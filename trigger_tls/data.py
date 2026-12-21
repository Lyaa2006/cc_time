"""Build one raw-metric timeline per benchmark from issued forecasts and revealed targets."""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[1]
SOURCE = Path(os.environ.get("OPENMLE_TTA_DATA_ROOT", "/mnt/lyaa/time_series"))
TRACE_ROOT = SOURCE / "trigger/datasets/performance_v1"
CACHE = {
    "nycbike": "outputs/nycbike_train_deepseek_rollout_cache_v1/chronos2.npz",
    "nyctaxi": "outputs/nyctaxi_chronos2_train_rollout_cache_v1/chronos2.npz",
    "eia930": "outputs/eia930_load_chronos2_train_rollout_cache_v1/chronos2.npz",
}


def revealed_metrics(prediction, target):
    """Score one fully revealed forecast without a reference baseline."""
    diff = np.asarray(prediction, np.float64) - np.asarray(target, np.float64)
    good = np.isfinite(diff)
    if not good.any():
        return np.array([np.nan, np.nan, np.nan], np.float32)
    err = diff[good]
    return np.array([np.abs(err).mean(), np.square(err).mean(), err.mean()], np.float32)


def load_metric_timeline(benchmark: str):
    """Return daily issue timestamps and [MAE, MSE, Bias] for the frozen model.

    All targets are used only after their 24-hour horizon has finished. The
    caller enforces strict availability before building every history window.
    """
    if benchmark in ("nycbike", "nyctaxi", "eia930"):
        with np.load(SOURCE / CACHE[benchmark], allow_pickle=False) as z:
            origins = np.asarray(z["starts" if benchmark == "nycbike" else "origins"], np.int64)
            predictions = np.asarray(z["predictions"], np.float32)
            metadata = json.loads(str(z["metadata"].item()))
        if benchmark == "eia930":
            with np.load(SOURCE / "data/derived/energybench_eia930_load_v1/panel.npz", allow_pickle=False) as z:
                observed = np.asarray(z["observed_targets"], np.float32)
                times = np.asarray(z["times"], dtype="datetime64[ns]")
                channel_names = json.loads(str(z["metadata"].item()))["channels"]
            if metadata["balancing_authorities"] != channel_names:
                raise ValueError("EIA forecast and target channels differ")
        else:
            os.environ.setdefault("TRAFFIC_DATASET_ROOT", str(SOURCE / "benchmark/data/Traffic-Demand-Bench/datasets"))
            sys.path.insert(0, str(REPO / "benchmark/data/Traffic-Demand-Bench"))
            from eval_tsfm.data import load_dataset
            from eval_tsfm.protocol import apply_setting
            apply_setting("A")
            dataset = load_dataset(benchmark.upper())
            ids = np.asarray(metadata["active_node_indices"], np.int64)
            observed = np.asarray(dataset.data[:, ids], np.float32)
            times = np.asarray(dataset.times, dtype="datetime64[ns]")
        if predictions.shape[0] != len(origins) or predictions.shape[2] != 24:
            raise ValueError("forecast cache has an unexpected shape")
        metrics = np.stack([revealed_metrics(predictions[i], observed[o:o + 24].T)
                            for i, o in enumerate(origins)])
        return times[origins], metrics
    if benchmark == "airquality":
        return _airquality_timeline()
    raise ValueError("benchmark must be nycbike, nyctaxi, airquality or eia930")


def _airquality_timeline():
    import h5py
    cache = SOURCE / "outputs/airquality_train_trajectory_cache_h24_v1/chronos2"
    schedule = json.loads((cache / "schedule.json").read_text())
    n = int(schedule["origins"])
    sums = np.zeros((n, 3), np.float64)
    counts = np.zeros(n, np.int64)
    files = [h5py.File(SOURCE / f"benchmark/data/AirQualityBench/aq_compact_{year}.h5", "r")
             for year in schedule["years"]]
    offsets = np.cumsum([0] + [len(f["values"]) for f in files])
    try:
        for path in sorted((cache / "chunks").glob("*.npz")):
            match = re.fullmatch(r"o(\d+)_(\d+)_s(\d+)_(\d+)\.npz", path.name)
            if match is None:
                continue
            first, last, station_first, station_last = map(int, match.groups())
            with np.load(path, allow_pickle=False) as z:
                origins = np.asarray(z["origins"], np.int64)
                predictions = np.asarray(z["predictions"], np.float32)
                stations = np.asarray(z["station_indices"], np.int64)
            if not np.array_equal(stations, np.arange(station_first, station_last)):
                raise ValueError("AirQuality station shard mismatch")
            if len(origins) != last - first:
                raise ValueError("AirQuality origin shard mismatch")
            year = int(np.searchsorted(offsets, origins[0], side="right") - 1)
            local = int(origins[0] - offsets[year])
            if local + len(origins) * 24 <= len(files[year]["values"]):
                shape = (len(origins), 24, station_last - station_first, int(schedule["pollutants"]))
                stop = local + len(origins) * 24
                target = np.asarray(files[year]["values"][local:stop, station_first:station_last], np.float32).reshape(shape).transpose(0, 2, 3, 1)
                mask = np.asarray(files[year]["masks"][local:stop, station_first:station_last], bool).reshape(shape).transpose(0, 2, 3, 1)
                diff = predictions - target
                valid = mask & np.isfinite(diff)
                safe = np.where(valid, diff, 0).astype(np.float64)
                counts[first:last] += valid.sum(axis=(1, 2, 3))
                sums[first:last, 0] += np.abs(safe).sum(axis=(1, 2, 3))
                sums[first:last, 1] += np.square(safe).sum(axis=(1, 2, 3))
                sums[first:last, 2] += safe.sum(axis=(1, 2, 3))
            else:
                for k, origin in enumerate(origins):
                    year = int(np.searchsorted(offsets, origin, side="right") - 1)
                    local = int(origin - offsets[year])
                    if local + 24 > len(files[year]["values"]):
                        raise ValueError("AirQuality forecast crosses a target-file boundary")
                    target = np.asarray(files[year]["values"][local:local + 24, station_first:station_last], np.float32).transpose(1, 2, 0)
                    mask = np.asarray(files[year]["masks"][local:local + 24, station_first:station_last], bool).transpose(1, 2, 0)
                    diff = predictions[k] - target
                    valid = mask & np.isfinite(diff)
                    error = diff[valid].astype(np.float64)
                    counts[first + k] += len(error)
                    sums[first + k] += (np.abs(error).sum(), np.square(error).sum(), error.sum())
    finally:
        for f in files:
            f.close()
    metrics = (sums / np.maximum(counts[:, None], 1)).astype(np.float32)
    metrics[counts == 0] = np.nan
    origins = int(schedule["origin_first"]) + 24 * np.arange(n, dtype=np.int64)
    times = np.datetime64("2021-01-01T00:00:00", "ns") + origins.astype("timedelta64[h]")
    return times, metrics


def load_trace_rows(benchmark: str):
    root = TRACE_ROOT / benchmark
    with np.load(root / "trigger_dataset.npz", allow_pickle=False) as z:
        hard = np.asarray(z["y"], np.int8)
        cutoff_ns = np.asarray(z["cutoff_time_ns"], np.int64)
    rows = [json.loads(line) for line in (root / "rows.jsonl").open()]
    if len(rows) != len(hard) or any(row["label"]["y"] != int(hard[i]) for i, row in enumerate(rows)):
        raise ValueError("Trace rows and Oracle labels disagree")
    return cutoff_ns.astype("datetime64[ns]"), hard, rows


def build_windows(benchmark: str, *, window: int = 28):
    """Pair unchanged Oracle labels with strictly prior, fully revealed metrics."""
    times, metrics = load_metric_timeline(benchmark)
    cutoffs, hard, rows = load_trace_rows(benchmark)
    if not np.all(np.diff(times.astype("int64")) > 0):
        raise ValueError("metric issue times must be strictly increasing")
    index = {int(t.astype("int64")): i for i, t in enumerate(times)}
    windows, labels, stamps, keys = [], [], [], []
    dropped = 0
    for row_number, (cutoff, label, row) in enumerate(zip(cutoffs, hard, rows)):
        # Oracle thresholds were fitted on the earliest 365 calendar rows.
        # Their values are retrospective for those rows, so do not use them
        # in training, calibration, or reported evaluation.
        if row_number < 365:
            dropped += 1
            continue
        t = index.get(int(cutoff.astype("int64")))
        if t is None:
            dropped += 1
            continue
        # A daily 24h target ending exactly at cutoff is treated as unrevealed.
        eligible = np.flatnonzero(times + np.timedelta64(24, "h") < cutoff)
        if len(eligible) < window:
            dropped += 1
            continue
        history = eligible[-window:]
        if not np.all(np.diff(times[history]).astype("timedelta64[h]").astype(int) == 24):
            dropped += 1
            continue
        x = metrics[history]
        if not np.isfinite(x).all():
            dropped += 1
            continue
        windows.append(x)
        labels.append(int(label))
        stamps.append(cutoff)
        keys.append(row.get("parent_trace_id", benchmark + ":frozen"))
    if not windows:
        raise ValueError("no causal windows align with the existing Trace")
    return np.stack(windows), np.asarray(labels, np.int8), np.asarray(stamps), keys, dropped
