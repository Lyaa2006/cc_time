"""Score cumulative windows of a completed causal EIA online replay."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .eia_fixed_ablation import load_inputs
from .evaluate_eia_original import original_metrics


def score_replay(output_dir, program_dir, backbone, start, windows=(7, 28, 56), *, fit_history_days=None):
    output_dir, program_dir = Path(output_dir), Path(program_dir)
    ledger, _, _, std, seasonal = load_inputs(backbone)
    start = np.datetime64(start, 'ns')
    requested = sorted(set(windows))
    if not requested or any(n <= 0 for n in requested): raise ValueError('invalid score windows')
    available = 0
    for day in range(max(requested)):
        origin = start + np.timedelta64(day, 'D')
        if not (output_dir/'predictions'/(str(origin.astype('datetime64[D]'))+'.npz')).is_file(): break
        available += 1
    complete = [n for n in requested if n <= available]
    expected = start + np.arange(available).astype('timedelta64[D]')
    indexes = np.searchsorted(ledger.issue_times, expected)
    if np.any(indexes >= len(ledger.issue_times)) or not np.array_equal(ledger.issue_times[indexes], expected):
        raise ValueError('baseline ledger does not contain all consecutive origins')
    forecasts = []
    for origin in expected:
        path = output_dir / 'predictions' / (str(origin.astype('datetime64[D]')) + '.npz')
        with np.load(path, allow_pickle=False) as data:
            if data['issue_time'].astype('datetime64[ns]') != origin:
                raise ValueError('prediction origin does not match its filename')
            forecasts.append(np.asarray(data['point'], dtype=float)[:, :, 0])
    pred = np.stack(forecasts) if forecasts else np.empty((0, *ledger.predictions.shape[1:]))
    base, truth, mask = ledger.predictions[indexes], ledger.targets[indexes], ledger.valid_mask[indexes]
    windows = {}
    for days in complete:
        raw = original_metrics(base[:days], truth[:days], mask[:days], std, seasonal)
        candidate = original_metrics(pred[:days], truth[:days], mask[:days], std, seasonal)
        improvements = {k: 100 * (raw[k] - candidate[k]) / raw[k]
                        for k in raw if k.startswith('test_') and raw[k] != 0}
        objective = .5 * (candidate['test_nMAE_train_std'] / raw['test_nMAE_train_std']
                          + candidate['test_nMSE_train_std'] / raw['test_nMSE_train_std'])
        windows[str(days)] = {'origins': days, 'start': str(expected[0]),
                              'end_inclusive': str(expected[days - 1]), 'baseline': raw,
                              'candidate': candidate, 'improvement_pct': improvements,
                              'equal_relative_nmae_nmse': objective}
    code = program_dir / 'candidate.py'
    report = {'backbone': backbone, 'candidate': str(code.resolve()),
              'candidate_sha256': hashlib.sha256(code.read_bytes()).hexdigest(),
              'scope': 'retrospective causal online replay; fixed candidate; no automatic trigger or publication',
              'history': 'strictly mature baseline ledger; candidate online state where implemented',
              'fit_history_days': fit_history_days, 'requested_windows': requested, 'completed_origins': available,
              'baseline': 'saved backbone point prediction ledger', 'windows': windows}
    path = output_dir / 'report.json'
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps(report, indent=2), flush=True)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir', required=True, type=Path)
    p.add_argument('--program-dir', required=True, type=Path)
    p.add_argument('--backbone', required=True, choices=('timesfm25', 'chronos2'))
    p.add_argument('--start', required=True)
    p.add_argument('--fit-history-days', type=int)
    p.add_argument('--windows', default='7,28,56')
    args = p.parse_args()
    score_replay(args.output_dir, args.program_dir, args.backbone, args.start,
                 [int(n) for n in args.windows.split(',')], fit_history_days=args.fit_history_days)


if __name__ == '__main__':
    main()
