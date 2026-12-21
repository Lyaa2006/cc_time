# Trigger-based forecasting probes

This repository contains the EIA trigger experiment with separate train and test research prompts. Both stages default to six probes. Experience retrieval combines statistical ranking and KEV text ranking; the test runner also supports a no-experience ablation.

The dataset and backbone adapters live in `openmle_tta/interfaces`. Configure local artifacts with `OPENMLE_EIA_PANEL`, `OPENMLE_TRAIN_CACHE_ROOT`, `OPENMLE_TEST_TRAJECTORY_ROOT`, `OPENMLE_TIMESFM25_CHECKPOINT`, and `OPENMLE_CHRONOS2_CHECKPOINT`. The original local paths remain defaults for compatibility. Data, model weights, logs and experiment output are not included.

Entry points:

- `python -m openmle_tta.train_probe_pipeline --help`
- `python -m openmle_tta.run_timersi_eia_point_phase1 --help`
- `python -m openmle_tta.run_timersi_eia_closed_loop --help`

The closed-loop runner preserves the original retrospective experiment's seed paths and requires the corresponding local artifacts. This snapshot does not change the existing API configuration or provide a self-contained service. TimeRSI source is included under `vendor/TimeRSI` and retains its license. Install the runtime dependencies and add `vendor/TimeRSI/src` to `PYTHONPATH` before running.
