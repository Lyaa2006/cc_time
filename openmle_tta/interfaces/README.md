# Dataset interfaces

`eia930/` holds the existing EIA panel, train/test ledgers and model inference
adapters. `nycbike/` holds separate NYCBIKE train-cache and TimesFM 3 adapter
drafts. Shared checkpoint selection and the panel type are in `backbones.py`
and `panel.py`. Research, trigger-profile and experience-card logic remain
outside these dataset packages.

The previous `interfaces.datasets`, `interfaces.train_ledger`,
`interfaces.test_ledger`, `interfaces.timersi_eia_chronos2`,
`interfaces.timersi_eia_timesfm25`, and top-level EIA model paths remain module
aliases so existing imports and patches reach the same implementations. Existing
EIA worker entry points remain unchanged. New code should use the dataset
package directly. The existing EIA ledger supports TimesFM 2.5 and Chronos-2;
adding the TimesFM 3 model adapter does not automatically add a TimesFM 3 EIA
ledger or experiment runner in this repository.

NYCBIKE is **not yet an integrated experiment**: the draft rejects research
histories with missing timestamps, has not been compared against cached native
forecasts, and has no runner, task-profile adapter, or completed evaluation.
Its model context is 2048 hours; the existing EIA interfaces retain their
72-hour protocol. `OPENMLE_NYCBIKE_TIMESFM3_TRAIN_CACHE` can override the local
NYCBIKE cache location. Raw data and roster remain external/local dependencies.

For new datasets, supply task metadata, source and cache validation, channel
IDs, forecast schedule, missing-data and time semantics, model inference
contract, and experiment settings. Reuse shared components after checking their
assumptions and record data and metadata provenance. The EIA task description
remains at `prompts/tasks/eia930.json`.
