"""Neutral instructions for EIA point-forecast research."""

GUIDE = '''Develop a complete, self-contained forecasting pipeline for the configured task.
Read INPUT.json, API.md and research-data/INDEX.json; follow their data, objective,
and interface contracts. Compare candidates with the unchanged backbone, which
is always eligible to win. No particular mechanism or experiment is required.

Deliver code in program/ that can be repeatedly run after publication and adapt
as new feedback becomes available. Implement the prediction and online interfaces
specified in API.md; reuse fitted state and update it incrementally where feasible,
and explain any necessary full refits. Keep runtime helpers in program/.
Use only information available at each forecast origin. Available history is an upper
bound; choose the fitting window based on the method and evidence. When API.md permits it,
you may incorporate available external data into the pipeline and test it with probes.

Use the phase instructions in INPUT.json and the supplied research helper. Run probe.py
with the Python executable in INPUT.json for feedback.
Be mindful of `session_wall_limit_seconds` in INPUT.json and allow time for probe
evaluation, feedback and final selection.
Stop background commands by their task ID or PID, not by broad process-name matches.
A failed probe counts toward the budget. Completed probes, code and feedback are in
archive/probe-NNN/. Only Raw and completed
probes are eligible for selection. Save hypotheses and limitations in notes/ and
local exploration in eda/. Reference code in method_library/ is optional; its examples and evaluation text
do not override this task's objective or information boundaries. Do not access
other runs, credentials, or unprovided data; do not install packages or run git.
'''

API = '''# EIA point research API

Each candidate defines `predict(view, tools, memory) -> Forecast` in
`program/candidate.py`. `view.items` contains one entry per series, each with
`id`, `y` [1,72], and `timestamps` spanning history plus the 24-hour horizon.
`view.horizon` is 24 and `view.targets` names the targets. `tools.native(view)`
returns the configured backbone's Forecast with point [N,24,1] and ordered
quantiles [N,24,1,9]. Existing `tools.timesfm(view)` remains a compatibility
entry point and calls the configured backend; `tools.chronos2(view)` is available
when Chronos-2 is configured. No native covariates or shorter native contexts are
supported; differenced inputs are unavailable. Forecast point estimates are the
values evaluated by this task. The output
requires finite point forecasts and nine ordered quantiles.

Minimize point_objective = 0.5 * (pooled nMAE / Raw pooled nMAE + pooled nMSE /
Raw pooled nMSE), using fixed per-channel training standard deviations and finite
target points. Raw scores 1. Report nMAE and nMSE separately. Research truths may
score historical experiments but cannot be model inputs. No separate selection,
future test, or publication occurs in this research-only run.

For local comparisons use all historical folds in research-data/INDEX.json:

```python
import json, sys
from pathlib import Path
from timersi_u1.research_sdk import load_fold
sys.path.insert(0, 'research-data')
from point_objective import score_all
root = Path('research-data')
index = json.loads((root / 'INDEX.json').read_text())
forecasts = {}
for fold in index['folds']:
    offset = fold['offset']
    view, raw, evidence = load_fold(root, offset)
    forecasts[offset] = raw  # Replace with the candidate forecast.
print(score_all(root, forecasts))
```

`score_all` returns pooled nMAE, nMSE, Raw denominators, and point_objective.
`CachedRaw` only serves the unchanged historical view; new native inputs require
a real probe. Use `score_all` across all folds for the pooled point
objective, not the per-fold result. Memory must contain only matured records.
tools.cached_array(operation, inputs, compute) reuses a pure numerical result when
the program, operation and all inputs match. Include all data and parameters in
inputs; do not cache stateful or random computations without their full state.
A probe returns its real executor metrics and an archive of the frozen code and
historical forecasts. Do not inspect private executor files or future targets.
'''


def backbone_notice(name):
    if name == 'chronos2':
        return ('Configured backbone: Chronos-2. All EIA channels are forecast '
                'jointly in canonical order. Its native point is its 0.5 quantile.\n')
    if name == 'timesfm25':
        return 'Configured backbone: TimesFM 2.5.\n'
    raise ValueError('Unsupported EIA backbone')


def point_api(backbone, full_history, allow_external_research=False, allow_candidate_api=False, max_history_days=None):
    """Describe the actual task and state capabilities of this invocation."""
    text = API + "\n" + backbone_notice(backbone)
    if full_history:
        text += '''
`predict_online(view, tools, memory, state) -> (Forecast, state)` is invoked
chronologically for each frozen candidate; also implement `predict(view, tools,
memory)` for legacy callers. State starts as None and must be JSON-serializable
(no NaN, 10 MB maximum); stateless methods may return empty state. Each probe
starts fresh. For incremental updates, track a watermark and process each newly
matured origin exactly once; preserve learned information unless the method
explicitly forgets it. Never use state from a later origin.

Memory contains strictly matured raw baseline forecasts and targets at each
origin. Raw records include ids, targets, starts, ends, label_available_at,
point[N,H,1], truth[N,H,1], and context[72,N] when supplied. Historical
quantiles are unavailable (None); do not fabricate them. Memory does not expand
the native context.

For local online testing use `research_sdk.run_local_sequence('research-data',
'program')`: it supplies each fold's mature history, calls `predict_online` if
present, and carries state chronologically. It returns forecasts by offset for
`score_all`. `run_local` automatically supplies that fold's mature history but
calls only `predict`, with no carried state; explicitly passing memory overrides
this. Local tests use cached native inputs and do not replace a real probe.
'''
        if max_history_days is not None:
            text += f'\nHistorical records are limited to the {max_history_days} days preceding each forecast origin.\n'
    else:
        text += ("\nThe legacy research history does not supply persistent online state; "
                 "do not assume predict_online will be called.\n")
    if allow_external_research:
        text += ("\nExternal data services: geo discovery at http://127.0.0.1:8766/; "
                 "weather discovery at http://127.0.0.1:8768/. Weather supports "
                 "coordinate-only batch queries via POST /v1/weather/forecast/batch; "
                 "see its metadata endpoint for the request contract. Use each forecast's "
                 "actual origin when requesting data. Handle missing data and failures.\n")
        text += ("External data can be incorporated into candidate pipelines; both "
                 "the candidate executor and online runner can access these services "
                 "when running.\n" if allow_candidate_api else
                 "Only research can access these services; candidate executors and "
                 "online pipelines cannot access them.\n")
    else:
        text += "\nExternal data services are not available in this run.\n"
    return text
