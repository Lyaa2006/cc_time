"""Generate pre-outcome EIA TimesFM train trigger profiles with Claude Code."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import tempfile
import numpy as np
from .eia_fixed_ablation import PANEL
from .eia_timesfm_template_train_28day import CACHE, REQUESTS
from .online_ledger import ForecastLedger
from .template_experience_cards import event_context
from .evo_adapter import load_dotenv
from .eia_task_context import load_task_context

ROOT = Path(__file__).resolve().parents[1]
PROMPT = ROOT / 'prompts/trigger_profile_generic.txt'

def ledger_and_triggers():
    with np.load(PANEL, allow_pickle=False) as z:
        times = z['times'].astype('datetime64[ns]')
        observed = z['observed_targets'].astype(np.float32)
        panel_meta = json.loads(str(z['metadata'].item()))
    with np.load(CACHE, allow_pickle=False) as z:
        origins = np.asarray(z['origins'], int)
        predictions = np.asarray(z['predictions'], np.float32)
        meta = json.loads(str(z['metadata'].item()))
    issue = times[origins]
    if panel_meta['channels'] != meta['balancing_authorities'] or meta['horizon'] != 24 or np.any(np.diff(issue) != np.timedelta64(1, 'D')):
        raise ValueError('unaligned TimesFM train inputs')
    targets = np.stack([observed[i:i+24].T for i in origins])
    ledger = ForecastLedger(predictions, targets, issue, issue + np.timedelta64(24, 'h'), dataset_id='eia930', model_id='timesfm25', layout_id='eia930-train-h24', frequency_seconds=3600, protocol='eia930-train')
    return ledger, json.loads(REQUESTS.read_text())['historical_requests']

def generate_profile(retrieval, cutoff, out, trigger, timeout=600, *, strict_cutoff=False):
    """Prepare EIA task facts for the dataset-independent profile generator."""
    from .trigger_profile import generate_profile as generate
    with np.load(PANEL, allow_pickle=False) as panel:
        metadata = json.loads(str(panel['metadata'].item()))
    facts = load_task_context()
    facts.update(benchmark=metadata['benchmark'], channels=metadata['channels'])
    text, model, trace = generate(task_facts=facts, cutoff=cutoff,
        horizon_hours=retrieval['task']['horizon_hours'], statistics=retrieval['statistics'],
        out=out, trigger=trigger, timeout=timeout, strict_cutoff=strict_cutoff)
    retrieval['description']['profile'] = text
    return text, model, trace


def run_one(ledger, trigger, out, timeout, *, strict_cutoff=False):
    out.mkdir(parents=True, exist_ok=True)
    path = out / (trigger + '.json')
    if path.exists():
        return 'exists'
    retrieval = event_context(ledger, trigger)
    cutoff = trigger + 'T00:00:00Z'
    profile, model, trace = generate_profile(retrieval, cutoff, out, trigger, timeout, strict_cutoff=strict_cutoff)
    card = {'status':'pending_results', 'trigger':cutoff, 'retrieval_context':retrieval, 'text_profile':profile, 'text_generator':{'agent':'Claude Code', 'model':model, 'prompt':str(PROMPT.relative_to(ROOT)), 'trace':trace.name, 'input_prompt':trigger + '.prompt.txt', 'strict_cutoff':strict_cutoff}, 'generated_at_utc':datetime.now(timezone.utc).isoformat()}
    path.write_text(json.dumps(card, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    return 'completed'

def main():
    p = argparse.ArgumentParser(); p.add_argument('--output-dir', type=Path, required=True); p.add_argument('--limit', type=int); p.add_argument('--workers', type=int, default=1); p.add_argument('--timeout', type=int, default=600); p.add_argument('--strict-cutoff', action='store_true', help='Filter search results by pre-cutoff publication metadata'); p.add_argument('--dotenv', type=Path, default=Path('/mnt/lyaa/time_series/.env')); args = p.parse_args()
    load_dotenv(args.dotenv)
    ledger, triggers = ledger_and_triggers()
    failures = []
    if args.workers < 1: raise ValueError('workers must be positive')
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = {pool.submit(run_one, ledger, trigger, args.output_dir, args.timeout, strict_cutoff=args.strict_cutoff): trigger for trigger in triggers[:args.limit]}
        for job in as_completed(jobs):
            trigger = jobs[job]
            try: print(trigger, job.result(), flush=True)
            except Exception as exc:
                print(trigger, 'failed', str(exc), flush=True); failures.append(trigger)
    if failures: raise SystemExit('failed: ' + ', '.join(failures))
if __name__ == '__main__': main()
