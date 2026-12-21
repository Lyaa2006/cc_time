"""Run a multi-probe TimeRSI train session and score frozen pipelines."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
from .interfaces.train_ledger import TRAIN_END, load_train_ledger
from .interfaces.datasets import load_panel
from .interfaces.backbones import make_tools
from .evaluate_eia_original import original_metrics
from .timersi_full_history import DEFAULT_MAX_HISTORY_DAYS

ROOT = Path(__file__).resolve().parents[1]



def evaluation_indices(ledger, cutoff, boundary=TRAIN_END):
    cutoff = np.datetime64(cutoff, 'ns')
    expected = cutoff + np.arange(1, 57) * np.timedelta64(1, 'D')
    indices = np.searchsorted(ledger.issue_times, expected)
    if np.any(indices >= len(ledger.issue_times)) or not np.array_equal(ledger.issue_times[indices], expected):
        raise ValueError('56 consecutive post-trigger training origins are required')
    if np.any(ledger.label_available_at[indices] >= boundary):
        raise ValueError('56-day evidence must mature strictly before the training boundary')
    return indices


def evaluate(run_dir, cutoff, backbone, checkpoint, out, *, candidate, max_history_days=DEFAULT_MAX_HISTORY_DAYS):
    # Imports are delayed so argument validation does not load the model runtime.
    sys.path.insert(0, str(ROOT/'vendor/TimeRSI/src'))
    from timersi_u1.core import ProgramBank
    from timersi_u1.data import View
    from .timersi_full_history import FullBaselineHistory
    from .timersi_online_state import PersistentPipelineRunner
    ledger, meta = load_train_ledger(backbone)
    if Path(meta['checkpoint']).resolve() != Path(checkpoint).resolve():
        raise ValueError('checkpoint differs from the training cache default')
    ix = evaluation_indices(ledger, cutoff)
    panel = load_panel()
    times, causal, channels = panel.times, panel.causal, panel.channels
    stop = np.searchsorted(times, np.datetime64(cutoff, 'ns'))
    train = causal[:stop].astype(np.float64)
    if len(train) <= 24: raise ValueError('insufficient pre-trigger scale history')
    std = np.maximum(train.std(axis=0), 1e-6)
    seasonal = np.maximum(np.abs(train[24:] - train[:-24]).mean(axis=0), 1e-6)
    records = json.loads((Path(run_dir)/'research/PROGRAM-BANK.json').read_text())
    import re
    if not re.fullmatch(r'e000_candidate_\d{3}', candidate) or candidate not in records:
        raise ValueError('unknown frozen candidate')
    name = candidate
    number = int(name.rsplit('_', 1)[1])
    feedback = json.loads((Path(run_dir)/f'research/iterations/e000-iter-{number:03d}/R-FEEDBACK.json').read_text())
    if feedback.get('status') != 'complete' or name not in feedback.get('results', {}):
        raise ValueError('probe did not complete historical evaluation')
    out = Path(out); out.mkdir(parents=True, exist_ok=False)
    os.environ['TIMERSI_E185_ROOT'] = str(out.resolve())
    bank = ProgramBank(records)
    provider = FullBaselineHistory(ledger, channels, context_times=times, context_values=causal, context_steps=72, max_history_days=max_history_days)
    tools = make_tools(checkpoint, out/'native-cache')
    runner = PersistentPipelineRunner(out/'state', bank, name, tools, provider, scope=f'{backbone}:{cutoff}:train')
    predictions = []
    try:
        for i in ix:
            origin = ledger.issue_times[i]; pos = int(np.searchsorted(times, origin))
            if pos < 72 or pos + 24 > len(times) or times[pos] != origin: raise ValueError('missing context')
            x = causal[pos-72:pos].T
            items = [{'id': channel, 'y': x[k:k+1], 'observed': np.isfinite(x[k:k+1]), 'timestamps': times[pos-72:pos+24],
                      'known': {}, 'past': {}, 'static': {}} for k, channel in enumerate(channels)]
            view = View(items, 24, 24, ['target'], 'h')
            predictions.append(runner.step(view).point[:, :, 0])
    finally:
        if tools.backend is not None and hasattr(tools.backend.forecaster, 'close'):
            tools.backend.forecaster.close()
    pred = np.stack(predictions); base = ledger.predictions[ix]; target = ledger.targets[ix]; mask = ledger.valid_mask[ix]
    np.savez_compressed(out/'predictions.npz', prediction=pred, baseline=base, target=target, mask=mask, origins=ledger.issue_times[ix])
    windows = {}
    for n in (28, 56):
        b = original_metrics(base[:n], target[:n], mask[:n], std, seasonal)
        c = original_metrics(pred[:n], target[:n], mask[:n], std, seasonal)
        windows[str(n)] = {'baseline': b, 'candidate': c,
            'relative_improvement': {key: (b[key]-c[key])/abs(b[key]) if b[key] else None
                for key in b if key.startswith('test_')}}
    result = {'candidate': name, 'candidate_sha256': records[name]['sha256'],
              'first_origin': str(ledger.issue_times[ix[0]]), 'last_origin': str(ledger.issue_times[ix[-1]]),
              'evidence_available_at_utc': str(np.max(ledger.label_available_at[ix]))+'Z',
              'windows': windows, 'research_feedback': feedback['results'][name],
              'limitations': 'Retrospective replay; 28 days is a prefix of 56 days; results are not independent selection evidence.'}
    (out/'report.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    return result


def completed_candidates(run_dir):
    """Return only formally scored frozen candidates, in submission order."""
    root = Path(run_dir)/'research'
    records = json.loads((root/'PROGRAM-BANK.json').read_text())
    completed = []
    for path in sorted((root/'iterations').glob('e000-iter-*/R-FEEDBACK.json')):
        feedback = json.loads(path.read_text())
        if feedback.get('status') != 'complete':
            continue
        for name in feedback.get('results', {}):
            if name in records and name in json.loads((root/'RESEARCH-RESULT.json').read_text())['point_scores']:
                completed.append(name)
    return completed


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cutoff', required=True); p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--prompt', type=Path, default=ROOT/'prompts/train_probe_control.txt')
    p.add_argument('--backbone', choices=('timesfm25', 'chronos2'), default='timesfm25')
    p.add_argument('--max-history-days', type=int, default=DEFAULT_MAX_HISTORY_DAYS)
    p.add_argument('--probes', type=int, default=6); p.add_argument('--experience-board', type=Path, required=True)
    p.add_argument('--shared-profile-source', type=Path, help='Reuse a frozen trigger profile for a matched comparison')
    p.add_argument('--experience-simulated-history', action='store_true')
    p.add_argument('--timesfm-device', choices=('cpu', 'cuda:0'), default='cpu')
    p.add_argument('--chronos-device', default='cpu')
    p.add_argument('--enable-api-network', action='store_true', help='Share host network with research, probe and replay candidate processes')
    args = p.parse_args(argv)
    if args.enable_api_network: os.environ['TIMERSI_EIA_API_NETWORK'] = '1'
    if args.probes < 1: p.error('--probes must be positive')
    if args.max_history_days < 1: p.error('--max-history-days must be positive')
    cutoff = np.datetime64(args.cutoff, 'ns')
    if np.isnat(cutoff) or cutoff != cutoff.astype('datetime64[D]').astype('datetime64[ns]'): p.error('cutoff must be a UTC daily origin')
    prompt = args.prompt.resolve().read_text(encoding='utf-8')
    if not prompt.strip(): p.error('prompt must not be empty')
    frozen_profile = None
    if args.shared_profile_source:
        from .online_ledger import timestamp
        frozen_profile = json.loads(args.shared_profile_source.read_text(encoding='utf-8'))
        if (timestamp(frozen_profile['cutoff']) != cutoff or frozen_profile.get('horizon_hours') != 24
                or frozen_profile.get('status') != 'complete' or not frozen_profile.get('profile', '').strip()):
            raise ValueError('shared profile must match the cutoff and h24 task')
    ledger, meta = load_train_ledger(args.backbone)
    evaluation_indices(ledger, cutoff)
    out = args.output_dir.resolve(); out.mkdir(parents=True, exist_ok=False)
    (out/'prompt.txt').write_text(prompt, encoding='utf-8')
    manifest = {'cutoff':str(cutoff), 'backbone':args.backbone, 'probes':args.probes,
        'max_history_days':args.max_history_days, 'prompt_sha256':hashlib.sha256(prompt.encode()).hexdigest(), 'training_end_exclusive':str(TRAIN_END),
        'shared_profile_source':str(args.shared_profile_source.resolve()) if args.shared_profile_source else None,
        'research':'one interactive session; each frozen candidate has Raw parent; completed feedback is shared',
        'api_network_enabled':os.environ.get('TIMERSI_EIA_API_NETWORK') == '1',
        'checkpoint_provenance':meta['checkpoint_provenance']}
    (out/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    from .evo_adapter import load_dotenv
    from .eia_fixed_ablation import SOURCE
    from .eia_train_trigger_profiles import generate_profile
    from .template_experience_cards import event_context
    load_dotenv(SOURCE/'.env')
    shared_profile = out/'shared-profile.json'
    if frozen_profile is None:
        context = event_context(ledger, cutoff)
        text, model, trace = generate_profile(context, str(cutoff)+'Z', out, 'shared-profile')
        profile = {'status':'complete', 'profile':text, 'cutoff':str(cutoff)+'Z', 'horizon_hours':24, 'model':model, 'trace':trace.name}
        shared_profile.write_text(json.dumps(profile, indent=2, ensure_ascii=False)+'\n')
    else:
        profile = frozen_profile
        shared_profile.write_text(json.dumps(profile, indent=2, ensure_ascii=False)+'\n')
    if profile.get('status') != 'complete' or not profile.get('profile', '').strip():
        profile['source_status'] = profile.get('status')
        profile['status'] = 'complete'
        profile['profile'] = 'No verified external context is available for this trigger.'
        shared_profile.write_text(json.dumps(profile, indent=2, ensure_ascii=False)+'\n')
    run = out/'session'
    cmd = [sys.executable, '-m', 'openmle_tta.train_probe_research', '--output-dir', str(run),
           '--cutoff', str(cutoff), '--backbone', args.backbone, '--prompt', str(out/'prompt.txt'),
           '--probes', str(args.probes), '--max-history-days', str(args.max_history_days), '--experience-board', str(args.experience_board.resolve()),
           '--shared-profile', str(shared_profile), '--timesfm-device', args.timesfm_device,
           '--chronos-device', args.chronos_device]
    if args.experience_simulated_history: cmd.append('--experience-simulated-history')
    subprocess.run(cmd, check=True)
    candidates = completed_candidates(run)
    reports, failures = [], []
    env = dict(os.environ, TIMERSI_EIA_72='1', TIMERSI_EIA_BACKBONE=args.backbone,
               TIMERSI_EIA_RUNTIME=str(Path(sys.prefix).resolve()), TIMERSI_TIMESFM_DEVICE=args.timesfm_device,
               TIMERSI_CHRONOS2_DEVICE=args.chronos_device)
    (out/'evaluations').mkdir()
    for candidate in candidates:
        target = out/'evaluations'/candidate
        result = subprocess.run([sys.executable, '-m', 'openmle_tta.train_probe_score', '--run', str(run),
                '--candidate', candidate, '--cutoff', str(cutoff), '--backbone', args.backbone,
                '--checkpoint', meta['checkpoint'], '--max-history-days', str(args.max_history_days), '--output-dir', str(target)], env=env, check=False)
        if result.returncode:
            failures.append({'candidate':candidate, 'exit_code':result.returncode})
        else:
            reports.append(json.loads((target/'report.json').read_text()))
    summary = {'completed_research_candidates':candidates, 'evaluated_candidates':[r['candidate'] for r in reports],
               'evaluation_failures':failures, 'requested_probe_budget':args.probes}
    (out/'evaluation_summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    if not reports:
        raise RuntimeError('no probe completed future evaluation; see evaluation_summary.json')
    from .train_probe_cards import write_card
    write_card(out, reports, args.experience_board)

if __name__ == '__main__': main()
