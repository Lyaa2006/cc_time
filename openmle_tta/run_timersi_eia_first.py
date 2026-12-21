"""One EIA h24 first-trigger TimeRSI adaptation; no automatic publication."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from .evo_adapter import load_dotenv
from .timersi_eia_task import make_dataset
from .dsh_process_freeze import preflight_scope

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = Path('/mnt/lyaa/time_series/foundation_baselines/foundation_baselines/weights/timesfm-2.5')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--phase1-only', action='store_true',
                        help='Run the EIA point-objective research stage only')
    args, remaining = parser.parse_known_args()
    if args.phase1_only:
        from .run_timersi_eia_point_phase1 import main as phase1_main
        phase1_main(['--output-dir', str(args.output_dir), *remaining])
        return
    if remaining:
        parser.error('unrecognized arguments: ' + ' '.join(remaining))
    os.environ['TIMERSI_EIA_72'] = '1'
    os.environ['TIMERSI_EIA_RUNTIME'] = str(Path(sys.prefix).resolve())
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise RuntimeError('Set CUDA_VISIBLE_DEVICES empty before starting Python')
    load_dotenv(Path('/mnt/lyaa/time_series/.env'))
    if not os.environ.get('DEEPSEEK_API_KEY'):
        raise RuntimeError('DeepSeek API key missing')
    if not (CHECKPOINT/'model.safetensors').is_file():
        raise RuntimeError('TimesFM 2.5 checkpoint missing')
    preflight_scope()
    subprocess.run(['bwrap','--unshare-all','--ro-bind','/','/','/usr/bin/true'],check=True)
    from timersi_u1.fev_adapter import TimeRSIConfig
    from timersi_u1.task_process import fit_predict
    import fev
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    manifest = make_dataset(out/'eia_first.parquet')
    manifest.update(backbone='timesfm-2.5', device='cpu', agent='claude-code',
                    provider='DeepSeek Anthropic-compatible API', model='deepseek-chat',
                    research_folds=3, selection_folds=1, initial_probes=12,
                    max_research_items=64, original_time_rsi_model='Fable 5 / TimesFM 3.0',
                    execution='bubblewrap, not original Docker',
                    eia_context_rule='72 observed hours per model call; strictly mature labels')
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    task=fev.Task(dataset_path=str(out/'eia_first.parquet'), task_name=manifest['task_name'],
        initial_cutoff=manifest['initial_cutoff'], horizon=24, num_windows=1,
        min_context_length=72, max_context_length=72, seasonality=24, target='target',
        past_dynamic_columns=['causal_input'], quantile_levels=[i/10 for i in range(1,10)],
        eval_metric='SQL', extra_metrics=['MASE','WAPE','WQL'])
    _, timing, run_dir = fit_predict(task, TimeRSIConfig(checkpoint_path=str(CHECKPOINT),
        vertex_project='', run_root=str(out/'runs'), device='cpu'))
    (out/'finished.json').write_text(json.dumps(dict(run_dir=str(run_dir),timing=timing),indent=2)+'\n')


if __name__ == '__main__':
    main()
