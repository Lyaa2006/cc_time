"""One multi-probe train-trigger research session, derived from the test runner."""
import argparse, json, os, subprocess, sys, time
from argparse import Namespace
from pathlib import Path
import numpy as np
from .evo_adapter import load_dotenv
from .eia_task_context import fev_task_descriptions
from .timersi_full_history import DEFAULT_MAX_HISTORY_DAYS
from .dsh_process_freeze import preflight_scope
from .interfaces.datasets import load_panel, make_research_task
from .interfaces.backbones import checkpoint_for, make_tools


def configure_history_environment(legacy):
    """Expose causal history independently of train-stage template references."""
    os.environ.pop('TIMERSI_MY_METHOD_LIB', None)
    if legacy:
        os.environ.pop('TIMERSI_EIA_FULL_HISTORY', None)
    else:
        os.environ['TIMERSI_EIA_FULL_HISTORY'] = '1'


def main(argv=None):
    p=argparse.ArgumentParser();p.add_argument('--probes', type=int, default=6);p.add_argument('--shared-profile', type=Path);p.add_argument('--prompt', type=Path, required=True);p.add_argument('--output-dir',type=Path,required=True);p.add_argument('--native-cache-source',type=Path)
    p.add_argument('--backbone',choices=('timesfm25','chronos2'),default='timesfm25')
    p.add_argument('--cutoff',help='Daily trigger origin; defaults to 2025-11-15 for TimesFM and 2025-11-28 for Chronos-2')
    p.add_argument('--checkpoint',type=Path)
    p.add_argument('--max-history-days', type=int, default=DEFAULT_MAX_HISTORY_DAYS)
    p.add_argument('--legacy-research-history', action='store_true', help='Use only the original TimeRSI research memory instead of the full causal baseline ledger')
    p.add_argument('--chronos-device',default='cpu',help='Chronos-2 worker device, e.g. cpu or cuda:0')
    p.add_argument('--enable-api-network', action='store_true', help='Share host network with research and candidate processes for local APIs')
    p.add_argument('--timesfm-device',choices=('cpu','cuda:0'),default='cpu',help='TimesFM inference device; CUDA requires one visible GPU')
    library = p.add_mutually_exclusive_group()
    library.add_argument('--hide-method-library', dest='hide_method_library', action='store_true', default=True,
                         help='Hide the bundled TimeRSI method library (default)')
    library.add_argument('--show-method-library', dest='hide_method_library', action='store_false',
                         help='Expose the bundled TimeRSI method library for explicit comparison')
    p.add_argument('--experience-board', type=Path, help='Experience board JSONL; defaults to outputs/experience_boards/<backbone>.jsonl')
    p.add_argument('--experience-simulated-history', action='store_true', help='Explicitly allow later-created cards in historical replay')
    p.add_argument('--experience-statistical-weight', type=float, default=.5)
    p.add_argument('--experience-max-cards', type=int, default=4)
    p.add_argument('--kev-python', type=Path, help='Python interpreter for the local KEV worker')
    p.add_argument('--kev-runtime-path', type=Path, help='KEV runtime source directory')
    p.add_argument('--kev-model-cache', type=Path, help='Hugging Face cache containing KEV and its base model')
    p.add_argument('--kev-checkpoint-path', type=Path, help='Local KEV adapter checkpoint')
    p.add_argument('--kev-device', choices=('auto', 'cpu', 'cuda'), help='Device used by the KEV worker')
    p.add_argument('--kev-cuda-visible-devices', help='Physical CUDA device IDs visible only to the KEV worker')
    args=p.parse_args(argv)
    if args.max_history_days < 1: p.error('--max-history-days must be positive')
    if args.enable_api_network: os.environ['TIMERSI_EIA_API_NETWORK']='1'
    if args.probes < 1: p.error('--probes must be positive')
    if args.backbone=='timesfm25' and args.timesfm_device=='cpu' and os.environ.get('CUDA_VISIBLE_DEVICES')!='': raise RuntimeError('TimesFM CPU requires CUDA_VISIBLE_DEVICES to be empty')
    if args.backbone=='timesfm25' and args.timesfm_device=='cuda:0' and os.environ.get('CUDA_VISIBLE_DEVICES')=='': raise RuntimeError('TimesFM CUDA requested without a visible GPU')
    if args.backbone=='chronos2' and args.chronos_device.startswith('cuda:') and os.environ.get('CUDA_VISIBLE_DEVICES')=='':
        raise RuntimeError('Chronos-2 CUDA requested while CUDA_VISIBLE_DEVICES is empty')
    checkpoint=checkpoint_for(args.backbone, args.checkpoint).resolve()
    if not (checkpoint/'model.safetensors').is_file(): raise FileNotFoundError('Local backbone checkpoint is missing')
    cutoff=np.datetime64(args.cutoff or ('2025-11-15' if args.backbone=='timesfm25' else '2025-11-28'),'ns')
    if cutoff!=cutoff.astype('datetime64[D]').astype('datetime64[ns]'): raise ValueError('Cutoff must be a UTC daily origin')
    os.environ['TIMERSI_EIA_BACKBONE']=args.backbone
    os.environ['TIMERSI_EIA_POINT_OBJECTIVE']='1'
    if args.hide_method_library:
        os.environ['TIMERSI_EIA_HIDE_METHOD_LIBRARY']='1'
    else:
        os.environ.pop('TIMERSI_EIA_HIDE_METHOD_LIBRARY',None)
    os.environ.pop('TIMERSI_EIA_AGENT_INSTRUCTIONS', None)
    os.environ['TIMERSI_CHRONOS2_DEVICE']=args.chronos_device
    os.environ['TIMERSI_TIMESFM_DEVICE']=args.timesfm_device
    os.environ['TIMERSI_EIA_72']='1';os.environ['TIMERSI_EIA_RUNTIME']=str(Path(sys.prefix).resolve())
    configure_history_environment(args.legacy_research_history)
    load_dotenv(Path('/mnt/lyaa/time_series/.env'))
    local_kev = Path('/mnt/lyaa/time_series/artifacts')
    defaults = {'KEV_RUNTIME_PATH': local_kev/'kev-runtime', 'KEV_MODEL_CACHE': local_kev/'kev-model-cache',
                'KEV_CHECKPOINT_PATH': local_kev/'kev-model-cache/hub/models--jaredpalmer--kev-0.8b/snapshots/bf75a6a8848ea6960ff2ed108d9ed44c2941174f'}
    for env_key, path in defaults.items():
        if path.is_dir():
            os.environ.setdefault(env_key, str(path))
    for attr, env_key in [('kev_python','KEV_LOCAL_PYTHON'), ('kev_runtime_path','KEV_RUNTIME_PATH'),
                          ('kev_model_cache','KEV_MODEL_CACHE'), ('kev_checkpoint_path','KEV_CHECKPOINT_PATH'),
                          ('kev_device','KEV_LOCAL_DEVICE')]:
        value = getattr(args, attr)
        if value is not None:
            # Preserve the venv interpreter path: resolving its symlink skips pyvenv.cfg.
            os.environ[env_key] = str((value.absolute() if attr == 'kev_python' else value.resolve())
                                      if isinstance(value, Path) else value)
    if args.kev_cuda_visible_devices is not None:
        os.environ['KEV_CUDA_VISIBLE_DEVICES'] = args.kev_cuda_visible_devices
    if not os.environ.get('DEEPSEEK_API_KEY'):raise RuntimeError('DeepSeek API key missing')
    preflight_scope()
    subprocess.run(['bwrap','--unshare-all','--ro-bind','/','/','/usr/bin/true'],check=True)
    import datasets
    from timersi_u1.core import ProgramBank,write
    from timersi_u1.memory import MaturedMemory
    out=args.output_dir.resolve();out.mkdir(parents=True,exist_ok=False)
    board = args.experience_board or Path('outputs/experience_boards')/(args.backbone+'.jsonl')
    from .timersi_trigger_experience import prepare
    from .interfaces.train_ledger import load_train_ledger
    train_ledger, train_meta = load_train_ledger(args.backbone)
    profile_generator = None
    if args.shared_profile:
        def profile_generator(cutoff, horizon, output):
            import shutil
            data = json.loads(args.shared_profile.read_text())
            shutil.copy2(args.shared_profile, output)
            return data
    experience = prepare(cutoff=cutoff, backbone=args.backbone, board_path=board, ledger=train_ledger, profile_generator=profile_generator,
        output_dir=out/'trigger-experience', simulated_history=args.experience_simulated_history,
        statistical_weight=args.experience_statistical_weight, max_cards=args.experience_max_cards,
        checkpoint=checkpoint)
    panel = load_panel()
    times, causal, channels = panel.times, panel.causal, panel.channels
    task, scale_by_id, scale_end, start = make_research_task(panel, cutoff, args.backbone, out/'eia_first.parquet')
    root=out/'research';root.mkdir();datasets.config.HF_DATASETS_CACHE=root/'dataset-cache'
    if args.native_cache_source:
        import shutil
        shutil.copytree(args.native_cache_source,root/'native-cache')
    os.environ['TIMERSI_E185_ROOT']=str(root);os.environ['TIMERSI_E185_CONTROL']=str(out/'shared-compute')
    from timersi_u1.bootstrap import install
    install()
    from timersi_u1.search import export_program
    from .train_probe_search import search
    config=Namespace(task=task.task_name,backbone=args.backbone,checkpoint=str(checkpoint),output=str(root),device='cpu',max_items=64,
        iterations=args.probes,research_windows=7,selection_windows=0,selection_objective='equal-relative-nmae-nmse',
        method_library_policy='hidden' if args.hide_method_library else 'available',
        model='fable',effort='high',vertex_project='',vertex_region='global',agent_timeout=900,
        deployment_policy='global',research_design='old-style',parent_mixtures=[],interactive_research=True)
    config.trigger_experience = experience
    config.train_probe_instructions = args.prompt.read_text(encoding='utf-8')
    write(out/'manifest.json',{'cutoff':str(cutoff),'backbone':args.backbone,'checkpoint':str(checkpoint),
        'method_library_policy':'hidden' if args.hide_method_library else 'available',
        'native_device':args.chronos_device if args.backbone=='chronos2' else args.timesfm_device,
        'dataset_start':str(times[start]),'research_windows':7,
        'selection_windows':0,'objective':'0.5*(pooled_nMAE/raw_pooled_nMAE + pooled_nMSE/raw_pooled_nMSE); minimize','scales':'per-channel causal std strictly before '+str(scale_end),'probe_budget':args.probes,'context_hours':72,'horizon_hours':24,
        'native_cache_source':str(args.native_cache_source.resolve()) if args.native_cache_source else None,
        'api_network_enabled':os.environ.get('TIMERSI_EIA_API_NETWORK') == '1',
        'scope':'research/search stage only; no current window evaluation, deployment, or composition',
        'label_rule':'strictly before trigger; research offsets 7..1, no selection windows'})
    write(root/'RUN.json',{**vars(config),'research_only':True,'pid':os.getpid(),
        'history_protocol':'legacy' if args.legacy_research_history else 'bounded_strictly_mature_baseline_ledger', 'max_history_days':args.max_history_days})
    task.load_full_dataset(num_proc=1);write(root/'TASK.json',task.to_dict())
    if not args.legacy_research_history:
        from .timersi_full_history import FullBaselineHistory
        ledger, ledger_meta = train_ledger, train_meta
        if Path(ledger_meta['checkpoint']).resolve() != checkpoint:
            raise ValueError('history ledger checkpoint path does not match current backbone')
        config.full_history = FullBaselineHistory(ledger, channels, context_times=times, context_values=causal, context_steps=72, max_history_days=args.max_history_days)
    bank=ProgramBank();tools=make_tools(checkpoint, root/'native-cache');memory=MaturedMemory(root/'memory-private')
    history=[];previous=[];beg=time.monotonic()
    try:
        selected,result=search(config,root,task,task.get_window(0,num_proc=1),bank,tools,memory,history,previous,scale_by_id)
    finally:
        if tools.backend is not None and hasattr(tools.backend.forecaster, 'close'):
            tools.backend.forecaster.close()
    if result.get('agent_session',{}).get('agent_error') and not result['agent_session'].get('timeout_fallback'):
        raise RuntimeError('Research agent failed: '+result['agent_session']['agent_error'])
    (root/'selected_program.py').write_text(export_program(bank,selected))
    write(root/'PROGRAM-BANK.json',bank.records)
    write(out/'finished.json',{'status':'complete','selected':selected,'elapsed_seconds':time.monotonic()-beg,
        'probe_requests':result.get('probe_requests'),'agent_session':result.get('agent_session'),
        'point_scores':result.get('point_scores'),
        'raw_research':{'nMAE':result['raw_research']['nMAE'],'nMSE':result['raw_research']['nMSE']},
        'research_splits':json.loads((root/'epochs/e000/SPLITS.json').read_text()),'scope':'multi-probe research only'})
    print(json.dumps({'status':'complete','selected':selected,'seconds':time.monotonic()-beg}),flush=True)

if __name__=='__main__':main()
