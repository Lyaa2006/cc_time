"""Docker isolation with narrow, credential-free Unix RPC interfaces."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import pickle
import shutil
import socketserver
import subprocess
import tempfile
import threading
import time
import uuid
import numpy as np
from .core import Forecast,write
from .isolation_wire import pack,unpack

class Server(socketserver.ThreadingUnixStreamServer):
    daemon_threads=True

class Handler(socketserver.StreamRequestHandler):
    def handle(self):
        try:
            request=unpack(json.loads(self.rfile.readline()))
            answer={'result':pack(self.server.callback(request))}
        except Exception as exc:answer={'error':f'{type(exc).__name__}: {exc}'}
        self.wfile.write(json.dumps(answer).encode()+b'\n')

@contextmanager
def broker(callback, name):
    with tempfile.TemporaryDirectory(prefix='timersi-broker-') as directory:
        folder=Path(directory);server=Server(str(folder/name),Handler);server.callback=callback
        thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        try:yield folder
        finally:server.shutdown();server.server_close();thread.join()

def docker_command(workspace, broker_dir=None, name=None):
    workspace=Path(workspace).resolve()
    package=Path(__file__).resolve().parents[1]
    command=['docker','run','--rm','--init','--name',name or 'timersi-'+uuid.uuid4().hex,
        '--network','none','--read-only','--cap-drop=ALL','--security-opt','no-new-privileges',
        '--user',f'{os.getuid()}:{os.getgid()}','--pids-limit','256','--cpus','8','--memory','16g',
        '--tmpfs','/tmp:rw,nosuid,nodev,size=2g','--env','HOME=/tmp/home','--env','PYTHONDONTWRITEBYTECODE=1',
        '--mount',f'type=bind,src={workspace},dst={workspace}',
        '--mount',f'type=bind,src={package},dst=/opt/timersi/src,readonly',
        '--workdir',str(workspace)]
    if broker_dir:command+=['--mount',f'type=bind,src={broker_dir},dst=/broker,readonly']
    return command

def image():return os.environ.get('TIMERSI_ISOLATION_IMAGE','timersi-isolation:1.1')

def share_host_network(command):
    """Opt in to the host network; loopback APIs are otherwise unreachable."""
    command[command.index('--unshare-all')+1:command.index('--unshare-all')+1] = ['--share-net']
    return command

def validate_workspace(workspace):
    """Host-side RPC must not follow links created by container code."""
    root=Path(workspace)
    for directory,folders,files in os.walk(root,followlinks=False):
        for name in folders+files:
            if (Path(directory)/name).is_symlink():
                raise ValueError('Workspace links are not accepted by the evaluator')

@contextmanager
def frozen_workspace(workspace):
    """Stop writers while the host snapshots a probe and publishes its response."""
    receipt=Path(workspace).parent/'ISOLATION.json'
    if os.environ.get('TIMERSI_EIA_72') == '1':
        from openmle_tta.dsh_process_freeze import frozen_scope
        record=json.loads(receipt.read_text())
        pid=json.loads((Path(workspace).parent/'AGENT-PID.json').read_text())['pid']
        with frozen_scope(pid,record['systemd_unit']):
            validate_workspace(workspace)
            yield
        return
    name=json.loads(receipt.read_text())['container_name'] if receipt.exists() else None
    paused=False
    if name:
        state=subprocess.run(['docker','pause',name],capture_output=True)
        paused=state.returncode==0
        if not paused:
            # The session may already have exited. Never read while it is running.
            alive=subprocess.run(['docker','inspect','--format','{{.State.Running}}',name],capture_output=True,text=True)
            if alive.returncode==0 and alive.stdout.strip()=='true':raise RuntimeError('Unable to freeze probe workspace')
    try:
        validate_workspace(workspace)
        yield
    finally:
        if paused:subprocess.run(['docker','unpause',name],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)

def vertex_callback(model, project, region):
    # Credentials stay on the host. There is no general URL, file or shell RPC.
    import requests
    token=[None,0.]
    base=model.removesuffix('[1m]')
    hostname='aiplatform.googleapis.com' if region=='global' else f'{region}-aiplatform.googleapis.com'
    url=f'https://{hostname}/v1/projects/{project}/locations/{region}/publishers/anthropic/models/{base}:streamRawPredict'
    def invoke(request):
        if time.monotonic()-token[1]>2400 or not token[0]:
            token[0]=subprocess.check_output(['gcloud','auth','application-default','print-access-token'],text=True,stderr=subprocess.DEVNULL).strip()
            token[1]=time.monotonic()
        payload=dict(request['body']);requested=payload.pop('model','').removesuffix('[1m]')
        if requested!=base:raise ValueError('The broker only serves the configured model')
        payload['anthropic_version']='vertex-2023-10-16'
        headers={'Authorization':'Bearer '+token[0],'Content-Type':'application/json'}
        headers.update({k:v for k,v in request.get('headers',{}).items() if k.lower()=='anthropic-beta'})
        response=requests.post(url,headers=headers,json=payload,timeout=1500)
        return {'status':response.status_code,'content_type':response.headers.get('Content-Type','application/json'),'body':response.text}
    return invoke

def eia_bwrap(workspace, broker_dir):
    """Minimal networkless filesystem; only the workspace and RPC socket are writable."""
    runtime=Path(os.environ['TIMERSI_EIA_RUNTIME']).resolve()
    package=Path(__file__).resolve().parents[1]
    cmd=['bwrap','--die-with-parent','--new-session','--unshare-all',
         '--ro-bind','/usr','/usr','--ro-bind','/bin','/bin',
         '--ro-bind','/lib','/lib','--ro-bind','/lib64','/lib64',
         '--proc','/proc','--dev','/dev','--tmpfs','/tmp',
         '--ro-bind',str(runtime),str(runtime),
         '--ro-bind',str(package),'/opt/timersi/src',
         '--bind',str(workspace),str(workspace),
         '--ro-bind',str(broker_dir),'/broker']
    if os.environ.get('TIMERSI_EIA_HIDE_METHOD_LIBRARY') == '1':
        # The workspace copy is omitted separately. Mask the mounted package too,
        # so the isolated agent/candidate cannot import the original references.
        cmd += ['--tmpfs','/opt/timersi/src/timersi_u1/method_library',
                '--remount-ro','/opt/timersi/src/timersi_u1/method_library']
    for key in os.environ:
        cmd += ['--unsetenv',key]
    cmd += ['--setenv','HOME','/tmp','--setenv','PATH',str(runtime/'bin')+':/usr/bin:/bin',
         '--setenv','PYTHONPATH','/opt/timersi/src','--setenv','PYTHONDONTWRITEBYTECODE','1',
         '--setenv','TIMERSI_EIA_72','1','--setenv','OMP_NUM_THREADS','4',
         '--chdir',str(workspace)]
    backbone = os.environ.get('TIMERSI_EIA_BACKBONE', 'timesfm25')
    if backbone not in ('timesfm25', 'chronos2'):
        raise ValueError('Unsupported EIA backbone')
    cmd += ['--setenv','TIMERSI_EIA_BACKBONE',backbone]
    if os.environ.get('TIMERSI_EIA_HIDE_METHOD_LIBRARY') == '1':
        cmd += ['--setenv','TIMERSI_EIA_HIDE_METHOD_LIBRARY','1']
    return cmd

def deepseek_callback(model):
    import requests
    key=os.environ['DEEPSEEK_API_KEY']
    def invoke(request):
        payload=dict(request['body'])
        if payload.get('model') != model:raise ValueError('Unexpected DeepSeek model')
        headers={'x-api-key':key,'anthropic-version':'2023-06-01','content-type':'application/json'}
        configured_base = os.environ.get('DEEPSEEK_BASE_URL', '').rstrip('/')
        url = (configured_base + '/messages' if configured_base.endswith('/v1')
               else configured_base + '/v1/messages') if configured_base else 'https://api.deepseek.com/anthropic/v1/messages'
        response=requests.post(url,
            headers=headers,json=payload,timeout=1500)
        return {'status':response.status_code,'content_type':response.headers.get('Content-Type','application/json'),'body':response.text}
    return invoke

@contextmanager
def agent_launch(command, workspace, model, effort, project, region):
    if os.environ.get('TIMERSI_EIA_72') == '1':
        executable=Path(os.environ.get('CLAUDE_CODE_BINARY') or shutil.which('claude')).resolve()
        unit='timersi-eia-'+uuid.uuid4().hex
        runtime=Path(os.environ['TIMERSI_EIA_RUNTIME']).resolve()
        with broker(deepseek_callback(model),'messages.sock') as endpoint:
            cli=['/opt/claude','--bare','--print','--model',model,'--effort',effort,
                 '--output-format','stream-json','--verbose','--max-turns',command[command.index('--max-turns')+1],
                 '--permission-mode','acceptEdits','--tools','Read,Write,Edit,Bash',
                 '--allowedTools','Read','Write','Edit','Bash','--setting-sources','','--',command[-1]]
            bubble=eia_bwrap(workspace,endpoint)+['--ro-bind',str(executable),'/opt/claude',
                str(runtime/'bin/python'),'-m','timersi_u1.isolated_agent',*cli]
            agent_network = (os.environ.get('TIMERSI_TRAIN_AGENT_NETWORK') == '1' or
                             os.environ.get('TIMERSI_EIA_API_NETWORK') == '1')
            if agent_network:
                share_host_network(bubble)
                bubble[ bubble.index('--share-net') + 1 : bubble.index('--share-net') + 1 ] = [
                    '--ro-bind', '/etc/resolv.conf', '/etc/resolv.conf',
                    '--ro-bind', '/etc/ssl', '/etc/ssl']
                insert_at = bubble.index('--chdir')
                proxy_env = []
                for key in ('http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY', 'all_proxy', 'NO_PROXY', 'no_proxy'):
                    if os.environ.get(key):
                        proxy_env += ['--setenv', key, os.environ[key]]
                proxy_env += ['--setenv', 'NO_PROXY', '127.0.0.1,localhost', '--setenv', 'no_proxy', '127.0.0.1,localhost']
                bubble[insert_at:insert_at] = proxy_env
            write(Path(workspace).parent/'ISOLATION.json',dict(filesystem='workspace and read-only runtime',
                network=('host network shared with agent and candidate' if os.environ.get('TIMERSI_EIA_API_NETWORK') == '1' else 'agent internet enabled; candidate remains networkless') if agent_network else 'none; DeepSeek messages-only Unix broker',systemd_unit=unit,
                method_library='hidden' if os.environ.get('TIMERSI_EIA_HIDE_METHOD_LIBRARY') == '1' else 'available'))
            yield ['systemd-run','--user','--scope','--quiet','--unit='+unit]+bubble
            validate_workspace(workspace)
        return
    if not project:raise ValueError('Set TIMERSI_VERTEX_PROJECT for the isolated provider broker')
    executable=Path(os.environ.get('CLAUDE_CODE_BINARY') or shutil.which('claude')).resolve()
    name='timersi-agent-'+uuid.uuid4().hex
    with broker(vertex_callback(model,project,region),'messages.sock') as endpoint:
        cli=['/opt/claude','--bare','--print','--model',model,'--effort',effort,
             '--output-format','stream-json','--verbose','--max-turns',command[command.index('--max-turns')+1],
             '--permission-mode','acceptEdits','--tools','Read,Write,Edit,Bash',
             '--allowedTools','Read','Write','Edit','Bash','--setting-sources','','--',command[-1]]
        docker=docker_command(workspace,endpoint,name)+['--mount',f'type=bind,src={executable},dst=/opt/claude,readonly',
            image(),'python','-m','timersi_u1.isolated_agent',*cli]
        write(Path(workspace).parent/'ISOLATION.json',dict(filesystem='task workspace only plus read-only runtime',
            network='none; messages-only Unix broker',generated_code='separate networkless containers',
            current_future_targets_mounted=False,container_name=name))
        try:yield docker
        finally:
            subprocess.run(['docker','stop','--time','2',name],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
            validate_workspace(workspace)

def predict(spec,view,tools,memory):
    root=Path(os.environ['TIMERSI_E185_ROOT'])/'isolated-candidates';root.mkdir(exist_ok=True)
    folder=Path(tempfile.mkdtemp(prefix='candidate-',dir=root)).resolve()
    write(folder/'program.json',spec)
    online = next((r for r in memory if r.get('source') == '__online_state__'), None)
    candidate_memory = [r for r in memory if r.get('source') != '__online_state__']
    with (folder/'context.pkl').open('wb') as stream:
        pickle.dump(dict(view=view,memory=candidate_memory,online_enabled=online is not None,
                         online_state=None if online is None else online.get('state')),stream,protocol=5)
    allowed={'contexts','horizon','past_only_covariates','past_future_covariates','return_quantiles',
             'use_symmetric_averaging','make_positive','sort_quantiles'}
    if os.environ.get('TIMERSI_EIA_BACKBONE') == 'chronos2':
        allowed.add('item_ids')
    def forecast(request):
        if set(request) == {'batches'}:
            if os.environ.get('TIMERSI_EIA_BACKBONE') != 'chronos2':
                raise ValueError('Joint native requests require Chronos-2')
            batches = request['batches']
            if not isinstance(batches, list) or any(set(batch) - allowed for batch in batches):
                raise ValueError('Unexpected joint native forecast parameters')
            return [[(r.forecast,r.quantiles) for r in group]
                    for group in tools._model().predict_many(batches)]
        if set(request)-allowed:raise ValueError('Unexpected native forecast parameter')
        outputs=tools._model().predict_batch(**request)
        return [(r.forecast,r.quantiles) for r in outputs]
    with broker(forecast,'native.sock') as endpoint:
        if os.environ.get('TIMERSI_EIA_72') == '1':
            command=eia_bwrap(folder,endpoint)+[str(Path(os.environ['TIMERSI_EIA_RUNTIME'])/'bin/python'),
                '-m','timersi_u1.isolated_candidate',str(folder)]
            if os.environ.get('TIMERSI_EIA_API_NETWORK') == '1':
                share_host_network(command)
        else:
            command=docker_command(folder,endpoint)+[image(),'python','-m','timersi_u1.isolated_candidate',str(folder)]
        with (folder/'execution.log').open('w') as log:
            subprocess.run(command,stdout=log,stderr=log,check=True,timeout=1800)
    validate_workspace(folder)
    with np.load(folder/'forecast.npz',allow_pickle=False) as saved:
        result=Forecast(saved['point'],saved['quantiles'])
    if online is not None and (folder/'online-state.json').is_file():
        state_path = folder/'online-state.json'
        if state_path.stat().st_size > 10_000_000: raise ValueError('online state exceeds 10 MB')
        online['next_state'] = json.loads(state_path.read_text(), parse_constant=lambda x: (_ for _ in ()).throw(ValueError('invalid state number')))
    record=json.loads((folder/'native-records.json').read_text())
    tools.calls+=record['calls'];tools.hits+=record['hits']
    if tools.native_records is not None:tools.native_records.extend(record['records'])
    return result
