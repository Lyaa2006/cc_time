"""A persistent code-agent session with real, archived executor feedback."""
import json
from pathlib import Path
import shutil
import threading
import time
import traceback
from .agent import propose
from .core import write
from .research_design import executable_root,archive_analysis


CLIENT = '''import argparse,json,time,uuid
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--parent',default=None)
a=p.parse_args();root=Path(__file__).resolve().parent/'.probe-queue'
key=uuid.uuid4().hex;request=root/(key+'.request.json');tmp=request.with_suffix('.tmp')
tmp.write_text(json.dumps({'parent':a.parent}));tmp.replace(request)
answer=root/(key+'.response.json')
while not answer.exists():time.sleep(.25)
print(answer.read_text())
'''


class ProbeService:
    """Serial file RPC; the outer executor owns native models and hidden S data."""
    def __init__(self,workspace,budget,callback):
        self.workspace=Path(workspace);self.budget=budget;self.callback=callback
        self.queue=self.workspace/'.probe-queue';self.stop=threading.Event();self.count=0

    def __enter__(self):
        self.queue.mkdir(exist_ok=True)
        (self.workspace/'probe.py').write_text(CLIENT)
        self.thread=threading.Thread(target=self.serve,name='research-probe',daemon=True)
        self.thread.start();return self

    def __exit__(self,*args):
        self.stop.set();self.thread.join()

    def serve(self):
        while not self.stop.is_set():
            for request in sorted(self.queue.glob('*.request.json'),key=lambda p:p.stat().st_mtime_ns):
                answer=request.with_name(request.name.replace('.request.json','.response.json'))
                if answer.exists():continue
                from .isolation import frozen_workspace
                with frozen_workspace(self.workspace):
                    if self.count>=self.budget:
                        result={'status':'budget_exhausted','completed_probes':self.count}
                    else:
                        number=self.count;self.count+=1
                        try:result=self.callback(self.workspace,number,json.loads(request.read_text()))
                        except Exception:result={'status':'failed','traceback':traceback.format_exc()}
                    write(answer,result)
            self.stop.wait(.1)


def freeze_program(workspace,folder):
    """Freeze executable research code, excluding prior archives and the RPC client."""
    workspace=Path(workspace);folder=Path(folder);files={}
    runtime=executable_root(workspace)
    for source in runtime.rglob('*.py'):
        relative=source.relative_to(runtime)
        if relative.parts[0] in ('archive','history','.probe-queue','research-data','research-history','eda','notes') or '__pycache__' in relative.parts:continue
        if str(relative)=='probe.py':continue
        target=folder/'code'/relative;target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(source,target);files[str(relative)]=source.read_text()
    code=files['candidate.py'];compile(code,'candidate.py','exec')
    (folder/'candidate.py').write_text(code)
    for name in ('HYPOTHESIS.md','REFLECTION.md'):
        if (workspace/name).exists():shutil.copy2(workspace/name,folder/name)
    archive_analysis(workspace,folder)
    return code,files


def interactive_session(folder,packet,history,parent_code,previous,research_directory,
                        budget,callback,model,effort,timeout,vertex_project=None,vertex_region='global'):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    # A stopped session is not silently replayed. search() reconstructs its frozen probes.
    if (folder/'SESSION.json').exists():return json.loads((folder/'SESSION.json').read_text())
    if (folder/'AGENT-PID.json').exists():
        receipt={'resumed_without_new_session':True,'reason':'prior session attempt retained'}
        write(folder/'SESSION.json',receipt);return receipt
    services=[]
    def service(workspace):
        obj=ProbeService(workspace,budget,callback);services.append(obj);return obj
    start=time.monotonic();error=None
    try:
        propose(folder,{**packet,'probe_budget':budget,'session_wall_limit_seconds':timeout},
            history,parent_code,previous,model=model,effort=effort,timeout=timeout,
            research_directory=research_directory,
            max_turns=256,workspace_service=service,
            vertex_project=vertex_project,vertex_region=vertex_region)
    except Exception:error=traceback.format_exc()
    receipt={'seconds':time.monotonic()-start,'probe_requests':services[0].count if services else 0,
        'agent_error':error,'agent_receipt':'AGENT-RESULT.json',
        'completed_probes_retained_on_session_error':True}
    write(folder/'SESSION.json',receipt);return receipt
