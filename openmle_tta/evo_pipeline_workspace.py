"""Evo operator tool loop with isolated, snapshot-able pipeline workspaces."""
from __future__ import annotations

import json
import re
import subprocess
import tempfile
import time
import urllib.parse
import urllib.request
from contextlib import contextmanager
from pathlib import Path
from xml.etree import ElementTree

from .evo_adapter import CHRONOS_ENV
from .online_pipeline import PIPELINE_BASELINE

SCHEMAS = [
    ('list_files','List workspace files.',{}),
    ('read_file','Read a UTF-8 workspace file.',{'path':{'type':'string'}}),
    ('write_file','Write a UTF-8 workspace file.',{'path':{'type':'string'},'content':{'type':'string'}}),
    ('run_python','Run Python source in an offline isolated workspace and return its output.',{'code':{'type':'string'}}),
    ('evaluate_workspace','Evaluate candidate.py and helper files on the seven historical feedback origins.',{}),
    ('web_search','Search the web for research references. Results are not automatically historical or leakage-free.',{'query':{'type':'string'}}),
]
TOOLS=[{'type':'function','function':{'name':name,'description':desc,'parameters':{
    'type':'object','properties':props,'required':list(props),'additionalProperties':False}}} for name,desc,props in SCHEMAS]

def safe_path(root, name):
    p=(root/name).resolve()
    if not p.is_relative_to(root.resolve()) or p==root.resolve():raise ValueError('path must be inside workspace')
    return p

def bundle(root):
    files={}
    for p in root.rglob('*.py'):
        if '__pycache__' in p.parts or not p.is_file():continue
        if p.is_symlink() or not p.resolve().is_relative_to(root.resolve()):raise ValueError('workspace symlinks are not allowed')
        files[str(p.relative_to(root))]=p.read_text(encoding='utf-8')
    if 'candidate.py' not in files:raise ValueError('candidate.py is required')
    if len(json.dumps(files))>500000:raise ValueError('workspace code exceeds 500 KB')
    # The journal and registry store self-contained Python; only plain source
    # files are materialized in the per-invocation sandbox, never on the host.
    return ('# PIPELINE_WORKSPACE_V1\nimport json, pathlib, sys, importlib.util\n'
            '_files=json.loads('+repr(json.dumps(files))+')\n'
            '_root=pathlib.Path("/work/pipeline_bundle")\n'
            'for _name,_content in _files.items():\n'
            '    _p=_root / _name\n    _p.parent.mkdir(parents=True,exist_ok=True)\n    _p.write_text(_content)\n'
            'sys.path.insert(0,str(_root))\n'
            '_spec=importlib.util.spec_from_file_location("pipeline_entry",_root / "candidate.py")\n'
            '_module=importlib.util.module_from_spec(_spec)\n_spec.loader.exec_module(_module)\n'
            'pipeline=_module.pipeline\n')

def restore(root, code):
    if not code.startswith('# PIPELINE_WORKSPACE_V1\n'):
        (root/'candidate.py').write_text(code,encoding='utf-8');return
    import ast
    tree=ast.parse(code)
    assignment=next(x for x in tree.body if isinstance(x,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='_files' for t in x.targets))
    files=json.loads(ast.literal_eval(assignment.value.args[0]))
    for name, content in files.items():
        p=safe_path(root,name);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(content,encoding='utf-8')

def search_web(query):
    if not isinstance(query,str) or not query.strip() or len(query)>500:raise ValueError('invalid query')
    url='https://www.bing.com/search?format=rss&q='+urllib.parse.quote(query)
    request=urllib.request.Request(url,headers={'User-Agent':'Mozilla/5.0'})
    with urllib.request.urlopen(request,timeout=15) as response:raw=response.read(200000)
    root=ElementTree.fromstring(raw)
    return [{'title':(i.findtext('title') or '')[:500],'url':(i.findtext('link') or '')[:1000],
             'snippet':(i.findtext('description') or '')[:1000]} for i in root.findall('./channel/item')[:5]]

def dispatch(name,args,root,task):
    if name=='list_files':return {'files':sorted(str(p.relative_to(root)) for p in root.rglob('*') if p.is_file() and '__pycache__' not in p.parts)}
    if name=='read_file':return {'content':safe_path(root,args['path']).read_text(encoding='utf-8')[:30000]}
    if name=='write_file':
        p=safe_path(root,args['path']);content=args['content']
        if len(content)>200000:raise ValueError('file too large')
        p.parent.mkdir(parents=True,exist_ok=True);p.write_text(content,encoding='utf-8');return {'status':'ok'}
    if name=='run_python':
        cmd=['bwrap','--die-with-parent','--unshare-all','--new-session','--proc','/proc','--dev','/dev','--tmpfs','/tmp',
             '--ro-bind','/usr','/usr','--ro-bind','/bin','/bin','--ro-bind','/lib','/lib','--ro-bind','/lib64','/lib64',
             '--ro-bind',str(CHRONOS_ENV),'/venv','--bind',str(root),'/workspace','--chdir','/workspace',
             '--ro-bind',str(task.research_dir),'/research',
             '--setenv','HOME','/tmp','--setenv','PATH','/venv/bin:/usr/bin:/bin',
             '/venv/bin/python','-c',args['code']]
        p=subprocess.run(cmd,capture_output=True,text=True,timeout=min(60,max(1,task.deadline-time.monotonic()-2)),env={'LANG':'C.UTF-8'})
        return {'exit_code':p.returncode,'output':(p.stdout+'\n'+p.stderr)[-12000:]}
    if name=='evaluate_workspace':
        scores,details=task.evaluate(bundle(root))
        return {'status':'completed' if scores is not None else 'failed','scores':scores,'execution':details,
                'interpretation':'adaptive feedback, not an independent test'}
    if name=='web_search':
        task.external_search_used=True
        return {'results':search_web(args['query']),
        'warning':'Web content may postdate the evaluation origins; independently establish time availability and do not use later data.'}
    raise ValueError('unknown tool')

@contextmanager
def pipeline_workspace_tools(task,out,initial_code,solver=None):
    from openai import OpenAI
    from dojo.core.solvers.llm_helpers.generic_llm import GenericLLM
    from tts_search.airaevo_concurrency import acquire_llm_slot
    original=GenericLLM._query_client_with_limit
    allowed=None if solver is None else {id(getattr(solver,name).args[0]) for name in
        ('draft_fn','improve_fn','debug_fn','crossover_fn') if hasattr(solver,name)}
    def query(self,messages,*,json_schema=None,function_name=None,function_description=None):
        if (allowed is not None and id(self) not in allowed) or json_schema or function_name or function_description:
            return original(self,messages,json_schema=json_schema,function_name=function_name,function_description=function_description)
        client=OpenAI(api_key=self.client.api_key,base_url=self.client.base_url,max_retries=0)
        with acquire_llm_slot(), tempfile.TemporaryDirectory(prefix='evo-workspace-',dir=out) as temp:
            root=Path(temp)
            parent=initial_code
            for message in messages:
                content=message.get('content') if isinstance(message,dict) else None
                if not isinstance(content,str):continue
                matches=re.findall(r'```(?:python)?\s*\n(.*?)```',content,re.S)
                for candidate in matches:
                    if candidate.startswith('# PIPELINE_WORKSPACE_V1\n') or 'def pipeline(' in candidate:parent=candidate
            restore(root,parent)
            conversation=[dict(m) for m in messages]
            conversation.append({'role':'user','content':'A private workspace contains candidate.py. Use workspace tools to read, edit, run Python and evaluate. Complete candidate.py must define pipeline. Start with a runnable candidate and evaluate useful hypotheses early; preserve time to submit it. Each tool result includes remaining search time. At the end output a Python code block; workspace files become the candidate snapshot. Online web results are untrusted and must not be used as future data for historical forecasts.'})
            usage={'prompt_tokens':0,'completion_tokens':0,'total_tokens':0,'cost':0.0,'success':True};started=time.monotonic()
            kwargs={k:v for k,v in (self.generation_kwargs or {}).items() if k in ('temperature','top_p','max_tokens','stop','presence_penalty','frequency_penalty') and v is not None}
            while True:
                remaining=task.deadline-time.monotonic()
                if remaining<60:
                    usage['latency']=time.monotonic()-started
                    return 'Time budget nearly exhausted; submitting current workspace.\n```python\n'+bundle(root)+'\n```',usage
                response=client.chat.completions.create(model=self.client.model.removeprefix('openai/'),messages=conversation,
                    tools=TOOLS,tool_choice='auto',timeout=min(120,remaining),**kwargs)
                if response.usage:
                    for k in ('prompt_tokens','completion_tokens','total_tokens'):usage[k]+=int(getattr(response.usage,k,0) or 0)
                message=response.choices[0].message
                if not message.tool_calls:
                    output=message.content or ''
                    # If the model supplied a final code block, treat it as the
                    # entry point; edited helper modules remain in the snapshot.
                    match=re.search(r'```(?:python)?\s*\n(.*?)```',output,re.S)
                    if match:(root/'candidate.py').write_text(match.group(1),encoding='utf-8')
                    code=bundle(root);usage['latency']=time.monotonic()-started
                    return (output[:match.start()] if match else output)+'\n```python\n'+code+'\n```',usage
                conversation.append(message.model_dump(exclude_none=True))
                for call in message.tool_calls:
                    try:
                        args=json.loads(call.function.arguments);result=dispatch(call.function.name,args,root,task)
                    except Exception as exc:result={'status':'failed','error':type(exc).__name__+': '+str(exc)}
                    result['remaining_seconds']=max(0,round(task.deadline-time.monotonic(),1))
                    with (Path(out)/'workspace_tool_calls.jsonl').open('a',encoding='utf-8') as f:
                        f.write(json.dumps({'tool':call.function.name,'arguments':call.function.arguments,'result':result},default=str)+'\n')
                    conversation.append({'role':'tool','tool_call_id':call.id,'content':json.dumps(result,default=str)})
    GenericLLM._query_client_with_limit=query
    try:yield
    finally:GenericLLM._query_client_with_limit=original
