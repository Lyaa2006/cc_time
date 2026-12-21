"""Atomic, local registry for the currently published TTA adapter."""
from __future__ import annotations
import hashlib
import json
import os
import tempfile
from pathlib import Path


def scope_key(ledger):
    payload={'dataset_id':ledger.dataset_id,'model_id':ledger.model_id,'layout_id':ledger.layout_id,
             'protocol':ledger.protocol,'protocol_options':ledger.protocol_options,'horizon':ledger.horizon,
             'frequency_seconds':ledger.frequency_seconds,'feature_shape':list(ledger.predictions.shape[1:-1])}
    raw=json.dumps(payload,sort_keys=True,separators=(',',':')).encode()
    return hashlib.sha256(raw).hexdigest()[:24],payload


def atomic_bytes(path, content):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(prefix='.'+path.name+'.',dir=path.parent)
    try:
        with os.fdopen(fd,'wb') as f:
            f.write(content);f.flush();os.fsync(f.fileno())
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)


class Registry:
    def __init__(self,root,ledger):
        self.key,self.scope=scope_key(ledger)
        self.root=Path(root).resolve()/self.key
        self.root.mkdir(parents=True,exist_ok=True)

    def active(self):
        pointer=self.root/'active.json'
        if not pointer.exists():return None
        data=json.loads(pointer.read_text())
        if data['scope']!=self.scope:raise ValueError('active adapter scope mismatch')
        path=self.root/'artifacts'/(data['sha256']+'.py')
        code=path.read_text()
        if hashlib.sha256(code.encode()).hexdigest()!=data['sha256']:
            raise ValueError('active adapter checksum mismatch')
        return data,code

    def publish(self,code,metadata):
        digest=hashlib.sha256(code.encode()).hexdigest()
        artifact=self.root/'artifacts'/(digest+'.py')
        if not artifact.exists():atomic_bytes(artifact,code.encode())
        record={'scope':self.scope,'sha256':digest,**metadata}
        atomic_bytes(self.root/'active.json',json.dumps(record,indent=2,default=str).encode())
        return record
