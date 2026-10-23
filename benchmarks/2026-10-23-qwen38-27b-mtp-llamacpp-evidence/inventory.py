"""Read-only server/build/GGUF inventory. Run with numpy and gguf-py available."""
import collections
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import urllib.request

HOME=Path.home()
REPO=HOME/'tmp/llama.cpp'
sys.path.insert(0,str(REPO/'gguf-py'))
from gguf import GGUFReader

def command(args):
    return subprocess.check_output(args,text=True).strip()

def get(path):
    return json.load(urllib.request.urlopen('http://127.0.0.1:8080'+path,timeout=20))

def hash_file(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()

data={'props':get('/props'),'slots':get('/slots'),'health':get('/health'),
      'git_commit':command(['git','-C',str(REPO),'rev-parse','HEAD']),
      'git_status':command(['git','-C',str(REPO),'status','--short']),
      'git_remote':command(['git','-C',str(REPO),'remote','-v']),
      'cmake_cache':(REPO/'build-v100/CMakeCache.txt').read_text(), 'models':{}}
for p in Path('/proc').glob('[0-9]*'):
    try:
        args=[v.decode() for v in (p/'cmdline').read_bytes().split(b'\0') if v]
        if not args or not args[0].endswith('/llama-server') or '8080' not in args:continue
        data['pid']=int(p.name);data['argv']=args
        env=(p/'environ').read_bytes().split(b'\0')
        data['performance_environment']=[v.decode() for v in env if v.startswith((b'CUDA_',b'GGML_',b'LLAMA_',b'OMP_',b'NCCL_'))]
        data['libraries']=sorted(set(line.split()[-1] for line in (p/'maps').read_text().splitlines() if '.so' in line and '/' in line))
    except (OSError,UnicodeError):pass
for name in ('Qwen3.8-27B-MTP-Q8_0.gguf','mmproj-Qwen3.8-27B.gguf'):
    path=HOME/'tmp/models/Qwen3.8-27B-MTP-Q8_0'/name
    reader=GGUFReader(str(path))
    fields={}
    for key,f in reader.fields.items():
        if key.startswith(('tokenizer.','GGUF.')):continue
        value=f.contents()
        if hasattr(value,'tolist'):value=value.tolist()
        fields[key]=value
    data['models'][name]={'bytes':path.stat().st_size,'metadata':fields,
        'tensor_types':dict(collections.Counter(t.tensor_type.name for t in reader.tensors)),
        'tensor_count':len(reader.tensors),'stored_tensor_elements':sum(int(t.n_elements) for t in reader.tensors)}
    if '--hash-models' in sys.argv:data['models'][name]['sha256']=hash_file(path)
data['binary_hashes']={name:hash_file(REPO/'build-v100/bin'/name) for name in ('llama-server','libllama-server-impl.so','libggml-cuda.so')}
print(json.dumps(data,indent=2).replace(str(HOME),'~'))
