"""Read-only inventory; run with the server's Python interpreter."""
import hashlib
import importlib.metadata as md
import json
import os
from pathlib import Path
import subprocess
import torch

def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8*1024*1024), b''):
            h.update(block)
    return h.hexdigest()

data = {'packages': sorted((d.metadata['Name'], d.version) for d in md.distributions()),
        'torch': torch.__version__, 'runtime_cuda': torch.version.cuda,
        'cudnn': torch.backends.cudnn.version(), 'nccl': torch.cuda.nccl.version(),
        'compiled_arches': torch.cuda.get_arch_list(), 'models': {}}
hub = Path.home()/'.cache/huggingface/hub'
for name in ('QUASAR-QAT--Qwen3.8-27B-QUASAR-NVFP4', 'incoai--Qwen3.8-27B-DFlash2'):
    revisions = {}
    for snapshot in (hub/('models--'+name)/'snapshots').iterdir():
        revisions[snapshot.name] = {
            'files': [{'name': str(p.relative_to(snapshot)), 'bytes': p.stat().st_size,
                       'blob_id': p.resolve().name} for p in snapshot.rglob('*') if p.is_file()],
            'config': json.loads((snapshot/'config.json').read_text())}
    data['models'][name] = revisions
wheel = Path.home()/'tmp/1cat_vllm-1.5.1-cp312-cp312-linux_x86_64.whl'
if wheel.exists():
    data['wheel'] = {'name': wheel.name, 'sha256': digest(wheel), 'bytes': wheel.stat().st_size}
# Restrict environment collection to performance settings, never secrets.
for proc in Path('/proc').glob('[0-9]*'):
    try:
        cmd = (proc/'cmdline').read_bytes().split(b'\0')
        if b'serve' not in cmd or not any(b'vllm' in c for c in cmd):
            continue
        data['launch_argv'] = [c.decode().replace(str(Path.home()), '~') for c in cmd if c]
        env = (proc/'environ').read_bytes().split(b'\0')
        data['performance_environment'] = [e.decode() for e in env if e.startswith((b'CUDA_', b'NCCL_', b'VLLM_', b'OMP_', b'TORCH_'))]
    except (OSError, UnicodeError):
        pass
print(json.dumps(data, indent=2))
