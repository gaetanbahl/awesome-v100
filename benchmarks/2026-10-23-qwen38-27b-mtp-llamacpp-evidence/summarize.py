"""Recompute llama.cpp summaries and checks from saved JSONL."""
import base64
import collections
import hashlib
import json
from pathlib import Path
import re
import statistics

ROOT=Path(__file__).resolve().parent

def main():
    rows=[json.loads(l) for l in (ROOT/'results.jsonl').read_text().splitlines()]
    groups=collections.defaultdict(list)
    for r in rows:
        if r['type']!='request' or r['label']=='warmup':continue
        label=r['label'];t=r['timings']
        if label.startswith('queue_'):group='_'.join(label.split('_')[:2])
        elif label.startswith(('spot_','quality_','retrieval_')):group=label
        else:group=label.rsplit('_',1)[0]
        assert 0<r['ttft_s']<=r['last_content_s']<=r['elapsed_s'],label
        r.update(input_tokens=t['cache_n']+t['prompt_n'],output_tokens=t['predicted_n'],cached_tokens=t['cache_n'],
                 engine_prefill_tps=t['prompt_per_second'],engine_decode_tps=t['predicted_per_second'])
        if label.startswith('fresh_'):assert r['input_tokens']==int(label.split('_')[1]),(label,r['input_tokens'])
        assert r['input_tokens']+r['output_tokens']<262144,label
        groups[group].append(r)
    summary={}
    for name,rs in groups.items():
        d={'n':len(rs)}
        for field in ('input_tokens','output_tokens','cached_tokens','ttft_s','answer_ttft_s','elapsed_s','engine_prefill_tps','engine_decode_tps','client_decode_estimate_tps'):
            values=[r[field] for r in rs if r.get(field) is not None]
            if values:d[field]={'median':statistics.median(values),'min':min(values),'max':max(values)}
        d['finish_reasons']=[r['finish_reason'] for r in rs]
        d['draft_tokens']=sum(r['timings'].get('draft_n',0) for r in rs)
        d['accepted_draft_tokens']=sum(r['timings'].get('draft_n_accepted',0) for r in rs)
        d['draft_acceptance']=d['accepted_draft_tokens']/d['draft_tokens'] if d['draft_tokens'] else None
        d['slot_ids']=sorted(set(r['native_final']['id_slot'] for r in rs if 'id_slot' in r.get('native_final',{})))
        summary[name]=d
    checks=[]
    for r in rows:
        if r['type']=='fixture':
            blob=base64.b64decode(r['image_base64']);assert hashlib.sha256(blob).hexdigest()==r['sha256']
            (ROOT/r['name']).write_bytes(blob)
        if r['type']!='check':continue
        out=r['output'].strip();expected=r['expected'];strict=True
        if isinstance(expected,dict) or r['label']=='json':
            try:parsed=json.loads(out)
            except ValueError:
                strict=False
                try:parsed=json.loads(re.sub(r'^```(?:json)?\s*|\s*```$','',out))
                except ValueError:parsed=None
            if isinstance(expected,str):expected=json.loads(expected)
            passed=parsed==expected
        elif r['label']=='reasoning':passed=out.lower().rstrip('.')==expected
        else:passed=out==expected
        checks.append(dict(label=r['label'],passed=passed,strict_format=strict,output=out,expected=expected,finish_reason=r['finish_reason']))
    summary['checks']=checks
    summary['waves']=[r|{'output_tps':r['output_tokens']/r['elapsed_s']} for r in rows if r['type']=='wave']
    gpu=collections.defaultdict(list);host=[]
    for r in rows:
        if r['type']=='telemetry':
            for line in r['gpu'].splitlines():
                vs=list(map(float,line.split(',')));gpu[int(vs[0])].append(vs[1:])
            mem=r['host_memory'];host.append((int(mem['MemTotal'].split()[0])-int(mem['MemAvailable'].split()[0]))*1024)
    summary['gpu_peaks']={str(g):dict(zip(('memory_mib','temperature_c','power_w','sm_mhz','mem_mhz','util_percent'),[max(v[i] for v in vs) for i in range(6)])) for g,vs in gpu.items()}
    summary['host_used_peak_bytes']=max(host) if host else None
    summary['request_count_including_warmup']=sum(r['type']=='request' for r in rows)
    summary['errors']=[r for r in rows if r['type']=='error']
    summary['complete']=[r for r in rows if r['type']=='complete']
    req={r['label']:r for r in rows if r['type']=='request'}
    summary['cache_pair_outputs_equal']=[req[f'cache_initial_{i}']['output']==req[f'cache_repeat_{i}']['output'] for i in range(3)] if 'cache_repeat_2' in req else []
    (ROOT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
