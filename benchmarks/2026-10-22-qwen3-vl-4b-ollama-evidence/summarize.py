"""Summarize and validate saved Ollama measurements without model access."""
import collections
import hashlib
import json
from pathlib import Path
import re
import statistics

ROOT=Path(__file__).resolve().parent

def main():
    rows=[]
    for name in ('results.jsonl','uncached.jsonl'):
        if (ROOT/name).exists():
            rows.extend(json.loads(l) for l in (ROOT/name).read_text().splitlines())
    groups=collections.defaultdict(list)
    for r in rows:
        if r['type']!='request' or r['label']=='warmup':continue
        label=r['label']
        group='queue' if label.startswith('queue_') else label if label.startswith(('quality_','retrieval_')) else label.rsplit('_',1)[0]
        stats=r['stats']
        assert stats['done'] and stats['done_reason'] in ('stop','length'),label
        assert 0<r['ttft_s']<=r['last_content_s']<=r['elapsed_s'],label
        n=stats['prompt_eval_count'];cached=stats.get('prompt_eval_cached_count',0)
        assert n<=4096,label
        if label.startswith('uncached_'):
            assert cached==0,label
            assert n==int(label.split('_')[1]),label
        r['input_tokens']=n;r['output_tokens']=stats['eval_count'];r['cached_tokens']=cached
        if stats.get('prompt_eval_duration',0)>0:
            r['uncached_prefill_tps']=(n-cached)*1e9/stats['prompt_eval_duration']
        groups[group].append(r)
    summary={}
    for group,rs in groups.items():
        d={'n':len(rs)}
        for field in ('input_tokens','output_tokens','cached_tokens','ttft_s','elapsed_s','engine_decode_tps','client_decode_estimate_tps','uncached_prefill_tps'):
            vals=[r[field] for r in rs if field in r]
            if vals:d[field]={'median':statistics.median(vals),'min':min(vals),'max':max(vals)}
        d['finish_reasons']=[r['stats']['done_reason'] for r in rs]
        summary[group]=d
    checks=[]
    for r in rows:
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
        checks.append(dict(label=r['label'],passed=passed,strict_format=strict,output=out,expected=expected))
    summary['checks']=checks
    summary['waves']=[{k:v for k,v in r.items()}|{'output_tps':r['output_tokens']/r['elapsed_s']} for r in rows if r['type']=='wave']
    gpu=[];host=[];runner=[]
    for r in rows:
        if r['type']=='telemetry':
            gpu.extend([list(map(float,l.split(',')))[1:] for l in r['gpu'].splitlines() if l.startswith('2,')])
            mem=r['host_memory'];host.append((int(mem['MemTotal'].split()[0])-int(mem['MemAvailable'].split()[0]))*1024)
            for line in r['processes'].splitlines():
                parts=line.split(',')
                if '/llama-server' in parts[1]:runner.append(float(parts[2]))
        if r['type']=='fixture':
            import base64
            blob=base64.b64decode(r['image_base64']);assert hashlib.sha256(blob).hexdigest()==r['sha256']
            assert (ROOT/r['name']).read_bytes()==blob
    if gpu:summary['gpu2_peaks']=dict(zip(('memory_mib','temperature_c','power_w','sm_mhz','mem_mhz','util_percent'),[max(v[i] for v in gpu) for i in range(6)]))
    summary['host_used_peak_bytes']=max(host) if host else None
    summary['runner_vram_peak_mib']=max(runner) if runner else None
    summary['complete_phases']=sum(r['type']=='complete' for r in rows)
    summary['request_count_including_warmup']=sum(r['type']=='request' for r in rows)
    summary['errors']=[r for r in rows if r['type']=='error']
    req={r['label']:r for r in rows if r['type']=='request'}
    summary['cache_pair_outputs_equal']=[req[f'cache_cold_{i}']['output']==req[f'cache_warm_{i}']['output'] for i in range(3)] if 'cache_warm_2' in req else []
    (ROOT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
