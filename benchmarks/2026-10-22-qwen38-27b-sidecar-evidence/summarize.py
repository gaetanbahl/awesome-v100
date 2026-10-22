"""Recompute summaries from raw JSONL; no external dependencies."""
import collections
import json
from pathlib import Path
import statistics as st

ROOT = Path(__file__).resolve().parent

def counters(text):
    result = collections.defaultdict(float)
    for line in text.splitlines():
        if line.startswith('#') or not line.strip():
            continue
        key, value = line.rsplit(' ', 1)
        name = key.split('{', 1)[0]
        if not name.endswith(('_bucket', '_created')):
            result[name] += float(value)
    return result

def main():
    rows = []
    for name in ('results.jsonl', 'natural.jsonl'):
        if (ROOT/name).exists():
            rows.extend(json.loads(line) for line in (ROOT/name).read_text().splitlines())
    groups = collections.defaultdict(list)
    deltas = {}
    for r in rows:
        if r['type'] in ('metrics', 'wave'):
            a,b = counters(r['before']),counters(r['after'])
            deltas[r['label']] = {k:b[k]-a[k] for k in b if k.endswith(('_total','_sum','_count'))}
    for r in rows:
        if r['type'] != 'request' or r['label']=='warmup':
            continue
        label = r['label']
        group = label.rsplit('_',1)[0] if label.startswith(('cold_', 'cache_', 'natural_')) else 'queue' if label.startswith('queue_') else label
        d = deltas.get(label, {})
        r['metric_deltas'] = d
        if (d.get('vllm:request_prefill_time_seconds_sum',0)>0
                and d.get('vllm:prefix_cache_hits_total',0)==0
                and d.get('vllm:external_prefix_cache_hits_total',0)==0):
            r['prefill_tps'] = r['usage']['prompt_tokens']/d['vllm:request_prefill_time_seconds_sum']
        groups[group].append(r)
    output = {}
    for name,rs in groups.items():
        s = {'n':len(rs), 'input_tokens':[r['usage']['prompt_tokens'] for r in rs], 'output_tokens':[r['usage']['completion_tokens'] for r in rs]}
        for field in ('ttft_s','elapsed_s','decode_estimate_tps','prefill_tps'):
            values = [r[field] for r in rs if field in r and r[field] is not None]
            if values:
                s[field] = {'median':st.median(values), 'min':min(values), 'max':max(values)}
        for metric in ('prefix_cache_hits_total','external_prefix_cache_hits_total','request_success_total','spec_decode_num_draft_tokens_total','spec_decode_num_accepted_tokens_total'):
            s[metric] = (sum(r['metric_deltas'].get('vllm:'+metric,0) for r in rs)
                         if all(r['metric_deltas'] for r in rs) else None)
        output[name] = s
    gpu = collections.defaultdict(list)
    host_used=[]
    for r in rows:
        if r['type']=='telemetry':
            for line in r['gpu'].splitlines():
                vs = [float(v.strip()) for v in line.split(',')]
                gpu[int(vs[0])].append(vs[1:])
            mem=r['host_memory']
            host_used.append((int(mem['MemTotal'].split()[0])-int(mem['MemAvailable'].split()[0]))*1024)
    output['telemetry'] = {str(g):dict(zip(('memory_mib','temperature_c','power_w','sm_mhz','mem_mhz','util_percent'),[max(v[i] for v in values) for i in range(6)])) for g,values in gpu.items()}
    output['host_used_peak_bytes'] = max(host_used)
    output['waves'] = [{k:v for k,v in r.items() if k not in ('before','after')} | {'output_tps':r['output_tokens']/r['elapsed_s']} for r in rows if r['type']=='wave']
    output['checks'] = [r for r in rows if r['type']=='check']
    output['complete'] = [r for r in rows if r['type']=='complete']
    (ROOT/'summary.json').write_text(json.dumps(output,indent=2)+'\n')
    print(json.dumps(output,indent=2))

if __name__=='__main__':
    main()
