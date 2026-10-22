"""Validate saved evidence, without issuing requests or loading model weights."""
import json
from pathlib import Path
from summarize import counters

ROOT = Path(__file__).resolve().parent
rows = []
for name in ('results.jsonl', 'natural.jsonl'):
    data = [json.loads(line) for line in (ROOT/name).read_text().splitlines()]
    assert data[-1] == {'type': 'complete', 'health_status': 200}, name
    rows.extend(data)
requests = {r['label']: r for r in rows if r['type'] == 'request'}
assert len(requests) == 39
for r in requests.values():
    assert r['finish_reason'] in ('stop', 'length'), r['label']
    assert 0 < r['ttft_s'] <= r['last_content_s'] <= r['elapsed_s'], r['label']
    assert r['usage']['prompt_tokens'] > 0 and r['usage']['completion_tokens'] > 0
for r in rows:
    if r['type'] not in ('metrics', 'wave'):
        continue
    a, b = counters(r['before']), counters(r['after'])
    assert b['vllm:request_success_total'] - a['vllm:request_success_total'] == (4 if r['type'] == 'wave' else 1), r['label']
    if r['label'].startswith(('cold_', 'cache_cold_', 'natural_')):
        for field in ('prefix_cache_hits_total', 'external_prefix_cache_hits_total'):
            assert b['vllm:' + field] - a['vllm:' + field] == 0, (r['label'], field)
    if r['type'] == 'metrics' and r['label'].startswith('cold_'):
        n = int(r['label'].split('_')[1])
        assert requests[r['label']]['usage']['prompt_tokens'] == n
        assert requests[r['label']]['usage']['completion_tokens'] == 256
checks = {
    'arithmetic': requests['quality_arithmetic']['output'].strip() == '391',
    'json': json.loads(requests['quality_json']['output']) == {'planet': 'Saturn'},
    'reasoning': requests['quality_reasoning']['output'].strip().lower().rstrip('.') == 'no',
}
for r in rows:
    if r['type'] == 'check' and r['label'].startswith('retrieval_'):
        checks[r['label']] = r['output'].strip() == r['expected']
result = {
    'requests_including_warmup': len(requests),
    'completed_phases': 2,
    'isolated_request_counts_match': True,
    'cold_and_natural_cache_hits_zero': True,
    'quality_checks': checks,
    'cache_pair_output_equal': [requests[f'cache_cold_{i}']['output'] == requests[f'cache_warm_{i}']['output'] for i in range(3)],
    'natural_finish_reasons': {label:r['finish_reason'] for label,r in requests.items() if label.startswith('natural_')},
}
health = (ROOT/'final-health.txt').read_text()
assert 'port8100_health=200' in health and 'port8101_health=200' in health
other_before = '\n'.join(line for line in (ROOT/'environment.txt').read_text().splitlines()
                         if line.startswith('vllm:request_success_total{') and 'qwen3.8-27b-1cat' in line)
other_after = '\n'.join(line for line in health.splitlines()
                        if line.startswith('vllm:request_success_total{') and 'qwen3.8-27b-1cat' in line)
assert other_before == other_after
result['both_servers_final_health_200'] = True
result['other_server_completion_counters_unchanged_since_inventory'] = True
(ROOT/'validation.json').write_text(json.dumps(result, indent=2)+'\n')
print(json.dumps(result, indent=2))
