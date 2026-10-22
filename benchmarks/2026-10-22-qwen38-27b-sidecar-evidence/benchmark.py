"""Non-destructive, standard-library benchmark; run on the serving host.

Usage: python3 benchmark.py > results.jsonl
Never restarts the server or flushes its caches. No third-party dependencies.
"""
import concurrent.futures
import datetime
import json
import os
import random
import subprocess
import sys
import threading
import time
import urllib.request
import uuid

BASE = os.environ.get('BENCH_URL', 'http://127.0.0.1:8101')
MODEL = 'qwen3.8-27b-sidecar'
RUN = uuid.uuid4().hex
LOCK = threading.Lock()


def emit(x):
    with LOCK:
        print(json.dumps(x), flush=True)


def api(path, body=None):
    req = urllib.request.Request(BASE + path, data=None if body is None else json.dumps(body).encode(),
                                 headers={'Content-Type': 'application/json'})
    return urllib.request.urlopen(req, timeout=900)


def metrics():
    return api('/metrics').read().decode()


def request(label, payload, chat=False):
    body = dict(model=MODEL, temperature=0, seed=42, stream=True,
                stream_options={'include_usage': True}, **payload)
    start = time.perf_counter()
    chunks, usage, output, reasoning, finish = [], {}, '', '', None
    with api('/v1/chat/completions' if chat else '/v1/completions', body) as response:
        for line in response:
            if not line.startswith(b'data: '):
                continue
            data = line[6:].strip()
            if data == b'[DONE]':
                break
            obj = json.loads(data)
            if obj.get('usage'):
                usage = obj['usage']
            for choice in obj.get('choices', []):
                delta = choice.get('delta', {})
                text = delta.get('content') or choice.get('text') or ''
                thought = delta.get('reasoning') or delta.get('reasoning_content') or ''
                if text or thought:
                    chunks.append(time.perf_counter() - start)
                    output += text
                    reasoning += thought
                finish = choice.get('finish_reason') or finish
    elapsed = time.perf_counter() - start
    result = dict(type='request', label=label, elapsed_s=elapsed,
                  ttft_s=chunks[0] if chunks else None, last_content_s=chunks[-1] if chunks else None,
                  usage=usage, finish_reason=finish, content_chunks=len(chunks),
                  output=output, reasoning=reasoning)
    # Chunk delivery can contain multiple speculative tokens; this is an estimate.
    if len(chunks) > 1:
        result['decode_estimate_tps'] = (usage['completion_tokens'] - 1) / (chunks[-1] - chunks[0])
    emit(result)
    return result


def tokens(n, label):
    rng = random.Random(label)
    words = 'river forest mountain garden train village library bridge copper blue green quiet bright morning evening'.split()
    text = f'Unique benchmark {RUN} {label}. Continue this descriptive text.\n'
    text += ' '.join(rng.choice(words) for _ in range(n * 2))
    ids = json.load(api('/tokenize', dict(model=MODEL, prompt=text)))['tokens'][:n]
    assert len(ids) == n
    return ids


def measured(label, payload, chat=False):
    before = metrics()
    result = request(label, payload, chat)
    emit(dict(type='metrics', label=label, before=before, after=metrics()))
    return result


def monitor(stop):
    while not stop.is_set():
        gpu = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.used,temperature.gpu,power.draw,clocks.sm,clocks.mem,utilization.gpu', '--format=csv,noheader,nounits'], text=True)
        mem = {line.split(':')[0]: line.split(':')[1].strip() for line in open('/proc/meminfo') if line.startswith(('MemTotal:', 'MemAvailable:'))}
        emit(dict(type='telemetry', time_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), gpu=gpu, host_memory=mem))
        stop.wait(1)


def main():
    emit(dict(type='run', run_id=RUN, time_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), model=MODEL))
    initial = metrics()
    for line in initial.splitlines():
        if line.startswith(('vllm:num_requests_running{', 'vllm:num_requests_waiting{')) and float(line.rsplit(' ', 1)[1]):
            raise RuntimeError('Server is busy; retry later')
    stop = threading.Event()
    worker = threading.Thread(target=monitor, args=(stop,), daemon=True)
    worker.start()
    try:
        measured('warmup', dict(prompt=tokens(512, 'warmup'), max_tokens=64, ignore_eos=True))
        for n in (512, 8192, 32768):
            for rep in range(3):
                measured(f'cold_{n}_{rep}', dict(prompt=tokens(n, f'{n}_{rep}'), max_tokens=256, ignore_eos=True))
        for rep in range(3):
            prompt = tokens(16384, f'cache_{rep}')
            for state in ('cold', 'warm'):
                measured(f'cache_{state}_{rep}', dict(prompt=prompt, max_tokens=128, ignore_eos=True))
        for wave in range(2):
            prompts = [tokens(512, f'queue_{wave}_{i}') for i in range(4)]
            before = metrics()
            start = time.perf_counter()
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                rows = list(pool.map(lambda item: request(f'queue_{wave}_{item[0]}', dict(prompt=item[1], max_tokens=128, ignore_eos=True)), enumerate(prompts)))
            emit(dict(type='wave', label=f'queue_{wave}', elapsed_s=time.perf_counter()-start,
                      output_tokens=sum(r['usage']['completion_tokens'] for r in rows), before=before, after=metrics()))
        checks = [
            ('arithmetic', 'What is 17 multiplied by 23? Reply with the integer only.', '391'),
            ('json', 'Return only a JSON object with key planet and value Saturn.', 'Saturn'),
            ('reasoning', 'All daxes are wugs. No wugs are zibs. Can any dax be a zib? Answer yes or no.', 'no'),
        ]
        for label, question, expected in checks:
            result = measured('quality_' + label, dict(messages=[dict(role='user', content=question)], max_tokens=2048), True)
            emit(dict(type='check', label=label, expected=expected, output=result['output'], finish_reason=result['finish_reason']))
        for rep, position in enumerate((0.1, 0.5, 0.9)):
            lines = [f'Record {i}: the warehouse stores ordinary blue boxes and green folders.' for i in range(1900)]
            secret = ('CEDAR-7319', 'MAPLE-4826', 'BIRCH-9053')[rep]
            lines.insert(int(len(lines)*position), f'The secret retrieval code is {secret}.')
            question = '\n'.join(lines) + '\nWhat is the secret retrieval code? Return the code only.'
            result = measured(f'retrieval_{position}', dict(messages=[dict(role='user', content=question)], max_tokens=2048), True)
            emit(dict(type='check', label=f'retrieval_{position}', expected=secret, passed=secret in result['output'], output=result['output']))
        emit(dict(type='complete', health_status=api('/health').status))
    finally:
        stop.set()
        worker.join()


def natural():
    emit(dict(type='run', run_id=RUN, time_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), model=MODEL, phase='natural'))
    tasks = {
        'explanation': 'Explain how a relational database uses a B-tree index. Discuss range scans, page splits, write costs, and a concrete query example.',
        'coding': 'Write a Python function that merges overlapping closed intervals. Explain its complexity and provide tests for empty input, touching intervals, nested intervals, and negative endpoints.',
        'planning': 'Design a fair experiment comparing two language model servers. Discuss warmup, prefix caching, prompt lengths, concurrency, latency, throughput, and correctness. Give a practical step-by-step procedure.'}
    stop = threading.Event()
    worker = threading.Thread(target=monitor, args=(stop,), daemon=True)
    worker.start()
    try:
        for task, question in tasks.items():
            for rep in range(3):
                measured(f'natural_{task}_{rep}', dict(messages=[dict(role='user', content=f'Benchmark identifier {RUN} {task} {rep}.\n{question}')], max_tokens=512), True)
        emit(dict(type='complete', health_status=api('/health').status))
    finally:
        stop.set()
        worker.join()


if __name__ == '__main__':
    natural() if '--natural' in sys.argv else main()
