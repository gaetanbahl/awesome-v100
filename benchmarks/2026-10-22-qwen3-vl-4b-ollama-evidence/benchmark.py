"""Ollama benchmark, standard library only; no service restarts/cache flushes.

Run on the serving host after loading the model at num_ctx=4096:
python3 benchmark.py > results.jsonl
PNG fixtures are generated deterministically and embedded in the evidence.
"""
import base64
import concurrent.futures
import datetime
import hashlib
import json
import os
from pathlib import Path
import random
import struct
import subprocess
import sys
import threading
import time
import urllib.request
import uuid
import zlib

BASE = os.environ.get('BENCH_URL', 'http://127.0.0.1:11435')
MODEL = 'qwen3-vl:4b-instruct-q8_0'
RUN = uuid.uuid4().hex
LOCK = threading.Lock()

def emit(obj):
    with LOCK:
        print(json.dumps(obj), flush=True)

def api(path, body=None, base=BASE):
    return urllib.request.urlopen(urllib.request.Request(base+path,
        data=None if body is None else json.dumps(body).encode(),
        headers={'Content-Type':'application/json'}), timeout=600)

def runner_url():
    for p in Path('/proc').glob('[0-9]*'):
        try:
            args = [a.decode() for a in (p/'cmdline').read_bytes().split(b'\0') if a]
            if not args or not args[0].endswith('/llama-server'):
                continue
            parent = next(l.split()[1] for l in (p/'status').read_text().splitlines() if l.startswith('PPid:'))
            env = (Path('/proc')/parent/'environ').read_bytes().split(b'\0')
            if any(e.startswith(b'OLLAMA_HOST=') and e.endswith(b':11435') for e in env):
                return 'http://127.0.0.1:'+args[args.index('--port')+1]
        except (OSError, ValueError):
            continue
    raise RuntimeError('Load the model at port 11435 before running this suite')

RUNNER = runner_url()

def exact_prompt(n, label, unique_first=None):
    rng = random.Random(label)
    words = 'river forest mountain garden train village library bridge copper blue green quiet bright morning evening'.split()
    text = f'{label} Benchmark {RUN}. Vocabulary for inspiration:\n'
    if unique_first is not None:
        text = unique_first+' '+text
    text += ' '.join(rng.choice(words) for _ in range(n*2))
    suffix = '\n\nTask: Write a detailed, varied 500-word essay about how public libraries help a community. Discuss education, technology access, local history, and social connections. Use complete sentences and avoid repeating phrases.\n\nEssay:\n'
    suffix_ids = json.load(api('/tokenize', {'content':suffix,'add_special':False}, RUNNER))['tokens']
    ids = json.load(api('/tokenize', {'content':text,'add_special':False}, RUNNER))['tokens'][:n-len(suffix_ids)] + suffix_ids
    text = json.load(api('/detokenize', {'tokens':ids}, RUNNER))['content']
    assert len(json.load(api('/tokenize', {'content':text,'add_special':False}, RUNNER))['tokens']) == n
    return text

def request(label, prompt, cap=256, chat=False, image=None):
    body = dict(model=MODEL, stream=True, keep_alive='30m',
                options=dict(num_ctx=4096, num_predict=cap, temperature=0, seed=42))
    if chat:
        msg = dict(role='user', content=prompt)
        if image:
            msg['images'] = [base64.b64encode(image).decode()]
        body['messages'] = [msg]
    else:
        body.update(prompt=prompt, raw=True)
    record_body = json.loads(json.dumps(body))
    if image:
        record_body['messages'][0]['images'] = ['sha256:'+hashlib.sha256(image).hexdigest()]
    start = time.perf_counter()
    times, output, final = [], '', None
    try:
        with api('/api/chat' if chat else '/api/generate', body) as resp:
            for line in resp:
                obj = json.loads(line)
                if obj.get('error'):
                    raise RuntimeError(obj['error'])
                text = obj.get('message',{}).get('content') or obj.get('response') or ''
                if text:
                    times.append(time.perf_counter()-start)
                    output += text
                if obj.get('done'):
                    final = {k:v for k,v in obj.items() if k not in ('context','message','response')}
        assert final is not None and times, 'No final stats or content'
        r = dict(type='request', label=label, request=record_body, elapsed_s=time.perf_counter()-start,
                 ttft_s=times[0], last_content_s=times[-1], content_chunks=len(times), output=output, stats=final)
        if final.get('eval_duration',0)>0:
            r['engine_decode_tps'] = final['eval_count']*1e9/final['eval_duration']
        if len(times)>1:
            r['client_decode_estimate_tps'] = (final['eval_count']-1)/(times[-1]-times[0])
        emit(r)
        return r
    except Exception as error:
        emit(dict(type='error', label=label, elapsed_s=time.perf_counter()-start, error=str(error)))
        raise

def monitor(stop):
    while not stop.is_set():
        gpu = subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,temperature.gpu,power.draw,clocks.sm,clocks.mem,utilization.gpu','--format=csv,noheader,nounits'],text=True)
        processes = subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name,used_gpu_memory','--format=csv,noheader,nounits'],text=True)
        mem = {l.split(':')[0]:l.split(':')[1].strip() for l in open('/proc/meminfo') if l.startswith(('MemTotal:','MemAvailable:'))}
        emit(dict(type='telemetry',time_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),gpu=gpu,processes=processes,host_memory=mem))
        stop.wait(1)

def fixture(code, swap=False):
    w,h=640,480
    pixels=bytearray([255]*(w*h*3))
    def pixel(x,y,color):
        pixels[(y*w+x)*3:(y*w+x)*3+3]=bytes(color)
    red,blue=(220,30,30),(30,60,220)
    for y in range(180,321):
        for x in range(60,201):pixel(x,y,blue if swap else red)
    for y in range(180,321):
        for x in range(380,521):
            if (x-450)**2+(y-250)**2<=70**2:pixel(x,y,red if swap else blue)
    glyphs={
      'C':['01111','10000','10000','10000','10000','10000','01111'],
      'O':['01110','10001','10001','10001','10001','10001','01110'],
      'D':['11110','10001','10001','10001','10001','10001','11110'],
      'E':['11111','10000','10000','11110','10000','10000','11111'],
      '1':['00100','01100','00100','00100','00100','00100','01110'],
      '2':['01110','10001','00001','00010','00100','01000','11111'],
      '3':['11110','00001','00001','01110','00001','00001','11110'],
      '4':['00010','00110','01010','10010','11111','00010','00010'],
      '5':['11111','10000','10000','11110','00001','00001','11110'],
      '6':['01110','10000','10000','11110','10001','10001','01110'],
      '7':['11111','00001','00010','00100','01000','01000','01000'],
      '8':['01110','10001','10001','01110','10001','10001','01110'],
      '9':['01110','10001','10001','01111','00001','00001','01110']}
    for i,c in enumerate('CODE '+code):
        for yy,row in enumerate(glyphs.get(c,[])):
            for xx,v in enumerate(row):
                if v=='1':
                    for dy in range(7):
                        for dx in range(7):pixel(65+i*56+xx*7+dx,55+yy*7+dy,(0,0,0))
    def chunk(tag,data):return struct.pack('!I',len(data))+tag+data+struct.pack('!I',zlib.crc32(tag+data)&0xffffffff)
    raw=b''.join(b'\0'+pixels[y*w*3:(y+1)*w*3] for y in range(h))
    return b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('!2I5B',w,h,8,2,0,0,0))+chunk(b'IDAT',zlib.compress(raw))+chunk(b'IEND',b'')

def main():
    emit(dict(type='run',run_id=RUN,time_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),model=MODEL,initial_ps=json.load(api('/api/ps'))))
    slots=json.load(api('/slots',base=RUNNER))
    assert all(not slot.get('is_processing') for slot in slots), 'Runner busy'
    stop=threading.Event();worker=threading.Thread(target=monitor,args=(stop,),daemon=True);worker.start()
    try:
        request('warmup',exact_prompt(512,'warmup'),64)
        for n in (512,2048,3072):
            for i in range(3):request(f'cold_{n}_{i}',exact_prompt(n,f'{n}_{i}'))
        for i in range(3):
            prompt=exact_prompt(2048,f'cache_{i}')
            for state in ('cold','warm'):request(f'cache_{state}_{i}',prompt,128)
        for wave in range(2):
            prompts=[exact_prompt(512,f'queue_{wave}_{i}') for i in range(4)]
            start=time.perf_counter()
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                rows=list(pool.map(lambda item:request(f'queue_{wave}_{item[0]}',item[1],128),enumerate(prompts)))
            emit(dict(type='wave',label=f'queue_{wave}',elapsed_s=time.perf_counter()-start,output_tokens=sum(r['stats']['eval_count'] for r in rows)))
        tasks={
          'explanation':'Explain how a relational database uses a B-tree index. Discuss range scans, page splits, write costs, and a concrete query example.',
          'coding':'Write a Python function that merges overlapping closed intervals. Explain its complexity and provide tests for empty input, touching intervals, nested intervals, and negative endpoints.',
          'planning':'Design a fair experiment comparing two language model servers. Discuss warmup, prefix caching, prompt lengths, concurrency, latency, throughput, and correctness. Give a practical step-by-step procedure.'}
        for task,question in tasks.items():
            for i in range(3):request(f'natural_{task}_{i}',f'Benchmark {RUN} {task} {i}.\n'+question,512,True)
        for label,prompt,expected in [
          ('arithmetic','What is 17 multiplied by 23? Reply with the integer only.','391'),
          ('json','Return only a JSON object with key planet and value Saturn.','{"planet":"Saturn"}'),
          ('reasoning','All daxes are wugs. No wugs are zibs. Can any dax be a zib? Answer yes or no.','no')]:
            r=request('quality_'+label,prompt,128,True)
            emit(dict(type='check',label=label,expected=expected,output=r['output']))
        for i,pos in enumerate((0.1,0.5,0.9)):
            lines=[f'Record {j}: the warehouse stores ordinary blue boxes and green folders.' for j in range(170)]
            secret=('CEDAR-7319','MAPLE-4826','BIRCH-9053')[i]
            lines.insert(int(len(lines)*pos),'The secret retrieval code is '+secret+'.')
            prompt=f'Benchmark {RUN} retrieval {i}.\n'+'\n'.join(lines)+'\nWhat is the secret retrieval code? Return the code only.'
            r=request(f'retrieval_{pos}',prompt,128,True)
            emit(dict(type='check',label=f'retrieval_{pos}',expected=secret,output=r['output']))
        for i,code in enumerate(('4827','6193','7358')):
            img=fixture(code,i==1)
            expected=dict(code=code,left_shape='square',left_color='blue' if i==1 else 'red',right_shape='circle',right_color='red' if i==1 else 'blue')
            emit(dict(type='fixture',name=f'vision-{i}.png',sha256=hashlib.sha256(img).hexdigest(),image_base64=base64.b64encode(img).decode(),expected=expected,width=640,height=480))
            r=request(f'vision_quality_{i}','Read the image. Return only JSON with keys code (digits as a string), left_shape, left_color, right_shape, right_color. Use lowercase English names.',128,True,img)
            emit(dict(type='check',label=f'vision_{i}',expected=expected,output=r['output']))
            request(f'vision_description_{i}',f'Benchmark {RUN} image {i}. Describe this image in detail, including all text, shapes, colors, and positions.',128,True,img)
        emit(dict(type='complete',version=json.load(api('/api/version')),final_ps=json.load(api('/api/ps'))))
    finally:
        stop.set();worker.join()

def uncached():
    emit(dict(type='run',run_id=RUN,phase='uncached',model=MODEL,time_utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
    assert all(not s.get('is_processing') for s in json.load(api('/slots',base=RUNNER)))
    first=iter('apple bison cherry dragon eagle forest grape harbor island'.split())
    stop=threading.Event();worker=threading.Thread(target=monitor,args=(stop,),daemon=True);worker.start()
    try:
        for n in (512,2048,3072):
            for i in range(3):
                r=request(f'uncached_{n}_{i}',exact_prompt(n,f'uncached_{n}_{i}',next(first)))
                assert r['stats']['prompt_eval_cached_count']==0, 'Unexpected prefix reuse'
        emit(dict(type='complete',version=json.load(api('/api/version')),final_ps=json.load(api('/api/ps'))))
    finally:
        stop.set();worker.join()

if __name__=='__main__':
    uncached() if '--uncached' in sys.argv else main()
