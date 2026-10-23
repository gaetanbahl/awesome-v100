"""Non-destructive llama.cpp HTTP benchmark. Python standard library only.
Run on the serving host: python3 benchmark.py > results.jsonl
Uses existing slots/caches, never restarts the server or erases caches.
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
import threading
import time
import urllib.request
import uuid
import zlib

BASE=os.environ.get('BENCH_URL','http://127.0.0.1:8080')
MODEL='qwen3.8-27b-mtp-q8'
RUN=os.environ.get('BENCH_RUN_ID',uuid.uuid4().hex)
LOCK=threading.Lock()

def emit(obj):
    with LOCK:print(json.dumps(obj),flush=True)

def api(path,body=None):
    return urllib.request.urlopen(urllib.request.Request(BASE+path,
        data=None if body is None else json.dumps(body).encode(),
        headers={'Content-Type':'application/json'}),timeout=1200)

def tokens(n,label,first):
    rng=random.Random(label)
    words='river forest mountain garden train village library bridge copper blue green quiet bright morning evening'.split()
    text=f'{first} Benchmark {RUN} {label}. Vocabulary for inspiration:\n'
    text+=' '.join(rng.choice(words) for _ in range(n*2))
    suffix='\n\nTask: Write a detailed, varied 500-word essay about how public libraries help a community. Discuss education, technology access, local history, and social connections. Use complete sentences and avoid repeating phrases.\n\nEssay:\n'
    tail=json.load(api('/tokenize',dict(content=suffix,add_special=False)))['tokens']
    ids=json.load(api('/tokenize',dict(content=text,add_special=False)))['tokens'][:n-len(tail)]+tail
    assert len(ids)==n
    return ids

def request(label,prompt,cap=256,chat=False,image=None,slot=0):
    body=dict(model=MODEL,stream=True,seed=42,temperature=1.0,top_p=0.95,top_k=20,min_p=0.0,
              presence_penalty=0.0,repeat_penalty=1.0,cache_prompt=True,id_slot=slot,timings_per_token=True)
    if chat:
        content=prompt
        if image:
            content=[dict(type='text',text=prompt),dict(type='image_url',image_url={'url':'data:image/png;base64,'+base64.b64encode(image).decode()})]
        body.update(messages=[dict(role='user',content=content)],max_tokens=cap,stream_options={'include_usage':True})
    else:body.update(prompt=prompt,n_predict=cap)
    saved=json.loads(json.dumps(body))
    if isinstance(prompt,list):saved['prompt']={'token_count':len(prompt),'token_ids_sha256':hashlib.sha256(json.dumps(prompt).encode()).hexdigest(),'generator_label':label}
    if image:saved['messages'][0]['content'][1]['image_url']['url']='sha256:'+hashlib.sha256(image).hexdigest()
    emit(dict(type='request_start',label=label,request=saved))
    start=time.perf_counter();times=[];output='';reasoning='';usage={};timings={};finish=None;answer_ttft=None;native_final={}
    try:
        with api('/v1/chat/completions' if chat else '/completion',body) as stream:
            for line in stream:
                if not line.startswith(b'data:'):continue
                data=line[5:].strip()
                if data==b'[DONE]':break
                obj=json.loads(data)
                if obj.get('error'):raise RuntimeError(str(obj['error']))
                if obj.get('timings'):timings=obj['timings']
                if obj.get('usage'):usage=obj['usage']
                if chat:
                    for choice in obj.get('choices',[]):
                        delta=choice.get('delta',{});text=delta.get('content') or '';thought=delta.get('reasoning_content') or delta.get('reasoning') or ''
                        if text or thought:times.append(time.perf_counter()-start)
                        if text and answer_ttft is None:answer_ttft=time.perf_counter()-start
                        output+=text;reasoning+=thought;finish=choice.get('finish_reason') or finish
                else:
                    text=obj.get('content') or ''
                    if text:times.append(time.perf_counter()-start);output+=text
                    if obj.get('stop'):
                        native_final={k:v for k,v in obj.items() if k not in ('content','prompt','generation_settings','timings')}
                        finish=obj.get('stop_type') or 'stop'
        assert times and timings and finish,(label,'missing completion/timing')
        r=dict(type='request',label=label,elapsed_s=time.perf_counter()-start,ttft_s=times[0],last_content_s=times[-1],answer_ttft_s=answer_ttft,
               output=output,reasoning=reasoning,usage=usage,timings=timings,finish_reason=finish,native_final=native_final,content_chunks=len(times))
        if len(times)>1:r['client_decode_estimate_tps']=(timings['predicted_n']-1)/(times[-1]-times[0])
        emit(r);return r
    except Exception as error:
        emit(dict(type='error',label=label,elapsed_s=time.perf_counter()-start,error=str(error)))
        raise

def monitor(stop):
    while not stop.is_set():
        gpu=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,temperature.gpu,power.draw,clocks.sm,clocks.mem,utilization.gpu','--format=csv,noheader,nounits'],text=True)
        mem={l.split(':')[0]:l.split(':')[1].strip() for l in open('/proc/meminfo') if l.startswith(('MemTotal:','MemAvailable:'))}
        emit(dict(type='telemetry',time_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),gpu=gpu,host_memory=mem))
        stop.wait(1)

def main():
    initial=json.load(api('/slots'));assert all(not s['is_processing'] for s in initial),'Server busy'
    emit(dict(type='run',run_id=RUN,time_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),slots=initial))
    stop=threading.Event();worker=threading.Thread(target=monitor,args=(stop,),daemon=True);worker.start()
    try:
        request('warmup',tokens(512,'warmup','walnut'),64)
        first=iter('apple bison cherry dragon eagle forest grape harbor island'.split())
        for n in (512,8192,32768):
            for i in range(3):request(f'fresh_{n}_{i}',tokens(n,f'{n}_{i}',next(first)))
        request('spot_65536',tokens(65536,'spot_65536','jungle'),128)
        for i,word in enumerate(('kangaroo','lemon','marble')):
            prompt=tokens(16384,f'cache_{i}',word)
            for state in ('initial','repeat'):request(f'cache_{state}_{i}',prompt,128)
        for clients in (3,6):
            for wave in range(2):
                prompts=[tokens(512,f'queue_{clients}_{wave}_{i}',f'Queue-{RUN}-{clients}-{wave}-{i}') for i in range(clients)]
                start=time.perf_counter()
                with concurrent.futures.ThreadPoolExecutor(max_workers=clients) as pool:
                    rs=list(pool.map(lambda item:request(f'queue_{clients}_{wave}_{item[0]}',item[1],128,slot=-1),enumerate(prompts)))
                emit(dict(type='wave',clients=clients,wave=wave,elapsed_s=time.perf_counter()-start,output_tokens=sum(r['timings']['predicted_n'] for r in rs)))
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
            r=request('quality_'+label,prompt,2048,True);emit(dict(type='check',label=label,expected=expected,output=r['output'],finish_reason=r['finish_reason']))
        for i,(count,pos) in enumerate(((1900,0.1),(1900,0.5),(1900,0.9),(3800,0.5))):
            lines=[f'Record {j}: the warehouse stores ordinary blue boxes and green folders.' for j in range(count)]
            secret=('CEDAR-7319','MAPLE-4826','BIRCH-9053','OAK-2684')[i]
            lines.insert(int(count*pos),'The secret retrieval code is '+secret+'.')
            prompt=f'Retrieval {RUN} {i}.\n'+'\n'.join(lines)+'\nWhat is the secret retrieval code? Return the code only.'
            r=request(f'retrieval_{i}',prompt,2048,True);emit(dict(type='check',label=f'retrieval_{i}',expected=secret,position=pos,records=count,output=r['output'],finish_reason=r['finish_reason']))
        for i,code in enumerate(('4827','6193','7358')):
            img=fixture(code,i==1);expected=dict(code=code,left_shape='square',left_color='blue' if i==1 else 'red',right_shape='circle',right_color='red' if i==1 else 'blue')
            emit(dict(type='fixture',name=f'vision-{i}.png',sha256=hashlib.sha256(img).hexdigest(),image_base64=base64.b64encode(img).decode(),expected=expected,width=640,height=480))
            r=request(f'vision_quality_{i}','Read the image. Return only JSON with keys code (digits as a string), left_shape, left_color, right_shape, right_color. Use lowercase English names.',2048,True,img)
            emit(dict(type='check',label=f'vision_{i}',expected=expected,output=r['output'],finish_reason=r['finish_reason']))
            request(f'vision_description_{i}',f'Benchmark {RUN} image {i}. Describe this image in detail, including all text, shapes, colors, and positions.',256,True,img)
        emit(dict(type='complete',health=json.load(api('/health')),slots=json.load(api('/slots'))))
    finally:stop.set();worker.join()

# The deterministic PNG generator is defined below before main is invoked.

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

if __name__ == "__main__":
    main()
