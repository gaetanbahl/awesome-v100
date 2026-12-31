"""Single-client Strata benchmark. Run on the GPU host, with stdout redirected to a fresh JSONL file."""
import json
import os
import subprocess
import time
import urllib.request
from threading import Event, Thread

BASE = "http://127.0.0.1:8080/v1/"
MODEL = "nemochonk-nano-95b-ud-q4_k_xl"
HEADERS = {"Authorization": "Bearer " + os.environ["STRATA_API_KEY"], "Content-Type": "application/json"}
GPU_FIELDS = ("index,memory.used,power.draw,temperature.gpu,clocks.sm,clocks.mem,"
              "pcie.link.gen.current,pcie.link.width.current,ecc.errors.uncorrected.volatile.total")
stop = Event()
start = time.monotonic()


def api(path, data=None):
    payload = None if data is None else json.dumps(data).encode()
    req = urllib.request.Request(BASE + path, payload, HEADERS)
    with urllib.request.urlopen(req, timeout=180) as resp:
        return json.load(resp)


def emit(kind, **fields):
    line = dict(kind=kind, elapsed_s=round(time.monotonic() - start, 4), **fields)
    print(json.dumps(line), flush=True)


def monitor():
    while not stop.is_set():
        raw = subprocess.check_output(["nvidia-smi", "--query-gpu=" + GPU_FIELDS,
                                       "--format=csv,noheader,nounits"], text=True)
        emit("gpu", rows=[[float(v) for v in row.split(",")] for row in raw.splitlines()])
        stop.wait(0.5)


def ask(name, text, limit, temperature=0, expected=None, history=None):
    messages = (history or []) + [dict(role="user", content=text)]
    body = dict(model=MODEL, temperature=temperature, reasoning_effort="none",
                max_tokens=limit, messages=messages, stream=False)
    if expected is None:
        body["seed"] = 135
    t = time.monotonic()
    reply = api("chat/completions", body)
    elapsed = time.monotonic() - t
    choice = reply["choices"][0]
    answer = choice["message"]["content"]
    extra = {}
    if expected is not None:
        extra = dict(expected=expected, answer=answer, passed=answer.strip() == expected)
    emit("request", task=name, wall_s=round(elapsed, 5), temperature=temperature, limit=limit,
         finish=choice["finish_reason"], usage=reply["usage"], timings=reply["timings"], **extra)
    return messages + [dict(role="assistant", content=answer)]


def suite():
    model = next(m for m in api("models")["data"] if m["id"] == MODEL)
    emit("settings", model=MODEL, context=model["max_model_len"], gpu_fields=GPU_FIELDS.split(","))
    ask("warmup", "What is the capital of France? Answer with one word.", 48)
    for _ in range(2):
        for i, task in enumerate(["bread", "weather", "python", "rail", "csv"]):
            ask(task, prompts[i], 128 if i < 2 else 192, int(i >= 3))
    archive = "".join(f"Sample {i}: count {i*13%917} and weight {i*31%987} grams.\n"
                      + ("Verification code is PEAR-2468.\n" if i == 490 else "")
                      for i in range(1010))
    ask("archive", "Report the verification code from this archive. Answer with only the code.\n"
        + archive + "What was the verification code?", 24, expected="PEAR-2468")
    keys = {102: "RUBY-1352", 2450: "JASPER-8972", 4700: "BIRCH-3294"}
    records = "".join(f"Record {i} had {i*41%921} parts, readout {i*11%801} degrees.\n"
                      + ("Important audit key: " + keys[i] + "\n" if i in keys else "")
                      for i in range(5000))
    history = ask("records", "Find the three audit keys in the records.\n" + records
                  + "\nList the three audit keys, one per line, in the order they occur.",
                  100, expected="\n".join(keys.values()))
    ask("followup", "Which of these keys was in the middle? Answer with just that key.",
        100, expected=keys[2450], history=history)
    for i, (question, expected) in enumerate(tests):
        ask(f"qa{i}", question, 24, expected=expected)
    emit("health", model_listed=any(m["id"] == MODEL for m in api("models")["data"]))

prompts = [
    'Write a detailed guide to making bread at home. Explain each step in a full paragraph.',
    'Read these measurements and write a detailed report on the trends, with recommendations.\n' + ''.join((f'Station {i}: temperature {14 + i % 8} C, humidity {40 + i % 23} percent.\n' for i in range(56))),
    'Implement a Python least recently used cache with a doubly linked list and a hash table. Include tests and comments. Begin with the code.',
    'Explain the engineering tradeoffs between a battery electric train and overhead electrification on a mountainous rural railway. Include a worked example with numbers and at least four sections.',
    'Write a C++17 parser for a simple CSV file supporting quoting, escaped quotes and commas. Provide a complete implementation and a test program.',
]

tests = [
    ('What is 183 plus 29? Output the number only.', '212'),
    ('Given 6, 8, 15, 25, 26, what is the median? Reply with the integer only.', '15'),
    ('What is the capital city of Japan? Reply with one English word.', 'Tokyo'),
    ('Output only the value of this Python 3 expression: sum(i*i for i in range(6))', '55'),
    ('Return only the number of distinct values in this list [1,4,5,5,6,4,8].', '5'),
    ("Translate the English noun 'cat' into French. Only give the singular noun, without an article.", 'chat'),
    ('What is the chemical symbol of potassium? Output the symbol only.', 'K'),
    ('Output the ISO 8601 date for March 15, 2025. Only output YYYY-MM-DD.', '2025-03-15'),
    ('Answer only with the base-10 integer equal to hexadecimal 0xFF.', '255'),
    ('What is the next prime strictly greater than 100? Respond with the number only.', '101'),
]


if __name__ == "__main__":
    monitor_thread = Thread(target=monitor)
    monitor_thread.start()
    try:
        suite()
    finally:
        stop.set()
        monitor_thread.join()
