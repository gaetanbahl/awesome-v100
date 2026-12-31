"""Recompute the report from the JSONL emitted by benchmark.py."""
import json
import statistics
import sys

with open(sys.argv[1], encoding="utf-8") as stream:
    log = [json.loads(line) for line in stream]
requests = [r for r in log if r["kind"] == "request"]
gpu = [r for r in log if r["kind"] == "gpu"]
assert len(requests) == 24 and any(r.get("model_listed") for r in log)
assert gpu and all(len(g["rows"]) == 3 for g in gpu)
names = ["bread", "weather", "python", "rail", "csv"]
timed = [r for r in requests if r["task"] in names]
assert [r["task"] for r in timed] == names * 2
assert all(r["timings"]["cache_n"] == 0 for r in timed)


def stats(label, rows):
    def total(field):
        return sum(r["timings"][field] for r in rows)
    tokens = total("predicted_n")
    decode = tokens * 1000 / total("predicted_ms")
    prefill = total("prompt_n") * 1000 / total("prompt_ms")
    wall = [r["wall_s"] for r in rows]
    acceptance = total("draft_n_accepted") / total("draft_n")
    print(f"{label:9} {tokens:4d} outputs, {decode:6.2f} decode, {prefill:7.2f} prefill, "
          f"{acceptance:.1%} accepted, {statistics.median(wall):.3f}s median, "
          f"{sum(wall):.3f}s total")


for name in names:
    stats(name, [r for r in timed if r["task"] == name])
for temp in (0, 1):
    stats(f"temp {temp}", [r for r in timed if r["temperature"] == temp])
stats("all", timed)
print("task, fresh tokens, cached tokens, prefill tok/s, decode tok/s, wall seconds, check")
for r in requests:
    t = r["timings"]
    print(r["task"], t["prompt_n"], t["cache_n"], t["prompt_per_second"],
          t["predicted_per_second"], r["wall_s"], r.get("passed", "-"))
print("samples per GPU", len(gpu))
for i in range(3):
    device = [r["rows"][i] for r in gpu]
    print("GPU", i, "min/max by settings.gpu_fields",
          [(min(v), max(v)) for v in zip(*device)])
