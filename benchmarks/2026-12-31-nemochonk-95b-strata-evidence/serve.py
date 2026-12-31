"""Recreate the benchmark settings from the root of the pinned Strata checkout."""
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


def main():
    root = Path.cwd()
    model = Path(sys.argv[1]).resolve()
    terminal = root / "terminal"
    binary = root / "release" / "strata-nemochonk"
    base = "NemoChonk-Nano-95B-A7B-Preview"
    first = model / "UD-Q4_K_XL" / f"{base}-UD-Q4_K_XL-00001-of-00002.gguf"
    mtp = model / f"mtp-{base}-Q8_0.gguf"
    args = ["--model", str(first), "--gpu-ids", "0,1,2", "--ctx", "1048576",
            "--chunk", "4096", "--mtp-gguf", str(mtp), "--mtp-depth", "2",
            "--mtp-adaptive", "1"]
    key = os.environ["STRATA_API_KEY"]
    if not key:
        raise ValueError("Set a nonempty STRATA_API_KEY")
    settings = {
        "arch": "nemochonk", "exe": str(binary), "cwd": str(terminal),
        "model_name": "nemochonk-nano-95b-ud-q4_k_xl",
        "tokenizer": str(model / "tokenizer-serve"), "args": args, "args_written": args,
        "log": str(terminal / "strata-benchmark.log"), "host": "127.0.0.1",
        "port": 8080, "api_key": key, "cuda": 12, "gpu": [0, 1, 2],
        "gpus_asked": True, "vision": False,
        "env": {"STRATA_NC_GDP_WY_MIN_T": "256", "NC_V100_PIPE": "1536",
                "NC_V100_HEAD": "1", "NC_V100_ROUTE": "1"},
    }
    with TemporaryDirectory() as tmp:
        config = Path(tmp) / "bench.json"
        config.write_text(json.dumps(settings), encoding="utf-8")
        subprocess.run([sys.executable, "-u", "serve/server.py", "--engine", "strata",
                        "--config", str(config), "--port", "8080"], cwd=terminal, check=True)


if __name__ == "__main__":
    main()
