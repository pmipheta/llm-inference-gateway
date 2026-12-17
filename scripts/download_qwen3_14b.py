"""Download official Qwen3-14B Q4_K_M candidate for benchmark comparison."""

from __future__ import annotations

import hashlib
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / ".models" / "gguf-qwen3"
URL = "https://huggingface.co/Qwen/Qwen3-14B-GGUF/resolve/main/Qwen3-14B-Q4_K_M.gguf"
NAME = "Qwen3-14B-Q4_K_M.gguf"
EXPECTED = "500a8806e85ee9c83f3ae08420295592451379b4f8cf2d0f41c15dffeb6b81f0"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    target = OUT / NAME
    if target.exists():
        digest = hashlib.sha256(target.read_bytes()).hexdigest()
        print("already", target, digest, flush=True)
        return
    part = OUT / (NAME + ".part")
    digest = hashlib.sha256()
    total = 0
    started = time.time()
    with requests.get(URL, stream=True, timeout=180) as response:
        response.raise_for_status()
        with open(part, "wb") as handle:
            for chunk in response.iter_content(8 * 1024 * 1024):
                if chunk:
                    handle.write(chunk)
                    digest.update(chunk)
                    total += len(chunk)
                    if total % (512 * 1024 * 1024) < 8 * 1024 * 1024:
                        print("downloaded GB", round(total / 1e9, 2), flush=True)
    actual = digest.hexdigest()
    print("done bytes", total, "seconds", round(time.time() - started, 1), "sha", actual, flush=True)
    if actual != EXPECTED:
        raise SystemExit("checksum mismatch")
    part.replace(target)
    print("verified", target, flush=True)


if __name__ == "__main__":
    main()
