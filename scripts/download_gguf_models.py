"""Download Qwen2.5 Instruct GGUF weights used by the Vulkan llama.cpp path.

Models:
  Fast   : Qwen2.5-0.5B-Instruct Q4_K_M
  Medium : Qwen2.5-3B-Instruct   Q4_K_M
  Strong : Qwen2.5-14B-Instruct  Q5_K_M (three official shards; pass shard 00001 to llama.cpp)

All files are verified against the SHA-256 published by the official Qwen repositories.
"""
from __future__ import annotations

import hashlib
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / ".models" / "gguf"

# filename: (repository, expected sha256)
FILES = {
    "qwen2.5-0.5b-instruct-q4_k_m.gguf": (
        "Qwen/Qwen2.5-0.5B-Instruct-GGUF",
        "74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db",
    ),
    "qwen2.5-3b-instruct-q4_k_m.gguf": (
        "Qwen/Qwen2.5-3B-Instruct-GGUF",
        "626b4a6678b86442240e33df819e00132d3ba7dddfe1cdc4fbb18e0a9615c62d",
    ),
    "qwen2.5-14b-instruct-q5_k_m-00001-of-00003.gguf": (
        "Qwen/Qwen2.5-14B-Instruct-GGUF",
        "5899521e6d7196db09bc78dc50c066b1514e48f0cd6ae085e481ee06e2134ac6",
    ),
    "qwen2.5-14b-instruct-q5_k_m-00002-of-00003.gguf": (
        "Qwen/Qwen2.5-14B-Instruct-GGUF",
        "ada99d5a4222c0d2b0394f35ad4cd4281bdd1d8b7e9fa4be4f80f036621c580a",
    ),
    "qwen2.5-14b-instruct-q5_k_m-00003-of-00003.gguf": (
        "Qwen/Qwen2.5-14B-Instruct-GGUF",
        "02a06964fa37f5e9cd21c92aa3851309ae3f3dcc2f52d631f1ce31b5b93640c0",
    ),
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, (repo, expected) in FILES.items():
        target = OUT / name
        if target.exists() and sha256_file(target) == expected:
            print("already verified", target, flush=True)
            continue
        url = f"https://huggingface.co/{repo}/resolve/main/{name}"
        print("downloading", url, flush=True)
        started = time.time()
        digest = hashlib.sha256()
        total = 0
        with requests.get(url, stream=True, timeout=180) as response:
            response.raise_for_status()
            with open(target, "wb") as handle:
                for chunk in response.iter_content(8 * 1024 * 1024):
                    if chunk:
                        handle.write(chunk)
                        digest.update(chunk)
                        total += len(chunk)
        actual = digest.hexdigest()
        print(f"got {total} bytes in {time.time()-started:.1f}s sha256={actual}", flush=True)
        if actual != expected:
            raise SystemExit(f"Checksum mismatch for {target}")


if __name__ == "__main__":
    main()
