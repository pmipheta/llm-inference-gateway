"""Download Qwen2.5 Instruct GGUF weights used by the Vulkan llama.cpp path."""
from __future__ import annotations
import hashlib
import time
from pathlib import Path
import requests

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / ".models" / "gguf"
FILES = {
    "qwen2.5-0.5b-instruct-q4_k_m.gguf": ("Qwen/Qwen2.5-0.5B-Instruct-GGUF", "74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db"),
    "qwen2.5-3b-instruct-q4_k_m.gguf": ("Qwen/Qwen2.5-3B-Instruct-GGUF", "626b4a6678b86442240e33df819e00132d3ba7dddfe1cdc4fbb18e0a9615c62d"),
}

def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, (repo, expected) in FILES.items():
        target = OUT / name
        if target.exists() and hashlib.sha256(target.read_bytes()).hexdigest() == expected:
            print("already verified", target, flush=True)
            continue
        url = f"https://huggingface.co/{repo}/resolve/main/{name}"
        print("downloading", url, flush=True)
        started = time.time()
        digest = hashlib.sha256()
        total = 0
        with requests.get(url, stream=True, timeout=120) as response:
            response.raise_for_status()
            with open(target, "wb") as handle:
                for chunk in response.iter_content(4 * 1024 * 1024):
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
