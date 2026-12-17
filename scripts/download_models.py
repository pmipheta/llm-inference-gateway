"""Download the two public Qwen2.5 checkpoints used by the AMD/local engine.

On Windows without Developer Mode set HF_HUB_DISABLE_SYMLINKS=1 before running.
Set HF_HOME to a writable cache directory (the README uses .models/hf).
"""

from __future__ import annotations

import os

from huggingface_hub import snapshot_download

MODELS = ["Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-3B-Instruct"]


def main() -> None:
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS", "1")
    for repo_id in MODELS:
        print(f"Fetching {repo_id} ...", flush=True)
        path = snapshot_download(repo_id)
        print(f"Ready: {path}", flush=True)


if __name__ == "__main__":
    main()
