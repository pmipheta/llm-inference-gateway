"""Print CUDA/ROCm free and total memory in MB for benchmark reports."""
from __future__ import annotations

import json

import torch


def main() -> int:
    if not torch.cuda.is_available():
        print(json.dumps({"available": False}))
        return 1
    free, total = torch.cuda.mem_get_info()
    print(json.dumps({"available": True, "device": torch.cuda.get_device_name(0), "free_mb": round(free / 1024**2, 1), "total_mb": round(total / 1024**2, 1), "used_mb": round((total - free) / 1024**2, 1)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
