"""Reproducibility helpers shared by all semi-supervised launchers."""

import hashlib
import json
import os
import random
from pathlib import Path

import numpy as np
import torch


def set_seed(seed):
    """Reset all RNGs before an independent experiment creates any model/loader."""
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


def seed_worker(_worker_id):
    """Seed NumPy/Python from the worker seed assigned by PyTorch."""
    worker_seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def install_deterministic_dataloader(module, seed):
    """Patch a training module's DataLoader with explicit generators/workers.

    The custom TwoStreamBatchSampler still uses NumPy in the main process; that
    stream is fixed by set_seed(). The generator here fixes worker base seeds.
    """
    original = module.DataLoader
    counter = {"value": 0}

    def deterministic_loader(*args, **kwargs):
        generator = torch.Generator()
        generator.manual_seed(seed + counter["value"])
        counter["value"] += 1
        kwargs["generator"] = generator
        # PNG augmentation is lightweight. A single-process loader prevents
        # worker prefetch scheduling from assigning RNG streams differently.
        kwargs["num_workers"] = 0
        kwargs.pop("worker_init_fn", None)
        return original(*args, **kwargs)

    module.DataLoader = deterministic_loader


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def code_fingerprint(paths):
    records = []
    for path in paths:
        p = Path(path).resolve()
        records.append({"path": str(p), "sha256": sha256_file(p)})
    payload = json.dumps(records, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return {
        "files": records,
        "combined_sha256": hashlib.sha256(payload).hexdigest(),
    }


def reproducibility_config(seed):
    return {
        "effective_seed": seed,
        "python_random_seeded": True,
        "numpy_seeded": True,
        "torch_cpu_seeded": True,
        "torch_cuda_seeded": True,
        "dataloader_generator_seeded": True,
        "dataloader_num_workers": 0,
        "worker_seed_source": "not applicable (single-process loader)",
        "cudnn_benchmark": False,
        "cudnn_deterministic": True,
        "torch_deterministic_algorithms": True,
        "cuda_matmul_allow_tf32": False,
        "cudnn_allow_tf32": False,
        "torch_num_threads": 1,
        "torch_num_interop_threads": 1,
        "cuda_device_max_connections": os.environ.get("CUDA_DEVICE_MAX_CONNECTIONS"),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
    }
