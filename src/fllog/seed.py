"""Seed management and device selection.

An experiment is defined by one master seed. Separate seeds for the partition, the model initialisation
and the local training of every client are derived from it in a stable way, so changing one component
does not shift the randomness of the others.
"""

from __future__ import annotations

import hashlib
import os
import random

import numpy as np
import torch


# Labels of the random streams. The experiments of the manuscript were run with the spellings on the
# right-hand side, and the label is part of the text that is hashed into a seed. The original spellings are
# therefore kept here byte for byte. With any other spelling every derived seed would change, and with it
# every split, client partition, model initialisation and participation draw of the published runs.
PUBLISHED_STREAM_LABELS = {
    "splitting": "bolme",
    "partition": "bolunti",
    "silhouette": "siluet",
    "centralized": "merkezi",
    "initial": "baslangic",
    "participation": "katilim",
    "natural": "dogal",
    "head_sharing": "ters_kafa",
    "local": "yerel",
}


def derive_seed(base_seed: int, *keys: object) -> int:
    """Derives a stable sub-seed from the master seed and keys (e.g. "partition", client number).

    SHA-256 is used because the ``hash`` function of Python changes between processes. Keys listed in
    ``PUBLISHED_STREAM_LABELS`` are replaced by the spelling used in the published runs before hashing.
    """
    text = "|".join([str(int(base_seed)), *(PUBLISHED_STREAM_LABELS.get(str(k), str(k)) for k in keys)])
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big")  # 0 … 2**32 − 1


def set_seed(seed: int, deterministic: bool = True) -> int:
    """Seeds the random generators of Python, NumPy and PyTorch (CPU, MPS, CUDA)."""
    seed = int(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    return seed


def make_rng(base_seed: int, *keys: object) -> np.random.Generator:
    """Returns an independent NumPy generator for a given job (e.g. the Dirichlet partition)."""
    return np.random.default_rng(derive_seed(base_seed, *keys))


def get_device(prefer: str = "auto") -> torch.device:
    """``auto``: CUDA if available, otherwise Apple MPS, otherwise CPU. An explicit choice is also possible."""
    if prefer != "auto":
        if prefer == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("MPS was requested but is not available on this machine.")
        if prefer == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available on this machine.")
        return torch.device(prefer)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
