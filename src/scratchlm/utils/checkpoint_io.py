"""Safe PyTorch checkpoint loading helpers."""

import numpy as np
import torch


def safe_torch_load(path, map_location="cpu"):
    """Load checkpoints with weights_only=True and a narrow legacy NumPy allowlist.

    New checkpoints store plain Python metadata. The single allowlisted NumPy
    scalar constructor supports older checkpoints that predate that fix without
    disabling PyTorch's restricted unpickler.
    """
    try:
        scalar_constructor = np._core.multiarray.scalar
    except AttributeError:  # NumPy 1.x compatibility
        scalar_constructor = np.core.multiarray.scalar
    with torch.serialization.safe_globals([scalar_constructor]):
        return torch.load(path, map_location=map_location, weights_only=True)
