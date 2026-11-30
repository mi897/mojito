"""What the GPU-physics tests need: PyTorch, MuJoCo, MuJoCo Warp. They use CUDA when there is a GPU and Warp's CPU device
otherwise (slow, but the same code), so they run in CI without a GPU."""
import importlib.util

HAS_GPUSIM = all(importlib.util.find_spec(name) is not None for name in ("torch", "mujoco", "mujoco_warp", "warp"))
SKIP_REASON = "needs torch, mujoco and mujoco_warp (uv sync --extra sim --extra gpu-sim and a torch extra)"


def test_device() -> str:
    """'cuda' when torch sees a GPU, else 'cpu'."""
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def warp_device() -> str:
    return "cuda:0" if test_device() == "cuda" else "cpu"
