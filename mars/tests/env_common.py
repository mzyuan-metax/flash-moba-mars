"""Shared bootstrap for flash-moba-mars functional tests (Mars HTHPCC).

Import this module BEFORE torch in every test file. It:

1. auto-exports ``HPCC_PATH`` (the hpcc torch build keys its GPU
   integrations off this variable at import time — it must be set before
   ``import torch``);
2. optionally appends a torch site-packages directory to ``sys.path``
   (``MOBA_TORCH_SITE_PACKAGES``) — needed when the test venv was created
   with ``--system-site-packages`` from the hpcc-torch venv interpreter but
   the hpcc torch wheel itself lives in the torch venv's site-packages;
3. provides small device/seed helpers shared by the test modules.

All variables are overridable from the environment; ``run_all.sh`` sets
them for the whole suite.
"""

import os
import sys

# --- HPCC_PATH auto-export (SDK root; must precede `import torch`) ---------
# /opt/hpcc is the standard HTHPCC SDK install root on the test machine.
os.environ.setdefault("HPCC_PATH", "/opt/hpcc")

# --- torch site-packages fallback ------------------------------------------
# The test venv is created with --system-site-packages from the hpcc-torch
# venv interpreter, but the hpcc torch wheel lives in the torch venv's
# site-packages — not on sys.path automatically. MOBA_TORCH_SITE_PACKAGES
# overrides; otherwise auto-discover under $HOME (fa-venv first).
def _discover_torch_site_packages():
    import glob

    explicit = os.environ.get("MOBA_TORCH_SITE_PACKAGES", "")
    if explicit and os.path.isdir(explicit):
        return explicit
    home = os.path.expanduser("~")
    patterns = [
        os.path.join(home, "fa-venv", "lib", "python3.*", "site-packages"),
        os.path.join(home, "*venv*", "lib", "python3.*", "site-packages"),
    ]
    for pat in patterns:
        for cand in sorted(glob.glob(pat)):
            if os.path.isdir(os.path.join(cand, "torch")):
                return cand
    return ""


_tp = _discover_torch_site_packages()
if _tp and _tp not in sys.path:
    sys.path.append(_tp)


def gpu_device():
    """Return the CUDA device index string used by the suite."""
    return os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]


def device_props():
    """Return a dict of the device properties the port depends on."""
    import torch

    p = torch.cuda.get_device_properties(0)
    return {
        "name": p.name,
        "cc": (p.major, p.minor) if hasattr(p, "major") else None,
        "total_memory": getattr(p, "total_memory", None),
        "warp_size": torch.cuda.get_device_properties(0).warp_size
        if hasattr(p, "warp_size")
        else None,
        "smem_per_block": getattr(p, "shared_memory_per_block", None),
        "smem_per_block_optin": getattr(p, "shared_memory_per_block_optin", None),
    }


def set_seed(seed=0):
    import torch

    torch.random.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def require_cuda():
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA (Mars GPU) not available")


def versions():
    """Return a dict of component versions for the run log."""
    import torch

    import flash_moba

    info = {
        "torch": torch.__version__,
        "flash_moba": flash_moba.__version__,
        "python": sys.version.split()[0],
        "hpcc_path": os.environ.get("HPCC_PATH", ""),
    }
    try:
        import triton

        info["triton"] = triton.__version__
    except Exception:  # pragma: no cover - triton optional for most tests
        info["triton"] = "unavailable"
    try:
        import einops

        info["einops"] = einops.__version__
    except Exception:  # pragma: no cover
        info["einops"] = "unavailable"
    return info