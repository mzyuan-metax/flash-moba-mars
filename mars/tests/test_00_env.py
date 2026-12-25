"""Environment probe gate: verifies the test environment before the
functional suites run (versions, device, extension module, imports).

Fails loudly when the environment does not match the build baseline so
that later failures are not misattributed.
"""

import env_common  # noqa: F401  (must precede torch: HPCC_PATH export)

import os

import pytest


def test_imports():
    import torch  # noqa: F401
    import flash_moba  # noqa: F401
    import flash_moba_cuda  # noqa: F401
    import flash_moba_cuda as fm
    for op in ("moba_varlen_fwd", "moba_varlen_bwd", "moba_fused_topk",
               "varlen_sort"):
        assert hasattr(fm, op), f"flash_moba_cuda missing {op}"


def test_versions():
    info = env_common.versions()
    print("\n--- environment ---")
    for k, v in info.items():
        print(f"  {k}: {v}")
    assert info["flash_moba"] == "2.0.0"
    assert "hpcc" in info["torch"] or "mars" in info["torch"], \
        f"expected hpcc/mars torch build, got {info['torch']}"
    assert os.environ.get("HPCC_PATH"), "HPCC_PATH not set"


def test_cuda_device():
    import torch
    assert torch.cuda.is_available(), "CUDA not available"
    n = torch.cuda.device_count()
    print(f"  device_count: {n}")
    assert n >= 1
    name = torch.cuda.get_device_name(0)
    print(f"  device: {name}")
    props = torch.cuda.get_device_properties(0)
    print(f"  cc: {getattr(props, 'major', '?')}.{getattr(props, 'minor', '?')}, "
          f"mem: {getattr(props, 'total_memory', '?')}")


def test_tiny_kernel():
    """Smoke: a trivial GPU tensor op works (driver/runtime sanity)."""
    import torch
    x = torch.randn(64, 64, device="cuda", dtype=torch.float16)
    y = (x @ x).sum().item()
    assert y == y  # not NaN
    assert torch.isfinite(torch.tensor(y))


if __name__ == "__main__":
    env_common.require_cuda()
    test_imports()
    test_versions()
    test_cuda_device()
    test_tiny_kernel()
    print("PASS")