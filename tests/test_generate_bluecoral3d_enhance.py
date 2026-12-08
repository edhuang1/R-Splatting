"""Unit tests for data_utils/generate_bluecoral3d_enhance.py."""

import sys
import tempfile
from pathlib import Path

from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data_utils.generate_bluecoral3d_enhance import (
    _minimal_rearrange,
    luminance_estimation_gpu,
    pad_reflect,
    save_rgb_tensor_atomic,
    selective_scan_chunked,
)


def _selective_scan_sequential_ref(u, delta, A, B, C, D=None, delta_bias=None, delta_softplus=True):
    batch, K, N, L = B.shape
    kcdim = u.shape[1]
    cdim = kcdim // K
    if delta_bias is not None:
        delta = delta + delta_bias[..., None]
    if delta_softplus:
        delta = torch.nn.functional.softplus(delta)
    u, delta, A = u.float(), delta.float(), A.float()
    B = B.float().view(batch, K, 1, N, L).expand(batch, K, cdim, N, L).reshape(batch, kcdim, N, L)
    C = C.float().view(batch, K, 1, N, L).expand(batch, K, cdim, N, L).reshape(batch, kcdim, N, L)
    dA = torch.exp(delta.unsqueeze(2) * A.unsqueeze(0).unsqueeze(-1))
    dBu = (delta * u).unsqueeze(2) * B
    x = torch.zeros((batch, kcdim, N), device=u.device, dtype=torch.float32)
    ys = []
    for t in range(L):
        x = dA[..., t] * x + dBu[..., t]
        ys.append((x * C[..., t]).sum(dim=2))
    y = torch.stack(ys, dim=2)
    return y if D is None else y + u * D.float().unsqueeze(-1)


def test_pad_reflect_odd_sizes():
    for h, w, mult in [(685, 1040, 16), (738, 1317, 128), (1056, 1888, 16)]:
        x = torch.rand(1, 3, h, w)
        xp, oh, ow = pad_reflect(x, mult)
        assert (oh, ow) == (h, w)
        assert xp.shape[2] % mult == 0 and xp.shape[3] % mult == 0
        assert torch.equal(xp[:, :, :h, :w], x)


def test_selective_scan_chunked_matches_sequential():
    # Exact fp32 algorithmic check on CPU (covers L < 32, L == 32, L > 32 non-multiple)
    torch.manual_seed(7)
    for L in (19, 32, 137):
        u = torch.randn(1, 16, L)
        delta = torch.randn(1, 16, L)
        A = -torch.exp(torch.randn(16, 1))
        B = torch.randn(1, 4, 1, L)
        C = torch.randn(1, 4, 1, L)
        D = torch.randn(16)
        db = torch.randn(16)
        ref = _selective_scan_sequential_ref(u, delta, A, B, C, D, db)
        got = selective_scan_chunked(u, delta, A, B, C, D, db)
        assert torch.allclose(got, ref, rtol=1e-4, atol=1e-4), f"CPU L={L} max={(ref-got).abs().max()}"

    if torch.cuda.is_available():
        u = torch.randn(1, 16, 137, device="cuda") * 0.25
        delta = torch.randn(1, 16, 137, device="cuda") * 0.5 - 1.0
        A = -torch.exp(torch.randn(16, 1, device="cuda") * 0.5)
        B = torch.randn(1, 4, 1, 137, device="cuda") * 0.25
        C = torch.randn(1, 4, 1, 137, device="cuda") * 0.25
        D = torch.randn(16, device="cuda") * 0.25
        db = torch.randn(16, device="cuda") * 0.5
        ref = _selective_scan_sequential_ref(u, delta, A, B, C, D, db)
        got = selective_scan_chunked(u, delta, A, B, C, D, db)
        mae = (ref - got).abs().mean().item()
        assert mae < 2e-3, f"CUDA bf16 MAE too high: {mae}"


def test_luminance_estimation_and_atomic_save():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x = torch.linspace(0.0, 1.0, 3 * 64 * 96, device=device).view(1, 3, 64, 96)
    L = luminance_estimation_gpu(x)
    assert L.shape == x.shape
    assert torch.isfinite(L).all()
    assert 0.0 <= L.min().item() <= L.max().item() <= 1.0

    with tempfile.TemporaryDirectory() as tmp:
        dst = Path(tmp) / "out.jpg"
        save_rgb_tensor_atomic(x.cpu(), dst)
        assert dst.is_file()
        with Image.open(dst) as im:
            assert im.size == (96, 64)


def test_minimal_rearrange_roundtrips():
    x = torch.randn(2, 12, 5, 7)
    flat = _minimal_rearrange(x, "b c h w -> b (h w) c")
    assert flat.shape == (2, 35, 12)
    assert torch.equal(_minimal_rearrange(flat, "b (h w) c -> b c h w", h=5, w=7), x)

    mh = _minimal_rearrange(x, "b (head c) h w -> b head c (h w)", head=3)
    assert mh.shape == (2, 3, 4, 35)
    assert torch.equal(_minimal_rearrange(mh, "b head c (h w) -> b (head c) h w", head=3, h=5, w=7), x)


if __name__ == "__main__":
    test_pad_reflect_odd_sizes()
    test_selective_scan_chunked_matches_sequential()
    test_luminance_estimation_and_atomic_save()
    test_minimal_rearrange_roundtrips()
    print("ALL TESTS PASSED")
