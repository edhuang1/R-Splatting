"""Generate pixel-aligned offline UIR enhanced images for BlueCoral3D.

Runs UIR models directly on `data/BlueCoral3D/Scene*/images/` and writes 1:1
aligned outputs into `data/BlueCoral3D/Scene*/enhance/<method>/`:
  Paper M=5 set:
    - bem_uieb      : BEM (UIEB two-stage CG_UNet + IE_UNet, deterministic)
    - bem_ucolor    : BEM (Ucolor two-stage CG_UNet + IE_UNet, deterministic)
    - puie          : PUIE-Net MC (20-sample Monte Carlo average, hoisted encoder)
    - cwr           : CWR (HICRD_CWR resnet_9blocks, native resolution)
    - semi_uir      : Semi-UIR (AIMnet with GPU multi-scale Gaussian luminance map)
  Additional verified UIR_Zoo set:
    - fiveaplus     : FiveAPlus / FA+Net alpha=0.1 (BMVC 2023)
    - usuir         : USUIR unsupervised physical model (AAAI 2022)
    - nu2net        : NU2Net / UnderwaterRanker (AAAI 2023 Oral)
    - wwe_uie       : WWE-UIE wavelet + GrayWorld Retinex (2026)
    - polykernel    : UIR-PolyKernel polymorphic large-kernel + FFT (ICASSP 2025)
    - hybsens       : GuidedHybSensUIR prior-guided hybrid attention (TCSVT 2025)
    - spectroformer : Spectroformer multi-domain Fourier Transformer (WACV 2024)
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import importlib
import importlib.util
import os
from pathlib import Path
import sys
import time
import types
from types import SimpleNamespace
import warnings

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.ops

warnings.filterwarnings("ignore", category=UserWarning)

DEFAULT_ROOT = Path(r"E:\Projects\URSplat\data\BlueCoral3D")
DEFAULT_SCENES = ["Scene1", "Scene2", "Scene3", "Scene4", "Scene5", "Scene6"]
PAPER_METHODS = ["cwr", "semi_uir", "puie", "bem_uieb", "bem_ucolor"]
ZOO_METHODS = ["fiveaplus", "usuir", "nu2net", "wwe_uie", "polykernel", "hybsens", "spectroformer"]
ALL_METHODS = PAPER_METHODS + ZOO_METHODS
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

ZOO_ROOT = Path(r"E:\Projects\UIR_Zoo")
REPO_PATHS = {
    "puie": Path(r"E:\Projects\PUIENet"),
    "cwr": Path(r"E:\Projects\CWR"),
    "semi_uir": Path(r"E:\Projects\Semi-UIR"),
    "bem": Path(r"E:\UIEMamba"),
    "fiveaplus": ZOO_ROOT / "FiveAPlus",
    "usuir": ZOO_ROOT / "USUIR",
    "nu2net": ZOO_ROOT / "UnderwaterRanker",
    "wwe_uie": ZOO_ROOT / "WWE-UIE",
    "polykernel": ZOO_ROOT / "UIR-PolyKernel",
    "hybsens": ZOO_ROOT / "GuidedHybSensUIR",
    "spectroformer": ZOO_ROOT / "Spectroformer",
}

BEM_CKPTS = {
    "bem_uieb": (
        r"E:\UIEMamba\experiments\final\UIEB\CG_UNet_nb448_nolnoise_sigma0.05_MIM_size384_down16_300kiter_lr2e-5_mse_UIEB\best_psnr_22.08_269000.pth",
        r"E:\UIEMamba\experiments\final\UIEB\IE_UNet_nlnoise_inputnoise0.1_fea40_sam_nb222_size128_down16_lr2e-4_l1_perc0.01_UIEB\best_psnr_31.80_62000.pth",
    ),
    "bem_ucolor": (
        r"E:\UIEMamba\experiments\final\Ucolor\CG_UNet_nb448_nolnoise_sigma0.05_MIM_size384_down16_300kiter_lr2e-5_mse_Uclor\best_psnr_20.87_282000.pth",
        r"E:\UIEMamba\experiments\final\Ucolor\IE_UNet_nlnoise_inputnoise0.1_fea40_sam_nb222_size128_down16_lr2e-4_l1_perc0.01_Ucolor\best_psnr_34.37_141000.pth",
    ),
}


# ---------------------------------------------------------------------------
# Image I/O & Exact Pad/Unpad
# ---------------------------------------------------------------------------
def load_rgb_tensor(path: Path) -> torch.Tensor:
    with Image.open(path) as im:
        arr = np.array(im.convert("RGB"), dtype=np.float32, copy=True) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)


def save_rgb_tensor_atomic(tensor: torch.Tensor, dst: Path, quality: int = 95) -> None:
    arr = (tensor.squeeze(0).clamp(0.0, 1.0).permute(1, 2, 0).numpy() * 255.0 + 0.5).astype(np.uint8)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.stem}.tmp{dst.suffix}")
    img = Image.fromarray(arr)
    if dst.suffix.lower() in {".jpg", ".jpeg"}:
        img.save(tmp, format="JPEG", quality=quality, subsampling=0)
    else:
        img.save(tmp)
    os.replace(tmp, dst)


def pad_reflect(x: torch.Tensor, mult: int) -> tuple[torch.Tensor, int, int]:
    _, _, h, w = x.shape
    pad_h = (mult - h % mult) % mult
    pad_w = (mult - w % mult) % mult
    if pad_h == 0 and pad_w == 0:
        return x, h, w
    return F.pad(x, (0, pad_w, 0, pad_h), mode="reflect"), h, w


def list_scene_images(scene_dir: Path) -> list[Path]:
    img_dir = scene_dir / "images"
    if not img_dir.is_dir():
        raise FileNotFoundError(f"Missing images directory: {img_dir}")
    return sorted(p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS)


# ---------------------------------------------------------------------------
# Fast 2-level chunked parallel prefix scan for VMamba selective_scan
# shortcut: monkey-patches VMamba selective_scan with pure-PyTorch 2-level bf16 chunked scan, upgrade if selective_scan_cuda is compiled on Windows
# ---------------------------------------------------------------------------
def selective_scan_chunked(
    u: torch.Tensor,
    delta: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor | None = None,
    delta_bias: torch.Tensor | None = None,
    delta_softplus: bool = True,
    oflex: bool = True,
    *args,
    **kwargs,
) -> torch.Tensor:
    dtype_in = u.dtype
    batch, K, N, L = B.shape
    kcdim = u.shape[1]
    cdim = kcdim // K

    use_bf16 = u.is_cuda and torch.cuda.is_bf16_supported()
    dt = torch.bfloat16 if use_bf16 else torch.float32

    u_w = u.to(dt)
    delta_w = delta.to(dt)
    if delta_bias is not None:
        delta_w = delta_w + delta_bias.to(dt)[..., None]
    if delta_softplus:
        delta_w = F.softplus(delta_w)

    A_w = A.to(dt)
    B_w = B.to(dt).view(batch, K, 1, N, L).expand(batch, K, cdim, N, L).reshape(batch, kcdim, N, L)
    C_w = C.to(dt).view(batch, K, 1, N, L).expand(batch, K, cdim, N, L).reshape(batch, kcdim, N, L)

    a = torch.exp(delta_w.unsqueeze(2) * A_w.unsqueeze(0).unsqueeze(-1))
    b = (delta_w * u_w).unsqueeze(2) * B_w

    chunk = 32
    if L <= chunk:
        step = 1
        while step < L:
            a_cur = a[..., step:]
            b = torch.cat([b[..., :step], a_cur * b[..., :-step] + b[..., step:]], dim=-1)
            a = torch.cat([a[..., :step], a_cur * a[..., :-step]], dim=-1)
            step <<= 1
        x_out = b
    else:
        pad = (chunk - (L % chunk)) % chunk
        if pad:
            a = F.pad(a, (0, pad), value=1.0)
            b = F.pad(b, (0, pad), value=0.0)
        n_chunks = (L + pad) // chunk
        ac = a.view(batch, kcdim, N, n_chunks, chunk)
        bc = b.view(batch, kcdim, N, n_chunks, chunk)

        # Level 1: intra-chunk scan (5 steps, ping-pong buffers avoid cat copies)
        ac_buf = torch.empty_like(ac)
        bc_buf = torch.empty_like(bc)
        step = 1
        while step < chunk:
            ac_buf[..., :step].copy_(ac[..., :step])
            bc_buf[..., :step].copy_(bc[..., :step])
            torch.mul(ac[..., step:], ac[..., :-step], out=ac_buf[..., step:])
            torch.addcmul(bc[..., step:], ac[..., step:], bc[..., :-step], out=bc_buf[..., step:])
            ac, ac_buf = ac_buf, ac
            bc, bc_buf = bc_buf, bc
            step <<= 1
        del ac_buf, bc_buf

        # Level 2: inter-chunk summary scan in fp32 (32x smaller, zero cumulative drift)
        sa = ac[..., -1].float()
        sb = bc[..., -1].float()
        step = 1
        while step < n_chunks:
            sa_cur = sa[..., step:]
            sb = torch.cat([sb[..., :step], sa_cur * sb[..., :-step] + sb[..., step:]], dim=-1)
            sa = torch.cat([sa[..., :step], sa_cur * sa[..., :-step]], dim=-1)
            step <<= 1

        carry = F.pad(sb[..., :-1], (1, 0), value=0.0).to(dt).unsqueeze(-1)
        x_out = bc.addcmul_(ac, carry).reshape(batch, kcdim, N, n_chunks * chunk)
        if pad:
            x_out = x_out[..., :L]

    y = (x_out * C_w).sum(dim=2).float()
    out = y if D is None else y + u.float() * D.float().unsqueeze(-1)
    return out if oflex else out.to(dtype=dtype_in)


# ---------------------------------------------------------------------------
# 1. CWR
# ---------------------------------------------------------------------------
def build_cwr():
    repo = str(REPO_PATHS["cwr"])
    for m in ("models", "models.networks"):
        sys.modules.pop(m, None)
    if repo in sys.path:
        sys.path.remove(repo)
    sys.path.insert(0, repo)
    from models.networks import define_G

    netG = define_G(
        input_nc=3, output_nc=3, ngf=64, netG="resnet_9blocks",
        norm="instance", use_dropout=False, init_type="xavier", init_gain=0.02,
        no_antialias=False, no_antialias_up=False, gpu_ids=[],
        opt=SimpleNamespace(),
    )
    ckpt = REPO_PATHS["cwr"] / "checkpoints" / "HICRD_CWR" / "latest_net_G.pth"
    netG.load_state_dict(torch.load(ckpt, map_location="cpu"), strict=True)
    return netG.cuda().eval()


@torch.inference_mode()
def run_cwr(netG, img_t: torch.Tensor) -> torch.Tensor:
    x, h, w = pad_reflect(img_t.cuda() * 2.0 - 1.0, 16)
    out = (netG(x) + 1.0) * 0.5
    return out[:, :, :h, :w].clamp(0.0, 1.0).cpu()


# ---------------------------------------------------------------------------
# 2. Semi-UIR (AIMnet)
# ---------------------------------------------------------------------------
def _gaussian_blur_gpu(x: torch.Tensor, sigma: float) -> torch.Tensor:
    ksize = int(round(sigma * 6.0 + 1.0)) | 1
    half = ksize // 2
    coords = torch.arange(-half, half + 1, device=x.device, dtype=torch.float32)
    k1d = torch.exp(-(coords ** 2) / (2.0 * sigma * sigma))
    k1d = k1d / k1d.sum()
    c = x.shape[1]
    kh = k1d.view(1, 1, 1, ksize).expand(c, 1, 1, ksize)
    kv = k1d.view(1, 1, ksize, 1).expand(c, 1, ksize, 1)
    mode_w = "reflect" if half < x.shape[3] else "replicate"
    mode_h = "reflect" if half < x.shape[2] else "replicate"
    y = F.conv2d(F.pad(x, (half, half, 0, 0), mode=mode_w), kh, groups=c)
    return F.conv2d(F.pad(y, (0, 0, half, half), mode=mode_h), kv, groups=c)


def luminance_estimation_gpu(img_t: torch.Tensor) -> torch.Tensor:
    img255 = (img_t * 255.0).round()
    illum = torch.ones_like(img255)
    for sigma in (15.0, 60.0, 90.0):
        blurred = _gaussian_blur_gpu(img255, sigma).round()
        illum = illum + torch.log10(blurred + 1e-8).clamp(0.0, 255.0)
    illum = illum / 3.0
    lo, hi = illum.min(), illum.max()
    L = (illum - lo) / (hi - lo + 1e-6)
    return (L * 255.0).floor().clamp(0.0, 255.0) / 255.0


def build_semi_uir():
    if "skimage" not in sys.modules:
        sk = types.ModuleType("skimage")
        skm = types.ModuleType("skimage.metrics")
        skm.peak_signal_noise_ratio = None
        skm.structural_similarity = None
        sk.metrics = skm
        sys.modules["skimage"] = sk
        sys.modules["skimage.metrics"] = skm

    # shortcut: shims mmcv.ops.modulated_deform_conv2d via torchvision.ops.deform_conv2d, upgrade if mmcv-full is installed
    if "mmcv" not in sys.modules:
        mmcv = types.ModuleType("mmcv")
        mmcv_ops = types.ModuleType("mmcv.ops")

        def modulated_deform_conv2d(inp, offset, mask, weight, bias, stride=1, padding=0, dilation=1, groups=1, deform_groups=1):
            return torchvision.ops.deform_conv2d(
                inp, offset, weight, bias=bias,
                stride=stride, padding=padding, dilation=dilation, mask=mask,
            )

        mmcv_ops.modulated_deform_conv2d = modulated_deform_conv2d
        mmcv.ops = mmcv_ops
        sys.modules["mmcv"] = mmcv
        sys.modules["mmcv.ops"] = mmcv_ops

    repo = str(REPO_PATHS["semi_uir"])
    for m in ("utils", "model", "attention", "deform_conv"):
        sys.modules.pop(m, None)
    if repo in sys.path:
        sys.path.remove(repo)
    sys.path.insert(0, repo)
    semi_mod = importlib.import_module("model")
    net = semi_mod.AIMnet()
    ckpt = torch.load(REPO_PATHS["semi_uir"] / "pretrained" / "model.pth", map_location="cpu")
    sd = {k.replace("module.", "", 1): v for k, v in ckpt["state_dict"].items()}
    net.load_state_dict(sd, strict=True)
    return net.cuda().eval()


@torch.inference_mode()
def run_semi_uir(net, img_t: torch.Tensor) -> torch.Tensor:
    x0 = img_t.cuda()
    la0 = luminance_estimation_gpu(x0)
    x, h, w = pad_reflect(x0, 16)
    la, _, _ = pad_reflect(la0, 16)
    torch.manual_seed(0)
    with torch.cuda.amp.autocast(dtype=torch.float16):
        out, _ = net(x, la)
    return out.float()[:, :, :h, :w].clamp(0.0, 1.0).cpu()


# ---------------------------------------------------------------------------
# 3. PUIE-Net MC (20-sample average, hoisted deterministic U-Net)
# ---------------------------------------------------------------------------
def build_puie():
    repo = str(REPO_PATHS["puie"])
    for m in ("utils", "PUIENet_MC"):
        sys.modules.pop(m, None)
    if repo in sys.path:
        sys.path.remove(repo)
    sys.path.insert(0, repo)
    from PUIENet_MC import mynet

    model = mynet(SimpleNamespace(device="cuda:0"))
    state = torch.load(REPO_PATHS["puie"] / "weights" / "puie.pth", map_location="cpu")
    model.load_state_dict(state, strict=True)
    return model.cuda().eval()


@torch.inference_mode()
def run_puie(model, img_t: torch.Tensor, num_samples: int = 20) -> torch.Tensor:
    dec = model.decoder
    x, h, w = pad_reflect(img_t.cuda(), 16)
    torch.manual_seed(123)
    with torch.cuda.amp.autocast(dtype=torch.float16):
        # Deterministic U-Net path computed once; only stochastic latent head sampled 20x
        pr_x1, pr_x2, pr_x3, pr_x4 = dec.pr_encoder(x)
        pr_x4 = dec.pr_conv(pr_x4)
        pr_d3 = dec.pr_UpConv3(torch.cat((pr_x3, dec.pr_Up3(pr_x4)), dim=1))
        pr_d2 = dec.pr_UpConv2(torch.cat((pr_x2, dec.pr_Up2(pr_d3)), dim=1))
        pr_d1 = torch.cat((pr_x1, dec.pr_Up1(pr_d2)), dim=1)
        pr_u_dist, pr_s_dist, _, _, _, _ = dec.compute_z_pr(pr_d1)
        norm_d1 = dec.insnorm(pr_d1)

        acc = torch.zeros_like(x, dtype=torch.float32)
        for _ in range(num_samples):
            lu = pr_u_dist.rsample().unsqueeze(-1).unsqueeze(-1)
            ls = pr_s_dist.rsample().unsqueeze(-1).unsqueeze(-1)
            pu = dec.conv_u(lu)
            ps = dec.conv_s(ls)
            acc += dec.out_conv(dec.pr_UpConv1(norm_d1 * torch.abs(ps) + pu)).float()
    return (acc / float(num_samples)).clamp(0.0, 1.0)[:, :, :h, :w].cpu()


# ---------------------------------------------------------------------------
# 4 & 5. BEM (UIEB & Ucolor)
# ---------------------------------------------------------------------------
def _install_bem_shims():
    if "timm" not in sys.modules:
        class DropPath(nn.Module):
            def __init__(self, drop_prob: float = 0.0):
                super().__init__()
                self.drop_prob = drop_prob

            def forward(self, x):
                return x

        def trunc_normal_(tensor, mean=0.0, std=1.0, a=-2.0, b=2.0):
            return nn.init.trunc_normal_(tensor, mean=mean, std=std, a=a, b=b)

        timm = types.ModuleType("timm")
        timm_models = types.ModuleType("timm.models")
        timm_layers = types.ModuleType("timm.models.layers")
        timm_layers.DropPath = DropPath
        timm_layers.trunc_normal_ = trunc_normal_
        timm_models.layers = timm_layers
        timm.models = timm_models
        sys.modules["timm"] = timm
        sys.modules["timm.models"] = timm_models
        sys.modules["timm.models.layers"] = timm_layers

    if "triton" not in sys.modules:
        triton_mod = types.ModuleType("triton")
        triton_mod.jit = lambda fn: fn
        triton_tl = types.ModuleType("triton.language")
        triton_tl.constexpr = int
        triton_mod.language = triton_tl
        sys.modules["triton"] = triton_mod
        sys.modules["triton.language"] = triton_tl

    ssd_stub = types.ModuleType("ssd_minimal")
    ssd_stub.selective_scan_chunk_fn = None
    for prefix in ("basicsr.vmamba.models.mamba2", "vmamba.models.mamba2", "mamba2"):
        pkg = types.ModuleType(prefix)
        pkg.ssd_minimal = ssd_stub
        sys.modules[prefix] = pkg
        sys.modules[f"{prefix}.ssd_minimal"] = ssd_stub

    if "fvcore" not in sys.modules:
        fvcore = types.ModuleType("fvcore")
        fv_nn = types.ModuleType("fvcore.nn")
        fv_nn.FlopCountAnalysis = object
        fv_nn.flop_count_str = lambda *a, **k: ""
        fv_nn.flop_count = lambda *a, **k: None
        fv_nn.parameter_count = lambda *a, **k: None
        fvcore.nn = fv_nn
        sys.modules["fvcore"] = fvcore
        sys.modules["fvcore.nn"] = fv_nn

    bem_root = REPO_PATHS["bem"]
    for p in (str(bem_root), str(bem_root / "basicsr"), str(bem_root / "basicsr" / "vmamba" / "models")):
        if p not in sys.path:
            sys.path.insert(0, p)

    if "basicsr" not in sys.modules:
        basicsr_pkg = types.ModuleType("basicsr")
        basicsr_pkg.__path__ = [str(bem_root / "basicsr")]
        sys.modules["basicsr"] = basicsr_pkg

        bu = types.ModuleType("basicsr.utils")
        bu.__path__ = [str(bem_root / "basicsr" / "utils")]
        bu.get_root_logger = lambda *a, **k: SimpleNamespace(info=lambda *x: None, warning=lambda *x: None)
        sys.modules["basicsr.utils"] = bu

        reg_mod = types.ModuleType("basicsr.utils.registry")

        class _DummyReg:
            def register(self, obj=None):
                return obj if obj is not None else (lambda cls: cls)

        reg_mod.ARCH_REGISTRY = _DummyReg()
        sys.modules["basicsr.utils.registry"] = reg_mod

        archs_pkg = types.ModuleType("basicsr.archs")
        archs_pkg.__path__ = [str(bem_root / "basicsr" / "archs")]
        sys.modules["basicsr.archs"] = archs_pkg


def build_bem(variant: str):
    _install_bem_shims()
    umamba_mod = importlib.import_module("basicsr.archs.UMamba_arch")
    for mod_name, mod in list(sys.modules.items()):
        if mod is None:
            continue
        if mod_name.endswith("csms6s"):
            mod.selective_scan_torch = selective_scan_chunked
        if mod_name.endswith("csm_triton"):
            mod.WITH_TRITON = False
        if mod_name.endswith("vmamba") and hasattr(mod, "selective_scan_fn"):
            mod.selective_scan_fn = selective_scan_chunked

    from basicsr.bayesian import convert2bnn_selective, set_prediction_type

    cg_ckpt, ie_ckpt = BEM_CKPTS[variant]

    cg_net = umamba_mod.Network(
        in_channels=3, out_channels=3, n_feat=40, d_state=[1, 1, 1],
        ssm_ratio=1, mlp_ratio=4, mlp_type="gdmlp", use_pixelshuffle=True,
        drop_path=0.0, stage=1, num_blocks=[4, 4, 8],
    )
    convert2bnn_selective(cg_net, {"sigma_init": 0.05, "decay": 0.998, "pretrain": False})
    set_prediction_type(cg_net, deterministic=True)
    cg_net.load_state_dict(torch.load(cg_ckpt, map_location="cpu")["params"], strict=True)
    cg_net.cuda().eval()

    ie_net = umamba_mod.Network(
        in_channels=6, out_channels=3, n_feat=40, d_state=[1, 1, 1],
        ssm_ratio=1, mlp_ratio=4, mlp_type="gdmlp", use_pixelshuffle=True,
        drop_path=0.0, sam=True, stage=1, num_blocks=[2, 2, 2],
    )
    ie_net.load_state_dict(torch.load(ie_ckpt, map_location="cpu")["params"], strict=True)
    ie_net.cuda().eval()
    return cg_net, ie_net


@torch.inference_mode()
def run_bem(
    nets,
    img_t: torch.Tensor,
    scale_factor: int = 16,
    tile_h: int = 608,
    tile_w: int = 672,
    overlap: int = 48,
) -> torch.Tensor:
    cg_net, ie_net = nets
    x_pad, h, w = pad_reflect(img_t.cuda(), 8 * scale_factor)
    with torch.cuda.amp.autocast(dtype=torch.float16):
        x_down = F.interpolate(x_pad, scale_factor=1.0 / scale_factor, mode="area")
        pred_cond = cg_net(x_down)[-1].float().clamp(0.0, 1.0)
        pred_cond_up = F.interpolate(pred_cond, scale_factor=scale_factor, mode="bilinear", align_corners=False)
        cat_in = torch.cat([x_pad, pred_cond_up], dim=1)

        _, _, hp, wp = cat_in.shape
        if hp <= tile_h and wp <= tile_w:
            out = ie_net(cat_in)[-1].float()
        else:
            th_eff = ((min(tile_h, hp) + 15) // 16) * 16
            tw_eff = ((min(tile_w, wp) + 15) // 16) * 16
            sy = max(th_eff - overlap, 16)
            sx = max(tw_eff - overlap, 16)

            out = torch.zeros((1, 3, hp, wp), device=cat_in.device, dtype=torch.float32)
            wmap = torch.zeros((1, 1, hp, wp), device=cat_in.device, dtype=torch.float32)

            ramp = torch.ones((th_eff, tw_eff), device=cat_in.device, dtype=torch.float32)
            if overlap > 0:
                r = torch.linspace(1e-3, 1.0, overlap, device=cat_in.device)
                ramp[:overlap, :] *= r[:, None]
                ramp[-overlap:, :] *= r.flip(0)[:, None]
                ramp[:, :overlap] *= r[None, :]
                ramp[:, -overlap:] *= r.flip(0)[None, :]
            ramp = ramp.view(1, 1, th_eff, tw_eff)

            ys = list(range(0, max(hp - th_eff, 0) + 1, sy))
            if ys[-1] + th_eff < hp:
                ys.append(max(hp - th_eff, 0))
            xs = list(range(0, max(wp - tw_eff, 0) + 1, sx))
            if xs[-1] + tw_eff < wp:
                xs.append(max(wp - tw_eff, 0))

            for y0 in ys:
                for x0 in xs:
                    y1, x1 = min(y0 + th_eff, hp), min(x0 + tw_eff, wp)
                    tile = cat_in[:, :, y0:y1, x0:x1]
                    th, tw = tile.shape[2], tile.shape[3]
                    tile_in = (
                        F.pad(tile, (0, tw_eff - tw, 0, th_eff - th), mode="reflect")
                        if (th < th_eff or tw < tw_eff)
                        else tile
                    )
                    pred_tile = ie_net(tile_in)[-1].float()[:, :, :th, :tw]
                    wt = ramp[:, :, :th, :tw]
                    out[:, :, y0:y1, x0:x1] += pred_tile * wt
                    wmap[:, :, y0:y1, x0:x1] += wt
            out = out / wmap
    return out[:, :, :h, :w].clamp(0.0, 1.0).cpu()


# ---------------------------------------------------------------------------
# 6..12. Additional Verified UIR_Zoo Models
# ---------------------------------------------------------------------------
def _clear_and_push(repo: Path, *mod_prefixes: str) -> None:
    for prefix in mod_prefixes:
        for k in list(sys.modules.keys()):
            if k == prefix or k.startswith(prefix + "."):
                sys.modules.pop(k, None)
    s = str(repo)
    if s in sys.path:
        sys.path.remove(s)
    sys.path.insert(0, s)


# shortcut: minimal einops.rearrange covering the 4 patterns used by UIR-PolyKernel and GuidedHybSensUIR, upgrade if einops is installed
def _minimal_rearrange(x: torch.Tensor, pattern: str, **axes: int) -> torch.Tensor:
    p = " ".join(pattern.split())
    if p == "b c h w -> b (h w) c":
        b, c, h, w = x.shape
        return x.permute(0, 2, 3, 1).reshape(b, h * w, c)
    if p == "b (h w) c -> b c h w":
        b, _, c = x.shape
        return x.reshape(b, axes["h"], axes["w"], c).permute(0, 3, 1, 2).contiguous()
    if p == "b (head c) h w -> b head c (h w)":
        b, ch, h, w = x.shape
        head = axes["head"]
        return x.reshape(b, head, ch // head, h * w)
    if p == "b head c (h w) -> b (head c) h w":
        b, head, c, _ = x.shape
        return x.reshape(b, head * c, axes["h"], axes["w"])
    raise NotImplementedError(f"Unsupported rearrange pattern: {pattern}")


def _install_zoo_shims() -> None:
    if "einops" not in sys.modules:
        ein = types.ModuleType("einops")
        ein.rearrange = _minimal_rearrange
        sys.modules["einops"] = ein

    if "timm" not in sys.modules:
        class DropPath(nn.Module):
            def __init__(self, drop_prob: float = 0.0):
                super().__init__()
                self.drop_prob = drop_prob

            def forward(self, x):
                return x

        timm = types.ModuleType("timm")
        tm = types.ModuleType("timm.models")
        tl = types.ModuleType("timm.models.layers")
        tl.DropPath = DropPath
        tl.trunc_normal_ = lambda t, mean=0.0, std=1.0, a=-2.0, b=2.0: nn.init.trunc_normal_(t, mean=mean, std=std, a=a, b=b)
        tm.layers = tl
        timm.models = tm
        sys.modules["timm"] = timm
        sys.modules["timm.models"] = tm
        sys.modules["timm.models.layers"] = tl

    mmcv = sys.modules.get("mmcv") or types.ModuleType("mmcv")
    sys.modules["mmcv"] = mmcv
    if "mmcv.cnn" not in sys.modules:
        mcnn = types.ModuleType("mmcv.cnn")

        def build_norm_layer(cfg, num_features):
            t = cfg.get("type", "BN")
            if t in ("BN", "SyncBN"):
                return "bn", nn.BatchNorm2d(num_features)
            if t == "GN":
                return "gn", nn.GroupNorm(cfg.get("num_groups", 32), num_features)
            if t == "LN":
                return "ln", nn.LayerNorm(num_features)
            raise NotImplementedError(f"Unsupported norm cfg: {cfg}")

        mcnn.build_norm_layer = build_norm_layer
        mmcv.cnn = mcnn
        sys.modules["mmcv.cnn"] = mcnn

    if "scipy" not in sys.modules:
        sp = types.ModuleType("scipy")
        sps = types.ModuleType("scipy.stats")
        # Only called for random quaternion init before pretrained weights overwrite parameters
        sps.chi = SimpleNamespace(rvs=lambda *a, **k: np.ones(k.get("size", 1), dtype=np.float32))
        sp.stats = sps
        sys.modules["scipy"] = sp
        sys.modules["scipy.stats"] = sps

    sys.modules.setdefault("cv2", types.ModuleType("cv2"))


def build_fiveaplus():
    _clear_and_push(REPO_PATHS["fiveaplus"], "archs")
    from archs.FIVE_APLUS import FIVE_APLUSNet

    net = FIVE_APLUSNet()
    ckpt = REPO_PATHS["fiveaplus"] / "model" / "FAPlusNet-alpha-0.1.pth"
    net.load_state_dict(torch.load(ckpt, map_location="cpu"), strict=True)
    return net.cuda().eval()


@torch.inference_mode()
def run_fiveaplus(net, img_t: torch.Tensor) -> torch.Tensor:
    x, h, w = pad_reflect(img_t.cuda(), 16)
    y, _ = net(x)
    return y[:, :, :h, :w].clamp(0.0, 1.0).cpu()


def build_usuir():
    _clear_and_push(REPO_PATHS["usuir"], "net")
    from net.net import net as USUIRNet

    model = USUIRNet()
    ckpt = REPO_PATHS["usuir"] / "final_weight" / "UIEBD_final.pth"
    model.load_state_dict(torch.load(ckpt, map_location="cpu"), strict=True)
    return model.cuda().eval()


@torch.inference_mode()
def run_usuir(model, img_t: torch.Tensor) -> torch.Tensor:
    x, h, w = pad_reflect(img_t.cuda(), 16)
    j_out, _ = model(x)
    return j_out[:, :, :h, :w].clamp(0.0, 1.0).cpu()


def build_nu2net():
    model_py = REPO_PATHS["nu2net"] / "all_model" / "NU2Net" / "model.py"
    spec = importlib.util.spec_from_file_location("nu2net_model", model_py)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    net = mod.NU2Net(basic_channel=64, is_residual=True, tail="norm")
    ckpt = torch.load(REPO_PATHS["nu2net"] / "checkpoints" / "NU2Net_ckpt.pth", map_location="cpu")
    sd = {k.replace("module.", "", 1): v for k, v in ckpt["net"].items()}
    net.load_state_dict(sd, strict=True)
    return net.cuda().eval()


@torch.inference_mode()
def run_nu2net(net, img_t: torch.Tensor) -> torch.Tensor:
    x, h, w = pad_reflect(img_t.cuda(), 16)
    return net(x)[:, :, :h, :w].clamp(0.0, 1.0).cpu()


def build_wwe_uie():
    _clear_and_push(REPO_PATHS["wwe_uie"], "model")
    from model import myModel

    net = myModel(in_channels=3, feature_channels=32, use_white_balance=True)
    ckpt = torch.load(REPO_PATHS["wwe_uie"] / "checkpoints" / "uieb_pretrained.pth", map_location="cpu")
    net.load_state_dict(ckpt, strict=True)
    return net.cuda().eval()


@torch.inference_mode()
def run_wwe_uie(net, img_t: torch.Tensor) -> torch.Tensor:
    x, h, w = pad_reflect(img_t.cuda(), 16)
    return net(x)[:, :, :h, :w].clamp(0.0, 1.0).cpu()


def build_polykernel():
    _install_zoo_shims()
    _clear_and_push(REPO_PATHS["polykernel"], "models")
    from models.model import UIR_PolyKernel

    net = UIR_PolyKernel()
    ckpt = torch.load(REPO_PATHS["polykernel"] / "checkpoints" / "weight.pth", map_location="cpu")
    sd = {k.replace("module.", "", 1): v for k, v in ckpt["state_dict"].items()}
    net.load_state_dict(sd, strict=True)
    return net.cuda().eval()


@torch.inference_mode()
def run_polykernel(net, img_t: torch.Tensor) -> torch.Tensor:
    # fp32 required because torch.fft.fft2 does not support half on non-power-of-2 sizes
    x, h, w = pad_reflect(img_t.cuda(), 32)
    return net(x)[:, :, :h, :w].clamp(0.0, 1.0).cpu()


def build_hybsens():
    _install_zoo_shims()
    _clear_and_push(REPO_PATHS["hybsens"], "models")
    from models.model import Model as GuidedHybSensModel

    net = GuidedHybSensModel()
    ckpt = torch.load(REPO_PATHS["hybsens"] / "checkpoints" / "weights.pth", map_location="cpu")
    sd = {k.replace("module.", "", 1): v for k, v in ckpt["state_dict"].items()}
    net.load_state_dict(sd, strict=True)
    return net.cuda().eval()


@torch.inference_mode()
def run_hybsens(net, img_t: torch.Tensor) -> torch.Tensor:
    x, h, w = pad_reflect(img_t.cuda(), 32)
    with torch.cuda.amp.autocast(dtype=torch.float16):
        y = net(x).float()
    return y[:, :, :h, :w].clamp(0.0, 1.0).cpu()


def build_spectroformer():
    _install_zoo_shims()
    _clear_and_push(REPO_PATHS["spectroformer"], "model_without_CA", "network1", "Final_model_AGSSF")
    net = torch.load(REPO_PATHS["spectroformer"] / "checkpoints" / "best.pth", map_location="cpu")
    return net.cuda().eval()


@torch.inference_mode()
def run_spectroformer(net, img_t: torch.Tensor) -> torch.Tensor:
    # fp32 required for cuFFT on non-power-of-2 HD dimensions
    x, h, w = pad_reflect(img_t.cuda() * 2.0 - 1.0, 32)
    out = net(x)
    if isinstance(out, (tuple, list)):
        out = out[0]
    if out.ndim == 3:
        out = out.unsqueeze(0)
    return ((out + 1.0) * 0.5)[:, :, :h, :w].clamp(0.0, 1.0).cpu()


METHOD_REGISTRY = {
    "cwr": (build_cwr, run_cwr),
    "semi_uir": (build_semi_uir, run_semi_uir),
    "puie": (build_puie, run_puie),
    "bem_uieb": (lambda: build_bem("bem_uieb"), run_bem),
    "bem_ucolor": (lambda: build_bem("bem_ucolor"), run_bem),
    "fiveaplus": (build_fiveaplus, run_fiveaplus),
    "usuir": (build_usuir, run_usuir),
    "nu2net": (build_nu2net, run_nu2net),
    "wwe_uie": (build_wwe_uie, run_wwe_uie),
    "polykernel": (build_polykernel, run_polykernel),
    "hybsens": (build_hybsens, run_hybsens),
    "spectroformer": (build_spectroformer, run_spectroformer),
}


def run_method_across_scenes(
    method: str,
    root: Path,
    scenes: list[str],
    skip_existing: bool = True,
    quality: int = 95,
) -> None:
    builder, runner = METHOD_REGISTRY[method]

    # Collect pending work before loading model onto GPU
    work: list[tuple[str, Path, Path]] = []
    total_all = 0
    for scene in scenes:
        scene_dir = root / scene
        out_dir = scene_dir / "enhance" / method
        out_dir.mkdir(parents=True, exist_ok=True)
        for src in list_scene_images(scene_dir):
            total_all += 1
            dst = out_dir / src.name
            if skip_existing and dst.is_file() and dst.stat().st_size > 0:
                continue
            work.append((scene, src, dst))

    if not work:
        print(f"[{method}] All {total_all} images already exist, skipping.", flush=True)
        return

    torch.cuda.empty_cache()
    t_load = time.perf_counter()
    model = builder()
    print(
        f"[{method}] Loaded in {time.perf_counter() - t_load:.2f}s | pending {len(work)}/{total_all} images",
        flush=True,
    )

    t_start = time.perf_counter()
    done = 0
    save_futures = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        # Prefetch first image
        next_fut = pool.submit(load_rgb_tensor, work[0][1])
        for idx, (scene, src, dst) in enumerate(work):
            inp = next_fut.result()
            if idx + 1 < len(work):
                next_fut = pool.submit(load_rgb_tensor, work[idx + 1][1])

            _, _, h, w = inp.shape
            out = runner(model, inp)
            if out.shape != (1, 3, h, w):
                raise RuntimeError(f"Output shape mismatch for {method} {src}: {out.shape} != {(1, 3, h, w)}")

            # Throttle pending saves so host RAM stays tiny
            if len(save_futures) >= 8:
                save_futures.pop(0).result()
            save_futures.append(pool.submit(save_rgb_tensor_atomic, out, dst, quality))

            done += 1
            if done % 25 == 0 or done == len(work):
                elapsed = time.perf_counter() - t_start
                rate = done / max(elapsed, 1e-6)
                eta_min = (len(work) - done) / max(rate, 1e-6) / 60.0
                print(
                    f"  [{method}] {done}/{len(work)} ({scene}/{src.name}) | {elapsed/done:.2f}s/img | ETA {eta_min:.1f}m",
                    flush=True,
                )
        for fut in save_futures:
            fut.result()

    del model
    torch.cuda.empty_cache()
    print(f"[{method}] Finished {done} images in {(time.perf_counter() - t_start)/60.0:.2f}m.", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate pixel-aligned UIR enhanced images for BlueCoral3D.")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="BlueCoral3D root directory.")
    parser.add_argument("--scenes", nargs="+", default=DEFAULT_SCENES, help="Scene names to process.")
    parser.add_argument(
        "--methods",
        nargs="+",
        default=ALL_METHODS,
        choices=ALL_METHODS,
        help="UIR methods to run.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Re-generate even if output already exists.")
    parser.add_argument("--quality", type=int, default=95, help="JPEG quality (default 95, subsampling=0).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for UIR enhancement generation.")

    t_all = time.perf_counter()
    for method in args.methods:
        run_method_across_scenes(
            method=method,
            root=args.root,
            scenes=args.scenes,
            skip_existing=not args.overwrite,
            quality=args.quality,
        )
    print(f"All requested methods finished in {(time.perf_counter() - t_all)/60.0:.2f}m.", flush=True)


if __name__ == "__main__":
    main()
