"""Unified CLI evaluation runner for TMM 3-Pillar and Secondary metrics."""

from argparse import ArgumentParser
import copy
import json
import math
import os
import re
import sys

import lpips
import torch

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from utils.tmm_metrics import (
    DEFAULT_ROIS_PATH,
    FROZEN_CONFIG,
    aggregate_scene_summaries,
    evaluate_scene,
    generate_colorchecker_overlays,
)

SCENE_KEY_MAP = {
    "curasao": "curacao",
    "curacao": "curacao",
    "panama": "panama",
    "iui3-redsea": "iui3",
    "iui3": "iui3",
    "japanesegradens": "jg",
    "japanesegardens": "jg",
    "jg": "jg",
    "scene1": "scene1",
    "scene2": "scene2",
    "scene3": "scene3",
    "scene4": "scene4",
    "scene5": "scene5",
    "scene6": "scene6",
}

ROI_NAME_MAP = {
    "curacao": "Curasao",
    "curasao": "Curasao",
    "panama": "Panama",
    "iui3": "IUI3-RedSea",
    "iui3-redsea": "IUI3-RedSea",
    "jg": "JapaneseGradens",
    "japanesegradens": "JapaneseGradens",
}


def canonical_scene_key(scene_path: str, explicit_key: str = None) -> str:
    raw = explicit_key or os.path.basename(os.path.normpath(scene_path))
    return SCENE_KEY_MAP.get(raw.lower(), raw.lower())


def resolve_run_dir(run_dir: str, iteration: int = -1, subdir_suffix: str = "") -> str:
    """Resolve either a direct run_dir (with renders/) or a URSplat model_path (test/ours_*)."""
    if os.path.isdir(os.path.join(run_dir, "renders")):
        return run_dir
    test_dir = os.path.join(run_dir, "test")
    if os.path.isdir(test_dir):
        if iteration > 0:
            cand = os.path.join(test_dir, f"ours_{iteration}{subdir_suffix}")
            if os.path.isdir(os.path.join(cand, "renders")):
                return cand
        # Auto-pick highest iteration matching subdir_suffix
        cands = []
        for name in os.listdir(test_dir):
            m = re.match(rf"^ours_(\d+){re.escape(subdir_suffix)}$", name)
            if m and os.path.isdir(os.path.join(test_dir, name, "renders")):
                cands.append((int(m.group(1)), os.path.join(test_dir, name)))
        if cands:
            cands.sort(key=lambda x: x[0], reverse=True)
            return cands[0][1]
    raise FileNotFoundError(
        f"Could not locate renders/ directly in '{run_dir}' or under '{run_dir}/test/ours_*'."
    )


def main():
    parser = ArgumentParser(description="Evaluate 3-pillar + secondary metrics for TMM revision.")
    parser.add_argument("--method", type=str, default="unknown", help="Method name recorded in output JSON.")
    parser.add_argument("--dataset", type=str, default="custom", help="Dataset name recorded in output JSON.")
    parser.add_argument("--scene_paths", nargs="+", required=False, default=[], help="Scene dataset paths.")
    parser.add_argument("--run_dirs", nargs="+", required=False, default=[], help="Run or model directories matching scene_paths.")
    parser.add_argument("--scene_keys", nargs="+", required=False, default=[], help="Optional explicit scene keys.")
    parser.add_argument("--iteration", type=int, default=-1, help="Checkpoint iteration if passing URSplat model_path.")
    parser.add_argument("--subdir_suffix", type=str, default="", help="Optional subdir suffix (e.g. _app1).")
    parser.add_argument("--appearance_id", type=int, default=None, help="Evaluated appearance index (inferred from --subdir_suffix _appK or 0).")
    parser.add_argument("--eval_half", type=str, default="full", choices=["full", "right"], help="Evaluation region (default: full).")
    parser.add_argument("--test_fit", action="store_true", default=False, help="Whether test-time appearance fitting was used (default: False).")
    parser.add_argument("--rois_path", type=str, default=DEFAULT_ROIS_PATH, help="Path to colorchecker_rois.json.")
    parser.add_argument("--output_json", type=str, default="", help="Destination JSON file path.")
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--generate_overlays", action="store_true", help="Generate ColorChecker overlay PNGs and exit.")
    parser.add_argument("--data_root", type=str, default=os.path.join(REPO_ROOT, "data"), help="Dataset root for overlays.")
    parser.add_argument(
        "--overlays_dir",
        type=str,
        default=os.path.join(REPO_ROOT, "output", "tmm", "results", "colorchecker_overlays"),
        help="Output directory for ColorChecker overlay PNGs.",
    )
    args = parser.parse_args()

    if args.generate_overlays:
        paths = generate_colorchecker_overlays(
            data_root=args.data_root,
            rois_path=args.rois_path,
            out_dir=args.overlays_dir,
        )
        for p in paths:
            print(f"Saved overlay: {p}")
        return

    if not args.scene_paths or len(args.scene_paths) != len(args.run_dirs):
        parser.error("--scene_paths and --run_dirs must be provided with equal length.")
    if args.scene_keys and len(args.scene_keys) != len(args.scene_paths):
        parser.error("--scene_keys length must match --scene_paths.")

    device = torch.device(args.device)
    lpips_fn = lpips.LPIPS(net="alex").to(device)
    lpips_spatial_fn = lpips.LPIPS(net="alex", spatial=True).to(device)

    per_scene = {}
    per_view = {}
    for idx, (sc_path, r_dir) in enumerate(zip(args.scene_paths, args.run_dirs)):
        sc_abs = sc_path if os.path.isabs(sc_path) else os.path.join(REPO_ROOT, sc_path)
        r_abs = r_dir if os.path.isabs(r_dir) else os.path.join(REPO_ROOT, r_dir)
        resolved_run = resolve_run_dir(r_abs, iteration=args.iteration, subdir_suffix=args.subdir_suffix)

        exp_key = args.scene_keys[idx] if args.scene_keys else None
        skey = canonical_scene_key(sc_abs, exp_key)
        roi_key = ROI_NAME_MAP.get(skey, os.path.basename(os.path.normpath(sc_abs)))

        res = evaluate_scene(
            scene_path=sc_abs,
            run_dir=resolved_run,
            scene_key=roi_key,
            rois_path=args.rois_path,
            device=device,
            lpips_fn=lpips_fn,
            lpips_spatial_fn=lpips_spatial_fn,
        )
        per_scene[skey] = res["summary"]
        per_view[skey] = res["per_view"]
        s = res["summary"]
        def _fmt(val, fmt):
            return format(val, fmt) if val is not None else "N/A"
        print(
            f"[{args.method} | {skey}] "
            f"S_loc={_fmt(s['s_loc'], '.4f')}  R-PSNR={_fmt(s['r_psnr'], '.2f')}  "
            f"R-LPIPS={_fmt(s['r_lpips'], '.4f')}  eps_geo={_fmt(s['eps_geo'], '.4f')}  "
            f"SfM_AbsRel={_fmt(s['sfm_abs_rel'], '.4f')}  PSNR={_fmt(s['psnr'], '.2f')}"
        )

    mean_summary = aggregate_scene_summaries(per_scene)
    if args.appearance_id is not None:
        appearance_id = int(args.appearance_id)
    else:
        m_app = re.search(r"_app(\d+)$", args.subdir_suffix or "")
        appearance_id = int(m_app.group(1)) if m_app else 0
    config_payload = copy.deepcopy(FROZEN_CONFIG)
    config_payload["appearance_id"] = appearance_id
    config_payload["test_fit"] = bool(args.test_fit)
    config_payload["eval_half"] = str(args.eval_half)
    if mean_summary.get("s_loc_self_check") is not None:
        config_payload["s_loc_self_check"] = mean_summary["s_loc_self_check"]
    output_payload = {
        "method": args.method,
        "dataset": args.dataset,
        "config": config_payload,
        "per_scene": per_scene,
        "mean": mean_summary,
        "per_view": per_view,
    }

    if args.output_json:
        def _sanitize(obj):
            if isinstance(obj, bool):
                return obj
            if isinstance(obj, float):
                return obj if math.isfinite(obj) else None
            if isinstance(obj, dict):
                return {k: _sanitize(v) for k, v in obj.items()}
            if isinstance(obj, list):
                return [_sanitize(v) for v in obj]
            return obj

        out_path = args.output_json if os.path.isabs(args.output_json) else os.path.join(REPO_ROOT, args.output_json)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(_sanitize(output_payload), f, indent=2, allow_nan=False)
        print(f"Saved evaluation JSON: {out_path}")


if __name__ == "__main__":
    main()
