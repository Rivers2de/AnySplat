from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

import torch

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.model.model.anysplat import AnySplat
from src.scripts.depth_aware_interpolation import (
    CameraConvention,
    evenly_spaced_source_indices,
    interpolate_views_depth_aware,
    interpolate_views_linear,
)
from src.scripts.export_looking_glass_quilt import (
    PRESETS,
    angular_span_to_baseline_span,
    baseline_span_to_angular_span_deg,
    build_horizontal_parallax_trajectory,
    estimate_baseline_span,
    estimate_focus_depth,
    load_images,
    resolve_pretrained_source,
    select_image_paths,
    should_rotate_image,
    timed,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export AnySplat direct and interpolated multi-view tensors at the model's original render resolution."
    )
    parser.add_argument("--image-folder", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--direct-views", type=int, default=66)
    parser.add_argument("--source-views", type=int, default=22)
    parser.add_argument("--near", type=float, default=0.1)
    parser.add_argument("--far", type=float, default=100.0)
    parser.add_argument("--angular-span-deg", type=float, default=53.0)
    parser.add_argument("--baseline-span", type=float, default=None)
    parser.add_argument("--baseline-scale", type=float, default=0.35)
    parser.add_argument("--focus-depth", type=float, default=None)
    parser.add_argument("--focus-depth-quantile", type=float, default=0.5)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("--rotate-90", action="store_true")
    parser.add_argument("--auto-rotate-portrait", action="store_true")
    parser.add_argument("--quilt-preset", choices=sorted(PRESETS), default="looking_glass_go")
    parser.add_argument(
        "--interpolation-mode",
        choices=("linear", "depth-aware", "both"),
        default="linear",
        help="Interpolation mode used when source-views differs from direct-views.",
    )
    parser.add_argument(
        "--save-direct",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Save the directly rendered reference tensor.",
    )
    parser.add_argument(
        "--save-source",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Save the source-view tensor before interpolation.",
    )
    parser.add_argument(
        "--gaussian-bundle-path",
        type=Path,
        default=None,
        help=(
            "Save DC-band Gaussians and the direct-view camera trajectory for "
            "the direct interlaced rasterizer experiment."
        ),
    )
    parser.add_argument(
        "--bundle-only",
        action="store_true",
        help="Stop after inference and Gaussian bundle export; skip view rendering.",
    )
    return parser.parse_args()


def render_views(
    *,
    model: AnySplat,
    gaussians,
    extrinsics: torch.Tensor,
    intrinsics: torch.Tensor,
    num_views: int,
    image_height: int,
    image_width: int,
    near: float,
    far: float,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    near_tensor = torch.full((1, num_views), near, device=device, dtype=torch.float32)
    far_tensor = torch.full((1, num_views), far, device=device, dtype=torch.float32)
    with torch.no_grad():
        output, render_s = timed(
            device,
            lambda: model.decoder.forward(
                gaussians,
                extrinsics,
                intrinsics,
                near_tensor,
                far_tensor,
                (image_height, image_width),
            ),
        )
    return output.color[0].clamp(0.0, 1.0), output.depth[0], render_s


def quality_metrics(
    prediction: torch.Tensor,
    reference: torch.Tensor,
    *,
    source_target_indices: torch.Tensor,
) -> dict[str, float | None]:
    difference = prediction.float() - reference.float()
    per_view_mse = difference.square().flatten(1).mean(dim=1)
    per_view_mae = difference.abs().flatten(1).mean(dim=1)
    mse_all = per_view_mse.mean()

    source_indices = torch.as_tensor(
        source_target_indices,
        device=reference.device,
        dtype=torch.long,
    )
    shared = torch.zeros(
        reference.shape[0],
        device=reference.device,
        dtype=torch.bool,
    )
    shared[source_indices] = True
    interpolated = ~shared
    mse_interpolated = per_view_mse[interpolated].mean() if interpolated.any() else None
    mae_interpolated = per_view_mae[interpolated].mean() if interpolated.any() else None

    def psnr(mse: torch.Tensor | None) -> float | None:
        if mse is None:
            return None
        value = float(mse.item())
        return 100.0 if value <= 1e-12 else float(-10.0 * torch.log10(mse).item())

    return {
        "psnr_all_db": psnr(mse_all),
        "mae_all": float(per_view_mae.mean().item()),
        "psnr_interpolated_only_db": psnr(mse_interpolated),
        "mae_interpolated_only": (
            float(mae_interpolated.item()) if mae_interpolated is not None else None
        ),
        "shared_direct_view_count": int(shared.sum().item()),
        "evaluated_interpolated_view_count": int(interpolated.sum().item()),
    }


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    model_source = resolve_pretrained_source(
        "lhjiang/anysplat",
        env_var="ANYSPLAT_MODEL_PATH",
        default_local_dir="/data/intern02/hf_models/anysplat",
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = AnySplat.from_pretrained(model_source)
    model = model.to(device)
    if device.type == "cpu":
        model.encoder.aggregator = model.encoder.aggregator.float()
    model.eval()
    for param in model.parameters():
        param.requires_grad = False

    image_paths = select_image_paths(
        args.image_folder,
        stride=args.stride,
        max_images=args.max_images,
    )
    images = load_images(
        image_paths,
        rotate_90=args.rotate_90,
        auto_rotate_portrait=args.auto_rotate_portrait,
    ).to(device)
    image_count = int(images.shape[1])
    image_height = int(images.shape[-2])
    image_width = int(images.shape[-1])

    rotated_flags = [
        should_rotate_image(
            path,
            rotate_90=args.rotate_90,
            auto_rotate_portrait=args.auto_rotate_portrait,
        )
        for path in image_paths
    ]

    with torch.no_grad():
        (gaussians, pred_context_pose), model_inference_s = timed(
            device,
            lambda: model.inference((images + 1.0) * 0.5),
        )

    context_extrinsics = pred_context_pose["extrinsic"]
    context_intrinsics = pred_context_pose["intrinsic"].float()
    center_index = image_count // 2
    center_extrinsic = context_extrinsics[:, center_index]
    center_intrinsic = context_intrinsics[:, center_index]

    focus_depth = (
        args.focus_depth
        if args.focus_depth is not None
        else estimate_focus_depth(
            gaussians,
            center_extrinsic,
            quantile=args.focus_depth_quantile,
        )
    )

    if args.angular_span_deg is not None:
        baseline_span = angular_span_to_baseline_span(args.angular_span_deg, focus_depth)
        angular_span_deg = args.angular_span_deg
        span_mode = "angular"
    else:
        baseline_span = (
            args.baseline_span
            if args.baseline_span is not None
            else estimate_baseline_span(context_extrinsics, center_index, args.baseline_scale)
        )
        angular_span_deg = baseline_span_to_angular_span_deg(baseline_span, focus_depth)
        span_mode = "baseline_auto" if args.baseline_span is None else "baseline_manual"

    direct_extrinsics, direct_intrinsics = build_horizontal_parallax_trajectory(
        center_extrinsic,
        center_intrinsic,
        num_views=int(args.direct_views),
        baseline_span=baseline_span,
    )
    if args.gaussian_bundle_path is not None:
        bundle_path = args.gaussian_bundle_path.resolve()
        bundle_path.parent.mkdir(parents=True, exist_ok=True)
        pixel_intrinsic = direct_intrinsics[0, 0].float().clone()
        pixel_intrinsic[0] *= image_width
        pixel_intrinsic[1] *= image_height
        opacity_logits = torch.logit(
            gaussians.opacities[0].float().clamp(1e-6, 1.0 - 1e-6)
        )
        gaussian_bundle = {
            "format_version": 1,
            "model": "AnySplat",
            "splats": {
                "means": gaussians.means[0].float().detach().cpu(),
                "quats": gaussians.rotations[0].float().detach().cpu(),
                "scales": gaussians.scales[0]
                .float()
                .clamp_min(1e-12)
                .log()
                .detach()
                .cpu(),
                "opacities": opacity_logits.detach().cpu(),
                "sh0": gaussians.harmonics[0, :, :, :1]
                .permute(0, 2, 1)
                .contiguous()
                .float()
                .detach()
                .cpu(),
            },
            "viewmats": torch.linalg.inv(direct_extrinsics[0])
            .float()
            .detach()
            .cpu(),
            "intrinsic": pixel_intrinsic.detach().cpu(),
            "image_width": image_width,
            "image_height": image_height,
            "camera": {
                "focus_depth": float(focus_depth),
                "baseline_span_m": float(baseline_span),
                "angular_span_deg": float(angular_span_deg),
                "span_mode": span_mode,
            },
            "source": {
                "image_folder": str(args.image_folder.resolve()),
                "selected_images": [str(path.resolve()) for path in image_paths],
                "model_source": model_source,
            },
        }
        _, save_bundle_s = timed(
            device,
            lambda: torch.save(gaussian_bundle, bundle_path),
        )
        print(
            f"Saved AnySplat Gaussian bundle to {bundle_path} "
            f"({save_bundle_s:.4f}s)"
        )
        if args.bundle_only:
            return

    direct_views, _, render_direct_s = render_views(
        model=model,
        gaussians=gaussians,
        extrinsics=direct_extrinsics,
        intrinsics=direct_intrinsics,
        num_views=int(args.direct_views),
        image_height=image_height,
        image_width=image_width,
        near=float(args.near),
        far=float(args.far),
        device=device,
    )

    source_target_indices = evenly_spaced_source_indices(
        int(args.direct_views),
        int(args.source_views),
        device=direct_extrinsics.device,
    )
    interp_source_extrinsics = direct_extrinsics.index_select(
        1,
        source_target_indices,
    )
    interp_source_intrinsics = direct_intrinsics.index_select(
        1,
        source_target_indices,
    )
    source_views, source_depths, render_source_s = render_views(
        model=model,
        gaussians=gaussians,
        extrinsics=interp_source_extrinsics,
        intrinsics=interp_source_intrinsics,
        num_views=int(args.source_views),
        image_height=image_height,
        image_width=image_width,
        near=float(args.near),
        far=float(args.far),
        device=device,
    )
    interpolation_modes = (
        ("linear", "depth-aware")
        if args.interpolation_mode == "both"
        else (args.interpolation_mode,)
    )
    interpolated_views: dict[str, torch.Tensor] = {}
    interpolation_timings: dict[str, float] = {}
    interpolation_quality: dict[str, dict[str, float | None]] = {}
    for interpolation_mode in interpolation_modes:
        if interpolation_mode == "depth-aware":
            interp_fn = lambda: interpolate_views_depth_aware(
                frames=source_views,
                depths=source_depths,
                source_extrinsics=interp_source_extrinsics[0],
                source_intrinsics=interp_source_intrinsics[0],
                target_extrinsics=direct_extrinsics[0],
                target_intrinsics=direct_intrinsics[0],
                convention=CameraConvention(extrinsics="c2w", intrinsics="normalized"),
                source_target_indices=source_target_indices,
            )
        else:
            interp_fn = lambda: interpolate_views_linear(
                source_views,
                int(args.direct_views),
                source_target_indices=source_target_indices,
            )
        frames, interpolation_s = timed(device, interp_fn)
        interpolated_views[interpolation_mode] = frames
        interpolation_timings[interpolation_mode] = interpolation_s
        interpolation_quality[interpolation_mode] = quality_metrics(
            frames,
            direct_views,
            source_target_indices=source_target_indices,
        )

    direct_path = output_dir / f"anysplat{args.direct_views}.pt"
    source_path = output_dir / (
        f"anysplat{args.source_views}.pt"
        if args.source_views != args.direct_views
        else f"anysplat_source{args.source_views}.pt"
    )
    metadata_path = output_dir / "metadata.json"

    output_files: dict[str, str] = {}
    save_timings: dict[str, float] = {}
    if args.save_direct:
        _, save_direct_s = timed(
            device,
            lambda: torch.save(direct_views.detach().cpu(), direct_path),
        )
        output_files["direct"] = direct_path.name
        output_files[f"direct{args.direct_views}"] = direct_path.name
        save_timings["save_direct_tensor"] = save_direct_s
    if args.save_source:
        _, save_source_s = timed(
            device,
            lambda: torch.save(source_views.detach().cpu(), source_path),
        )
        output_files["source"] = source_path.name
        output_files[f"source{args.source_views}"] = source_path.name
        save_timings["save_source_tensor"] = save_source_s

    for interpolation_mode, frames in interpolated_views.items():
        suffix = (
            f"interp{args.direct_views}"
            if len(interpolation_modes) == 1
            else f"interp{args.direct_views}_{interpolation_mode.replace('-', '_')}"
        )
        interp_path = output_dir / f"anysplat_{suffix}.pt"
        _, save_interp_s = timed(
            device,
            lambda frames=frames, path=interp_path: torch.save(
                frames.detach().cpu(),
                path,
            ),
        )
        output_files[f"interpolated_{interpolation_mode}"] = interp_path.name
        if len(interpolation_modes) == 1:
            output_files[f"interp{args.direct_views}"] = interp_path.name
        save_timings[f"save_interpolated_{interpolation_mode}_tensor"] = save_interp_s

    total_interpolation_s = sum(interpolation_timings.values())
    total_save_s = sum(save_timings.values())

    metadata = {
        "image_folder": str(args.image_folder.resolve()),
        "image_count": image_count,
        "selected_images": [str(path.resolve()) for path in image_paths],
        "input_rotation_applied": rotated_flags,
        "model_source": model_source,
        "output_files": output_files,
        "render": {
            "resolution": [image_width, image_height],
            "tensor_shape_direct": list(direct_views.shape),
            "tensor_shape_source": list(source_views.shape),
            "tensor_shape_interpolated": {
                mode: list(frames.shape) for mode, frames in interpolated_views.items()
            },
            "near": args.near,
            "far": args.far,
            "span_mode": span_mode,
            "baseline_span": baseline_span,
            "angular_span_deg": angular_span_deg,
            "baseline_scale": args.baseline_scale,
            "focus_depth": focus_depth,
            "focus_depth_quantile": args.focus_depth_quantile,
            "center_index": center_index,
            "rotate_90": args.rotate_90,
            "auto_rotate_portrait": args.auto_rotate_portrait,
            "interpolation_mode": args.interpolation_mode,
            "direct_views": args.direct_views,
            "source_views": args.source_views,
            "source_target_indices": source_target_indices.detach().cpu().tolist(),
            "interpolated_view_count": int(args.direct_views - args.source_views),
            "original_preprocess_resolution": [image_width, image_height],
            "quilt_preset_reference": asdict(PRESETS[args.quilt_preset]),
        },
        "quality_vs_direct": interpolation_quality,
        "timings_s": {
            "model_inference": model_inference_s,
            "render_direct": render_direct_s,
            "render_source": render_source_s,
            f"render_direct{args.direct_views}": render_direct_s,
            f"render_source{args.source_views}": render_source_s,
            "render_direct66": render_direct_s,
            "render_source22": render_source_s,
            "interpolation": interpolation_timings,
            f"interpolate_{args.source_views}_to_{args.direct_views}": (
                interpolation_timings[interpolation_modes[0]]
                if len(interpolation_modes) == 1
                else total_interpolation_s
            ),
            "interpolate_22_to_66": (
                interpolation_timings[interpolation_modes[0]]
                if len(interpolation_modes) == 1
                else total_interpolation_s
            ),
            **save_timings,
            "full_pipeline_total": (
                model_inference_s
                + render_direct_s
                + render_source_s
                + total_interpolation_s
                + total_save_s
            ),
        },
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"Saved original-resolution AnySplat tensors to {output_dir}")
    for output_kind, output_name in output_files.items():
        print(f"{output_kind}={output_dir / output_name}")
    print(f"resolution={image_width}x{image_height}")


if __name__ == "__main__":
    main()
