from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import asdict, dataclass
from math import atan, radians, tan
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.misc.image_io import prep_image, save_image
from src.model.model.anysplat import AnySplat
from src.utils.image import process_image
from src.utils.pretrained import resolve_pretrained_source


@dataclass(frozen=True)
class QuiltPreset:
    name: str
    columns: int
    rows: int
    total_views: int
    quilt_width: int
    quilt_height: int
    aspect: float

    @property
    def view_width(self) -> int:
        return self.quilt_width // self.columns

    @property
    def view_height(self) -> int:
        return self.quilt_height // self.rows


PRESETS: dict[str, QuiltPreset] = {
    "looking_glass_go": QuiltPreset(
        name="looking_glass_go",
        columns=11,
        rows=6,
        total_views=66,
        quilt_width=4092,
        quilt_height=4092,
        aspect=0.56,
    ),
    "go": QuiltPreset(
        name="looking_glass_go",
        columns=11,
        rows=6,
        total_views=66,
        quilt_width=4092,
        quilt_height=4092,
        aspect=0.56,
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export a Looking Glass quilt image from AnySplat."
    )
    parser.add_argument(
        "--image-folder",
        type=Path,
        default=Path("/home/intern02/AnySplat/examples/vrnerf/riverview"),
        help="Folder containing input images.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/home/intern02/looking_glass_exports/anysplat_riverview"),
        help="Directory to store quilt outputs.",
    )
    parser.add_argument(
        "--quilt-preset",
        choices=sorted(PRESETS),
        default="looking_glass_go",
        help="Looking Glass quilt preset.",
    )
    parser.add_argument(
        "--baseline-span",
        type=float,
        default=None,
        help="Total horizontal camera sweep in scene units. Ignored when --angular-span-deg is set.",
    )
    parser.add_argument(
        "--angular-span-deg",
        type=float,
        default=53.0,
        help="Total horizontal viewing angle to cover across all quilt views.",
    )
    parser.add_argument(
        "--baseline-scale",
        type=float,
        default=0.35,
        help="Multiplier applied to the median camera-center distance when baseline is auto.",
    )
    parser.add_argument(
        "--near",
        type=float,
        default=0.1,
        help="Near plane used during rendering.",
    )
    parser.add_argument(
        "--far",
        type=float,
        default=100.0,
        help="Far plane used during rendering.",
    )
    parser.add_argument(
        "--focus-depth",
        type=float,
        default=None,
        help="Scene depth used to convert --angular-span-deg into a baseline span.",
    )
    parser.add_argument(
        "--focus-depth-quantile",
        type=float,
        default=0.5,
        help="Positive Gaussian-depth quantile used when focus depth is auto-estimated.",
    )
    parser.add_argument(
        "--save-preview",
        action="store_true",
        help="Also save a full-resolution preview with tile borders. This is slow and not needed for Looking Glass upload.",
    )
    parser.add_argument(
        "--max-images",
        type=int,
        default=None,
        help="Uniformly sample at most this many input images from the folder.",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=1,
        help="Take every Nth image before optional max-image sampling.",
    )
    parser.add_argument(
        "--rotate-90",
        action="store_true",
        help="Rotate every input image 90 degrees clockwise before preprocessing.",
    )
    parser.add_argument(
        "--auto-rotate-portrait",
        action="store_true",
        help="Rotate portrait inputs 90 degrees clockwise before preprocessing.",
    )
    return parser.parse_args()


def select_image_paths(
    image_folder: Path,
    *,
    stride: int,
    max_images: int | None,
) -> list[Path]:
    image_paths = sorted(
        path
        for path in image_folder.iterdir()
        if path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    if not image_paths:
        raise ValueError(f"No input images found in {image_folder}")
    if stride < 1:
        raise ValueError("--stride must be at least 1")
    image_paths = image_paths[::stride]
    if max_images is not None and max_images > 0 and len(image_paths) > max_images:
        sample_indices = np.linspace(0, len(image_paths) - 1, max_images, dtype=int)
        image_paths = [image_paths[index] for index in sample_indices.tolist()]
    return image_paths


def should_rotate_image(
    image_path: Path,
    *,
    rotate_90: bool,
    auto_rotate_portrait: bool,
) -> bool:
    if rotate_90:
        return True
    if not auto_rotate_portrait:
        return False
    with Image.open(image_path) as img:
        width, height = img.size
    return height > width


def load_images(
    image_paths: list[Path],
    *,
    rotate_90: bool,
    auto_rotate_portrait: bool,
) -> torch.Tensor:
    images = [
        process_image(
            str(path),
            rotate_clockwise_90=should_rotate_image(
                path,
                rotate_90=rotate_90,
                auto_rotate_portrait=auto_rotate_portrait,
            ),
        )
        for path in image_paths
    ]
    return torch.stack(images, dim=0).unsqueeze(0)


def build_horizontal_parallax_trajectory(
    center_extrinsic: torch.Tensor,
    center_intrinsic: torch.Tensor,
    *,
    num_views: int,
    baseline_span: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    offsets = torch.linspace(
        -baseline_span / 2.0,
        baseline_span / 2.0,
        num_views,
        device=center_extrinsic.device,
        dtype=center_extrinsic.dtype,
    )
    extrinsics = center_extrinsic.unsqueeze(1).repeat(1, num_views, 1, 1).clone()
    intrinsics = center_intrinsic.unsqueeze(1).repeat(1, num_views, 1, 1).clone()
    right_axis = center_extrinsic[:, :3, 0]
    translation_offsets = right_axis[:, None, :] * offsets[None, :, None]
    extrinsics[:, :, :3, 3] = extrinsics[:, :, :3, 3] + translation_offsets
    return extrinsics, intrinsics


def pack_quilt(views: torch.Tensor, preset: QuiltPreset) -> torch.Tensor:
    _, _, view_height, view_width = views.shape
    quilt = views.new_zeros((3, preset.quilt_height, preset.quilt_width))
    index = 0
    for row_from_bottom in range(preset.rows):
        y0 = preset.quilt_height - (row_from_bottom + 1) * view_height
        y1 = y0 + view_height
        for col in range(preset.columns):
            x0 = col * view_width
            x1 = x0 + view_width
            quilt[:, y0:y1, x0:x1] = views[index]
            index += 1
    return quilt


def save_preview(quilt: torch.Tensor, preset: QuiltPreset, path: Path) -> None:
    save_preview_array(prep_image(quilt), preset, path)


def save_preview_array(quilt: np.ndarray, preset: QuiltPreset, path: Path) -> None:
    preview = Image.fromarray(quilt)
    draw = ImageDraw.Draw(preview)
    tile_w = preset.view_width
    tile_h = preset.view_height
    for row_from_bottom in range(preset.rows):
        y0 = preset.quilt_height - (row_from_bottom + 1) * tile_h
        y1 = y0 + tile_h
        for col in range(preset.columns):
            x0 = col * tile_w
            x1 = x0 + tile_w
            draw.rectangle((x0, y0, x1 - 1, y1 - 1), outline=(255, 255, 255), width=1)
    path.parent.mkdir(parents=True, exist_ok=True)
    preview.save(path)


def link_or_copy(source: Path, target: Path) -> None:
    if target.exists():
        target.unlink()
    try:
        os.link(source, target)
    except OSError:
        target.write_bytes(source.read_bytes())


def estimate_baseline_span(extrinsics: torch.Tensor, center_index: int, scale: float) -> float:
    centers = extrinsics[0, :, :3, 3]
    deltas = centers - centers[center_index]
    distances = torch.linalg.norm(deltas, dim=-1)
    nonzero = distances[distances > 0]
    if nonzero.numel() == 0:
        return 0.05
    return float(nonzero.median().item() * scale)


def estimate_focus_depth(
    gaussians,
    center_extrinsic: torch.Tensor,
    *,
    quantile: float,
) -> float:
    if not 0.0 < quantile <= 1.0:
        raise ValueError("--focus-depth-quantile must be in the range (0, 1]")

    means = gaussians.means[0].float()
    world_to_cam = torch.linalg.inv(center_extrinsic.float())
    means_h = torch.cat([means, torch.ones_like(means[:, :1])], dim=-1)
    points_cam = torch.einsum("bij,nj->bni", world_to_cam, means_h)[..., :3]
    positive_depths = points_cam[..., 2]
    positive_depths = positive_depths[positive_depths > 1e-4]

    if positive_depths.numel() == 0:
        return 1.0
    return float(positive_depths.quantile(quantile).item())


def angular_span_to_baseline_span(angular_span_deg: float, focus_depth: float) -> float:
    if angular_span_deg <= 0:
        raise ValueError("--angular-span-deg must be greater than 0")
    if focus_depth <= 0:
        raise ValueError("--focus-depth must be greater than 0")
    return float(2.0 * focus_depth * tan(radians(angular_span_deg) / 2.0))


def baseline_span_to_angular_span_deg(baseline_span: float, focus_depth: float) -> float | None:
    if baseline_span <= 0 or focus_depth <= 0:
        return None
    return float(np.degrees(2.0 * atan(baseline_span / (2.0 * focus_depth))))


def sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def timed(device: torch.device, fn):
    sync_device(device)
    start = time.perf_counter()
    result = fn()
    sync_device(device)
    return result, time.perf_counter() - start


def main() -> None:
    args = parse_args()
    preset = PRESETS[args.quilt_preset]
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
    image_count = images.shape[1]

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

    quilt_extrinsics, quilt_intrinsics = build_horizontal_parallax_trajectory(
        center_extrinsic,
        center_intrinsic,
        num_views=preset.total_views,
        baseline_span=baseline_span,
    )

    near = torch.full((1, preset.total_views), args.near, device=device, dtype=torch.float32)
    far = torch.full((1, preset.total_views), args.far, device=device, dtype=torch.float32)

    with torch.no_grad():
        output, render_views_s = timed(
            device,
            lambda: model.decoder.forward(
                gaussians,
                quilt_extrinsics,
                quilt_intrinsics,
                near,
                far,
                (preset.view_height, preset.view_width),
            ),
        )

    views = output.color[0].clamp(0.0, 1.0)
    quilt, pack_quilt_s = timed(
        device,
        lambda: pack_quilt(views, preset),
    )

    quilt_path = output_dir / "quilt.png"
    named_quilt_path = output_dir / f"quilt_qs{preset.columns}x{preset.rows}_a{preset.aspect:.2f}.png"
    view_tensor_path = output_dir / "looking_glass_views.pt"
    preview_path = output_dir / "preview.png"
    center_view_path = output_dir / "center_view.png"
    metadata_path = output_dir / "metadata.json"

    _, save_view_tensor_s = timed(
        device,
        lambda: torch.save(views.detach().cpu(), view_tensor_path),
    )
    quilt_uint8 = prep_image(quilt)
    save_png_start = time.perf_counter()
    Image.fromarray(quilt_uint8).save(named_quilt_path)
    link_or_copy(named_quilt_path, quilt_path)
    save_image(views[preset.total_views // 2], center_view_path)
    if args.save_preview:
        save_preview_array(quilt_uint8, preset, preview_path)
    save_png_s = time.perf_counter() - save_png_start

    metadata = {
        "image_folder": str(args.image_folder.resolve()),
        "image_count": image_count,
        "selected_images": [str(path.resolve()) for path in image_paths],
        "model_source": model_source,
        "output_files": {
            "quilt": quilt_path.name,
            "quilt_named": named_quilt_path.name,
            "view_tensor": view_tensor_path.name,
            "preview": preview_path.name if args.save_preview else None,
            "center_view": center_view_path.name,
        },
        "preset": asdict(preset),
        "render": {
            "view_width": preset.view_width,
            "view_height": preset.view_height,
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
            "tensor_shape": list(views.shape),
        },
        "timings_s": {
            "model_inference": model_inference_s,
            "render_views": render_views_s,
            "pack_quilt": pack_quilt_s,
            "save_view_tensor": save_view_tensor_s,
            "save_pngs": save_png_s,
            "tensor_pipeline_total": render_views_s + save_view_tensor_s,
            "full_pipeline_total": (
                model_inference_s
                + render_views_s
                + pack_quilt_s
                + save_view_tensor_s
                + save_png_s
            ),
        },
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"Saved quilt export to {output_dir}")


if __name__ == "__main__":
    main()
