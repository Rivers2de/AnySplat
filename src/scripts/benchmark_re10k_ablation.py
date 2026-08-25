from __future__ import annotations

import argparse
import csv
import io
import json
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image
from torchvision.transforms.functional import pil_to_tensor

sys.path.append(str(Path(__file__).resolve().parents[2]))

from src.model.model.anysplat import AnySplat
from src.scripts.evaluate_re10k_ground_truth import apply_similarity, fit_similarity
from src.scripts.export_looking_glass_quilt import resolve_pretrained_source


DEFAULT_SCENES = (
    "5aca87f95a9412c6",
    "67a69088a2695987",
    "bc95e5c7e357f1b7",
)


@dataclass(frozen=True)
class Variant:
    name: str
    output_stride: int = 1
    topk_ratio: float = 1.0


VARIANTS = (
    Variant("baseline"),
    Variant("output_stride_2", output_stride=2),
    Variant("prehead_topk_50", topk_ratio=0.5),
    Variant("prehead_topk_25", topk_ratio=0.25),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark AnySplat Gaussian-candidate ablations on RE10K."
    )
    parser.add_argument("--dataset-root", type=Path, default=Path("/data/intern02/re10k"))
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--scenes", default=",".join(DEFAULT_SCENES))
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    return parser.parse_args()


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def configure(model: AnySplat, variant: Variant) -> None:
    cfg = model.encoder.cfg
    cfg.gs_prune = False
    cfg.gaussian_output_stride = variant.output_stride
    cfg.prehead_topk = variant.topk_ratio < 1.0
    cfg.prehead_topk_ratio = variant.topk_ratio


def select_indices(frame_count: int) -> tuple[list[int], list[int]]:
    if frame_count < 10:
        raise ValueError(f"At least 10 frames are required, got {frame_count}")
    context = [round((frame_count - 1) * fraction) for fraction in (0.1, 0.3, 0.5, 0.7, 0.9)]
    target = [round((frame_count - 1) * fraction) for fraction in (0.2, 0.4, 0.6, 0.8)]
    if len(set(context + target)) != 9:
        raise ValueError("Frame sampling produced duplicate indices")
    return context, target


def decode_frame(encoded: torch.Tensor) -> Image.Image:
    return Image.open(io.BytesIO(encoded.numpy().tobytes())).convert("RGB")


def preprocess_frame(image: Image.Image) -> tuple[torch.Tensor, tuple[int, int, int, int]]:
    width, height = image.size
    if width > height:
        new_height = 448
        new_width = int(width * (new_height / height))
    else:
        new_width = 448
        new_height = int(height * (new_width / width))
    image = image.resize((new_width, new_height), Image.Resampling.BICUBIC)
    left = (new_width - 448) // 2
    top = (new_height - 448) // 2
    image = image.crop((left, top, left + 448, top + 448))
    tensor = pil_to_tensor(image).float().div_(255.0)
    return tensor, (new_width, new_height, left, top)


def processed_intrinsic(
    camera: torch.Tensor,
    original_size: tuple[int, int],
    transform: tuple[int, int, int, int],
) -> torch.Tensor:
    width, height = original_size
    new_width, new_height, left, top = transform
    fx, fy, cx, cy = [float(value) for value in camera[:4]]
    sx = new_width / width
    sy = new_height / height
    intrinsic = torch.eye(3, dtype=torch.float32)
    intrinsic[0, 0] = fx * width * sx / 448.0
    intrinsic[1, 1] = fy * height * sy / 448.0
    intrinsic[0, 2] = (cx * width * sx - left) / 448.0
    intrinsic[1, 2] = (cy * height * sy - top) / 448.0
    return intrinsic


def camera_c2w(camera: torch.Tensor) -> torch.Tensor:
    w2c = torch.eye(4, dtype=torch.float32)
    w2c[:3] = camera[6:].reshape(3, 4).float()
    return w2c.inverse()


def load_scene(
    dataset_root: Path,
    scene: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[int], list[int]]:
    index = json.loads((dataset_root / "test" / "index.json").read_text(encoding="utf-8"))
    chunk = torch.load(
        dataset_root / "test" / index[scene],
        map_location="cpu",
        weights_only=False,
    )
    example = next(item for item in chunk if item["key"] == scene)
    context_indices, target_indices = select_indices(len(example["images"]))

    images: dict[int, torch.Tensor] = {}
    intrinsics: dict[int, torch.Tensor] = {}
    poses: dict[int, torch.Tensor] = {}
    for index_value in context_indices + target_indices:
        image = decode_frame(example["images"][index_value])
        original_size = image.size
        tensor, transform = preprocess_frame(image)
        images[index_value] = tensor
        intrinsics[index_value] = processed_intrinsic(
            example["cameras"][index_value], original_size, transform
        )
        poses[index_value] = camera_c2w(example["cameras"][index_value])

    context_images = torch.stack([images[index_value] for index_value in context_indices])
    target_images = torch.stack([images[index_value] for index_value in target_indices])
    context_c2w = torch.stack([poses[index_value] for index_value in context_indices])
    target_c2w = torch.stack([poses[index_value] for index_value in target_indices])
    target_intrinsics = torch.stack(
        [intrinsics[index_value] for index_value in target_indices]
    )
    return (
        context_images,
        target_images,
        context_c2w,
        target_c2w,
        target_intrinsics,
        context_indices,
        target_indices,
    )


def generate(
    model: AnySplat,
    context_images: torch.Tensor,
    *,
    measure: bool,
) -> tuple[object, dict, float, float, float]:
    torch.cuda.reset_peak_memory_stats()
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    wall_start = time.perf_counter()
    start_event.record()
    with torch.inference_mode():
        gaussians, poses = model.inference(context_images)
    end_event.record()
    torch.cuda.synchronize()
    wall_ms = (time.perf_counter() - wall_start) * 1000.0
    gpu_ms = float(start_event.elapsed_time(end_event))
    peak_gb = torch.cuda.max_memory_allocated() / float(2**30)
    if not measure:
        return gaussians, poses, 0.0, 0.0, peak_gb
    return gaussians, poses, wall_ms, gpu_ms, peak_gb


def psnr_per_frame(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    mse = (prediction.float() - target.float()).square().mean(dim=(1, 2, 3))
    return -10.0 * torch.log10(mse.clamp_min(1e-12))


def evaluate_quality(
    model: AnySplat,
    context_images: torch.Tensor,
    target_images: torch.Tensor,
    gt_context_c2w: torch.Tensor,
    gt_target_c2w: torch.Tensor,
    target_intrinsics: torch.Tensor,
) -> tuple[list[float], dict[str, float]]:
    gaussians, predicted_poses, _, _, _ = generate(
        model, context_images, measure=False
    )
    predicted_context_c2w = predicted_poses["extrinsic"][0].float().cpu()
    rotation, scale, translation, diagnostics = fit_similarity(
        gt_context_c2w,
        predicted_context_c2w,
    )
    aligned_target_c2w = apply_similarity(
        gt_target_c2w,
        rotation=rotation,
        scale=scale,
        translation=translation,
    ).unsqueeze(0).to(context_images.device)
    target_count = target_images.shape[0]
    with torch.inference_mode():
        output = model.decoder.forward(
            gaussians,
            aligned_target_c2w,
            target_intrinsics.unsqueeze(0).to(context_images.device),
            torch.full((1, target_count), 0.1, device=context_images.device),
            torch.full((1, target_count), 100.0, device=context_images.device),
            (448, 448),
        )
    prediction = output.color[0].clamp(0.0, 1.0)
    values = psnr_per_frame(prediction, target_images).tolist()
    del gaussians, predicted_poses, output, prediction
    return [float(value) for value in values], diagnostics


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    scenes = [value.strip() for value in args.scenes.split(",") if value.strip()]
    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")

    model_source = resolve_pretrained_source(
        "lhjiang/anysplat",
        env_var="ANYSPLAT_MODEL_PATH",
        default_local_dir="/data/intern02/hf_models/anysplat",
    )
    torch.cuda.synchronize()
    load_start = time.perf_counter()
    model = AnySplat.from_pretrained(model_source).to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad = False
    torch.cuda.synchronize()
    model_load_ms = (time.perf_counter() - load_start) * 1000.0

    timing_rows: list[dict[str, object]] = []
    quality_rows: list[dict[str, object]] = []
    frame_manifest: dict[str, dict[str, list[int]]] = {}
    for scene in scenes:
        (
            context_images,
            target_images,
            context_c2w,
            target_c2w,
            target_intrinsics,
            context_indices,
            target_indices,
        ) = load_scene(args.dataset_root, scene)
        frame_manifest[scene] = {
            "context_indices": context_indices,
            "target_indices": target_indices,
        }
        context_images = context_images.unsqueeze(0).to(device)
        target_images = target_images.to(device)

        for variant in VARIANTS:
            configure(model, variant)
            for _ in range(args.warmup):
                gaussians, poses, _, _, _ = generate(
                    model, context_images, measure=False
                )
                del gaussians, poses

        for repeat in range(1, args.repeats + 1):
            for variant in VARIANTS:
                configure(model, variant)
                gaussians, poses, wall_ms, gpu_ms, peak_gb = generate(
                    model, context_images, measure=True
                )
                gaussian_count = int(gaussians.means.shape[1])
                timing_rows.append(
                    {
                        "scene": scene,
                        "variant": variant.name,
                        "repeat": repeat,
                        "generation_wall_ms": wall_ms,
                        "generation_gpu_ms": gpu_ms,
                        "gaussian_count": gaussian_count,
                        "peak_vram_gb": peak_gb,
                    }
                )
                write_csv(output_root / "timing_raw.csv", timing_rows)
                print(
                    f"{scene} {variant.name} repeat={repeat}: "
                    f"wall={wall_ms:.3f}ms gpu={gpu_ms:.3f}ms "
                    f"gaussians={gaussian_count:,}",
                    flush=True,
                )
                del gaussians, poses

        for variant in VARIANTS:
            configure(model, variant)
            psnr_values, diagnostics = evaluate_quality(
                model,
                context_images,
                target_images,
                context_c2w,
                target_c2w,
                target_intrinsics,
            )
            for target_index, psnr_db in zip(target_indices, psnr_values):
                quality_rows.append(
                    {
                        "scene": scene,
                        "variant": variant.name,
                        "target_index": target_index,
                        "psnr_db": psnr_db,
                        "context_center_rmse": diagnostics["context_center_rmse"],
                        "context_rotation_error_deg_mean": diagnostics[
                            "context_rotation_error_deg_mean"
                        ],
                    }
                )
            write_csv(output_root / "quality_raw.csv", quality_rows)
            print(
                f"{scene} {variant.name}: GT PSNR={statistics.fmean(psnr_values):.3f}dB",
                flush=True,
            )

        del context_images, target_images
        torch.cuda.empty_cache()

    summary_rows: list[dict[str, object]] = []
    baseline_wall = statistics.fmean(
        float(row["generation_wall_ms"])
        for row in timing_rows
        if row["variant"] == "baseline"
    )
    baseline_psnr = statistics.fmean(
        float(row["psnr_db"])
        for row in quality_rows
        if row["variant"] == "baseline"
    )
    for variant in VARIANTS:
        timing = [row for row in timing_rows if row["variant"] == variant.name]
        quality = [row for row in quality_rows if row["variant"] == variant.name]
        wall_values = [float(row["generation_wall_ms"]) for row in timing]
        gpu_values = [float(row["generation_gpu_ms"]) for row in timing]
        psnr_values = [float(row["psnr_db"]) for row in quality]
        wall_mean = statistics.fmean(wall_values)
        psnr_mean = statistics.fmean(psnr_values)
        summary_rows.append(
            {
                "variant": variant.name,
                "candidate_ratio": (
                    variant.topk_ratio / float(variant.output_stride**2)
                ),
                "runs": len(timing),
                "generation_wall_mean_ms": wall_mean,
                "generation_wall_median_ms": statistics.median(wall_values),
                "generation_wall_std_ms": (
                    statistics.stdev(wall_values) if len(wall_values) > 1 else 0.0
                ),
                "generation_gpu_mean_ms": statistics.fmean(gpu_values),
                "speedup_percent_vs_baseline": 100.0 * (baseline_wall - wall_mean) / baseline_wall,
                "gaussian_count_mean": statistics.fmean(
                    int(row["gaussian_count"]) for row in timing
                ),
                "peak_vram_max_gb": max(float(row["peak_vram_gb"]) for row in timing),
                "heldout_gt_psnr_mean_db": psnr_mean,
                "psnr_delta_db_vs_baseline": psnr_mean - baseline_psnr,
            }
        )
    write_csv(output_root / "summary.csv", summary_rows)
    (output_root / "manifest.json").write_text(
        json.dumps(
            {
                "model": "AnySplat",
                "model_source": str(model_source),
                "model_load_ms_excluded": model_load_ms,
                "dataset": str(args.dataset_root),
                "scenes": scenes,
                "frames": frame_manifest,
                "input_views": 5,
                "heldout_target_views_per_scene": 4,
                "input_resolution": [448, 448],
                "warmup": args.warmup,
                "repeats": args.repeats,
                "variants": [variant.__dict__ for variant in VARIANTS],
                "timing_scope": "model.inference only; model load, data decoding, preprocessing, rendering, metrics, and file I/O excluded",
                "quality_scope": "held-out RE10K RGB targets; target images are not passed to the encoder; target GT poses are transformed into the predicted coordinate system using context-only Sim(3) alignment",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(json.dumps(summary_rows, indent=2), flush=True)


if __name__ == "__main__":
    main()
