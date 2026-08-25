from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.append(str(Path(__file__).resolve().parents[2]))

from src.scripts.benchmark_re10k_ablation import (
    DEFAULT_SCENES,
    evaluate_quality,
    generate,
    load_scene,
)
from src.utils.lightweight_anysplat import load_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, default=Path("/data/intern02/re10k"))
    parser.add_argument(
        "--model-source",
        type=Path,
        default=Path("/data/intern02/hf_models/anysplat"),
    )
    parser.add_argument("--head-checkpoint", type=Path)
    parser.add_argument("--aggregator-checkpoint", type=Path)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--sh-degree", type=int, required=True)
    parser.add_argument("--output-stride", type=int, required=True)
    parser.add_argument("--aggregator-depth", type=int, default=24)
    parser.add_argument("--scenes", default=",".join(DEFAULT_SCENES))
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    return parser.parse_args()


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    scenes = [item.strip() for item in args.scenes.split(",") if item.strip()]
    device = torch.device("cuda")

    torch.cuda.synchronize()
    load_start = time.perf_counter()
    model = load_model(
        args.model_source,
        sh_degree=args.sh_degree,
        output_stride=args.output_stride,
        aggregator_depth=args.aggregator_depth,
        head_checkpoint=args.head_checkpoint,
        aggregator_checkpoint=args.aggregator_checkpoint,
    ).to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad = False
    torch.cuda.synchronize()
    load_ms = (time.perf_counter() - load_start) * 1000.0

    timing_rows: list[dict[str, object]] = []
    quality_rows: list[dict[str, object]] = []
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
        context_images = context_images.unsqueeze(0).to(device)
        target_images = target_images.to(device)

        for _ in range(args.warmup):
            gaussians, poses, _, _, _ = generate(
                model, context_images, measure=False
            )
            del gaussians, poses
        for repeat in range(1, args.repeats + 1):
            gaussians, poses, wall_ms, gpu_ms, peak_gb = generate(
                model, context_images, measure=True
            )
            timing_rows.append(
                {
                    "name": args.name,
                    "scene": scene,
                    "repeat": repeat,
                    "generation_wall_ms": wall_ms,
                    "generation_gpu_ms": gpu_ms,
                    "gaussian_count": int(gaussians.means.shape[1]),
                    "peak_vram_gb": peak_gb,
                }
            )
            del gaussians, poses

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
                    "name": args.name,
                    "scene": scene,
                    "target_index": target_index,
                    "psnr_db": psnr_db,
                    "context_center_rmse": diagnostics["context_center_rmse"],
                    "context_rotation_error_deg_mean": diagnostics[
                        "context_rotation_error_deg_mean"
                    ],
                }
            )
        del context_images, target_images
        torch.cuda.empty_cache()

    write_csv(args.output_root / "timing_raw.csv", timing_rows)
    write_csv(args.output_root / "quality_raw.csv", quality_rows)
    wall_values = [float(row["generation_wall_ms"]) for row in timing_rows]
    gpu_values = [float(row["generation_gpu_ms"]) for row in timing_rows]
    summary = {
        "name": args.name,
        "sh_degree": args.sh_degree,
        "output_stride": args.output_stride,
        "aggregator_depth": args.aggregator_depth,
        "intermediate_layer_idx": model.encoder.cfg.intermediate_layer_idx,
        "head_checkpoint": str(args.head_checkpoint) if args.head_checkpoint else None,
        "aggregator_checkpoint": (
            str(args.aggregator_checkpoint) if args.aggregator_checkpoint else None
        ),
        "model_load_ms_excluded": load_ms,
        "timed_runs": len(timing_rows),
        "generation_wall_mean_ms": statistics.fmean(wall_values),
        "generation_wall_median_ms": statistics.median(wall_values),
        "generation_wall_std_ms": (
            statistics.stdev(wall_values) if len(wall_values) > 1 else 0.0
        ),
        "generation_gpu_mean_ms": statistics.fmean(gpu_values),
        "gaussian_count_mean": statistics.fmean(
            int(row["gaussian_count"]) for row in timing_rows
        ),
        "peak_vram_max_gb": max(float(row["peak_vram_gb"]) for row in timing_rows),
        "heldout_gt_psnr_mean_db": statistics.fmean(
            float(row["psnr_db"]) for row in quality_rows
        ),
        "scenes": scenes,
        "quality_scope": "held-out RE10K targets with context-only Sim(3) pose alignment",
    }
    (args.output_root / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
