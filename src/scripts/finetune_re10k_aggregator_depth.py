from __future__ import annotations

import argparse
import copy
import csv
import json
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.append(str(Path(__file__).resolve().parents[2]))

from src.scripts.finetune_re10k_lightweight import Re10kSceneStore
from src.utils.lightweight_anysplat import (
    load_model,
    scaled_intermediate_layers,
    truncate_aggregator_module,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Distill a reduced-depth AnySplat VGGT aggregator."
    )
    parser.add_argument("--dataset-root", type=Path, default=Path("/data/intern02/re10k"))
    parser.add_argument(
        "--model-source",
        type=Path,
        default=Path("/home/intern02/model_cache/anysplat"),
    )
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--aggregator-depth", type=int, default=18)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--context-views", type=int, default=5)
    parser.add_argument("--learning-rate", type=float, default=2e-6)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--checkpoint-every", type=int, default=250)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--samples-per-chunk", type=int, default=1000)
    parser.add_argument("--max-scenes", type=int)
    parser.add_argument("--seed", type=int, default=20260819)
    return parser.parse_args()


def selected_prefixes(block_indices: list[int]) -> tuple[str, ...]:
    return tuple(
        f"{kind}_blocks.{index}."
        for index in block_indices
        for kind in ("frame", "global")
    )


def selected_state_dict(
    aggregator: torch.nn.Module, prefixes: tuple[str, ...]
) -> dict[str, torch.Tensor]:
    return {
        key: value.detach().cpu()
        for key, value in aggregator.state_dict().items()
        if key.startswith(prefixes)
    }


def save_checkpoint(
    path: Path,
    *,
    aggregator: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    prefixes: tuple[str, ...],
    step: int,
    args: argparse.Namespace,
) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(
        {
            "step": step,
            "aggregator_depth": args.aggregator_depth,
            "intermediate_layer_idx": scaled_intermediate_layers(
                args.aggregator_depth
            ),
            "trainable_block_indices": [3, 8, 13, 17],
            "aggregator_state_dict": selected_state_dict(aggregator, prefixes),
            "optimizer": optimizer.state_dict(),
        },
        temporary,
    )
    temporary.replace(path)


def append_metric(path: Path, row: dict[str, object]) -> None:
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def main() -> None:
    args = parse_args()
    if args.aggregator_depth != 18:
        raise ValueError("The current boundary-block pilot is defined for depth 18")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")

    args.output_root.mkdir(parents=True, exist_ok=True)
    latest_path = args.output_root / "latest.pt"
    final_path = args.output_root / "final.pt"
    metrics_path = args.output_root / "training_metrics.csv"
    status_path = args.output_root / "status.json"
    block_indices = [3, 8, 13, 17]
    prefixes = selected_prefixes(block_indices)

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device("cuda")
    prepare_start = time.perf_counter()
    print("Loading full-depth AnySplat teacher...", flush=True)
    model = load_model(
        args.model_source,
        sh_degree=4,
        output_stride=1,
        aggregator_depth=24,
    )
    teacher = model.encoder.aggregator
    student = copy.deepcopy(teacher)
    student_layers = truncate_aggregator_module(student, args.aggregator_depth)
    del model
    teacher = teacher.to(device).eval()
    student = student.to(device)
    teacher.use_checkpoint = False
    student.use_checkpoint = True
    print(
        f"Teacher/student preparation complete in "
        f"{time.perf_counter() - prepare_start:.1f}s",
        flush=True,
    )

    for parameter in teacher.parameters():
        parameter.requires_grad = False
    for parameter in student.parameters():
        parameter.requires_grad = False
    for index in block_indices:
        for module in (student.frame_blocks[index], student.global_blocks[index]):
            for parameter in module.parameters():
                parameter.requires_grad = True
    student.eval()
    for index in block_indices:
        student.frame_blocks[index].train()
        student.global_blocks[index].train()

    trainable = [parameter for parameter in student.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable,
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    start_step = 0
    if latest_path.exists():
        checkpoint = torch.load(latest_path, map_location="cpu")
        if int(checkpoint["aggregator_depth"]) != args.aggregator_depth:
            raise ValueError("Existing checkpoint depth does not match")
        student.load_state_dict(checkpoint["aggregator_state_dict"], strict=False)
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_step = int(checkpoint["step"])

    store = Re10kSceneStore(
        args.dataset_root,
        seed=args.seed + start_step,
        max_scenes=args.max_scenes,
        samples_per_chunk=args.samples_per_chunk,
    )
    manifest = {
        "model_source": str(args.model_source.resolve()),
        "dataset_root": str(args.dataset_root.resolve()),
        "teacher_depth": 24,
        "teacher_intermediate_layers": [4, 11, 17, 23],
        "student_depth": args.aggregator_depth,
        "student_intermediate_layers": student_layers,
        "trainable_block_indices": block_indices,
        "trainable_scope": "frame/global boundary blocks only",
        "loss": "mean MSE over four teacher/student aggregator feature stages",
        "target_steps": args.steps,
        "context_views": args.context_views,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "samples_per_chunk": args.samples_per_chunk,
        "seed": args.seed,
        "scene_count": len(store.scene_keys),
    }
    (args.output_root / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    status_path.write_text(
        json.dumps({"status": "running", "step": start_step}, indent=2),
        encoding="utf-8",
    )

    training_start = time.perf_counter()
    for step in range(start_step + 1, args.steps + 1):
        data_start = time.perf_counter()
        scene, images, indices = store.sample(args.context_views)
        context = images.unsqueeze(0).to(device, non_blocking=True)
        data_ms = (time.perf_counter() - data_start) * 1000.0

        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        step_start = time.perf_counter()
        with torch.no_grad(), torch.autocast(
            device_type="cuda", dtype=torch.bfloat16
        ):
            teacher_features, _ = teacher(
                context.to(torch.bfloat16),
                intermediate_layer_idx=[4, 11, 17, 23],
            )
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            student_features, _ = student(
                context.to(torch.bfloat16),
                intermediate_layer_idx=student_layers,
            )
            stage_losses = [
                F.mse_loss(student_feature.float(), teacher_feature.float())
                for student_feature, teacher_feature in zip(
                    student_features, teacher_features, strict=True
                )
            ]
            loss = torch.stack(stage_losses).mean()
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss at step {step}: {loss}")
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
        optimizer.step()
        torch.cuda.synchronize()
        step_ms = (time.perf_counter() - step_start) * 1000.0

        if step == 1 or step % args.log_every == 0:
            row: dict[str, object] = {
                "step": step,
                "scene": scene,
                "frame_indices": "-".join(str(index) for index in indices),
                "loss_mse": float(loss.detach()),
                "grad_norm": float(grad_norm),
                "step_ms": step_ms,
                "data_ms": data_ms,
            }
            for stage, stage_loss in enumerate(stage_losses):
                row[f"stage_{stage}_mse"] = float(stage_loss.detach())
            append_metric(metrics_path, row)
            print(json.dumps(row), flush=True)

        if step % args.checkpoint_every == 0 or step == args.steps:
            save_checkpoint(
                latest_path,
                aggregator=student,
                optimizer=optimizer,
                prefixes=prefixes,
                step=step,
                args=args,
            )
            status_path.write_text(
                json.dumps({"status": "running", "step": step}, indent=2),
                encoding="utf-8",
            )

        del context, images, teacher_features, student_features, stage_losses, loss

    save_checkpoint(
        final_path,
        aggregator=student,
        optimizer=optimizer,
        prefixes=prefixes,
        step=args.steps,
        args=args,
    )
    elapsed = time.perf_counter() - training_start
    status_path.write_text(
        json.dumps(
            {"status": "complete", "step": args.steps, "elapsed_seconds": elapsed},
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
