from __future__ import annotations

import argparse
import csv
import io
import json
import random
import sys
import time
from collections import OrderedDict
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms.functional import pil_to_tensor

sys.path.append(str(Path(__file__).resolve().parents[2]))

from src.utils.lightweight_anysplat import (
    _sh_output_indices,
    build_student_gaussian_head,
    load_model,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Distill a lightweight AnySplat Gaussian head on RE10K."
    )
    parser.add_argument("--dataset-root", type=Path, default=Path("/data/intern02/re10k"))
    parser.add_argument(
        "--model-source",
        type=Path,
        default=Path("/data/intern02/hf_models/anysplat"),
    )
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--sh-degree", type=int, choices=(0, 1, 2, 3, 4), required=True)
    parser.add_argument("--output-stride", type=int, choices=(1, 2, 4), required=True)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--context-views", type=int, default=5)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--checkpoint-every", type=int, default=500)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=20260818)
    parser.add_argument("--max-scenes", type=int)
    parser.add_argument("--samples-per-chunk", type=int, default=128)
    return parser.parse_args()


class Re10kSceneStore:
    def __init__(
        self,
        root: Path,
        *,
        seed: int,
        max_scenes: int | None,
        samples_per_chunk: int,
        cache_size: int = 4,
    ) -> None:
        self.root = root.resolve()
        self.index = json.loads(
            (self.root / "train" / "index.json").read_text(encoding="utf-8")
        )
        self.scene_keys = sorted(self.index)
        if max_scenes is not None:
            self.scene_keys = self.scene_keys[:max_scenes]
        self.rng = random.Random(seed)
        self.samples_per_chunk = samples_per_chunk
        self.cache_size = cache_size
        self.cache: OrderedDict[str, dict[str, dict]] = OrderedDict()
        self.chunk_to_scenes: dict[str, list[str]] = {}
        for scene in self.scene_keys:
            self.chunk_to_scenes.setdefault(self.index[scene], []).append(scene)
        self.chunk_names = sorted(self.chunk_to_scenes)
        self.active_chunk: str | None = None
        self.active_samples_left = 0

    def _load_chunk(self, filename: str) -> dict[str, dict]:
        if filename in self.cache:
            self.cache.move_to_end(filename)
            return self.cache[filename]
        examples = torch.load(
            self.root / "train" / filename,
            map_location="cpu",
            weights_only=False,
        )
        chunk = {str(example["key"]): example for example in examples}
        self.cache[filename] = chunk
        if len(self.cache) > self.cache_size:
            self.cache.popitem(last=False)
        return chunk

    def sample(self, views: int) -> tuple[str, torch.Tensor, list[int]]:
        while True:
            if self.active_chunk is None or self.active_samples_left <= 0:
                self.active_chunk = self.rng.choice(self.chunk_names)
                self.active_samples_left = self.samples_per_chunk
            self.active_samples_left -= 1
            scene = self.rng.choice(self.chunk_to_scenes[self.active_chunk])
            example = self._load_chunk(self.active_chunk)[scene]
            frame_count = len(example["images"])
            if frame_count < views:
                continue
            indices = sorted(self.rng.sample(range(frame_count), views))
            images = torch.stack(
                [preprocess_jpeg(example["images"][index]) for index in indices]
            )
            return scene, images, indices


def preprocess_jpeg(encoded: torch.Tensor) -> torch.Tensor:
    image = Image.open(io.BytesIO(encoded.numpy().tobytes())).convert("RGB")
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
    return pil_to_tensor(image).float().div_(255.0)


def save_checkpoint(
    path: Path,
    *,
    gaussian_param_head,
    optimizer: torch.optim.Optimizer,
    step: int,
    args: argparse.Namespace,
) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(
        {
            "step": step,
            "sh_degree": args.sh_degree,
            "output_stride": args.output_stride,
            "gaussian_param_head": gaussian_param_head.state_dict(),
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
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    args.output_root.mkdir(parents=True, exist_ok=True)
    latest_path = args.output_root / "latest.pt"
    final_path = args.output_root / "final.pt"
    metrics_path = args.output_root / "training_metrics.csv"
    status_path = args.output_root / "status.json"

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device("cuda")
    prepare_start = time.perf_counter()
    print("Loading and adapting AnySplat checkpoint...", flush=True)
    model = load_model(
        args.model_source,
        sh_degree=4,
        output_stride=1,
    )
    print("Moving AnySplat model to CUDA...", flush=True)
    model = model.to(device)
    print(
        f"Model preparation complete in {time.perf_counter() - prepare_start:.1f}s",
        flush=True,
    )

    for parameter in model.parameters():
        parameter.requires_grad = False
    teacher_head = model.encoder.gaussian_param_head
    student_head = build_student_gaussian_head(
        teacher_head,
        source_degree=4,
        target_degree=args.sh_degree,
    ).to(device)
    for parameter in student_head.parameters():
        parameter.requires_grad = False
    for module in (student_head.input_merger, student_head.scratch.output_conv2):
        for parameter in module.parameters():
            parameter.requires_grad = True
    model.eval()
    teacher_head.eval()
    student_head.eval()
    student_head.input_merger.train()
    student_head.scratch.output_conv2.train()

    trainable = [
        parameter
        for parameter in student_head.parameters()
        if parameter.requires_grad
    ]
    optimizer = torch.optim.AdamW(
        trainable,
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    start_step = 0
    if latest_path.exists():
        checkpoint = torch.load(latest_path, map_location="cpu")
        if int(checkpoint["sh_degree"]) != args.sh_degree or int(
            checkpoint["output_stride"]
        ) != args.output_stride:
            raise ValueError("Existing checkpoint does not match requested structure")
        student_head.load_state_dict(
            checkpoint["gaussian_param_head"], strict=True
        )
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
        "sh_degree": args.sh_degree,
        "output_stride": args.output_stride,
        "target_steps": args.steps,
        "context_views": args.context_views,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "trainable_scope": "student input_merger and output_conv2",
        "loss": "raw Gaussian-parameter teacher distillation MSE",
        "teacher": "official AnySplat SH4, full-resolution Gaussian head",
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
            tokens, patch_start_idx = model.encoder.aggregator(
                context.to(torch.bfloat16),
                intermediate_layer_idx=model.encoder.cfg.intermediate_layer_idx,
            )
            teacher_raw = teacher_head(
                tokens,
                None,
                context,
                patch_start_idx=patch_start_idx,
                image_size=context.shape[-2:],
                output_stride=1,
            )
            selected = torch.tensor(
                _sh_output_indices(4, args.sh_degree),
                device=teacher_raw.device,
            )
            teacher_target = teacher_raw.index_select(2, selected)
            if args.output_stride > 1:
                teacher_target = teacher_target[
                    ..., :: args.output_stride, :: args.output_stride
                ]
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            student_raw = student_head(
                tokens,
                None,
                context,
                patch_start_idx=patch_start_idx,
                image_size=context.shape[-2:],
                output_stride=args.output_stride,
            )
            loss = F.mse_loss(student_raw.float(), teacher_target.float())
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss at step {step}: {loss}")
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
        optimizer.step()
        torch.cuda.synchronize()
        step_ms = (time.perf_counter() - step_start) * 1000.0

        if step == 1 or step % args.log_every == 0:
            row = {
                "step": step,
                "scene": scene,
                "frame_indices": "-".join(str(index) for index in indices),
                "loss_mse": float(loss.detach()),
                "raw_rmse": float(loss.detach().sqrt()),
                "grad_norm": float(grad_norm),
                "step_ms": step_ms,
                "data_ms": data_ms,
            }
            append_metric(metrics_path, row)
            print(json.dumps(row), flush=True)

        if step % args.checkpoint_every == 0 or step == args.steps:
            save_checkpoint(
                latest_path,
                gaussian_param_head=student_head,
                optimizer=optimizer,
                step=step,
                args=args,
            )
            status_path.write_text(
                json.dumps({"status": "running", "step": step}, indent=2),
                encoding="utf-8",
            )

        del context, images, tokens, teacher_raw, teacher_target, student_raw, loss

    save_checkpoint(
        final_path,
        gaussian_param_head=student_head,
        optimizer=optimizer,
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
