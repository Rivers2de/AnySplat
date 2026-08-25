from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.misc.image_io import save_image
from src.model.model.anysplat import AnySplat
from src.scripts.export_looking_glass_quilt import resolve_pretrained_source
from src.utils.image import process_image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate AnySplat against held-out RE10K target images."
    )
    parser.add_argument("--scene-input-root", type=Path, required=True)
    parser.add_argument("--scene-keys", required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    return parser.parse_args()


def load_scene(scene_root: Path) -> tuple[dict, dict]:
    metadata_path = next(
        (scene_root / "sample" / "lvsm_dataset" / "metadata").glob("*.json")
    )
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    evaluation = json.loads(
        (scene_root / "sample" / "lvsm_dataset" / "evaluation_index.json").read_text(
            encoding="utf-8"
        )
    )
    return metadata, evaluation[metadata["scene_name"]]


def frame_c2w(frame: dict) -> torch.Tensor:
    return torch.tensor(frame["w2c"], dtype=torch.float32).inverse()


def processed_intrinsic(frame: dict, image_path: Path) -> torch.Tensor:
    from PIL import Image

    width, height = Image.open(image_path).size
    if width > height:
        new_height = 448
        new_width = int(width * (new_height / height))
    else:
        new_width = 448
        new_height = int(height * (new_width / width))
    left = (new_width - 448) // 2
    top = (new_height - 448) // 2
    sx = new_width / width
    sy = new_height / height
    fx, fy, cx, cy = map(float, frame["fxfycxcy"])

    intrinsic = torch.eye(3, dtype=torch.float32)
    intrinsic[0, 0] = fx * sx / 448.0
    intrinsic[1, 1] = fy * sy / 448.0
    intrinsic[0, 2] = (cx * sx - left) / 448.0
    intrinsic[1, 2] = (cy * sy - top) / 448.0
    return intrinsic


def fit_similarity(
    gt_c2w: torch.Tensor,
    predicted_c2w: torch.Tensor,
) -> tuple[torch.Tensor, float, torch.Tensor, dict[str, float]]:
    rotation_products = torch.stack(
        [
            predicted_c2w[index, :3, :3] @ gt_c2w[index, :3, :3].T
            for index in range(gt_c2w.shape[0])
        ]
    )
    u, _, vh = torch.linalg.svd(rotation_products.mean(dim=0))
    rotation = u @ vh
    if torch.linalg.det(rotation) < 0:
        u[:, -1] *= -1
        rotation = u @ vh

    gt_centers_rotated = torch.einsum(
        "ij,vj->vi",
        rotation,
        gt_c2w[:, :3, 3],
    )
    predicted_centers = predicted_c2w[:, :3, 3]
    gt_centered = gt_centers_rotated - gt_centers_rotated.mean(dim=0)
    predicted_centered = predicted_centers - predicted_centers.mean(dim=0)
    scale = float(
        (gt_centered * predicted_centered).sum()
        / gt_centered.square().sum().clamp_min(1e-8)
    )
    translation = (
        predicted_centers.mean(dim=0)
        - scale * gt_centers_rotated.mean(dim=0)
    )

    aligned_context = apply_similarity(
        gt_c2w,
        rotation=rotation,
        scale=scale,
        translation=translation,
    )
    center_rmse = float(
        (aligned_context[:, :3, 3] - predicted_centers)
        .square()
        .sum(dim=1)
        .mean()
        .sqrt()
    )
    relative_rotation = (
        aligned_context[:, :3, :3].transpose(1, 2)
        @ predicted_c2w[:, :3, :3]
    )
    trace = relative_rotation.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
    rotation_deg = torch.rad2deg(
        torch.acos(((trace - 1.0) / 2.0).clamp(-1.0, 1.0))
    )
    diagnostics = {
        "context_center_rmse": center_rmse,
        "context_rotation_error_deg_mean": float(rotation_deg.mean()),
        "context_rotation_error_deg_max": float(rotation_deg.max()),
    }
    return rotation, scale, translation, diagnostics


def apply_similarity(
    c2w: torch.Tensor,
    *,
    rotation: torch.Tensor,
    scale: float,
    translation: torch.Tensor,
) -> torch.Tensor:
    result = c2w.clone()
    result[:, :3, :3] = torch.einsum(
        "ij,vjk->vik",
        rotation,
        c2w[:, :3, :3],
    )
    result[:, :3, 3] = (
        scale * torch.einsum("ij,vj->vi", rotation, c2w[:, :3, 3])
        + translation
    )
    return result


def psnr(prediction: torch.Tensor, target: torch.Tensor) -> float:
    mse = (prediction.float() - target.float()).square().mean()
    return float(-10.0 * torch.log10(mse.clamp_min(1e-12)))


def main() -> None:
    args = parse_args()
    scene_keys = [item.strip() for item in args.scene_keys.split(",") if item.strip()]
    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")

    model_source = resolve_pretrained_source(
        "lhjiang/anysplat",
        env_var="ANYSPLAT_MODEL_PATH",
        default_local_dir="/data/intern02/hf_models/anysplat",
    )
    model = AnySplat.from_pretrained(model_source).to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad = False

    results = []
    for scene_key in scene_keys:
        scene_root = args.scene_input_root.resolve() / scene_key
        metadata, evaluation = load_scene(scene_root)
        frames = metadata["frames"]
        context_indices = [int(index) for index in evaluation["context"]]
        target_indices = [int(index) for index in evaluation["target"]]

        context_images = torch.stack(
            [
                process_image(frames[index]["image_path"])
                for index in context_indices
            ]
        ).unsqueeze(0).to(device)
        target_images = torch.stack(
            [
                (process_image(frames[index]["image_path"]) + 1.0) * 0.5
                for index in target_indices
            ]
        ).to(device)

        with torch.no_grad():
            gaussians, predicted_context_pose = model.inference(
                (context_images + 1.0) * 0.5
            )

        gt_context_c2w = torch.stack(
            [frame_c2w(frames[index]) for index in context_indices]
        )
        gt_target_c2w = torch.stack(
            [frame_c2w(frames[index]) for index in target_indices]
        )
        predicted_context_c2w = predicted_context_pose["extrinsic"][0].float().cpu()
        rotation, scale, translation, diagnostics = fit_similarity(
            gt_context_c2w,
            predicted_context_c2w,
        )
        target_c2w = apply_similarity(
            gt_target_c2w,
            rotation=rotation,
            scale=scale,
            translation=translation,
        ).unsqueeze(0).to(device)
        target_intrinsics = torch.stack(
            [
                processed_intrinsic(
                    frames[index],
                    Path(frames[index]["image_path"]),
                )
                for index in target_indices
            ]
        ).unsqueeze(0).to(device)

        target_count = len(target_indices)
        with torch.no_grad():
            output = model.decoder.forward(
                gaussians,
                target_c2w,
                target_intrinsics,
                torch.full((1, target_count), 0.1, device=device),
                torch.full((1, target_count), 100.0, device=device),
                (448, 448),
            )
        prediction = output.color[0].clamp(0.0, 1.0)

        scene_output = output_root / scene_key / "anysplat"
        frame_results = []
        for local_index, target_position in enumerate(target_indices):
            predicted_path = scene_output / f"pred_{target_position:02d}.png"
            target_path = scene_output / f"gt_{target_position:02d}.png"
            save_image(prediction[local_index], predicted_path)
            save_image(target_images[local_index], target_path)
            frame_results.append(
                {
                    "target_position": target_position,
                    "image_path": frames[target_position]["image_path"],
                    "psnr_db": psnr(
                        prediction[local_index],
                        target_images[local_index],
                    ),
                }
            )

        result = {
            "scene": scene_key,
            "model": "anysplat",
            "context_positions": context_indices,
            "target_positions": target_indices,
            "target_image_used_by_encoder": False,
            "pose_alignment_uses_target": False,
            "similarity_scale": scale,
            "alignment": diagnostics,
            "frames": frame_results,
            "psnr_mean_db": sum(item["psnr_db"] for item in frame_results)
            / len(frame_results),
        }
        (scene_output / "metrics.json").write_text(
            json.dumps(result, indent=2),
            encoding="utf-8",
        )
        results.append(result)
        print(json.dumps(result, indent=2), flush=True)

    summary = {
        "model": "anysplat",
        "scene_count": len(results),
        "target_frame_count": sum(len(result["frames"]) for result in results),
        "psnr_mean_db": sum(
            frame["psnr_db"]
            for result in results
            for frame in result["frames"]
        )
        / sum(len(result["frames"]) for result in results),
        "scenes": results,
    }
    (output_root / "anysplat_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
