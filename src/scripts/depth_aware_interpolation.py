from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class CameraConvention:
    extrinsics: str = "w2c"
    intrinsics: str = "pixel"


def evenly_spaced_source_indices(
    total_views: int,
    source_views: int,
    *,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    if total_views <= 0 or source_views <= 0:
        raise ValueError("total_views and source_views must be positive")
    if source_views > total_views:
        raise ValueError("source_views cannot exceed total_views")
    if source_views == total_views:
        return torch.arange(total_views, device=device, dtype=torch.long)
    indices = torch.linspace(
        0,
        total_views - 1,
        source_views,
        device=device,
        dtype=torch.float32,
    ).round().long()
    if source_views > 1 and (torch.diff(indices) <= 0).any():
        raise ValueError("source view indices must be unique and increasing")
    return indices


def _validate_source_target_indices(
    frames: torch.Tensor,
    total_views: int,
    source_target_indices: torch.Tensor,
) -> torch.Tensor:
    indices = torch.as_tensor(
        source_target_indices,
        device=frames.device,
        dtype=torch.long,
    )
    if indices.ndim != 1 or indices.numel() != frames.shape[0]:
        raise ValueError("source_target_indices must have one index per source frame")
    if indices[0] < 0 or indices[-1] >= total_views:
        raise ValueError("source_target_indices are outside the target view range")
    if indices.numel() > 1 and (torch.diff(indices) <= 0).any():
        raise ValueError("source_target_indices must be unique and increasing")
    if indices.numel() > 1 and (
        int(indices[0].item()) != 0
        or int(indices[-1].item()) != total_views - 1
    ):
        raise ValueError("source views must include both target trajectory endpoints")
    return indices


def interpolate_views_linear(
    frames: torch.Tensor,
    total_views: int,
    *,
    source_target_indices: torch.Tensor | None = None,
) -> torch.Tensor:
    source_views = int(frames.shape[0])
    if source_views == total_views:
        return frames.clone()
    if source_views < 2:
        return frames.expand(total_views, *frames.shape[1:]).clone()

    if source_target_indices is not None:
        source_indices = _validate_source_target_indices(
            frames,
            total_views,
            source_target_indices,
        )
        output = torch.empty(
            (total_views, *frames.shape[1:]),
            device=frames.device,
            dtype=frames.dtype,
        )
        output.index_copy_(0, source_indices, frames)

        missing_mask = torch.ones(
            total_views,
            device=frames.device,
            dtype=torch.bool,
        )
        missing_mask[source_indices] = False
        missing = torch.arange(
            total_views,
            device=frames.device,
            dtype=torch.long,
        )[missing_mask]
        right_slots = torch.searchsorted(source_indices, missing)
        left_slots = right_slots - 1
        left_indices = source_indices[left_slots]
        right_indices = source_indices[right_slots]
        alpha = (
            (missing - left_indices).to(frames.dtype)
            / (right_indices - left_indices).to(frames.dtype)
        ).view(-1, 1, 1, 1)
        interpolated = (
            frames.index_select(0, left_slots) * (1.0 - alpha)
            + frames.index_select(0, right_slots) * alpha
        )
        output.index_copy_(0, missing, interpolated)
        return output

    positions = torch.linspace(0, source_views - 1, total_views, device=frames.device)
    left = positions.floor().long()
    right = positions.ceil().long()
    alpha = (positions - left.to(positions.dtype)).view(total_views, 1, 1, 1)
    left_frames = frames.index_select(0, left)
    right_frames = frames.index_select(0, right)
    return left_frames * (1.0 - alpha) + right_frames * alpha


def interpolate_views_depth_aware(
    *,
    frames: torch.Tensor,
    depths: torch.Tensor,
    source_extrinsics: torch.Tensor,
    source_intrinsics: torch.Tensor,
    target_extrinsics: torch.Tensor,
    target_intrinsics: torch.Tensor,
    convention: CameraConvention,
    fallback_frames: torch.Tensor | None = None,
    source_target_indices: torch.Tensor | None = None,
    depth_epsilon: float = 1e-6,
) -> torch.Tensor:
    source_views = int(frames.shape[0])
    total_views = int(target_extrinsics.shape[0])

    if source_views == total_views:
        return frames.clone()
    if source_views < 2:
        return frames.expand(total_views, *frames.shape[1:]).clone()

    frames = frames.float()
    depths = _normalize_depths(depths).float()
    source_extrinsics = source_extrinsics.float()
    source_intrinsics = source_intrinsics.float()
    target_extrinsics = target_extrinsics.float()
    target_intrinsics = target_intrinsics.float()
    source_indices = (
        _validate_source_target_indices(
            frames,
            total_views,
            source_target_indices,
        )
        if source_target_indices is not None
        else None
    )

    if fallback_frames is None:
        fallback_frames = interpolate_views_linear(
            frames,
            total_views,
            source_target_indices=source_indices,
        )
    else:
        fallback_frames = fallback_frames.float()

    positions = (
        torch.arange(total_views, device=frames.device, dtype=torch.float32)
        if source_indices is not None
        else torch.linspace(
            0,
            source_views - 1,
            total_views,
            device=frames.device,
        )
    )
    source_lookup = None
    if source_indices is not None:
        source_lookup = torch.full(
            (total_views,),
            -1,
            device=frames.device,
            dtype=torch.long,
        )
        source_lookup[source_indices] = torch.arange(
            source_views,
            device=frames.device,
            dtype=torch.long,
        )

    outputs: list[torch.Tensor] = []
    for target_index, position in enumerate(positions):
        if source_indices is not None:
            source_slot = int(source_lookup[target_index].item())
            if source_slot >= 0:
                outputs.append(frames[source_slot].clone())
                continue
            right = int(
                torch.searchsorted(
                    source_indices,
                    torch.tensor(target_index, device=frames.device),
                ).item()
            )
            left = right - 1
            left_target = int(source_indices[left].item())
            right_target = int(source_indices[right].item())
            alpha = (target_index - left_target) / (right_target - left_target)
        else:
            left = int(torch.floor(position).item())
            right = int(torch.ceil(position).item())
            alpha = float(position.item() - left)

        if left == right:
            outputs.append(frames[left].clone())
            continue

        fallback = fallback_frames[target_index]
        left_color, left_mask = _warp_view_to_target(
            color=frames[left],
            depth=depths[left],
            src_extrinsic=source_extrinsics[left],
            src_intrinsic=source_intrinsics[left],
            tgt_extrinsic=target_extrinsics[target_index],
            tgt_intrinsic=target_intrinsics[target_index],
            convention=convention,
            depth_epsilon=depth_epsilon,
        )
        right_color, right_mask = _warp_view_to_target(
            color=frames[right],
            depth=depths[right],
            src_extrinsic=source_extrinsics[right],
            src_intrinsic=source_intrinsics[right],
            tgt_extrinsic=target_extrinsics[target_index],
            tgt_intrinsic=target_intrinsics[target_index],
            convention=convention,
            depth_epsilon=depth_epsilon,
        )

        output = fallback.clone()
        both = left_mask & right_mask
        output[:, left_mask & ~right_mask] = left_color[:, left_mask & ~right_mask]
        output[:, right_mask & ~left_mask] = right_color[:, right_mask & ~left_mask]
        if both.any():
            output[:, both] = (
                left_color[:, both] * (1.0 - alpha) + right_color[:, both] * alpha
            )
        outputs.append(output.clamp(0.0, 1.0))

    return torch.stack(outputs, dim=0)


def _normalize_depths(depths: torch.Tensor) -> torch.Tensor:
    if depths.ndim == 4 and depths.shape[1] == 1:
        return depths[:, 0]
    return depths


def _warp_view_to_target(
    *,
    color: torch.Tensor,
    depth: torch.Tensor,
    src_extrinsic: torch.Tensor,
    src_intrinsic: torch.Tensor,
    tgt_extrinsic: torch.Tensor,
    tgt_intrinsic: torch.Tensor,
    convention: CameraConvention,
    depth_epsilon: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    device = color.device
    _, height, width = color.shape
    src_k = _intrinsics_to_pixel_matrix(src_intrinsic, height, width, convention.intrinsics)
    tgt_k = _intrinsics_to_pixel_matrix(tgt_intrinsic, height, width, convention.intrinsics)

    ys, xs = torch.meshgrid(
        torch.arange(height, device=device, dtype=torch.float32),
        torch.arange(width, device=device, dtype=torch.float32),
        indexing="ij",
    )
    depth = depth.float()
    valid = torch.isfinite(depth) & (depth > depth_epsilon)
    if not valid.any():
        return torch.zeros_like(color), torch.zeros((height, width), dtype=torch.bool, device=device)

    z = depth[valid]
    x = (xs[valid] - src_k[0, 2]) * z / src_k[0, 0]
    y = (ys[valid] - src_k[1, 2]) * z / src_k[1, 1]
    points_cam = torch.stack((x, y, z), dim=-1)
    points_world = _camera_to_world(points_cam, src_extrinsic, convention.extrinsics)
    points_tgt = _world_to_camera(points_world, tgt_extrinsic, convention.extrinsics)

    z_tgt = points_tgt[:, 2]
    valid_tgt = torch.isfinite(z_tgt) & (z_tgt > depth_epsilon)
    if not valid_tgt.any():
        return torch.zeros_like(color), torch.zeros((height, width), dtype=torch.bool, device=device)

    points_tgt = points_tgt[valid_tgt]
    z_tgt = z_tgt[valid_tgt]
    source_colors = color.permute(1, 2, 0)[valid][valid_tgt]

    u = tgt_k[0, 0] * (points_tgt[:, 0] / z_tgt) + tgt_k[0, 2]
    v = tgt_k[1, 1] * (points_tgt[:, 1] / z_tgt) + tgt_k[1, 2]
    u_rounded = torch.round(u).long()
    v_rounded = torch.round(v).long()

    inside = (
        (u_rounded >= 0)
        & (u_rounded < width)
        & (v_rounded >= 0)
        & (v_rounded < height)
        & torch.isfinite(u)
        & torch.isfinite(v)
    )
    if not inside.any():
        return torch.zeros_like(color), torch.zeros((height, width), dtype=torch.bool, device=device)

    linear_index = v_rounded[inside] * width + u_rounded[inside]
    z_inside = z_tgt[inside]
    colors_inside = source_colors[inside]

    pixel_count = height * width
    nearest_depth = torch.full(
        (pixel_count,),
        torch.inf,
        dtype=z_inside.dtype,
        device=device,
    )
    nearest_depth.scatter_reduce_(
        0,
        linear_index,
        z_inside,
        reduce="amin",
        include_self=True,
    )

    point_indices = torch.arange(linear_index.numel(), device=device, dtype=torch.long)
    visible = z_inside <= nearest_depth[linear_index] + depth_epsilon
    missing_index = linear_index.numel()
    nearest_point = torch.full(
        (pixel_count,),
        missing_index,
        dtype=torch.long,
        device=device,
    )
    nearest_point.scatter_reduce_(
        0,
        linear_index[visible],
        point_indices[visible],
        reduce="amin",
        include_self=True,
    )
    valid_pixels = nearest_point < missing_index

    out = torch.zeros((height * width, 3), dtype=color.dtype, device=device)
    out[valid_pixels] = colors_inside[nearest_point[valid_pixels]]
    mask = valid_pixels

    out = out.view(height, width, 3).permute(2, 0, 1).contiguous()
    return out, mask.view(height, width)


def _intrinsics_to_pixel_matrix(
    intrinsic: torch.Tensor,
    height: int,
    width: int,
    convention: str,
) -> torch.Tensor:
    if convention == "pixel":
        return intrinsic
    if convention == "normalized":
        matrix = intrinsic.clone()
        matrix[0] = matrix[0] * width
        matrix[1] = matrix[1] * height
        return matrix
    raise ValueError(f"Unsupported intrinsics convention: {convention}")


def _camera_to_world(
    points_cam: torch.Tensor,
    extrinsic: torch.Tensor,
    convention: str,
) -> torch.Tensor:
    if convention == "w2c":
        rotation = extrinsic[:3, :3]
        translation = extrinsic[:3, 3]
        return (points_cam - translation) @ rotation
    if convention == "c2w":
        rotation = extrinsic[:3, :3]
        translation = extrinsic[:3, 3]
        return points_cam @ rotation.transpose(0, 1) + translation
    raise ValueError(f"Unsupported extrinsics convention: {convention}")


def _world_to_camera(
    points_world: torch.Tensor,
    extrinsic: torch.Tensor,
    convention: str,
) -> torch.Tensor:
    if convention == "w2c":
        rotation = extrinsic[:3, :3]
        translation = extrinsic[:3, 3]
        return points_world @ rotation.transpose(0, 1) + translation
    if convention == "c2w":
        rotation = extrinsic[:3, :3]
        translation = extrinsic[:3, 3]
        return (points_world - translation) @ rotation
    raise ValueError(f"Unsupported extrinsics convention: {convention}")
