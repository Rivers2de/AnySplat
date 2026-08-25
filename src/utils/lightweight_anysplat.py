from __future__ import annotations

import json
import copy
from pathlib import Path

import torch
from torch import nn
from safetensors.torch import load_file

from src.model.decoder.decoder_splatting_cuda import DecoderSplattingCUDACfg
from src.model.encoder.anysplat import EncoderAnySplatCfg
from src.model.encoder.heads.vggt_dpt_gs_head import VGGT_DPT_GS_Head
from src.model.model.anysplat import AnySplat


SOURCE_AGGREGATOR_DEPTH = 24
SOURCE_INTERMEDIATE_LAYERS = (4, 11, 17, 23)


def scaled_intermediate_layers(target_depth: int) -> list[int]:
    if not 4 <= target_depth <= SOURCE_AGGREGATOR_DEPTH:
        raise ValueError(
            f"aggregator depth must be in [4, {SOURCE_AGGREGATOR_DEPTH}]"
        )
    source_last = SOURCE_AGGREGATOR_DEPTH - 1
    target_last = target_depth - 1
    layers = [
        round(layer * target_last / source_last)
        for layer in SOURCE_INTERMEDIATE_LAYERS
    ]
    if len(set(layers)) != 4 or layers[-1] != target_last:
        raise ValueError(
            f"depth {target_depth} does not provide four distinct feature stages"
        )
    return layers


def truncate_aggregator_module(aggregator: nn.Module, target_depth: int) -> list[int]:
    if target_depth > len(aggregator.frame_blocks) or target_depth > len(
        aggregator.global_blocks
    ):
        raise ValueError("target depth exceeds the loaded aggregator depth")
    intermediate_layers = scaled_intermediate_layers(target_depth)
    aggregator.frame_blocks = nn.ModuleList(
        list(aggregator.frame_blocks[:target_depth])
    )
    aggregator.global_blocks = nn.ModuleList(
        list(aggregator.global_blocks[:target_depth])
    )
    aggregator.depth = target_depth
    aggregator.aa_block_num = target_depth // aggregator.aa_block_size
    return intermediate_layers


def truncate_aggregator(model: AnySplat, target_depth: int) -> list[int]:
    intermediate_layers = truncate_aggregator_module(
        model.encoder.aggregator, target_depth
    )
    model.encoder.cfg.intermediate_layer_idx = intermediate_layers
    return intermediate_layers


def _sh_output_indices(source_degree: int, target_degree: int) -> list[int]:
    if target_degree > source_degree:
        raise ValueError("target SH degree cannot exceed source SH degree")
    source_coefficients = (source_degree + 1) ** 2
    target_coefficients = (target_degree + 1) ** 2
    # density, scale (3), and rotation (4)
    indices = list(range(8))
    for channel in range(3):
        start = 8 + channel * source_coefficients
        indices.extend(range(start, start + target_coefficients))
    # confidence is the final source output channel.
    indices.append(8 + 3 * source_coefficients)
    return indices


def adapt_sh_state_dict(
    state_dict: dict[str, torch.Tensor],
    *,
    source_degree: int,
    target_degree: int,
    target_hidden: int = 128,
) -> dict[str, torch.Tensor]:
    if source_degree == target_degree:
        return state_dict
    if source_degree != 4 or target_degree not in {0, 1, 2, 3}:
        raise ValueError(
            f"Unsupported SH conversion: {source_degree} -> {target_degree}"
        )

    result = dict(state_dict)
    prefix = "encoder.gaussian_param_head."
    hidden = target_hidden
    for suffix in ("input_merger.0.weight", "input_merger.0.bias"):
        key = prefix + suffix
        result[key] = result[key][:hidden].clone()

    for suffix in ("scratch.output_conv2.0.weight", "scratch.output_conv2.0.bias"):
        key = prefix + suffix
        result[key] = result[key][:hidden].clone()

    final_weight_key = prefix + "scratch.output_conv2.2.weight"
    final_bias_key = prefix + "scratch.output_conv2.2.bias"
    output_indices = torch.tensor(
        _sh_output_indices(source_degree, target_degree),
        dtype=torch.long,
        device=result[final_weight_key].device,
    )
    result[final_weight_key] = (
        result[final_weight_key]
        .index_select(0, output_indices)
        [:, :hidden]
        .clone()
    )
    result[final_bias_key] = (
        result[final_bias_key].index_select(0, output_indices).clone()
    )
    return result


def build_student_gaussian_head(
    teacher_head: VGGT_DPT_GS_Head,
    *,
    source_degree: int,
    target_degree: int,
    target_hidden: int = 128,
) -> VGGT_DPT_GS_Head:
    if target_degree == source_degree:
        return copy.deepcopy(teacher_head)

    output_dim = 9 + 3 * (target_degree + 1) ** 2
    student = VGGT_DPT_GS_Head(
        dim_in=2048,
        patch_size=(14, 14),
        output_dim=output_dim,
        activation="norm_exp",
        conf_activation="expp1",
        features=256,
        head_features_2=target_hidden,
    )
    prefixed = {
        f"encoder.gaussian_param_head.{key}": value
        for key, value in teacher_head.state_dict().items()
    }
    adapted = adapt_sh_state_dict(
        prefixed,
        source_degree=source_degree,
        target_degree=target_degree,
        target_hidden=target_hidden,
    )
    prefix = "encoder.gaussian_param_head."
    student_state = {
        key[len(prefix) :]: value
        for key, value in adapted.items()
        if key.startswith(prefix)
    }
    student.load_state_dict(student_state, strict=True, assign=True)
    return student


def load_model(
    model_source: Path,
    *,
    sh_degree: int,
    output_stride: int,
    aggregator_depth: int = SOURCE_AGGREGATOR_DEPTH,
    head_checkpoint: Path | None = None,
    aggregator_checkpoint: Path | None = None,
) -> AnySplat:
    model_source = model_source.resolve()
    config = json.loads((model_source / "config.json").read_text(encoding="utf-8"))
    source_degree = int(config["encoder_cfg"]["gaussian_adapter"]["sh_degree"])
    config["encoder_cfg"]["gaussian_adapter"]["sh_degree"] = sh_degree
    config["encoder_cfg"]["gaussian_output_stride"] = output_stride
    config["encoder_cfg"]["scale_gaussians_for_output_stride"] = True
    config["encoder_cfg"]["prehead_topk"] = False
    config["encoder_cfg"]["prehead_topk_ratio"] = 1.0
    config["encoder_cfg"]["load_vggt_pretrained"] = False
    # Keep the pretrained DPT fusion width fixed; this isolates SH output
    # compression from a separate hidden-width architecture change.
    config["encoder_cfg"]["gaussian_head_width"] = 128

    encoder_cfg = EncoderAnySplatCfg(**config["encoder_cfg"])
    decoder_cfg = DecoderSplattingCUDACfg(**config["decoder_cfg"])
    model = AnySplat(encoder_cfg, decoder_cfg)

    state_dict = load_file(model_source / "model.safetensors", device="cpu")
    state_dict = adapt_sh_state_dict(
        state_dict,
        source_degree=source_degree,
        target_degree=sh_degree,
        target_hidden=128,
    )
    # The official checkpoint is roughly 3 GB. Assigning tensors avoids a second
    # full parameter copy and makes repeated architecture pilots practical.
    incompatibility = model.load_state_dict(state_dict, strict=True, assign=True)
    if incompatibility.missing_keys or incompatibility.unexpected_keys:
        raise RuntimeError(f"State dict mismatch: {incompatibility}")

    if head_checkpoint is not None:
        checkpoint = torch.load(head_checkpoint, map_location="cpu")
        model.encoder.gaussian_param_head.load_state_dict(
            checkpoint["gaussian_param_head"], strict=True
        )
    truncate_aggregator(model, aggregator_depth)
    if aggregator_checkpoint is not None:
        checkpoint = torch.load(aggregator_checkpoint, map_location="cpu")
        if int(checkpoint["aggregator_depth"]) != aggregator_depth:
            raise ValueError(
                "Aggregator checkpoint depth does not match requested depth"
            )
        incompatibility = model.encoder.aggregator.load_state_dict(
            checkpoint["aggregator_state_dict"], strict=False
        )
        if incompatibility.unexpected_keys:
            raise RuntimeError(
                f"Unexpected aggregator keys: {incompatibility.unexpected_keys}"
            )
    return model
