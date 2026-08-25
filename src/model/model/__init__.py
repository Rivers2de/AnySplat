from typing import Optional, Union

from ..encoder import Encoder
from ..encoder.visualization.encoder_visualizer import EncoderVisualizer
from ..encoder.anysplat import EncoderAnySplat, EncoderAnySplatCfg
from ..decoder.decoder_splatting_cuda import DecoderSplattingCUDACfg
from torch import nn
from pathlib import Path
from safetensors.torch import load_file
from .anysplat import AnySplat

MODELS = {
    "anysplat": AnySplat,
}

EncoderCfg = Union[EncoderAnySplatCfg]
DecoderCfg = DecoderSplattingCUDACfg


# hard code for now
def load_compatible_pretrained_weights(model: nn.Module, source: str) -> None:
    source_path = Path(source).expanduser().resolve()
    weights_path = source_path / "model.safetensors" if source_path.is_dir() else source_path
    if not weights_path.is_file():
        raise FileNotFoundError(f"AnySplat pretrained weights were not found: {weights_path}")

    source_state = load_file(weights_path, device="cpu")
    target_state = model.state_dict()
    compatible = {
        key: value
        for key, value in source_state.items()
        if key in target_state and target_state[key].shape == value.shape
    }
    skipped = sorted(set(source_state) - set(compatible))
    result = model.load_state_dict(compatible, strict=False, assign=True)
    non_aggregator_missing = [
        key for key in result.missing_keys if not key.startswith("encoder.aggregator.")
    ]
    if non_aggregator_missing:
        preview = ", ".join(non_aggregator_missing[:8])
        raise RuntimeError(
            "Pretrained initialization missed non-aggregator parameters: " + preview
        )
    print(
        "Loaded compatible AnySplat weights: "
        f"{len(compatible)} tensors, skipped {len(skipped)} architecture-specific tensors"
    )


def get_model(encoder_cfg: EncoderCfg, decoder_cfg: DecoderCfg) -> nn.Module:
    model = MODELS['anysplat'](encoder_cfg, decoder_cfg)
    if encoder_cfg.pretrained_weights:
        load_compatible_pretrained_weights(model, encoder_cfg.pretrained_weights)
    return model
