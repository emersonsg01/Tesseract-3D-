"""Fábrica de leitores do UniCeption, só com os que o MapAnything usa (DINOv2 e as representações densas e
globais). Os outros (CroCo, DINOv3, RADIO, Cosmos...) ficaram de fora do Tesseract 3D Studio."""

from tesseract3d.vendor.uniception.models.encoders.base import (
    EncoderGlobalRepInput,
    EncoderInput,
    UniCeptionEncoderBase,
    UniCeptionViTEncoderBase,
    ViTEncoderInput,
    ViTEncoderNonImageInput,
    ViTEncoderOutput,
)
from tesseract3d.vendor.uniception.models.encoders.dense_rep_encoder import DenseRepresentationEncoder
from tesseract3d.vendor.uniception.models.encoders.dinov2 import DINOv2Encoder, DINOv2IntermediateFeatureReturner
from tesseract3d.vendor.uniception.models.encoders.global_rep_encoder import GlobalRepresentationEncoder
from tesseract3d.vendor.uniception.models.encoders.patch_embedder import PatchEmbedder

ENCODER_CONFIGS = {
    "dense_rep_encoder": {"class": DenseRepresentationEncoder},
    "dinov2": {"class": DINOv2Encoder, "intermediate_feature_returner_class": DINOv2IntermediateFeatureReturner},
    "global_rep_encoder": {"class": GlobalRepresentationEncoder},
    "patch_embedder": {"class": PatchEmbedder},
}


def encoder_factory(encoder_str: str, **kwargs) -> UniCeptionEncoderBase:
    if encoder_str not in ENCODER_CONFIGS:
        raise ValueError(f"Leitor não incluído no Tesseract 3D Studio: {encoder_str}")
    return ENCODER_CONFIGS[encoder_str]["class"](**kwargs)


def feature_returner_encoder_factory(encoder_str: str, **kwargs) -> UniCeptionEncoderBase:
    if "intermediate_feature_returner_class" not in ENCODER_CONFIGS.get(encoder_str, {}):
        raise ValueError(f"Leitor não incluído no Tesseract 3D Studio: {encoder_str}")
    return ENCODER_CONFIGS[encoder_str]["intermediate_feature_returner_class"](**kwargs)


__all__ = [
    "encoder_factory", "feature_returner_encoder_factory", "UniCeptionEncoderBase", "UniCeptionViTEncoderBase",
    "EncoderInput", "EncoderGlobalRepInput", "ViTEncoderInput", "ViTEncoderNonImageInput", "ViTEncoderOutput",
]
