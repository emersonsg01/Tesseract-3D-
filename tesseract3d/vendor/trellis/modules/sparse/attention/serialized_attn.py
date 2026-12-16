# Modificado pelo Tesseract 3D Studio em 2026-12-15: só a enumeração dos modos; a atenção serializada (extensão vox2seq) não é usada pelos modelos de imagem.
from enum import Enum

__all__ = ['SerializeMode', 'SerializeModes', 'sparse_serialized_scaled_dot_product_self_attention']


class SerializeMode(Enum):
    Z_ORDER = 0
    Z_ORDER_TRANSPOSED = 1
    HILBERT = 2
    HILBERT_TRANSPOSED = 3


SerializeModes = [
    SerializeMode.Z_ORDER,
    SerializeMode.Z_ORDER_TRANSPOSED,
    SerializeMode.HILBERT,
    SerializeMode.HILBERT_TRANSPOSED
]


def sparse_serialized_scaled_dot_product_self_attention(*args, **kwargs):
    raise NotImplementedError('A atenção serializada do TRELLIS não está nesta cópia.')
