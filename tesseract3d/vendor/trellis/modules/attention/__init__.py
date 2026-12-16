# Modificado (Tesseract 3D Studio, 2026-12-15): atenção sempre pela scaled_dot_product_attention do
# PyTorch. O original lia ATTN_BACKEND e escolhia entre flash-attn, xformers, sdpa e naive.
BACKEND = 'sdpa'
DEBUG = False

from .full_attn import *
from .modules import *
