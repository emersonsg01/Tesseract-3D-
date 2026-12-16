# Modificado (Tesseract 3D Studio, 2026-12-15): tudo em PyTorch puro. O original escolhia spconv ou
# torchsparse e flash-attn ou xformers por variáveis de ambiente e importava os módulos sob demanda.
DEBUG = False

from .basic import *
from .norm import *
from .nonlinearity import *
from .linear import *
from .attention import *
from .conv import *
from .spatial import *
from . import transformer
