# Novo (Tesseract 3D Studio, 2026-12-15): só a parte do Gaussian do original que a geração usa, os
# parâmetros que o decodificador preenche e as ativações (get_xyz, get_opacity, get_scaling,
# get_rotation, get_features), com as mesmas contas. O original também renderizava e salvava .ply,
# com extensões CUDA (diff-gaussian-rasterization) e utils3d.
import math

import torch
import torch.nn.functional as F


class Gaussian:
    def __init__(
            self,
            aabb: list,
            sh_degree: int = 0,
            mininum_kernel_size: float = 0.0,
            scaling_bias: float = 0.01,
            opacity_bias: float = 0.1,
            scaling_activation: str = "exp",
            device=None,
        ):
        self.aabb = torch.tensor(aabb, dtype=torch.float32)
        self.sh_degree = sh_degree
        self.mininum_kernel_size = mininum_kernel_size
        self.scaling_activation_type = scaling_activation
        if scaling_activation == "exp":
            self.scaling_activation = torch.exp
            self.scale_bias = math.log(scaling_bias)
        elif scaling_activation == "softplus":
            self.scaling_activation = F.softplus
            self.scale_bias = scaling_bias + math.log(-math.expm1(-scaling_bias))  # inversa do softplus
        else:
            raise ValueError(f"Ativação de escala desconhecida: {scaling_activation}")
        self.opacity_bias = math.log(opacity_bias / (1 - opacity_bias))  # inversa da sigmoide
        self._xyz = None
        self._features_dc = None
        self._features_rest = None
        self._scaling = None
        self._rotation = None
        self._opacity = None

    @property
    def get_scaling(self):
        scales = self.scaling_activation(self._scaling + self.scale_bias)
        scales = torch.square(scales) + self.mininum_kernel_size ** 2
        return torch.sqrt(scales)

    @property
    def get_rotation(self):
        bias = torch.tensor([1.0, 0.0, 0.0, 0.0], device=self._rotation.device, dtype=self._rotation.dtype)
        return F.normalize(self._rotation + bias[None, :])

    @property
    def get_xyz(self):
        aabb = self.aabb.to(self._xyz.device, self._xyz.dtype)
        return self._xyz * aabb[None, 3:] + aabb[None, :3]

    @property
    def get_features(self):
        if self._features_rest is not None:
            return torch.cat((self._features_dc, self._features_rest), dim=2)
        return self._features_dc

    @property
    def get_opacity(self):
        return torch.sigmoid(self._opacity + self.opacity_bias)
