# Modificado pelo Tesseract 3D Studio: usa o marching cubes do scikit-image no lugar do
# torchmcubes (que exige compilação). Código original: TripoSR (MIT), Tripo AI & Stability AI.
from typing import Tuple, Optional

import numpy as np
import torch
import torch.nn as nn
from skimage.measure import marching_cubes as _sk_marching_cubes


class IsosurfaceHelper(nn.Module):
    points_range: Tuple[float, float] = (0, 1)

    @property
    def grid_vertices(self) -> torch.FloatTensor:
        raise NotImplementedError


class MarchingCubeHelper(IsosurfaceHelper):
    def __init__(self, resolution: int) -> None:
        super().__init__()
        self.resolution = resolution
        self._grid_vertices: Optional[torch.FloatTensor] = None

    @property
    def grid_vertices(self) -> torch.FloatTensor:
        if self._grid_vertices is None:
            # mantém os vértices na CPU para suportar resoluções grandes
            x, y, z = (
                torch.linspace(*self.points_range, self.resolution),
                torch.linspace(*self.points_range, self.resolution),
                torch.linspace(*self.points_range, self.resolution),
            )
            x, y, z = torch.meshgrid(x, y, z, indexing="ij")
            verts = torch.cat(
                [x.reshape(-1, 1), y.reshape(-1, 1), z.reshape(-1, 1)], dim=-1
            ).reshape(-1, 3)
            self._grid_vertices = verts
        return self._grid_vertices

    def forward(
        self,
        level: torch.FloatTensor,
    ) -> Tuple[torch.FloatTensor, torch.LongTensor]:
        device = level.device
        # valores positivos = dentro do objeto
        volume = (-level.view(self.resolution, self.resolution, self.resolution)).detach().float().cpu().numpy()
        vmin, vmax = float(volume.min()), float(volume.max())
        if not (vmin < 0.0 < vmax):
            raise RuntimeError("A superfície não foi encontrada (o objeto ficou vazio ou cheio).")
        # índices (i, j, k) = (x, y, z) da grade; 'descent' deixa as normais para fora
        verts, faces, _normals, _values = _sk_marching_cubes(volume, level=0.0, gradient_direction="descent")
        v_pos = torch.from_numpy(np.ascontiguousarray(verts, dtype=np.float32))
        t_pos_idx = torch.from_numpy(np.ascontiguousarray(faces, dtype=np.int64))
        v_pos = v_pos / (self.resolution - 1.0)
        return v_pos.to(device), t_pos_idx.to(device)
