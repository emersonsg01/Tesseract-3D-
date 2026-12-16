# Reescrito pelo Tesseract 3D Studio em 2026-12-15: o SparseTensor guarda feats e coords direto em
# tensores do PyTorch. O original embrulhava um SparseConvTensor do spconv ou um SparseTensor do
# torchsparse; a interface usada pelos modelos (replace, layout, operações, cache espacial) é a mesma.
from typing import *
import torch
from . import DEBUG

__all__ = [
    'SparseTensor',
    'sparse_batch_broadcast',
    'sparse_batch_op',
    'sparse_cat',
    'sparse_unbind',
]


def _layout(coords: torch.Tensor, batch_size: int) -> List[slice]:
    seq_len = torch.bincount(coords[:, 0].long(), minlength=batch_size).tolist()
    layout, start = [], 0
    for n in seq_len:
        layout.append(slice(start, start + n))
        start += n
    return layout


class SparseTensor:
    """
    feats: [T, ...]; coords: [T, 4] int32 (lote, x, y, z). Os elementos de um mesmo lote ficam juntos.
    """

    def __init__(self, feats: torch.Tensor, coords: torch.Tensor, shape: Optional[torch.Size] = None,
                 layout: Optional[List[slice]] = None, scale=(1, 1, 1), spatial_cache=None):
        self.feats = feats
        self.coords = coords
        if shape is None:
            batch = int(coords[:, 0].max()) + 1 if coords.shape[0] else 0
            shape = torch.Size([batch, *feats.shape[1:]])
        self._shape = torch.Size(shape)
        self._layout = layout if layout is not None else _layout(coords, self._shape[0])
        self._scale = scale
        self._spatial_cache = {} if spatial_cache is None else spatial_cache
        if DEBUG:
            assert feats.shape[0] == coords.shape[0], f"feats {feats.shape} e coords {coords.shape}"
            for i, part in enumerate(self._layout):
                assert torch.all(coords[part, 0] == i), f"o lote {i} não está contíguo"

    @property
    def shape(self) -> torch.Size:
        return self._shape

    def dim(self) -> int:
        return len(self.shape)

    @property
    def layout(self) -> List[slice]:
        return self._layout

    @property
    def dtype(self):
        return self.feats.dtype

    @property
    def device(self):
        return self.feats.device

    def to(self, *args, **kwargs) -> 'SparseTensor':
        device = dtype = None
        if len(args) == 2:
            device, dtype = args
        elif len(args) == 1:
            if isinstance(args[0], torch.dtype):
                dtype = args[0]
            else:
                device = args[0]
        dtype = kwargs.get('dtype', dtype)
        device = kwargs.get('device', device)
        return self.replace(self.feats.to(device=device, dtype=dtype), self.coords.to(device=device))

    def type(self, dtype) -> 'SparseTensor':
        return self.replace(self.feats.type(dtype))

    def cpu(self) -> 'SparseTensor':
        return self.replace(self.feats.cpu(), self.coords.cpu())

    def cuda(self) -> 'SparseTensor':
        return self.replace(self.feats.cuda(), self.coords.cuda())

    def half(self) -> 'SparseTensor':
        return self.replace(self.feats.half())

    def float(self) -> 'SparseTensor':
        return self.replace(self.feats.float())

    def detach(self) -> 'SparseTensor':
        return self.replace(self.feats.detach(), self.coords.detach())

    def reshape(self, *shape) -> 'SparseTensor':
        return self.replace(self.feats.reshape(self.feats.shape[0], *shape))

    def unbind(self, dim: int) -> List['SparseTensor']:
        return sparse_unbind(self, dim)

    def replace(self, feats: torch.Tensor, coords: Optional[torch.Tensor] = None) -> 'SparseTensor':
        new_shape = torch.Size([self.shape[0], *feats.shape[1:]])
        return SparseTensor(
            feats, self.coords if coords is None else coords, shape=new_shape, layout=self.layout,
            scale=self._scale, spatial_cache=self._spatial_cache,
        )

    @staticmethod
    def full(aabb, dim, value, dtype=torch.float32, device=None) -> 'SparseTensor':
        N, C = dim
        x = torch.arange(aabb[0], aabb[3] + 1)
        y = torch.arange(aabb[1], aabb[4] + 1)
        z = torch.arange(aabb[2], aabb[5] + 1)
        coords = torch.stack(torch.meshgrid(x, y, z, indexing='ij'), dim=-1).reshape(-1, 3)
        coords = torch.cat([
            torch.arange(N).view(-1, 1).repeat(1, coords.shape[0]).view(-1, 1),
            coords.repeat(N, 1),
        ], dim=1).to(dtype=torch.int32, device=device)
        feats = torch.full((coords.shape[0], C), value, dtype=dtype, device=device)
        return SparseTensor(feats=feats, coords=coords)

    def __neg__(self) -> 'SparseTensor':
        return self.replace(-self.feats)

    def __elemwise__(self, other: Union[torch.Tensor, 'SparseTensor'], op: callable) -> 'SparseTensor':
        if isinstance(other, torch.Tensor):
            try:
                other = torch.broadcast_to(other, self.shape)
                other = sparse_batch_broadcast(self, other)
            except:
                pass
        if isinstance(other, SparseTensor):
            other = other.feats
        # O original tentava juntar os caches espaciais aqui, mas testava `other` depois de trocá-lo por
        # other.feats, então nunca juntava: o resultado fica com o cache de self, como aqui.
        return self.replace(op(self.feats, other))

    def __add__(self, other):
        return self.__elemwise__(other, torch.add)

    def __radd__(self, other):
        return self.__elemwise__(other, torch.add)

    def __sub__(self, other):
        return self.__elemwise__(other, torch.sub)

    def __rsub__(self, other):
        return self.__elemwise__(other, lambda x, y: torch.sub(y, x))

    def __mul__(self, other):
        return self.__elemwise__(other, torch.mul)

    def __rmul__(self, other):
        return self.__elemwise__(other, torch.mul)

    def __truediv__(self, other):
        return self.__elemwise__(other, torch.div)

    def __rtruediv__(self, other):
        return self.__elemwise__(other, lambda x, y: torch.div(y, x))

    def __getitem__(self, idx):
        if isinstance(idx, int):
            idx = [idx]
        elif isinstance(idx, slice):
            idx = range(*idx.indices(self.shape[0]))
        elif isinstance(idx, torch.Tensor):
            if idx.dtype == torch.bool:
                assert idx.shape == (self.shape[0],), f"Invalid index shape: {idx.shape}"
                idx = idx.nonzero().squeeze(1)
            elif idx.dtype in [torch.int32, torch.int64]:
                assert len(idx.shape) == 1, f"Invalid index shape: {idx.shape}"
            else:
                raise ValueError(f"Unknown index type: {idx.dtype}")
        else:
            raise ValueError(f"Unknown index type: {type(idx)}")
        coords, feats = [], []
        for new_idx, old_idx in enumerate(idx):
            coords.append(self.coords[self.layout[old_idx]].clone())
            coords[-1][:, 0] = new_idx
            feats.append(self.feats[self.layout[old_idx]])
        return SparseTensor(feats=torch.cat(feats, dim=0).contiguous(), coords=torch.cat(coords, dim=0).contiguous())

    def register_spatial_cache(self, key, value) -> None:
        """Guarda qualquer coisa ligada à escala atual (a partição em janelas, por exemplo)."""
        scale_key = str(self._scale)
        if scale_key not in self._spatial_cache:
            self._spatial_cache[scale_key] = {}
        self._spatial_cache[scale_key][key] = value

    def get_spatial_cache(self, key=None):
        cur_scale_cache = self._spatial_cache.get(str(self._scale), {})
        if key is None:
            return cur_scale_cache
        return cur_scale_cache.get(key, None)


def sparse_batch_broadcast(input: SparseTensor, other: torch.Tensor) -> torch.Tensor:
    """Repete o valor de cada lote (other[k]) em todos os elementos desse lote."""
    broadcasted = torch.zeros_like(input.feats)
    for k in range(input.shape[0]):
        broadcasted[input.layout[k]] = other[k]
    return broadcasted


def sparse_batch_op(input: SparseTensor, other: torch.Tensor, op: callable = torch.add) -> SparseTensor:
    return input.replace(op(input.feats, sparse_batch_broadcast(input, other)))


def sparse_cat(inputs: List[SparseTensor], dim: int = 0) -> SparseTensor:
    if dim == 0:
        start = 0
        coords = []
        for input in inputs:
            coords.append(input.coords.clone())
            coords[-1][:, 0] += start
            start += input.shape[0]
        coords = torch.cat(coords, dim=0)
        feats = torch.cat([input.feats for input in inputs], dim=0)
        return SparseTensor(coords=coords, feats=feats)
    feats = torch.cat([input.feats for input in inputs], dim=dim)
    return inputs[0].replace(feats)


def sparse_unbind(input: SparseTensor, dim: int) -> List[SparseTensor]:
    if dim == 0:
        return [input[i] for i in range(input.shape[0])]
    feats = input.feats.unbind(dim)
    return [input.replace(f) for f in feats]
