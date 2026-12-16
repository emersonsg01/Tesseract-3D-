# Modificado pelo Tesseract 3D Studio em 2026-12-15: __call__ extrai a malha só dos cubos ocupados
# (o original montava grades densas na placa); o caminho original ficou em dense(), com as grades
# montadas na hora e sem somar o viés do sdf em cima das features recebidas; sem o easydict.
import torch
from ...modules.sparse import SparseTensor
from .utils_cube import *
from .flexicubes.flexicubes import FlexiCubes


class MeshExtractResult:
    def __init__(self,
        vertices,
        faces,
        vertex_attrs=None,
        res=64
    ):
        self.vertices = vertices
        self.faces = faces.long()
        self.vertex_attrs = vertex_attrs
        self.face_normal = self.comput_face_normals(vertices, faces)
        self.res = res
        self.success = (vertices.shape[0] != 0 and faces.shape[0] != 0)

        # training only
        self.tsdf_v = None
        self.tsdf_s = None
        self.reg_loss = None
        
    def comput_face_normals(self, verts, faces):
        i0 = faces[..., 0].long()
        i1 = faces[..., 1].long()
        i2 = faces[..., 2].long()

        v0 = verts[i0, :]
        v1 = verts[i1, :]
        v2 = verts[i2, :]
        face_normals = torch.cross(v1 - v0, v2 - v0, dim=-1)
        face_normals = torch.nn.functional.normalize(face_normals, dim=1)
        # print(face_normals.min(), face_normals.max(), face_normals.shape)
        return face_normals[:, None, :].repeat(1, 3, 1)
                
    def comput_v_normals(self, verts, faces):
        i0 = faces[..., 0].long()
        i1 = faces[..., 1].long()
        i2 = faces[..., 2].long()

        v0 = verts[i0, :]
        v1 = verts[i1, :]
        v2 = verts[i2, :]
        face_normals = torch.cross(v1 - v0, v2 - v0, dim=-1)
        v_normals = torch.zeros_like(verts)
        v_normals.scatter_add_(0, i0[..., None].repeat(1, 3), face_normals)
        v_normals.scatter_add_(0, i1[..., None].repeat(1, 3), face_normals)
        v_normals.scatter_add_(0, i2[..., None].repeat(1, 3), face_normals)

        v_normals = torch.nn.functional.normalize(v_normals, dim=1)
        return v_normals   


class SparseFeatures2Mesh:
    def __init__(self, device="cuda", res=64, use_color=True):
        '''
        a model to generate a mesh from sparse features structures using flexicube
        '''
        super().__init__()
        self.device=device
        self.res = res
        self._extractors = {}  # FlexiCubes por dispositivo, criado no primeiro uso
        self.sdf_bias = -1.0 / res
        self.use_color = use_color
        self._calc_layout()

    def _extractor(self, device):
        key = str(device)
        if key not in self._extractors:
            self._extractors[key] = FlexiCubes(device=device)
        return self._extractors[key]
    
    def _calc_layout(self):
        LAYOUTS = {
            'sdf': {'shape': (8, 1), 'size': 8},
            'deform': {'shape': (8, 3), 'size': 8 * 3},
            'weights': {'shape': (21,), 'size': 21}
        }
        if self.use_color:
            '''
            6 channel color including normal map
            '''
            LAYOUTS['color'] = {'shape': (8, 6,), 'size': 8 * 6}
        self.layouts = LAYOUTS  # o original usava EasyDict; só há acesso por chave
        start = 0
        for k, v in self.layouts.items():
            v['range'] = (start, start + v['size'])
            start += v['size']
        self.feats_channels = start
        
    def get_layout(self, feats : torch.Tensor, name : str):
        if name not in self.layouts:
            return None
        return feats[:, self.layouts[name]['range'][0]:self.layouts[name]['range'][1]].reshape(-1, *self.layouts[name]['shape'])
    
    def __call__(self, cubefeats : SparseTensor, training=False):
        """
        Malha dos cubos ocupados (Tesseract 3D Studio). Dá a mesma malha que dense(), sem montar as grades
        cheias de (res + 1)³ vértices e res³ cubos (em 256, passavam de 4 GB na placa de vídeo).

        Só os cubos que tocam um vértice com sdf < 0 podem ter superfície; os vértices fora da casca
        ocupada ficam com o valor inicial da grade densa (sdf 1, sem deformação, cor 0) e os cubos fora
        dela, com pesos 0, como em dense().
        """
        assert not training, "a extração esparsa é só para inferência"
        device = cubefeats.feats.device
        res, R = self.res, self.res + 1
        coords = cubefeats.coords[:, 1:].long()
        feats = cubefeats.feats
        sdf, deform, color, weights = [self.get_layout(feats, name) for name in ['sdf', 'deform', 'color', 'weights']]
        sdf = sdf + self.sdf_bias
        v_attrs = [sdf, deform, color] if self.use_color else [sdf, deform]
        v_pos, v_attrs, _ = sparse_cube2verts(coords, torch.cat(v_attrs, dim=-1), training=False)
        v_pos = v_pos.long()
        v_key = (v_pos[:, 0] * R + v_pos[:, 1]) * R + v_pos[:, 2]  # crescente: unique(dim=0) ordena as linhas
        corners = cube_corners.to(device).long()

        inside = v_pos[v_attrs[:, 0] < 0]
        cand = (inside[:, None, :] - corners[None]).reshape(-1, 3)
        cand = torch.unique(cand[((cand >= 0) & (cand < res)).all(dim=1)], dim=0)
        corner_key = ((cand[:, None, :] + corners[None]) * torch.tensor([R * R, R, 1], device=device)).sum(-1).reshape(-1)

        found_at = torch.searchsorted(v_key, corner_key).clamp(max=len(v_key) - 1)
        found = v_key[found_at] == corner_key
        new_key = torch.unique(corner_key[~found])
        cube_idx = torch.where(found, found_at, len(v_key) + torch.searchsorted(new_key, corner_key)).reshape(-1, 8)
        all_key = torch.cat([v_key, new_key])
        positions = torch.stack([all_key // (R * R), (all_key // R) % R, all_key % R], dim=1)
        default = torch.zeros(len(new_key), v_attrs.shape[1], device=device, dtype=v_attrs.dtype)
        default[:, 0] = 1  # initial outside sdf value, como em get_dense_attrs
        attrs = torch.cat([v_attrs, default])

        active_key = (coords[:, 0] * res + coords[:, 1]) * res + coords[:, 2]
        cand_key = (cand[:, 0] * res + cand[:, 1]) * res + cand[:, 2]
        active_sorted, active_order = active_key.sort()
        hit_at = torch.searchsorted(active_sorted, cand_key).clamp(max=len(active_sorted) - 1)
        hit = active_sorted[hit_at] == cand_key
        cube_weights = torch.zeros(len(cand), weights.shape[1], device=device, dtype=torch.float32)
        cube_weights[hit] = weights[active_order[hit_at[hit]]].float()

        x_nx3 = get_defomed_verts(positions, attrs[:, 1:4], res)
        vertices, faces, _, colors = self._extractor(device)(
            voxelgrid_vertices=x_nx3,
            scalar_field=attrs[:, 0],
            cube_idx=cube_idx,
            resolution=res,
            beta=cube_weights[:, :12],
            alpha=cube_weights[:, 12:20],
            gamma_f=cube_weights[:, 20],
            voxelgrid_colors=attrs[:, 4:] if self.use_color else None,
            training=False,
            cube_pos=cand)
        return MeshExtractResult(vertices=vertices, faces=faces, vertex_attrs=colors, res=res)

    def dense(self, cubefeats : SparseTensor, training=False):
        """
        Generates a mesh based on the specified sparse voxel structures.
        Args:
            cube_attrs [Nx21] : Sparse Tensor attrs about cube weights
            verts_attrs [Nx10] : [0:1] SDF [1:4] deform [4:7] color [7:10] normal 
        Returns:
            return the success tag and ni you loss, 
        """
        # add sdf bias to verts_attrs
        coords = cubefeats.coords[:, 1:]
        feats = cubefeats.feats
        
        sdf, deform, color, weights = [self.get_layout(feats, name) for name in ['sdf', 'deform', 'color', 'weights']]
        sdf = sdf + self.sdf_bias
        v_attrs = [sdf, deform, color] if self.use_color else [sdf, deform]
        v_pos, v_attrs, reg_loss = sparse_cube2verts(coords, torch.cat(v_attrs, dim=-1), training=training)
        v_attrs_d = get_dense_attrs(v_pos, v_attrs, res=self.res+1, sdf_init=True)
        weights_d = get_dense_attrs(coords, weights, res=self.res, sdf_init=False)
        self.reg_v, self.reg_c = construct_dense_grid(self.res, feats.device)
        self.mesh_extractor = self._extractor(feats.device)
        if self.use_color:
            sdf_d, deform_d, colors_d = v_attrs_d[..., 0], v_attrs_d[..., 1:4], v_attrs_d[..., 4:]
        else:
            sdf_d, deform_d = v_attrs_d[..., 0], v_attrs_d[..., 1:4]
            colors_d = None
            
        x_nx3 = get_defomed_verts(self.reg_v, deform_d, self.res)
        
        vertices, faces, L_dev, colors = self.mesh_extractor(
            voxelgrid_vertices=x_nx3,
            scalar_field=sdf_d,
            cube_idx=self.reg_c,
            resolution=self.res,
            beta=weights_d[:, :12],
            alpha=weights_d[:, 12:20],
            gamma_f=weights_d[:, 20],
            voxelgrid_colors=colors_d,
            training=training)
        
        mesh = MeshExtractResult(vertices=vertices, faces=faces, vertex_attrs=colors, res=self.res)
        if training:
            if mesh.success:
                reg_loss += L_dev.mean() * 0.5
            reg_loss += (weights[:,:20]).abs().mean() * 0.2
            mesh.reg_loss = reg_loss
            mesh.tsdf_v = get_defomed_verts(v_pos, v_attrs[:, 1:4], self.res)
            mesh.tsdf_s = v_attrs[:, 0]
        return mesh
