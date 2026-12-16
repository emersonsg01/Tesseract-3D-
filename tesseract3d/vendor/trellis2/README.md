# trellis2 (TRELLIS.2, partes da inferência em PyTorch puro)

Origem: https://github.com/microsoft/TRELLIS.2, commit em `UPSTREAM_COMMIT`. Licença MIT em `LICENSE`.
Usado pelo motor BLIP-3D, que treinou os próprios fluxos sobre os decodificadores do TRELLIS.2-4B.

O original precisa de extensões CUDA compiladas (FlexGEMM, o-voxel, CuMesh, flash-attn ou xformers) que não
instalam no Windows sem compilador. Esta cópia troca cada uma por PyTorch puro e roda com o PyTorch do programa.

## O que está aqui

- `flows.py`: os dois fluxos (`SparseStructureFlowModel`, denso, e `SLatFlowModel`, esparso), os blocos com
  modulação compartilhada, RoPE 3D e normalização RMS de q e k, e o amostrador de Euler com guia num
  intervalo e "CFG rescale" (`FlowEulerGuidanceIntervalSampler`). A atenção é o
  `scaled_dot_product_attention` do PyTorch. O fluxo esparso trata um objeto por vez: os voxels viram uma
  sequência só, o que dá a mesma conta do original para um objeto.
- `decoders.py`: os decodificadores de forma (`FlexiDualGridVaeDecoder`) e de textura
  (`SparseUnetVaeDecoder`), com os blocos ConvNeXt e canal para espaço. A convolução submanifold é a de
  `vendor/trellis` (mesma conta da FlexGEMM: peso `[saída, x, y, z, entrada]`).
- `mesh.py`: a malha da grade dual flexível (de `o_voxel/convert/flexible_dual_grid.py`) e a leitura
  trilinear dos atributos nos vértices (a `grid_sample_3d` da FlexGEMM), com busca ordenada no lugar das
  tabelas de hash. A opção `orient` é nova: o original deixa as faces de cada eixo viradas para um lado fixo
  e a orientação para a limpeza da CuMesh; aqui cada aresta cruzada vira conforme a paridade dos cruzamentos
  nos raios dos três eixos que saem das suas pontas (paredes internas de objetos ocos ficam viradas para o
  buraco; uma linha em que a rede deixou de marcar um cruzamento não vota).

## Fora da cópia

Pipelines, treino, codificadores, o condicionamento por imagem (DINOv3), o caminho de 1024 voxels
(cascata), o preenchimento de furos e a simplificação da CuMesh e a exportação com textura UV. O programa
faz a própria limpeza e exportação.
