# trellis (TRELLIS, cópia do código de inferência em PyTorch puro)

Origem: https://github.com/microsoft/TRELLIS, pasta `trellis`, commit em `UPSTREAM_COMMIT`. Licença MIT
em `LICENSE`. A pasta `representations/mesh/flexicubes` vem de https://github.com/MaxtirError/FlexiCubes
(commit 815e075a2a400d06c48d94c347674344ed6ae5c5), licença Apache 2.0 em `flexicubes/LICENSE.txt`.

O original precisa de extensões CUDA compiladas (spconv ou torchsparse, flash-attn ou xformers, kaolin,
diff-gaussian-rasterization, nvdiffrast) que não instalam no Windows sem compilador. Esta cópia troca cada
uma por PyTorch puro e roda com o PyTorch do programa.

## Fora da cópia

Pipelines, treino, conjuntos de dados, renderizadores, o decodificador de campo de radiância
(`slat_dec_rf`), as variantes Elastic (só servem para treino), o codificador do VAE e os utilitários de
pós-processamento e exportação. O programa faz a própria exportação.

## Trocado por PyTorch puro

- `modules/sparse/basic.py`: o `SparseTensor` guarda as coordenadas e as características em tensores comuns,
  sem o backend spconv/torchsparse. A disposição dos lotes vem de um `bincount`.
- `modules/sparse/conv.py` (novo): convolução 3D esparsa com passo 1 (`SparseConv3d`). A tabela de vizinhos
  sai de uma busca ordenada nas coordenadas e fica no cache espacial do tensor. Cada bloco de voxels vira uma
  multiplicação de matrizes. Os pesos ficam no formato do spconv (`[saída, k, k, k, entrada]`). Passo maior
  que 1 e convolução inversa não são usados pelos modelos de inferência e dão erro.
- `modules/sparse/attention/full_attn.py` e `windowed_attn.py`: atenção com o
  `scaled_dot_product_attention` do PyTorch, lote por lote e janela por janela (janelas agrupadas por
  tamanho, com máscara), em vez do flash-attn/xformers com sequências de tamanho variável.
- `modules/sparse/attention/serialized_attn.py`: só o necessário para importar; os modelos usados não
  serializam a atenção.
- `modules/attention/__init__.py` e `modules/sparse/__init__.py`: backend fixo em `sdpa`, sem ler
  variáveis de ambiente.
- `representations/mesh/cube2mesh.py`: sem `easydict`. A extração da malha roda só nos cubos em volta da
  superfície (busca ordenada dos cantos), não na grade densa de 256³; o caminho denso do original continua
  em `dense()`, para comparar nos testes.
- `representations/mesh/flexicubes/flexicubes.py`: sem o `kaolin` (a verificação de tensores é local) e
  com o parâmetro `cube_pos`, que aceita só os cubos ocupados.
- `representations/gaussian.py` (novo): a classe `Gaussian` do original sem o rasterizador nem a gravação em
  `.ply`; só guarda os campos que o decodificador escreve e as ativações que os leem.

## Outras mudanças

- `__init__.py`, `representations/__init__.py` e `models/structured_latent_vae/__init__.py`: importam só o
  que o programa usa.
- `models/__init__.py`: no lugar do `from_pretrained` (que baixaria do Hugging Face), `from_local` lê o
  `.json` e o `.safetensors` locais e só aceita as cinco classes esperadas.
- `models/structured_latent_flow.py`, `decoder_mesh.py` e `decoder_gs.py`: sem as variantes Elastic. O
  `decoder_gs.py` importa a `Gaussian` local.
- O adaptador `tesseract3d/engines/trellis.py` faz o que os pipelines do original faziam: prepara as fotos,
  lê o DINOv2 pelo `transformers` e amostra os dois fluxos com guia. A cor da malha sai das Gaussianas.
