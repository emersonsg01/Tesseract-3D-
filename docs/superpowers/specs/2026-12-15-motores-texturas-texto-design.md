# Mais motores, texturas e entrada por texto — desenho

Aprovado pelo usuário em 15/12/2026 ("Sim, pode seguir"), junto com os downloads listados abaixo.

## Intenção

O usuário pediu mais motores de geração 3D, geradores de textura e mais opções. A máquina tem uma
RTX 3060 de 12 GB, 64 GB de RAM, Windows e nenhum compilador de C++/CUDA. Por isso, tudo o que
exigiria uma peça compilada usa código PyTorch/numpy escrito aqui.

## O que entra

| Item | Download (origem) | Licença |
|---|---|---|
| TripoSG (forma) | 8,0 GB — Hugging Face `VAST-AI/TripoSG`; código GitHub `VAST-AI-Research/TripoSG` @ fc5c409 | MIT |
| Hunyuan3D-2.1 (forma) | 8,0 GB — `tencent/Hunyuan3D-2.1` (dit-v2-1, vae-v2-1); código `Tencent-Hunyuan/Hunyuan3D-2.1` @ 82920d6 (só hy3dshape) | Tencent Hunyuan 2.1 Community (fora da UE, Reino Unido e Coreia do Sul) |
| Hunyuan3D-2 completo turbo (forma) | 5,3 GB — `tencent/Hunyuan3D-2` (dit-v2-0-turbo; o VAE turbo já existe) | Tencent Hunyuan 2.0 Community |
| Textura por projeção | nada | — |
| Pintura por IA: Hunyuan3D-Paint 2.0 turbo + remoção de luz | 11 GB — `tencent/Hunyuan3D-2` (paint-v2-0-turbo, delight-v2-0) | Tencent Hunyuan 2.0 Community |
| Texto → imagem: Z-Image-Turbo | 33 GB — `Tongyi-MAI/Z-Image-Turbo` | Apache 2.0 |

## O que o usuário vê

- **Motor:** a lista ganha TripoSG, Hunyuan3D-2.1 e Hunyuan3D-2 completo. A tela Modelos agrupa
  motores 3D, geradores de textura e texto → imagem, com licença e tamanho.
- **Entrada:** novo modo "Texto". A pessoa escreve, vê a imagem gerada, pode pedir outra e segue
  para o 3D. A API, o MCP e o lote também aceitam texto.
- **Ajustes → Textura:** Nenhuma, Projeção da foto ou Pintura por IA. Resolução de 1024, 2048 ou
  4096. Opção "tirar luz e sombra da foto" (só na pintura por IA).
- **Exportar:** GLB com a textura embutida; OBJ com MTL e PNG. STL e 3MF continuam só com a forma.

## Decisões técnicas (minhas)

1. **Campo de cor por trabalho.** A parte cara (projeção ou pintura) roda uma vez por trabalho e
   configuração de textura, no processo do motor. O resultado é uma nuvem de pontos coloridos sobre
   a superfície (`texture/<chave>.npz`). Cada variante transfere a cor desse campo para a própria
   malha no processo principal, sem PyTorch.
2. **Transferência:**
   - Low poly, quads e originais com até 200 mil faces ganham mapa UV (xatlas) e textura assada a
     partir do campo.
   - Malhas mais densas recebem cor por vértice, que nessa densidade guarda o detalhe.
   - Voxel e estilizado usam a cor por vértice da base, como já fazem hoje.
3. **Quads com UV:** o desdobramento é feito em triângulos. Cada par de triângulos que forma um
   quad volta a ser quad quando a diagonal não é uma costura.
4. **Rasterizador em PyTorch** com a mesma interface do `custom_rasterizer` do Hunyuan. Faz as
   mesmas contas de pixel, profundidade e baricêntricas com correção de perspectiva. Serve à pintura
   por IA e à visibilidade da projeção. O cozimento em UV no processo principal usa um rasterizador
   2D em numpy.
5. **Projeção:**
   - Câmera ortográfica alinhada pela caixa da silhueta.
   - Visibilidade pelo mapa de profundidade.
   - Várias vistas misturadas pelo ângulo da normal.
   - Pontos que nenhuma vista enxerga recebem a cor "atravessada" da vista mais alinhada.
   - A orientação de frente de cada motor fica no catálogo e é medida com uma imagem assimétrica.
6. **Pintura por IA:**
   - Roda numa cópia com 40 mil faces, girada para o referencial do Hunyuan.
   - Os modelos sobem para a placa só enquanto rodam (CPU offload).
   - A rede de pintura vem do `.safetensors` em meia precisão (3,7 GB), não do `.bin` (7,3 GB).
     Os dois trazem os mesmos 1.571 tensores.
7. **TripoSG e Hunyuan 2.1:** o código fica copiado em `tesseract3d/vendor/`, com a licença. A
   superfície sai do nosso extrator em blocos, no lugar do `diso` compilado do TripoSG. As
   resoluções vão até 2048 como nos outros motores.
8. **Texto → imagem:**
   - O Z-Image-Turbo roda no processo do motor como mais um modelo carregável.
   - Os pesos ficam na RAM e sobem por partes para caber nos 12 GB.
   - Um trabalho com `prompt` e sem imagens gera a imagem primeiro e salva em `inputs/front.png`.
9. **Remover um modelo** não apaga arquivos que outro modelo instalado também usa (por exemplo, o
   VAE turbo do Hunyuan 2.0).

## Fora do escopo

TRELLIS e TRELLIS.2, a textura PBR do Hunyuan 2.1, Stable Fast 3D e SPAR3D. Eles passam de 12 GB de
memória de vídeo ou dependem de peças compiladas difíceis de substituir.

## Acréscimo aprovado em 15/12/2026: várias vistas com cor

A pessoa pediu um motor que transforme várias fotos do mesmo objeto num modelo 3D com textura e cor, e
aprovou o download do TRELLIS (Microsoft, MIT; 4,05 GB com o DINOv2 com registradores, Apache 2.0).

- O TRELLIS entra como motor de forma com cor, para uma foto ou várias (frente, lados, costas). Com
  várias fotos, usa o modo em que cada passo da geração olha uma das fotos.
- Roda em PyTorch puro no Windows, sem compilador: atenção e convolução esparsa reescritas em PyTorch.
- A pintura por IA passa a usar todas as fotos: a IA pinta a partir da frente e as fotos reais entram por
  cima, onde cada uma vê a superfície.
- Fica fora: o TRELLIS.2, que pede 24 GB de vídeo.
