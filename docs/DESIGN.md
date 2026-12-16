# Tesseract 3D Studio: design

## Visão

Programa instalado no PC (Windows) que gera modelos 3D a partir de imagens, como a Tripo 3D, mas
rodando 100% local e sem limite de uso. Serve para impressão 3D e para jogos, do ultra realista ao
low poly.

## O que foi combinado

- **Vários motores de geração** à escolha, baixados pelo próprio programa (gerenciador de modelos).
- **Onde roda:** placa de vídeo (GPU + VRAM), processador (CPU + RAM) ou os dois juntos
  (partes do modelo esperam na RAM e sobem para a placa quando precisam).
- **Ajustes de parâmetros** por motor, a partir de predefinições.
- **Entradas:** imagem única; várias imagens (vistas de ângulos diferentes); uma imagem que já traz
  as vistas (folha de referência / blueprint), que o programa recorta.
- **Tipos de malha na saída:** triângulos originais, low poly, quads, voxel e low poly estilizado.
- **Espectro de estilo:** do ultra realista ao low poly.
- **Saídas:** impressão 3D (STL/3MF, malha fechada, em milímetros) e jogos (GLB/OBJ).
- **Lote e automação:** várias imagens, pastas, grupos de vistas, folhas de referência, PDF e GIF,
  pela interface e por comando de terminal.

## Decisões de construção

- **Desktop em Python + interface web numa janela nativa.** Backend FastAPI; interface React +
  three.js; janela via pywebview (WebView2, já presente no Windows 11). A mesma interface abre no
  navegador para desenvolvimento.
- **Motores num processo separado (worker).** Isola travamentos, libera VRAM ao trocar de motor e
  permite cancelar. No futuro, cada motor pode ter o próprio ambiente Python.
- **Tratado como se fosse distribuído:** nenhum modelo vem embutido; cada um mostra a licença e é
  baixado pelo usuário.
- **Sem compilação de CUDA na Etapa 1:** só motores em PyTorch puro (a máquina de desenvolvimento
  não tem nvcc/MSVC).
- **Dados numa pasta própria** (`data/` em desenvolvimento, configurável por `TESSERACT3D_HOME`):
  modelos, envios, trabalhos e lotes. Nada é gravado em AppData.

## Arquitetura

```
Janela (pywebview) ─► Interface React + three.js
                         │  HTTP + eventos (127.0.0.1)
                      API FastAPI ─► Fila de trabalhos ─► Worker (processo separado)
                         │                                 └─ motores: Hunyuan3D-2 mini / multivista, TripoSR
                         └─ Pós-processamento (CPU): limpeza, low poly, quads, voxel, estilizado, impressão
CLI (tesseract3d batch …) ─► mesma fila, mesmos motores
```

## Motores da Etapa 1

| Motor | Entrada | Onde roda | Cor | Licença |
|---|---|---|---|---|
| Hunyuan3D-2 mini Turbo | imagem única | GPU, GPU + RAM, CPU (lento) | não (só forma) | Tencent Hunyuan Community (não vale na UE, Reino Unido e Coreia do Sul) |
| Hunyuan3D-2 multivista Turbo | 2 a 4 vistas | GPU, GPU + RAM | não (só forma) | idem |
| TripoSR | imagem única | GPU, CPU | sim (cor por vértice) | MIT |

## Fluxo

```
imagem(ns) → remove o fundo → motor → malha bruta → variantes de pós-processamento → exportação
```

- A malha bruta é normalizada: maior dimensão = 1, centralizada, base no chão, Y para cima.
- Trocar o tipo de malha cria uma **variante** a partir da malha bruta, sem gerar de novo.
- Impressão: gira para Z para cima, escala para a altura pedida em mm, põe na mesa e fecha a malha.

## Predefinições

| Predefinição | Malha | Uso |
|---|---|---|
| Ultra realista / impressão | densa, só limpeza | impressão, render |
| Jogo realista | ~25 mil polígonos em quads | PC/console |
| Jogo mobile | ~4 mil triângulos | celular |
| Low poly estilizado | ~800 faces, cores chapadas | jogos estilizados |
| Voxel | blocos | jogos de blocos |

## Lote

- Arquivo de imagem → 1 modelo.
- Pasta (ou grupo) com vistas nomeadas (frente/esquerda/costas/direita, ou front/left/back/right)
  → 1 modelo multivista.
- PDF → cada página vira uma imagem (ou uma folha de vistas).
- GIF → cada quadro vira um modelo, ou um GIF girando vira as vistas de um único modelo.
- Resultados exportados automaticamente numa pasta, nos formatos escolhidos.
- Terminal: `tesseract3d batch <entradas…> --engine … --preset … --formats glb,stl --out <pasta>`.

## Etapas

1. **Fundação (esta):** app desktop, gerenciador de modelos, 3 motores, 3 modos de entrada, tipos
   de malha, impressão, exportação, histórico, lote e CLI.
2. **Textura de verdade:** UV + "bake" de cor e normal map da malha densa na leve, PBR, LODs, FBX.
3. **Texto → 3D e estilos:** gerar a imagem localmente antes; blueprint de traço → render.
4. **Mais motores:** TRELLIS, TripoSG, Hunyuan3D 2.1 (PBR)… exige compilador CUDA ou ambiente por motor.
5. **Fotogrametria** (muitas fotos de um objeto real) e pasta monitorada.
6. **Instalador para Windows** e atualizações.

## Limites conhecidos

- A IA não respeita medidas exatas; peças com encaixe precisam de ajuste em CAD.
- Na Etapa 1, o Hunyuan gera só a forma (sem cor); o TripoSR gera cor por vértice.
- Quads automáticos seguem a forma, não as articulações de personagens.
- CPU só nos motores que suportam, e bem mais lento.
- Com uma imagem só, a IA inventa os lados que não vê; várias vistas melhoram muito.
