# Tesseract 3D Studio

Programa para Windows que gera modelos 3D a partir de imagens ou de uma descrição em texto, no seu
computador e sem limite de uso. Os modelos servem para impressão 3D e para jogos, do ultra realista ao low poly.

## O que ele faz

- **Entradas:** uma imagem; várias vistas do mesmo objeto (frente, esquerda, costas, direita); uma
  folha com as vistas lado a lado, que o programa recorta sozinho; ou uma descrição em texto.
- **Texturas:** a foto projetada no modelo ou a pintura por IA, que inventa também os lados que a foto
  não mostra. Saem em textura UV (1024, 2048 ou 4096 pixels) ou em cor por vértice nas malhas densas.
- **Vários motores de IA**, baixados pelo próprio programa na tela **Modelos**.
- **Onde processar:** placa de vídeo, placa de vídeo + RAM (modo híbrido, para placas com pouca
  memória) ou só o processador.
- **Tipos de malha:** original, low poly, quads (para jogos), voxel e low poly estilizado. Trocar o
  tipo cria uma variante a partir da mesma geração, sem rodar a IA de novo.
- **Predefinições:** Ultra realista / impressão, Jogo realista, Jogo mobile, Low poly estilizado e
  Voxel.
- **Resolução da malha até 2048** (veja abaixo).
- **Exporta** GLB, OBJ, STL, 3MF e PLY. Para impressão, STL e 3MF saem em milímetros, com a malha
  fechada e apoiada na mesa.
- **Lote:** imagens, pastas, PDFs, GIFs e listas de descrições, pela tela **Lote** ou pelo terminal.
- **Integração com agentes de IA:** servidor MCP e API local, e um assistente dentro do programa.

## Requisitos

- Windows 10 ou 11, 64 bits.
- Placa NVIDIA com 6 GB de memória de vídeo ou mais (testado numa RTX 3060 de 12 GB). Sem placa,
  o TripoSR e o Hunyuan3D-2 mini rodam no processador, mais devagar.
- 16 GB de RAM. Recomendado 32 GB para as resoluções 1536 e 2048 e para usar o Hunyuan no
  processador.
- Espaço em disco: cada modelo baixa só o que usa (de 1,7 GB no TripoSR a 33 GB no Z-Image; veja a
  tabela abaixo). Todos juntos ocupam cerca de 115 GB. Uma geração em 2048 ocupa cerca de 300 MB.
- [uv](https://docs.astral.sh/uv/) (instala o Python) e Node.js 20.19 ou 22.12 em diante (monta a
  interface).

## Instalação

Na pasta do programa, rode:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
```

O script instala o Python 3.11, cria o ambiente `.venv`, instala o PyTorch com CUDA, as
dependências, o código oficial do Hunyuan3D-2 (do GitHub da Tencent) e monta a interface. Opções:

- `-Cuda cu128`: versão do CUDA do PyTorch (padrão `cu128`, que serve para as placas atuais).
- `-SkipUI`: não monta a interface de novo.

Tudo fica dentro da pasta do programa (`.runtime`, `.venv` e `data`); nada é gravado em AppData.
Os modelos de IA não vêm junto: cada um é baixado depois, na tela **Modelos**, onde você vê e
aceita a licença.

## Como usar

Abrir o programa (janela própria):

```powershell
.venv\Scripts\python.exe -m tesseract3d
```

Rodar só o servidor, sem janela (a interface abre no navegador em `http://127.0.0.1:8765`):

```powershell
.venv\Scripts\tesseract3d.exe serve --port 8765
```

Gerar em lote pelo terminal (imagens, pastas, PDFs, GIFs e listas `.txt` de descrições):

```powershell
.venv\Scripts\tesseract3d.exe batch fotos\ catalogo.pdf --out saida --formats glb,stl --preset game_mobile
```

Opções do lote: `--engine`, `--device` (`auto`, `gpu`, `hybrid`, `cpu`), `--mesh-type`,
`--faces`, `--pdf-mode` (`pages` ou `sheet`), `--gif-mode` (`frames` ou `turntable`), `--sheets`
(cada imagem é uma folha de vistas), `--print-height` (altura em mm para STL e 3MF) e
`--no-remove-bg`.

Baixar e gerenciar os modelos pelo terminal:

```powershell
.venv\Scripts\tesseract3d.exe models list
```

```powershell
.venv\Scripts\tesseract3d.exe models download triposr --accept-license
```

Os dados ficam em `data\` dentro da pasta do programa. Para usar outra pasta, passe
`--data <pasta>` ou defina a variável `TESSERACT3D_HOME`.

## Motores

Motores que geram a forma:

| Motor | Entrada | Onde roda | Cor | Download | Licença |
|---|---|---|---|---|---|
| Hunyuan3D-2 mini Turbo | 1 imagem | placa, placa + RAM, processador | não, só a forma | 4,2 GB | [Tencent Hunyuan 3D 2.0 Community](https://huggingface.co/tencent/Hunyuan3D-2mini/blob/main/LICENSE) |
| Hunyuan3D-2 multivista Turbo | 2 a 4 vistas | placa, placa + RAM | não, só a forma | 5,3 GB | [Tencent Hunyuan 3D 2.0 Community](https://huggingface.co/tencent/Hunyuan3D-2mv/blob/main/LICENSE) |
| Hunyuan3D-2 Turbo | 1 imagem | placa, placa + RAM | não, só a forma | 5,3 GB | [Tencent Hunyuan 3D 2.0 Community](https://huggingface.co/tencent/Hunyuan3D-2/blob/main/LICENSE.txt) |
| Hunyuan3D-2.1 | 1 imagem | placa, placa + RAM | não, só a forma | 7,4 GB | [Tencent Hunyuan 3D 2.1 Community](https://huggingface.co/tencent/Hunyuan3D-2.1/blob/main/LICENSE) |
| TripoSG | 1 imagem | placa | não, só a forma | 8,0 GB | [MIT](https://huggingface.co/VAST-AI/TripoSG) |
| TRELLIS | 1 imagem ou várias vistas | placa | sim | 4,1 GB | [MIT](https://huggingface.co/microsoft/TRELLIS-image-large) |
| TRELLIS texto XL | descrição | placa | sim | 6,3 GB | [MIT](https://huggingface.co/microsoft/TRELLIS-text-xlarge) |
| TRELLIS texto | descrição | placa | sim | 4,5 GB | [MIT](https://huggingface.co/microsoft/TRELLIS-text-large) |
| BLIP-3D texto | descrição | placa | sim | 26,5 GB | [CC BY-NC 4.0](https://huggingface.co/weikaih/BLIP-3D) (só uso não comercial) |
| TripoSR | 1 imagem | placa, processador | sim, por vértice | 1,7 GB | [MIT](https://huggingface.co/stabilityai/TripoSR) |
| MapAnything | 1 a 4 fotos reais | placa | sim, por vértice | 4,9 GB | [Apache 2.0](https://huggingface.co/facebook/map-anything-apache) |
| InstantMesh | 1 imagem (desenha 6 vistas) | placa | sim, por vértice | 5,4 GB | [Apache 2.0](https://huggingface.co/TencentARC/InstantMesh) e [CC BY-NC 4.0](https://huggingface.co/sudo-ai/zero123plus-v1.2) (Zero123++, só uso não comercial) |

Modelos de apoio:

| Modelo | Para quê | Download | Licença |
|---|---|---|---|
| Hunyuan3D-Paint 2.0 Turbo | pintura por IA da textura (com remoção de luz e sombra da foto) | 11,0 GB | [Tencent Hunyuan 3D 2.0 Community](https://huggingface.co/tencent/Hunyuan3D-2/blob/main/LICENSE.txt) |
| Z-Image Turbo | texto → imagem, antes de um motor de imagem | 32,9 GB | [Apache 2.0](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo) |

- As licenças do Hunyuan3D **não valem na União Europeia, no Reino Unido e na Coreia do Sul**, e
  produtos com mais de 1 milhão de usuários por mês precisam de licença da Tencent.
- O **BLIP-3D** (Salesforce) só pode ser usado para fins **não comerciais**, inclusive os modelos
  gerados com ele. A tela **Modelos** mostra esse aviso antes do download.
- O **InstantMesh** usa o Zero123++ para desenhar as vistas, e os pesos dele só podem ser usados para fins
  **não comerciais** (o código do InstantMesh é Apache 2.0). A tela **Modelos** também mostra esse aviso.
- O **MapAnything** mede a forma nas fotos, sem inventar: o lado que nenhuma foto mostra fica aberto. Com
  as quatro vistas, o programa diz ao modelo de que lado cada foto foi tirada; se as fotos não estiverem a
  90° umas das outras, desligue **Usar o lado de cada foto** nas opções avançadas.
- O código de terceiros que vem junto está em `tesseract3d/vendor`, cada pasta com a licença e o
  commit de origem: TripoSR (`tsr`), TripoSG, Hunyuan3D-2.1 (`hy3dshape`), TRELLIS, TRELLIS.2,
  BLIP-3D, MapAnything (com o UniCeption e o DINOv2) e InstantMesh (com o pipeline do Zero123++). As
  partes que dependiam de extensões compiladas (CUDA/C++) foram trocadas por PyTorch. Os blocos do
  cabeçote DPT do MapAnything vêm do DPT original da Intel (MIT), no lugar da versão do CroCo, que é
  só para uso não comercial.
- O fundo das imagens é removido com o [rembg](https://github.com/danielgatis/rembg) (MIT) e o modelo
  IS-Net de uso geral do projeto [DIS](https://github.com/xuebinqin/DIS) (Apache 2.0), baixado no
  primeiro uso.

Medido numa RTX 3060 de 12 GB (o carregamento só pesa na primeira geração depois de abrir o programa):

| Motor | Carregar | Gerar | Pico de memória de vídeo |
|---|---|---|---|
| TRELLIS (25 + 25 passos) | 23 s (72 s a frio) | 24 s | 6,2 GB |
| TRELLIS texto XL (25 + 25 passos) | 33 s | 40 s | 3,2 GB |
| BLIP-3D texto (24 + 24 + 24 passos) | 10 s (cerca de 1 min a frio) | 70 s | 6,2 GB |
| Hunyuan3D-Paint (textura 2048) | cerca de 100 s | cerca de 100 s | — |
| MapAnything (4 fotos) | 25 s | 17 s | 7,4 GB |
| InstantMesh (50 passos) | 17 s | 37 s | 7,2 GB |
| Z-Image Turbo (imagem 1024, 9 passos) | 17 min na primeira vez (lê 31 GB do disco) | 32 s (80 s na primeira imagem) | 7,8 GB |

## Texturas

Na tela **Gerar**, a opção **Textura** pinta o modelo depois da forma:

- **Projeção da foto:** rápida e sem IA. Cada vista enviada pinta a parte do modelo que ela vê; o
  resto recebe a cor da vista mais próxima.
- **Pintura por IA:** o Hunyuan3D-Paint gera seis vistas do objeto a partir da foto e as junta numa
  textura, inventando os lados que a foto não mostra. Com **Tirar luz e sombra**, a foto passa antes
  por uma IA que remove reflexos e sombras. Com várias vistas, a IA pinta a partir da frente e as
  fotos de verdade entram por cima onde veem o modelo.

A textura é calculada uma vez por trabalho e por configuração. Trocar o tipo de malha reaproveita a
mesma pintura. Malhas de até 200 mil faces recebem textura UV; as mais densas recebem cor por vértice.
Os motores de texto já geram a cor e não usam textura, porque não há foto.

## Do texto ao 3D

Na tela **Gerar**, escolha **Texto** e descreva um objeto, de preferência em inglês. Há dois caminhos:

- **Motores de texto** (TRELLIS texto, TRELLIS texto XL e BLIP-3D) criam a forma com cor direto da
  descrição.
- **Os outros motores** recebem antes uma imagem gerada pelo Z-Image Turbo: um objeto inteiro,
  centralizado e sobre fundo branco. Depois seguem como se a imagem fosse uma foto, inclusive com
  textura.

O Z-Image demora para carregar: 17 minutos medidos, quase tudo lendo os 31 GB do disco. O programa
mantém um modelo por vez na memória, então ele carrega de novo a cada descrição que passa para um motor
de imagem. Para várias descrições, prefira um motor de texto ou gere as imagens antes.

No **Lote**, a aba **Descrições** gera um modelo por linha. Arquivos `.txt` também entram no lote,
inclusive pelo terminal: cada linha vira um modelo (linhas vazias e as que começam com `#` são ignoradas).

## Resolução da malha (até 2048)

O Hunyuan aceita de 256 a 2048 (padrão 384) e o TripoSR de 128 a 2048 (padrão 256). Até 512 cada
motor usa o próprio extrator. Acima disso, a forma é extraída em blocos: o programa só consulta a
região perto da superfície e costura as divisas entre os blocos, então a malha sai fechada e a
memória de vídeo não cresce com a resolução.

Medido numa RTX 3060 de 12 GB, com a mesma cadeira:

| Motor | Resolução | Tempo da IA | Faces | Pico de memória de vídeo |
|---|---|---|---|---|
| Hunyuan3D-2 mini Turbo | 1024 | 15 s na extração | 4,5 milhões | 5,0 GB |
| Hunyuan3D-2 mini Turbo | 2048 | 75 s na extração | 17,9 milhões | 5,0 GB |
| Hunyuan3D-2 multivista Turbo | 1024 | 25 s | 3,7 milhões | 6,5 GB |
| TripoSR (com cor) | 1024 | 6 s | 1,4 milhão | 3,0 GB |

- Uma geração completa em 2048 leva cerca de 3 minutos: 33 s para carregar o modelo (só na
  primeira vez), 80 s de IA e 58 s para preparar a malha. O pico de memória de vídeo da geração
  inteira foi de 5,4 GB.
- No modo híbrido, o Hunyuan em 768 usa só 2,6 GB de memória de vídeo.
- Com mais de 1,5 milhão de faces, o visualizador mostra uma prévia reduzida. A exportação usa a
  malha inteira.
- Low poly e quads também saem de uma malha de 2048. O low poly levou 37 s.

## Integração com agentes de IA (MCP e API)

A tela **Integrações** mostra os comandos prontos para o seu computador. Troque
`C:\caminho\Tesseract-3D-` pela pasta onde o programa está.

Claude Code:

```powershell
claude mcp add tesseract3d -- C:\caminho\Tesseract-3D-\.venv\Scripts\tesseract3d.exe mcp
```

Claude Desktop, no arquivo `claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "tesseract3d": {
      "command": "C:\\caminho\\Tesseract-3D-\\.venv\\Scripts\\tesseract3d.exe",
      "args": ["mcp"]
    }
  }
}
```

Com o programa aberto, o MCP também responde por HTTP em `http://127.0.0.1:8765/mcp/`, e a API
local em `http://127.0.0.1:8765/api`, com a documentação interativa em
`http://127.0.0.1:8765/docs`.

Ferramentas MCP: `status_do_estudio`, `listar_motores`, `listar_predefinicoes`, `gerar_modelo`,
`gerar_lote`, `ver_trabalho`, `aguardar_trabalho`, `listar_trabalhos`, `cancelar_trabalho`,
`criar_variante`, `exportar_modelo`, `verificar_impressao` e `separar_folha`.

`gerar_modelo` aceita `descricao` (texto em vez de imagem), `textura` (`projection` ou `paint`),
`tamanho_textura` e `remover_luz`; `gerar_lote` aceita `descricoes`, uma lista de textos; e
`listar_motores` diz o tipo de cada modelo (`shape`, `texture` ou `image`).

## Assistente

A tela **Assistente** conversa com uma IA que usa as mesmas ferramentas: gera modelos, cria
variantes e exporta. Ela funciona com:

- **Claude (Anthropic)**, com o modelo `claude-opus-5-5` por padrão. Sem chave no programa, ele usa
  o login do computador: rode `ant auth login` (login pelo navegador numa conta do Claude Console)
  ou defina a variável `ANTHROPIC_API_KEY`. Também dá para colar uma chave nas configurações do
  assistente; ela fica em `data\settings.json`.
- **Um servidor local** compatível com `/v1/chat/completions`, como Ollama ou LM Studio.

Se você usa o Claude Code nesta máquina e ele avisar que o `/login` dele está expirando ou acabou,
rode `/login` antes de continuar. Senão, ele pode passar a usar o login do `ant` sem perguntar, o
que manda a conversa para a organização do Console e cobra nela.

Os pedidos ao Claude usam **fallbacks no servidor** (`fallbacks: "default"` com o beta
`server-side-fallback-2026-07-01`). Se o modelo recusar um pedido por um filtro de segurança, a
própria API tenta de novo num modelo adequado.

Alternativa: com os **Managed Agents** da Anthropic, o ciclo do agente e o ambiente onde as
ferramentas rodam ficam nos servidores da Anthropic, e não no seu computador. O recurso está em
beta, cobra o tempo de sessão além dos tokens e guarda o histórico da sessão até você apagar. Aqui
o ciclo roda no próprio programa, que tem acesso direto aos arquivos e à placa de vídeo.

## Dependências travadas

- **transformers 4.x** (`<5`): a 5.x renomeou as camadas do DINOv2, e o Hunyuan3D não carrega os
  pesos.
- **diffusers 0.39** (`<0.40`): a 0.40 em diante exige huggingface-hub 1.x, que a transformers 4.x
  não aceita.

## Documentação

- [Motores e modelos](docs/referencia/motores.md): todos os modelos, com parâmetros, licenças e tamanhos.
- [API local](docs/referencia/api.md): rotas e corpos das requisições ([OpenAPI](docs/referencia/openapi.json)).
- [Ferramentas MCP](docs/referencia/ferramentas-mcp.md): o que cada ferramenta faz e seus parâmetros.

Essa referência é gerada a partir do código. Depois de mudar um motor, uma rota ou uma ferramenta, rode:

```powershell
.venv\Scripts\python.exe scripts\gerar_docs.py
```

## Pastas

| Pasta | Conteúdo |
|---|---|
| `data\models` | modelos de IA baixados |
| `data\jobs` | cada geração: imagens de entrada, malha bruta e variantes |
| `data\uploads` | imagens enviadas |
| `data\exportados` | exportações automáticas e saídas de lote |
| `data\logs` | registros do servidor |

## Testes

```powershell
.venv\Scripts\python.exe -m pytest -q
```

```powershell
cd ui; npm run build
```

## Limites conhecidos

- Hunyuan3D e TripoSG geram só a forma; a cor vem da textura (projeção ou pintura por IA). TRELLIS,
  BLIP-3D e TripoSR geram a cor junto.
- Os motores de texto entendem melhor descrições em inglês, de um objeto só.
- A IA não respeita medidas exatas: peças com encaixe precisam de ajuste num programa de CAD.
- Com uma imagem só, a IA inventa os lados que não vê. Várias vistas melhoram muito o resultado.
- No processador, o Hunyuan leva cerca de 20 minutos por modelo (medido num Ryzen 9 5900XT: 20 min
  em 256 e 17 min em 768, com 5 passos). O TripoSR no processador leva menos de 30 s.

## Autoria

Desenvolvido por [Tesseract Studio / Emerson de Souza Gonçalves](https://portifolio-henna-omega.vercel.app/).
