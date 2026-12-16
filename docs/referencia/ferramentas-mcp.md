<!-- Gerado por scripts/gerar_docs.py: não edite à mão. -->


# Ferramentas MCP (versão 0.1.0)

O servidor MCP do programa responde por HTTP em `http://127.0.0.1:8765/mcp/` com o programa aberto. Os agentes leem estas mesmas descrições.

## `status_do_estudio`

Mostra a máquina (placa de vídeo, memória), os motores instalados e a fila de trabalhos.

## `listar_motores`

Lista os modelos: tipo shape (gera o 3D), texture (pinta a textura) ou image (texto → imagem); se estão instalados, que entradas aceitam (single = uma imagem, multi = várias vistas, text = descrição), onde rodam, licença e parâmetros.

## `listar_predefinicoes`

Lista as predefinições, do ultra realista ao voxel, com o pós-processamento de cada uma.

## `gerar_modelo`

Gera um modelo 3D a partir de uma imagem (imagem), de várias vistas (imagens) ou de uma descrição em inglês (descricao). Com textura, pinta o modelo pela foto. Por padrão espera terminar e devolve o resultado; com formatos ou pasta_saida também salva os arquivos (STL e 3MF saem prontos para impressão, com Z para cima).

| Parâmetro | Tipo | Obrigatório | Padrão | Descrição |
|---|---|---|---|---|
| `imagem` | string | não | `null` | Caminho de uma imagem (PNG, JPG, WEBP). |
| `imagens` | object | não | `null` | Várias vistas: chaves front, left, back, right; valores são caminhos. |
| `motor` | string | não | `null` | Id do motor. Vazio escolhe o melhor instalado. |
| `predefinicao` | string | não | `null` | ultra, game_realistic, game_mobile, lowpoly_stylized ou voxel. |
| `tipo_malha` | `original` \| `lowpoly` \| `quads` \| `voxel` \| `stylized` | não | `null` | Tipo da malha final. |
| `faces_alvo` | integer | não | `null` | Número de faces desejado. |
| `resolucao_voxel` | integer | não | `null` | Cubos no lado maior (voxel). |
| `cores_paleta` | integer | não | `null` | Cores do low poly estilizado. |
| `dispositivo` | `auto` \| `gpu` \| `hybrid` \| `cpu` | não | `"auto"` | gpu, hybrid (placa de vídeo + RAM), cpu ou auto. |
| `remover_fundo` | boolean | não | `true` | Remove o fundo da imagem antes de gerar. |
| `parametros` | object | não | `null` | Parâmetros do motor (veja listar_motores), como steps ou seed. |
| `nome` | string | não | `null` | Nome do modelo e dos arquivos. |
| `formatos` | lista de `glb` \| `obj` \| `stl` \| `3mf` \| `ply` | não | `null` | Formatos para salvar. |
| `pasta_saida` | string | não | `null` | Pasta onde salvar os arquivos. |
| `altura_impressao_mm` | number | não | `null` | Altura para impressão (STL e 3MF). Padrão 100 mm. |
| `aguardar` | boolean | não | `true` | Espera terminar (até cerca de 10 minutos). |
| `descricao` | string | não | `null` | Sem imagens: descrição do objeto, em inglês. Motores de texto (entradas ["text"]) criam direto; os outros recebem antes uma imagem gerada. |
| `modelo_imagem` | string | não | `null` | Modelo de texto → imagem para a descrição (padrão z-image-turbo). |
| `textura` | `none` \| `projection` \| `paint` | não | `null` | none, projection (a foto projetada) ou paint (pintura por IA). Precisa de foto. |
| `tamanho_textura` | `1024` \| `2048` \| `4096` | não | `null` | Lado da textura em pixels. Padrão 2048. |
| `remover_luz` | boolean | não | `null` | Na pintura por IA, tira luz e sombra da foto antes. Padrão sim. |

## `gerar_lote`

Gera vários modelos de uma vez a partir de arquivos e pastas (imagens, PDFs, GIFs e listas .txt com uma descrição por linha) e de descrições em inglês (descricoes, um modelo por texto). Numa pasta, imagens com nome de vista (carro_frente, carro_costas...) viram um modelo multivista. Salva tudo em pasta_saida.

| Parâmetro | Tipo | Obrigatório | Padrão | Descrição |
|---|---|---|---|---|
| `pasta_saida` | string | sim |  | Pasta onde salvar os modelos. |
| `caminhos` | lista de string | não | `null` | Arquivos e pastas. |
| `descricoes` | lista de string | não | `null` | Descrições de objetos, em inglês; cada uma vira um modelo. |
| `modelo_imagem` | string | não | `null` | Modelo de texto → imagem das descrições (padrão z-image-turbo). |
| `formatos` | lista de `glb` \| `obj` \| `stl` \| `3mf` \| `ply` | não | `null` | Formatos para salvar. Padrão glb. |
| `motor` | string | não | `null` | Id do motor. Vazio escolhe o melhor instalado. |
| `predefinicao` | string | não | `null` | Id da predefinição. |
| `tipo_malha` | `original` \| `lowpoly` \| `quads` \| `voxel` \| `stylized` | não | `null` | Tipo da malha final. |
| `faces_alvo` | integer | não | `null` |  |
| `dispositivo` | `auto` \| `gpu` \| `hybrid` \| `cpu` | não | `"auto"` |  |
| `remover_fundo` | boolean | não | `true` |  |
| `parametros` | object | não | `null` |  |
| `modo_pdf` | `pages` \| `sheet` | não | `"pages"` | pages: cada página é um modelo; sheet: cada página é uma folha de vistas. |
| `modo_gif` | `frames` \| `turntable` | não | `"frames"` | frames: cada quadro é um modelo; turntable: o GIF gira 360° e vira um modelo multivista. |
| `imagens_sao_folhas` | boolean | não | `false` | Trata cada imagem como folha de referência com várias vistas. |
| `altura_impressao_mm` | number | não | `null` |  |
| `aguardar` | boolean | não | `false` | Espera todos terminarem antes de responder. |

## `ver_trabalho`

Mostra a situação de um trabalho: status (queued, running, processing, done, error, cancelled), progresso, variantes e arquivos exportados.

| Parâmetro | Tipo | Obrigatório | Padrão | Descrição |
|---|---|---|---|---|
| `id_trabalho` | string | sim |  |  |

## `aguardar_trabalho`

Espera um trabalho terminar (ou o tempo acabar) e devolve a situação.

| Parâmetro | Tipo | Obrigatório | Padrão | Descrição |
|---|---|---|---|---|
| `id_trabalho` | string | sim |  |  |
| `segundos` | number | não | `300` | Tempo máximo de espera. |

## `listar_trabalhos`

Lista os trabalhos mais recentes.

| Parâmetro | Tipo | Obrigatório | Padrão | Descrição |
|---|---|---|---|---|
| `limite` | integer | não | `10` |  |

## `cancelar_trabalho`

Cancela um trabalho na fila ou rodando.

| Parâmetro | Tipo | Obrigatório | Padrão | Descrição |
|---|---|---|---|---|
| `id_trabalho` | string | sim |  |  |

## `criar_variante`

Cria outra versão da malha de um trabalho pronto (low poly, quads, voxel, estilizado ou original), sem gerar de novo.

| Parâmetro | Tipo | Obrigatório | Padrão | Descrição |
|---|---|---|---|---|
| `id_trabalho` | string | sim |  |  |
| `tipo_malha` | `original` \| `lowpoly` \| `quads` \| `voxel` \| `stylized` | sim |  |  |
| `faces_alvo` | integer | não | `null` |  |
| `resolucao_voxel` | integer | não | `null` |  |
| `cores_paleta` | integer | não | `null` |  |

## `exportar_modelo`

Salva um modelo em arquivo (glb, obj, stl, 3mf ou ply). Com altura_impressao_mm, prepara para impressão: fecha furos, põe Z para cima e ajusta a altura.

| Parâmetro | Tipo | Obrigatório | Padrão | Descrição |
|---|---|---|---|---|
| `id_trabalho` | string | sim |  |  |
| `caminho` | string | sim |  | Arquivo de destino, por exemplo C:/modelos/carro.glb. |
| `formato` | `glb` \| `obj` \| `stl` \| `3mf` \| `ply` | não | `null` |  |
| `id_variante` | string | não | `null` | Vazio usa a variante mais recente. |
| `altura_impressao_mm` | number | não | `null` |  |

## `verificar_impressao`

Confere se o modelo está pronto para imprimir: fechado (watertight), volume e tamanho em milímetros na altura pedida.

| Parâmetro | Tipo | Obrigatório | Padrão | Descrição |
|---|---|---|---|---|
| `id_trabalho` | string | sim |  |  |
| `id_variante` | string | não | `null` |  |
| `altura_mm` | number | não | `100` |  |

## `separar_folha`

Separa uma folha de referência (várias vistas numa imagem) em imagens por vista: da esquerda para a direita viram front, left, back e right.

| Parâmetro | Tipo | Obrigatório | Padrão | Descrição |
|---|---|---|---|---|
| `imagem` | string | sim |  | Caminho da folha. |
| `modo` | `auto` \| `grid` | não | `"auto"` | auto acha as vistas; grid divide igual. |
| `colunas` | integer | não | `null` |  |
| `linhas` | integer | não | `1` |  |
