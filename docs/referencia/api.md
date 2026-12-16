<!-- Gerado por scripts/gerar_docs.py: não edite à mão. -->


# API local (versão 0.1.0)

Com o programa aberto, a API responde em `http://127.0.0.1:8765` e a documentação interativa fica em `http://127.0.0.1:8765/docs`. A especificação completa está em [openapi.json](openapi.json).

| Método | Caminho | O que faz |
|---|---|---|
| GET | `/api/health` | Diz se o servidor está no ar. |
| GET | `/api/system` | Máquina: processador, RAM, placas de vídeo e o motor carregado. |
| GET | `/api/integrations` | Endereços do MCP e da API e como ligar um agente. |
| POST | `/api/worker/unload` | Tira o modelo carregado da memória. |
| GET | `/api/events` | Fluxo de eventos (progresso dos trabalhos e downloads). |
| GET | `/api/engines` | Motores e modelos, com o que está instalado. |
| POST | `/api/engines/{engine_id}/download` | Baixa um modelo (exige aceitar a licença). |
| DELETE | `/api/engines/{engine_id}/files` | Apaga os arquivos baixados de um modelo. |
| GET | `/api/presets` | Predefinições, do ultra realista ao voxel. |
| GET | `/api/presets/{preset_id}/settings` | Ajustes de uma predefinição para um motor. |
| POST | `/api/uploads` | Envia uma imagem. |
| POST | `/api/images/generate` | Cria a imagem a partir do texto; ela volta como uma imagem enviada, pronta para virar 3D. |
| POST | `/api/sheets/split` | Recorta uma folha de referência em vistas. |
| POST | `/api/jobs` | Cria um trabalho de geração (imagens enviadas ou descrição). |
| GET | `/api/jobs` | Lista os trabalhos. |
| POST | `/api/generate` | Cria um trabalho e (opcionalmente) espera terminar. Aceita caminhos de arquivo. |
| GET | `/api/jobs/{job_id}` | Mostra um trabalho. |
| DELETE | `/api/jobs/{job_id}` | Apaga um trabalho e seus arquivos. |
| GET | `/api/jobs/{job_id}/wait` | Espera um trabalho terminar. |
| POST | `/api/jobs/{job_id}/cancel` | Cancela um trabalho. |
| POST | `/api/jobs/{job_id}/variants` | Cria uma variante (outro tipo de malha ou textura) sem rodar a IA de novo. |
| DELETE | `/api/jobs/{job_id}/variants/{variant_id}` | Apaga uma variante. |
| GET | `/api/jobs/{job_id}/variants/{variant_id}/export` | Baixa a variante em GLB, OBJ, STL, 3MF ou PLY. |
| POST | `/api/jobs/{job_id}/variants/{variant_id}/save` | Salva a variante numa pasta. |
| GET | `/api/jobs/{job_id}/variants/{variant_id}/print-check` | Verifica se a malha está pronta para imprimir. |
| POST | `/api/batches/scan` | Lê arquivos enviados e monta os itens de um lote. |
| POST | `/api/batches/scan-paths` | Lê arquivos e pastas do computador e monta os itens de um lote. |
| POST | `/api/batches` | Cria os trabalhos de um lote. |
| GET | `/api/assistant/settings` | Configurações do assistente. |
| PUT | `/api/assistant/settings` | Muda as configurações do assistente. |
| GET | `/api/assistant/models` | Modelos de IA disponíveis para o assistente. |
| GET | `/api/assistant/conversations` | Lista as conversas do assistente. |
| GET | `/api/assistant/conversations/{conv_id}` | Mostra uma conversa. |
| DELETE | `/api/assistant/conversations/{conv_id}` | Apaga uma conversa. |
| POST | `/api/assistant/chat` | Manda uma mensagem ao assistente. |

## Corpo `AssistantSettingsIn`

| Campo | Tipo | Obrigatório | Descrição |
|---|---|---|---|
| `provider` | string | não |  |
| `model` | string | não |  |
| `base_url` | string | não |  |
| `api_key` | string | não |  |
| `effort` | string | não |  |

## Corpo `BatchCreate`

| Campo | Tipo | Obrigatório | Descrição |
|---|---|---|---|
| `items` | lista de object | sim | Cada item: {name, views} com imagens ou {name, prompt} com um texto. |
| `image_model` | string | não | Modelo de texto → imagem dos itens com texto (padrão: z-image-turbo). |
| `batch_id` | string | não |  |
| `engine` | string | não |  |
| `preset` | string | não |  |
| `device` | string | não |  |
| `params` | object | não |  |
| `remove_bg` | boolean | não |  |
| `postprocess` | object | não |  |
| `export` | object | não |  |

## Corpo `ChatRequest`

| Campo | Tipo | Obrigatório | Descrição |
|---|---|---|---|
| `text` | string | sim |  |
| `conversation_id` | string | não |  |
| `attachments` | lista de string | não |  |

## Corpo `DownloadRequest`

| Campo | Tipo | Obrigatório | Descrição |
|---|---|---|---|
| `accept_license` | boolean | não |  |

## Corpo `GenerateRequest`

| Campo | Tipo | Obrigatório | Descrição |
|---|---|---|---|
| `images` | object | não | Vista → id de imagem enviada ou caminho no computador. |
| `prompt` | string | não | Sem imagens: texto que vira a imagem da frente antes do 3D. Nos motores de texto (input_modes ["text"]), vai direto para o motor. |
| `image_model` | string | não | Modelo de texto → imagem (padrão: z-image-turbo). |
| `engine` | string | não |  |
| `preset` | string | não |  |
| `device` | string | não |  |
| `params` | object | não |  |
| `remove_bg` | boolean | não |  |
| `postprocess` | object | não |  |
| `name` | string | não |  |
| `export` | object | não |  |
| `wait` | number | não | Segundos para esperar o resultado (0 = não espera). |

## Corpo `ImageGenerate`

| Campo | Tipo | Obrigatório | Descrição |
|---|---|---|---|
| `prompt` | string | sim | Descrição do objeto (de 3 a 1000 caracteres). |
| `seed` | integer | não | Semente; -1 sorteia uma. |
| `model` | string | não | Modelo de texto → imagem (padrão: z-image-turbo). |

## Corpo `JobCreate`

| Campo | Tipo | Obrigatório | Descrição |
|---|---|---|---|
| `images` | object | não | Vista → id de imagem enviada ou caminho no computador. |
| `prompt` | string | não | Sem imagens: texto que vira a imagem da frente antes do 3D. Nos motores de texto (input_modes ["text"]), vai direto para o motor. |
| `image_model` | string | não | Modelo de texto → imagem (padrão: z-image-turbo). |
| `engine` | string | não |  |
| `preset` | string | não |  |
| `device` | string | não |  |
| `params` | object | não |  |
| `remove_bg` | boolean | não |  |
| `postprocess` | object | não |  |
| `name` | string | não |  |
| `export` | object | não |  |

## Corpo `SaveRequest`

| Campo | Tipo | Obrigatório | Descrição |
|---|---|---|---|
| `path` | string | sim |  |
| `format` | string | não |  |
| `print_height_mm` | number | não |  |

## Corpo `ScanPathsRequest`

| Campo | Tipo | Obrigatório | Descrição |
|---|---|---|---|
| `paths` | lista de string | sim |  |
| `pdf_mode` | string | não |  |
| `gif_mode` | string | não |  |
| `images_as_sheets` | boolean | não |  |

## Corpo `SplitRequest`

| Campo | Tipo | Obrigatório | Descrição |
|---|---|---|---|
| `upload_id` | string | não |  |
| `path` | string | não |  |
| `mode` | string | não |  |
| `columns` | integer | não |  |
| `rows` | integer | não |  |
