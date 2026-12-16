# Motores novos, texturas e entrada por texto — plano de implementação

> **Para agentes:** SUB-SKILL OBRIGATÓRIA: use superpowers:executing-plans (ou subagent-driven-development)
> para executar tarefa por tarefa. Os passos usam caixas (`- [ ]`) para acompanhar.

**Objetivo:** adicionar três motores de forma (TripoSG, Hunyuan3D-2.1, Hunyuan3D-2 completo turbo), dois
tipos de textura (projeção da foto e pintura por IA com o Hunyuan3D-Paint 2.0) e a entrada por texto
(Z-Image-Turbo).

**Arquitetura:** os modelos pesados rodam no processo do motor (`worker.py`), um por vez na placa.
- **Textura:** gera, uma vez por trabalho e por configuração, um campo de cor (nuvem de pontos
  coloridos). Cada variante transfere esse campo para a própria malha no processo principal: textura
  em UV quando a malha é leve, cor por vértice quando é densa.
- **Texto → imagem:** é mais um modelo carregável no worker.

**Tecnologias:** Python 3.11, PyTorch 2.11 (cu128), diffusers 0.39, transformers 4.57, xatlas 0.0.11,
OpenCV 5.1, SciPy, trimesh; interface em React/TypeScript (Vite).

**Desenho:** `docs/superpowers/specs/2026-12-15-motores-texturas-texto-design.md`

## Restrições globais

- Nada que precise de compilador de C++/CUDA. As peças compiladas dos projetos originais (`custom_rasterizer`,
  `diso`) são trocadas por código PyTorch/numpy.
- O processo principal não importa PyTorch. Rasterizador de UV, campo de cor e cozimento são numpy/SciPy.
- Pesos em `data/models/<repo_id>/<arquivo>`, no formato do gerenciador (`models.file_path`).
- Pintura por IA: a rede vem de `hunyuan3d-paint-v2-0-turbo/unet/diffusion_pytorch_model.safetensors`
  (fp16), não do `.bin`.
- Textos da interface em português do Brasil, frases curtas, sem caixa alta em rótulos; cores da paleta
  `minha-paleta` (tokens já existentes em `ui/src/styles.css`).
- Resoluções de malha dos motores novos: as mesmas escolhas dos atuais (256 a 2048), com o extrator em blocos
  acima de 512.
- Resolução de textura: escolhas 1024, 2048 e 4096 (padrão 2048).
- UV só em malhas com até `UV_MAX_FACES = 200_000` faces; acima disso, cor por vértice.
- Sem commits (o usuário não pediu). Cada tarefa termina com os testes dela passando.

## Foco da revisão

1. Textura pedida numa malha de milhões de faces (2048): não pode tentar desdobrar UV. Usa cor por vértice e
   termina em tempo comparável ao do resto do preparo. Teste na Tarefa 4.
2. Pintura por IA ou texto escolhidos sem o modelo instalado: o pedido é recusado na hora, com mensagem que
   diz qual modelo baixar. Não pode falhar no meio do trabalho. Teste na Tarefa 8.
3. Imagem cujo recorte saiu vazio (fundo não removido ou tudo transparente): a projeção usa a imagem inteira e
   não quebra. Teste na Tarefa 7.
4. Trocar a textura de um trabalho já pronto: a mesma configuração reaproveita o campo salvo, outra
   configuração gera um campo novo, e as variantes antigas não mudam. Teste na Tarefa 8.
5. Quads com textura: continuam quads onde a diagonal não é costura, e o OBJ sai com `f v/vt` de 4 cantos.
   Teste na Tarefa 3.

---

### Tarefa 1: catálogo com tipos de modelo e os modelos novos

**Arquivos:** modificar `tesseract3d/engines/catalog.py`, `tesseract3d/engines/hunyuan.py`,
`tesseract3d/models.py`, `tesseract3d/studio.py`. Teste: `tests/test_catalog_models.py`.

**Interfaces produzidas:**
- `EngineInfo.kind: str = "shape"` (`"shape" | "texture" | "image"`) e `EngineInfo.frame: str = "hunyuan"`.
  `frame` é o referencial da malha, que diz para onde aponta a frente; os valores vêm da calibração da
  Tarefa 7. Os dois entram em `to_dict()`.
- `list_engines(include_hidden=False, kind="shape")`; `list_models(include_hidden=False)` devolve todos os
  tipos.
- Entradas novas:
  - `hunyuan3d-2-turbo` (shape, adaptador `HunyuanFullEngine`);
  - `hunyuan3d-21` (shape, `tesseract3d.engines.hunyuan21:Hunyuan21Engine`);
  - `triposg` (shape, `tesseract3d.engines.triposg:TripoSGEngine`);
  - `hunyuan3d-paint` (texture, `tesseract3d.texture.paint:HunyuanPaint`);
  - `z-image-turbo` (image, `tesseract3d.engines.text2image:ZImageGenerator`);
  - `debug-image` (image, oculto, desenha um círculo colorido; para testes).
- `models.remove_engine_files(info, models_dir, keep=frozenset())`: não apaga arquivos de `keep`.
  `studio.remove_engine` passa os arquivos dos outros modelos instalados.
- `studio.engine_list()` devolve todos os tipos, com `kind`.

- [ ] Teste `test_kinds_split_shape_engines_from_other_models`:
  - `{e.id for e in list_engines()}` contém `triposg`, `hunyuan3d-21` e `hunyuan3d-2-turbo`, e não contém
    `hunyuan3d-paint` nem `z-image-turbo`;
  - `list_models()` contém todos;
  - `get_engine_info("hunyuan3d-paint").kind == "texture"`.
- [ ] Teste `test_removing_a_model_keeps_files_another_installed_model_uses`:
  - cria os arquivos do multivista e do `hunyuan3d-2-turbo` em `tmp_path`;
  - remove o `hunyuan3d-2-turbo` pelo `Studio`;
  - `hunyuan3d-vae-v2-0-turbo/model.fp16.safetensors` continua lá, e o arquivo `dit-v2-0-turbo` sumiu.
- [ ] Rodar e ver falhar; implementar; rodar `pytest tests/test_catalog_models.py` e ver passar.

### Tarefa 2: malha com UV e textura

**Arquivos:** modificar `tesseract3d/mesh/types.py`. Teste: `tests/test_mesh.py`.

**Interfaces:**
- Novos campos em `PolyMesh`:
  - `uv: np.ndarray | None`, float32 com forma (V, 2), em [0, 1], origem embaixo à esquerda (convenção OBJ);
  - `texture: np.ndarray | None`, uint8 com forma (H, W, 3), linha 0 no topo.
- `stats()["has_texture"]` e `stats()["texture_size"]`. Com textura, `has_color` também é verdadeiro.
- `save_npz`/`load_npz` guardam `uv` e `texture`; `copy()` copia os dois.
- `to_trimesh()` com `uv` devolve `TextureVisuals(uv, material=PBRMaterial(baseColorTexture=PIL))`.

- [ ] Teste `test_uv_and_texture_survive_save_load_and_copy` (ida e volta exata).
- [ ] Teste `test_textured_mesh_becomes_textured_trimesh` (`tm.visual.kind == "texture"`, imagem do mesmo
  tamanho).
- [ ] Teste `test_uv_must_match_vertex_count` (`ValueError`).
- [ ] Falhar → implementar → passar.

### Tarefa 3: rasterizador 2D e desdobramento UV que preserva quads

**Arquivos:** criar `tesseract3d/texture/__init__.py`, `tesseract3d/texture/raster.py` e
`tesseract3d/texture/uv.py`. Teste: `tests/test_texture.py`.

**Interfaces:**
- `rasterize_2d(points: (V,2) float em pixels, faces: (F,3), height, width) -> (face_id int32 (H,W),
  bary float32 (H,W,3))`.
  - O centro do pixel é (x+0,5; y+0,5) e o fundo recebe -1.
  - Enumera os pixels da caixa de cada triângulo em lotes de no máximo 8 milhões de candidatos.
  - Testa por baricêntricas com tolerância de 1e-6.
  - Quando dois triângulos cobrem o mesmo pixel, vence o de menor índice.
- `unwrap(mesh: PolyMesh, resolution: int = 2048, padding: int = 4) -> PolyMesh`:
  - chama `xatlas` com `PackOptions(resolution, padding)` sobre a malha triangulada;
  - cria os vértices novos pelo `vmapping`;
  - copia as cores por vértice pelo `vmapping`;
  - quad cuja diagonal não virou costura volta a ser quad; os demais saem como 2 triângulos.

- [ ] Teste `test_raster_covers_a_triangle_with_correct_barycentrics`:
  - triângulo (0,0), (8,0), (0,8) em 8x8;
  - 36 pixels cobertos (contagem calculada com a regra do centro);
  - soma das baricêntricas = 1;
  - no pixel (1,1) o peso do 1º vértice é 1 − 1,5/8 − 1,5/8.
- [ ] Teste `test_unwrap_keeps_positions_and_quads`:
  - grade 6x6 de quads (`ops`/numpy);
  - após `unwrap`: `uv` em [0,1], todo vértice novo tem posição igual a um vértice original;
  - pelo menos 80% das faces continuam quads;
  - a área total é preservada (1e-9).
- [ ] Teste `test_unwrap_carries_vertex_colors`.
- [ ] Falhar → implementar → passar.

### Tarefa 4: campo de cor, cozimento e pós-processamento com textura

**Arquivos:** criar `tesseract3d/texture/field.py` e `tesseract3d/texture/bake.py`; modificar
`tesseract3d/mesh/pipeline.py`. Teste: `tests/test_texture.py`.

**Interfaces:**
- `ColorField(points float32 (N,3), colors uint8 (N,3))`, com:
  - `sample(points, k=4) -> uint8 (M,3)`: `cKDTree`, pesos 1/distância, `workers=-1`;
  - `save(path)`, `ColorField.load(path)`, `len()`.
- `field_key(method: str, size: int, delight: bool) -> str`, por exemplo `"projection-2048"` ou
  `"paint-2048-delight"`.
- `bake_texture(mesh_uv: PolyMesh, field: ColorField, size: int) -> uint8 (size,size,3)`:
  - texels cobertos recebem a cor do campo no ponto 3D;
  - a borda é dilatada 8 px com `cv2.inpaint(..., INPAINT_TELEA)` sobre a máscara não coberta.
- `apply_field(mesh, field, size, mesh_type) -> PolyMesh`, com `UV_MAX_FACES = 200_000`:
  - `lowpoly` e `quads` recebem UV + textura;
  - `original` com até 200 mil faces recebe UV + textura; acima disso, cor por vértice;
  - `voxel` e `stylized` não passam por aqui (ver abaixo).
- Novos campos de `PostProcess`:
  - `texture: str = "none"`, com valores `none`, `projection` ou `paint`;
  - `texture_size: int = 2048`, um de 1024, 2048 ou 4096 (outros valores sobem para o mais próximo);
  - `delight: bool = True`.
- `apply_postprocess(raw, spec, field: ColorField | None = None)`:
  - com campo, a base limpa recebe cor por vértice do campo antes do tipo de malha;
  - depois do tipo de malha, se for `lowpoly`, `quads` ou `original`, chama `apply_field`;
  - `info` ganha `texture` e `texture_size`.

- [ ] Teste `test_field_samples_nearest_colors` (dois pontos, vermelho e azul; consultas perto de cada um).
- [ ] Teste `test_bake_reproduces_a_gradient`:
  - plano com UV;
  - o campo é um gradiente em x (cor = 255·x);
  - erro médio < 3 nos texels cobertos;
  - nenhum texel preto na faixa de dilatação.
- [ ] Teste `test_huge_mesh_gets_vertex_colors_not_uv` (Foco 1):
  - esfera com `UV_MAX_FACES` monkeypatched para 100;
  - `uv is None` e `vertex_colors` preenchido.
- [ ] Teste `test_lowpoly_with_field_has_uv_texture` via `apply_postprocess`, com a esfera colorida e
  `texture="projection"`.
- [ ] Falhar → implementar → passar.

### Tarefa 5: exportação, prévia e arame com textura

**Arquivos:** modificar `tesseract3d/mesh/export.py` e `tesseract3d/jobs.py` (prévia). Teste:
`tests/test_export_print.py`.

**Interfaces:**
- `export_mesh(..., "glb")` embute a textura.
- `write_obj` com UV:
  - escreve `vt`, `f v/vt` (3 ou 4 cantos) e `<nome>.mtl` com `map_Kd <nome>.png`;
  - grava o PNG;
  - devolve os três caminhos.
- `ply` recebe cor por vértice amostrada da textura.
- A prévia de malha enorme decimada mantém a cor por vértice.

- [ ] Teste `test_glb_keeps_the_texture` (ler com trimesh: `visual.kind == "texture"`).
- [ ] Teste `test_obj_with_texture_writes_vt_quads_mtl_and_png` (Foco 5): pelo menos uma linha
  `f a/a b/b c/c d/d`, `map_Kd` aponta para o PNG, e o PNG existe.
- [ ] Falhar → implementar → passar.

### Tarefa 6: rasterizador PyTorch compatível com `custom_rasterizer`

**Arquivos:** criar `tesseract3d/texture/torch_raster.py`. Teste: `tests/test_torch_raster.py` (CPU).

**Interfaces:** é o mesmo contrato do `custom_rasterizer` do Hunyuan3D-2.

`rasterize(pos, tri, resolution, clamp_depth=None, use_depth_prior=0) -> (findices int32 (H,W),
barycentric float32 (H,W,3))`:
- `pos` (1,V,4) ou (V,4) em coordenadas de recorte; `resolution` = (H, W).
- Tela: x = (x/w·0,5+0,5)·(W−1)+0,5 e y = (y/w·0,5+0,5)·(H−1)+0,5, sem inverter y.
- Centro do pixel: (px+0,5; py+0,5).
- Profundidade: z/w·0,49999+0,5, e vence a menor.
- `findices` começa em 1; 0 é fundo.
- Baricêntricas com correção de perspectiva: dividir por w e normalizar.
- Algoritmo: candidatos (face, pixel) por caixa em lotes; chave
  `(profundidade quantizada · 2^18) << 32 | (face+1)` com `scatter_reduce("amin")`; depois as
  baricêntricas da face vencedora.

`interpolate(col (1,V,C), findices, barycentric, tri) -> (1,H,W,C)`, igual ao original.

- [ ] Teste `test_front_triangle_wins_and_ids_start_at_one`: dois triângulos sobrepostos com z diferentes.
- [ ] Teste `test_barycentrics_are_perspective_correct`: w diferentes por vértice; o valor no centro bate
  com a fórmula.
- [ ] Teste `test_interpolate_matches_manual_mix`.
- [ ] Falhar → implementar → passar.

### Tarefa 7: referenciais dos motores e textura por projeção

**Arquivos:** criar `tesseract3d/texture/frames.py` e `tesseract3d/texture/projection.py`. Teste:
`tests/test_projection.py`.

**Interfaces:**
- `view_basis(frame: str, view: str) -> (right, up, toward_camera)`, vetores unitários no espaço da malha
  normalizada.
  - `frame` vem do catálogo, por exemplo `"hunyuan"` ou `"triposr"`.
  - Cada frame guarda: o eixo para onde aponta a frente, se o eixo x da imagem está espelhado, e o sinal
    do ângulo da vista "esquerda".
- `to_hunyuan(frame) -> 3x3`: leva a malha para o referencial que a pintura por IA espera.
- `project_views(mesh: PolyMesh, images: dict[str, PIL.Image], frame: str, n_points: int = 2_000_000,
  device="cpu") -> ColorField`:
  - pontos amostrados por área na superfície;
  - câmera ortográfica alinhada pela caixa da máscara alfa; com máscara vazia, usa a imagem inteira
    (Foco 3);
  - visibilidade pelo mapa de profundidade (`torch_raster`, 1024 px, tolerância 0,5% da altura);
  - peso das vistas = max(0, n·d)²;
  - ponto sem vista visível recebe a cor atravessada da vista mais alinhada.
- **Calibração:** gerar uma caneca assimétrica sintética (alça à direita e faixa vermelha na frente) em cada
  motor. Conferir onde a alça e a faixa caem e gravar o `frame` de cada um no catálogo.

- [ ] Teste `test_front_half_colors_land_on_the_right_side`: esfera; imagem com metade esquerda vermelha e
  metade direita azul; frame `"hunyuan"`; pontos com x da imagem > 0 saem azuis.
- [ ] Teste `test_back_points_get_through_projection`.
- [ ] Teste `test_empty_mask_uses_whole_image` (Foco 3).
- [ ] Falhar → implementar → passar.
- [ ] Calibração na placa para cada motor de forma, com o `frame` registrado e comentado no catálogo.

### Tarefa 8: worker com textura e imagem, campo por trabalho, texto no trabalho

**Arquivos:** modificar `tesseract3d/worker.py`, `tesseract3d/worker_client.py`, `tesseract3d/jobs.py`,
`tesseract3d/studio.py`, `tesseract3d/api.py` e `tesseract3d/engines/debug.py` (`DebugImage`). Testes:
`tests/test_jobs.py` e `tests/test_api.py`.

**Interfaces:**
- `WorkerClient.run_command(cmd, payload, on_progress) -> dict`; `run_generate` passa a usá-lo.
- Worker `texture`:
  - recebe `{job_id, mesh_path, images, method, size, delight, frame, seed, out_path}`;
  - devolve `{type: result, field_path}`;
  - `projection` não carrega modelo; `paint` carrega `hunyuan3d-paint`.
- Worker `image`: recebe `{job_id, model, prompt, seed, width, height, out_path}` e devolve
  `{type: result, image_path, seed}`.
- O worker guarda um modelo carregado por vez, com a chave `(id, device)`, sejam motores de forma, a
  pintura ou o texto → imagem.
- `JobManager._texture_field(job, spec) -> ColorField | None`, com cache em
  `jobs/<id>/texture/<field_key>.npz`.
- `JobManager.generate_image(prompt, seed=-1, model="z-image-turbo") -> dict`:
  - devolve `{upload_id, url, path, seed}`;
  - usa a mesma trava do worker.
- `JobSpec.prompt: str | None`. Um trabalho com `prompt` e sem imagens gera a imagem antes da forma.
- API:
  - `POST /api/images/generate {prompt, seed}`;
  - `JobCreate.prompt`;
  - validações: texto entre 3 e 1000 caracteres; recusa na hora, com o nome do modelo a baixar, quando a
    pintura ou o texto → imagem não estão instalados (Foco 2).

- [ ] Teste `test_texture_field_is_cached_per_setting` (Foco 4):
  - debug-sphere com `texture=projection`;
  - a segunda variante igual não chama o worker de novo (contador);
  - outra resolução gera outro arquivo;
  - a variante antiga continua igual.
- [ ] Teste `test_prompt_job_generates_the_image_first` (`debug-image` + `debug-sphere`;
  `inputs/front.png` existe).
- [ ] Teste `test_missing_paint_or_text_model_is_refused_up_front` (HTTP 400 com o nome do modelo).
- [ ] Teste `test_image_endpoint_returns_an_upload`.
- [ ] Falhar → implementar → passar.

### Tarefa 9: interface

**Arquivos:** modificar `ui/src/api.ts`, `ui/src/views/Generate.tsx`, `ui/src/views/Models.tsx`,
`ui/src/components/Viewer.tsx`, `ui/src/views/Batch.tsx` e `ui/src/styles.css`.

- Gerar:
  - modo de entrada "Texto": campo de descrição, botão "Gerar imagem", a imagem gerada no lugar da
    frente e "Gerar outra";
  - a lista de motores mostra só `kind == "shape"`;
  - seção "Textura": Nenhuma, Projeção da foto ou Pintura por IA (desabilitada, com aviso de baixar,
    quando não instalada); resolução 1024, 2048 ou 4096; "Tirar luz e sombra da foto" (só na pintura).
- Modelos: grupos "Motores 3D", "Texturas" e "Texto → imagem".
- Visualizador: no modo Cor, o material com textura do GLB aparece.
- Ficha: "Textura 2048 px" quando houver.
- Lote: opção de textura e uma lista de descrições (uma por linha) como fonte.
- [ ] `npm run build` em `ui/` passa (tsc + vite).
- [ ] Conferir no navegador: modo Texto, seção Textura e um modelo com textura no visualizador.

### Tarefa 10: TripoSG

**Arquivos:** criar `tesseract3d/vendor/triposg/` (cópia do upstream @ fc5c409, com `LICENSE` e `NOTICE`) e
`tesseract3d/engines/triposg.py`. Teste: `tests/test_highres_engines.py`.

**Interfaces:**
- `TripoSGEngine(Engine)`, com parâmetros:
  - `steps` (int, padrão 50);
  - `guidance` (7,0);
  - `resolution` (as escolhas de 256 a 2048, padrão 512);
  - `seed`.
- A imagem entra no formato do upstream: recorte, fundo branco, quadrado com margem.
- A superfície sai de `extract_surface` sobre o SDF do VAE, com o sinal ajustado para positivo dentro.
- `jaxtyping` e `typeguard` são trocados por um stub local; não há `diso`.

- [ ] Teste com pipeline falso: 768 passa pelos blocos e devolve malha fechada; os parâmetros chegam ao
  pipeline.
- [ ] Rodar na placa: 512 e 1024 com a cadeira; anotar tempo, VRAM e faces.

### Tarefa 11: Hunyuan3D-2.1 e Hunyuan3D-2 completo

**Arquivos:** criar `tesseract3d/vendor/hy3dshape/` (só o necessário para a inferência, @ 82920d6, com
`LICENSE`) e `tesseract3d/engines/hunyuan21.py`. Teste: `tests/test_highres_engines.py`.

**Interfaces:**
- `Hunyuan21Engine`: mesmos parâmetros dos Hunyuan atuais e decodificação em blocos acima de 512.
- `HunyuanFullEngine(_HunyuanEngine)` com `REPO="tencent/Hunyuan3D-2"` e
  `SUBFOLDER="hunyuan3d-dit-v2-0-turbo"`.

- [ ] Teste com pipeline falso para o 2.1 (blocos em 768).
- [ ] Rodar na placa: os dois motores em 384 e 1024.

### Tarefa 15: TRELLIS, várias vistas com cor (acréscimo aprovado em 15/12/2026)

Executada depois da Tarefa 11 e antes da 12. A pessoa aprovou o download de 4,05 GB:
`microsoft/TRELLIS-image-large` (MIT), sem os codificadores e o decodificador de campo de radiância,
mais `facebook/dinov2-with-registers-large` (Apache 2.0).

**Arquivos:** criar `tesseract3d/vendor/trellis/` (só o necessário do repositório oficial, lido antes) e
`tesseract3d/engines/trellis.py`; modificar `tesseract3d/texture/frames.py` (`FRONTS["trellis"]`).
Teste: `tests/test_trellis.py`.

**Interfaces:**
- `TrellisEngine` (motor de forma com cor; entrada única ou várias vistas), com
  `generate(images, params, progress) -> RawMesh` com cor por vértice.
- Tudo em PyTorch puro, sem compilar nada:
  - atenção por `scaled_dot_product_attention`, inclusive a esparsa em janelas;
  - convolução esparsa submanifold por tabela de vizinhos e multiplicação por deslocamento;
  - DINOv2 com registradores pelo `transformers` (`hidden_states[-1]` = `x_prenorm`).
- Várias fotos: modo "stochastic" do `run_multi_image` original (uma foto por passo).
- Cor: a do decodificador de malha quando existir; senão, a das gaussianas, levada aos pontos da
  superfície.

- [ ] Testes sem pesos:
  - a convolução esparsa bate com a convolução densa 3D nos voxels ativos;
  - a atenção em janelas bate com a atenção feita janela por janela;
  - o modo de várias fotos alterna a condição a cada passo.
- [ ] Rodar na placa: uma foto e quatro fotos; tempo, VRAM e o resultado no visualizador.
- [ ] Calibrar a frente do TRELLIS como nas Tarefas 7 e 10.

### Tarefa 16: TRELLIS de texto XL e Large (acréscimo escolhido em 15/12/2026)

**Arquivos:** criar `tesseract3d/engines/trellis_text.py` e `tesseract3d/mesh/preview.py`; modificar
`engines/trellis.py` (a parte comum vira `TrellisBase`), `engines/base.py` (`generate_from_text`), `engines/debug.py`
(`DebugText`), `engines/catalog.py`, `worker.py`, `jobs.py`, `studio.py`, `api.py` e as telas Gerar e Lote.

- Motor de texto direto: `input_modes == ("text",)`; a descrição vai do trabalho ao worker sem a etapa da imagem.
- O CLIP ViT-L/14 lê o texto (77 tokens; a negativa é o texto vazio); guia 7,5 nas duas etapas entre t = 0,5 e 0,95.
- Sem foto: miniatura renderizada do próprio modelo; projeção e pintura por IA recusadas com explicação.
- [x] Testes em `tests/test_trellis.py`, `tests/test_jobs.py`, `tests/test_api.py` e `tests/test_mesh.py`.
- [x] Na placa: XL e Large, e um trabalho pela tela.

### Tarefa 17: BLIP-3D (acréscimo escolhido em 15/12/2026)

Texto, uma foto ou 2 a 4 vistas, com PBR. Licença CC BY-NC 4.0 (uso não comercial). Só entra se rodar sem as
extensões CUDA compiladas (flex_gemm, cumesh, o_voxel, nvdiffrast) e sem pesos fechados por cadastro.

### Tarefa 12: pintura por IA

**Arquivos:** criar `tesseract3d/texture/paint.py`. Teste: `tests/test_paint.py`.

**Interfaces:** `HunyuanPaint`, com `load(device, progress)`, `unload()` e
`paint(mesh, image, frame, size, delight, seed, progress) -> ColorField`. Ele:
- instala `torch_raster` como `sys.modules["custom_rasterizer"]`;
- troca `UNet2p5DConditionModel.from_pretrained` para ler o `.safetensors`;
- liga `enable_model_cpu_offload`;
- decima uma cópia para 40 mil faces e gira para `to_hunyuan(frame)`;
- pula a remoção de luz quando `delight=False`;
- gira o resultado de volta e converte a textura em `ColorField` (texels cobertos → pontos 3D).
- com várias fotos (acréscimo aprovado em 15/12/2026): a IA pinta a partir da frente e as fotos reais
  entram por cima, pela projeção, onde cada uma vê a superfície.

- [ ] Teste com pipeline falso:
  - o shim está instalado;
  - a malha chegou girada;
  - o campo volta no referencial original;
  - a cor de um texel chega ao ponto certo.
- [ ] Rodar na placa: cadeira com o Hunyuan mini; tempo, VRAM e o resultado no visualizador.

### Tarefa 13: texto → imagem

**Arquivos:** criar `tesseract3d/engines/text2image.py`. Teste: `tests/test_text2image.py`.

**Interfaces:**
- `ZImageGenerator`, com `load(device, progress)`, `unload()` e
  `generate(prompt, seed, width=1024, height=1024, steps=8, progress) -> PIL.Image`.
- Carrega em bf16. A rede principal fica com pesos em fp8 por camada (`enable_layerwise_casting`) e o
  restante com `enable_model_cpu_offload`.
- O texto recebe o complemento "objeto inteiro, centralizado, fundo branco liso, luz de estúdio", em
  inglês, que é o idioma do modelo.

- [ ] Teste com pipeline falso: o complemento entra no texto, a semente é respeitada e o tamanho chega
  ao pipeline.
- [ ] Rodar na placa: tempo, VRAM e a imagem; depois, texto → 3D de ponta a ponta.

### Tarefa 14: agentes, documentação e verificação final

**Arquivos:** modificar `tesseract3d/agent_tools.py`, `tesseract3d/batch.py` e `README.md` (seções de
motores, texturas e texto; o resto é da outra sessão).

- `generate_3d` aceita `prompt`, `texture`, `texture_size` e `delight`; `list_models` mostra os tipos.
- O lote aceita `prompts` (lista de textos).
- [ ] Testes em `tests/test_agent_tools.py` e `tests/test_images_batch.py`.
- [ ] Suíte inteira (`pytest -q`) e `npm run build` passando.
- [ ] Mensagem final: números das execuções na placa, licenças e o que ficou de fora.
