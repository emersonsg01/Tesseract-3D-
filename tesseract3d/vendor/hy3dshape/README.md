# hy3dshape (Hunyuan3D-2.1, cópia do código de inferência da forma)

Origem: https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1, pasta `hy3dshape/hy3dshape`, commit em
`UPSTREAM_COMMIT`. Licença em `LICENSE` (Tencent Hunyuan 3D 2.1 Community License) e créditos em `NOTICE`.

- Fora da cópia: pós-processadores, carregadores de dados, treino, difusão de treino, visualizadores e `rembg.py`.
- Modificado: `__init__.py` (sem os pós-processadores) e `models/denoisers/moe_layers.py` (sem o import do
  `timm`, que não é usado).
- O programa não usa `from_pretrained`/`smart_load_model` (que baixaria do Hugging Face): o adaptador
  `tesseract3d/engines/hunyuan21.py` lê os arquivos locais e só aceita as classes esperadas no `config.yaml`.
