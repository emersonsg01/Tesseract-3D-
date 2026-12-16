# TripoSG (cópia do código de inferência)

Origem: https://github.com/VAST-AI-Research/TripoSG, commit em `UPSTREAM_COMMIT`.

- `LICENSE`: MIT, do repositório. `NOTICE`: créditos do original.
- Parte do código vem do HunyuanDiT (Tencent Hunyuan Community License, no cabeçalho de
  `models/transformers/triposg_transformer.py`) e do FlashVDM (`LICENSE-FlashVDM`).
- Fora da cópia: `inference_utils.py` (precisa do `diso`), o modo rabisco e os scripts.
- Modificado: `pipelines/pipeline_triposg.py` devolve os latentes em vez da malha;
  os `__init__.py` vazios de `triposg/`, `models/` e `pipelines/` foram acrescentados.
