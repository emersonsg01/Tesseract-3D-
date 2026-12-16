# blip3d (BLIP-3D, o caminho da geração por texto)

Origem: https://github.com/SalesforceAIResearch/BLIP-3D, commit em `UPSTREAM_COMMIT`. Licença
**CC BY-NC 4.0** em `LICENSE.txt`: **só para uso não comercial**. Os pesos (https://huggingface.co/weikaih/BLIP-3D)
têm a mesma licença.

O BLIP-3D treinou três fluxos (estrutura, forma e cor) sobre os decodificadores do TRELLIS.2-4B, com o texto
lido pelo Qwen3-VL-2B-Instruct e levado ao espaço da condição por um conector pequeno em cada torre. Os
fluxos, os decodificadores e a malha estão em `vendor/trellis2`; aqui fica só o que é do BLIP-3D.

## O que está aqui

- `prompts.py`: o pedido (`"[3D Gen] Generate a 3D asset: ..."`) no modelo de conversa do Qwen e a leitura
  dos estados da última camada, sem as marcas de conversa nem os papéis.
- `connector.py`: o conector (projeção de 2048 para 1024 canais e dois blocos de atenção) e a condição do
  texto com a negativa (o mesmo texto zerado), cada uma com o código do segmento de texto.
- `presets.py`: as predefinições do texto (passos, guia, "CFG rescale", intervalo e deformação do tempo de
  cada etapa).
- `checkpoint.py`: os nomes dos pesos lançados ("v12") e a configuração das três torres.

## Fora da cópia

Treino, dados, avaliação, o condicionamento por imagem (DINOv3, de acesso restrito), os códigos de vista e
de posição de imagem, o laço unificado e o caminho de 1024 voxels.
