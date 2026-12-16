<!-- Gerado por scripts/gerar_docs.py: não edite à mão. -->


# Motores e modelos (versão 0.1.0)

Lista tirada do catálogo do programa (`tesseract3d/engines/catalog.py`). Os modelos são baixados na tela **Modelos** ou com `tesseract3d models download <id> --accept-license`.

| Id | Nome | Tipo | Entrada | Onde roda | Cor | Memória de vídeo mínima | Download | Licença |
|---|---|---|---|---|---|---|---|---|
| `hunyuan3d-2mini-turbo` | Hunyuan3D-2 mini Turbo | Forma 3D | 1 imagem | placa de vídeo, placa + RAM, processador | não | 6 GB | 4,2 GB | [Tencent Hunyuan 3D 2.0 Community License](https://huggingface.co/tencent/Hunyuan3D-2mini/blob/main/LICENSE) |
| `hunyuan3d-2mv-turbo` | Hunyuan3D-2 multivista Turbo | Forma 3D | várias vistas | placa de vídeo, placa + RAM | não | 8 GB | 5,3 GB | [Tencent Hunyuan 3D 2.0 Community License](https://huggingface.co/tencent/Hunyuan3D-2mv/blob/main/LICENSE) |
| `hunyuan3d-2-turbo` | Hunyuan3D-2 Turbo | Forma 3D | 1 imagem | placa de vídeo, placa + RAM | não | 8 GB | 5,3 GB | [Tencent Hunyuan 3D 2.0 Community License](https://huggingface.co/tencent/Hunyuan3D-2/blob/main/LICENSE.txt) |
| `hunyuan3d-21` | Hunyuan3D-2.1 | Forma 3D | 1 imagem | placa de vídeo, placa + RAM | não | 10 GB | 7,4 GB | [Tencent Hunyuan 3D 2.1 Community License](https://huggingface.co/tencent/Hunyuan3D-2.1/blob/main/LICENSE) |
| `triposg` | TripoSG | Forma 3D | 1 imagem | placa de vídeo | não | 8 GB | 7,9 GB | [MIT](https://huggingface.co/VAST-AI/TripoSG) |
| `trellis` | TRELLIS | Forma 3D | 1 imagem, várias vistas | placa de vídeo | sim | 8 GB | 4,1 GB | [MIT](https://huggingface.co/microsoft/TRELLIS-image-large) |
| `mapanything` | MapAnything | Forma 3D | 1 imagem, várias vistas | placa de vídeo | sim | 8 GB | 4,9 GB | [Apache 2.0](https://huggingface.co/facebook/map-anything-apache) |
| `instantmesh` | InstantMesh | Forma 3D | 1 imagem | placa de vídeo | sim | 8 GB | 5,4 GB | [Apache 2.0 (código) e CC BY-NC 4.0 (Zero123++)](https://huggingface.co/TencentARC/InstantMesh) |
| `trellis-text-xl` | TRELLIS texto XL | Forma 3D | descrição | placa de vídeo | sim | 8 GB | 6,3 GB | [MIT](https://huggingface.co/microsoft/TRELLIS-text-xlarge) |
| `trellis-text-large` | TRELLIS texto | Forma 3D | descrição | placa de vídeo | sim | 8 GB | 4,5 GB | [MIT](https://huggingface.co/microsoft/TRELLIS-text-large) |
| `blip3d-text` | BLIP-3D texto | Forma 3D | descrição | placa de vídeo | sim | 8 GB | 26,5 GB | [CC BY-NC 4.0](https://huggingface.co/weikaih/BLIP-3D) |
| `triposr` | TripoSR | Forma 3D | 1 imagem | placa de vídeo, processador | sim | 4 GB | 1,7 GB | [MIT](https://huggingface.co/stabilityai/TripoSR) |
| `hunyuan3d-paint` | Hunyuan3D-Paint 2.0 Turbo | Textura | 1 imagem | placa de vídeo | sim | 6 GB | 11,0 GB | [Tencent Hunyuan 3D 2.0 Community License](https://huggingface.co/tencent/Hunyuan3D-2/blob/main/LICENSE.txt) |
| `z-image-turbo` | Z-Image Turbo | Texto → imagem | descrição | placa de vídeo | sim | 8 GB | 32,8 GB | [Apache 2.0](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo) |

## Hunyuan3D-2 mini Turbo (`hunyuan3d-2mini-turbo`)

Forma detalhada a partir de uma imagem, em poucos segundos na placa de vídeo. Gera só a forma, sem cor.

**Licença:** Não vale na União Europeia, no Reino Unido e na Coreia do Sul. Produtos com mais de 1 milhão de usuários por mês precisam de licença da Tencent.

| Parâmetro | Nome na tela | Tipo | Padrão | Mín. | Máx. | Opções | Ajuda |
|---|---|---|---|---|---|---|---|
| `steps` | Passos | int | 5 | 1 | 50 |  | Mais passos dão mais detalhe e levam mais tempo. O modo Turbo foi feito para 5. |
| `octree_resolution` | Resolução da malha | choice | 384 |  |  | 256, 320, 384, 512, 768, 1024, 1536, 2048 | Resoluções maiores capturam detalhes finos. Acima de 512 a forma é extraída em blocos: leva mais tempo e a malha original fica pesada (em 2048 passa de 10 milhões de faces). |
| `guidance` | Fidelidade à imagem | float | 5.0 | 1.0 | 10.0 |  | Quanto o modelo segue a imagem de entrada. |
| `num_chunks` | Tamanho do bloco de decodificação | int | 20000 | 4000 | 200000 |  | Valores menores usam menos memória de vídeo. |
| `seed` | Semente | int | -1 | -1 | 2147483647 |  | Mesmo número = mesmo resultado. -1 sorteia uma nova a cada geração. |

## Hunyuan3D-2 multivista Turbo (`hunyuan3d-2mv-turbo`)

Usa de 2 a 4 vistas (frente, esquerda, costas, direita) para uma forma mais fiel. Gera só a forma, sem cor.

**Licença:** Não vale na União Europeia, no Reino Unido e na Coreia do Sul. Produtos com mais de 1 milhão de usuários por mês precisam de licença da Tencent.

| Parâmetro | Nome na tela | Tipo | Padrão | Mín. | Máx. | Opções | Ajuda |
|---|---|---|---|---|---|---|---|
| `steps` | Passos | int | 5 | 1 | 50 |  | Mais passos dão mais detalhe e levam mais tempo. O modo Turbo foi feito para 5. |
| `octree_resolution` | Resolução da malha | choice | 384 |  |  | 256, 320, 384, 512, 768, 1024, 1536, 2048 | Resoluções maiores capturam detalhes finos. Acima de 512 a forma é extraída em blocos: leva mais tempo e a malha original fica pesada (em 2048 passa de 10 milhões de faces). |
| `guidance` | Fidelidade à imagem | float | 5.0 | 1.0 | 10.0 |  | Quanto o modelo segue a imagem de entrada. |
| `num_chunks` | Tamanho do bloco de decodificação | int | 20000 | 4000 | 200000 |  | Valores menores usam menos memória de vídeo. |
| `seed` | Semente | int | -1 | -1 | 2147483647 |  | Mesmo número = mesmo resultado. -1 sorteia uma nova a cada geração. |

## Hunyuan3D-2 Turbo (`hunyuan3d-2-turbo`)

O modelo completo do Hunyuan3D-2 no modo rápido: mais detalhe que o mini, a partir de uma imagem. Gera só a forma, sem cor.

**Licença:** Não vale na União Europeia, no Reino Unido e na Coreia do Sul. Produtos com mais de 1 milhão de usuários por mês precisam de licença da Tencent.

| Parâmetro | Nome na tela | Tipo | Padrão | Mín. | Máx. | Opções | Ajuda |
|---|---|---|---|---|---|---|---|
| `steps` | Passos | int | 5 | 1 | 50 |  | Mais passos dão mais detalhe e levam mais tempo. O modo Turbo foi feito para 5. |
| `octree_resolution` | Resolução da malha | choice | 384 |  |  | 256, 320, 384, 512, 768, 1024, 1536, 2048 | Resoluções maiores capturam detalhes finos. Acima de 512 a forma é extraída em blocos: leva mais tempo e a malha original fica pesada (em 2048 passa de 10 milhões de faces). |
| `guidance` | Fidelidade à imagem | float | 5.0 | 1.0 | 10.0 |  | Quanto o modelo segue a imagem de entrada. |
| `num_chunks` | Tamanho do bloco de decodificação | int | 20000 | 4000 | 200000 |  | Valores menores usam menos memória de vídeo. |
| `seed` | Semente | int | -1 | -1 | 2147483647 |  | Mesmo número = mesmo resultado. -1 sorteia uma nova a cada geração. |

## Hunyuan3D-2.1 (`hunyuan3d-21`)

A versão mais nova do Hunyuan: forma mais fiel e limpa a partir de uma imagem. Mais lento que os Turbo. Gera só a forma, sem cor.

**Licença:** Não vale na União Europeia, no Reino Unido e na Coreia do Sul. Produtos com mais de 1 milhão de usuários por mês precisam de licença da Tencent.

| Parâmetro | Nome na tela | Tipo | Padrão | Mín. | Máx. | Opções | Ajuda |
|---|---|---|---|---|---|---|---|
| `steps` | Passos | int | 30 | 5 | 100 |  | Mais passos dão mais detalhe e levam mais tempo. 30 é um bom equilíbrio. |
| `octree_resolution` | Resolução da malha | choice | 384 |  |  | 256, 320, 384, 512, 768, 1024, 1536, 2048 | Resoluções maiores capturam detalhes finos. Acima de 512 a forma é extraída em blocos: leva mais tempo e a malha original fica pesada (em 2048 passa de 10 milhões de faces). |
| `guidance` | Fidelidade à imagem | float | 5.0 | 1.0 | 10.0 |  | Quanto o modelo segue a imagem de entrada. |
| `num_chunks` | Tamanho do bloco de decodificação | int | 20000 | 4000 | 200000 |  | Valores menores usam menos memória de vídeo. |
| `seed` | Semente | int | -1 | -1 | 2147483647 |  | Mesmo número = mesmo resultado. -1 sorteia uma nova a cada geração. |

## TripoSG (`triposg`)

Forma de alta fidelidade a partir de uma imagem, com bordas nítidas e detalhes finos. Gera só a forma, sem cor.

**Licença:** Os pesos são MIT. Parte do código vem do HunyuanDiT e do FlashVDM, da Tencent, cujas licenças não valem na União Europeia (o FlashVDM também exclui o Reino Unido e a Coreia do Sul).

| Parâmetro | Nome na tela | Tipo | Padrão | Mín. | Máx. | Opções | Ajuda |
|---|---|---|---|---|---|---|---|
| `steps` | Passos | int | 50 | 8 | 100 |  | Mais passos dão mais detalhe e levam mais tempo. |
| `resolution` | Resolução da malha | choice | 512 |  |  | 256, 384, 512, 768, 1024, 1536, 2048 | Resoluções maiores capturam detalhes finos. Acima de 512 a forma é extraída em blocos: leva mais tempo e a malha original fica pesada (em 2048 passa de 10 milhões de faces). |
| `guidance` | Fidelidade à imagem | float | 7.0 | 1.0 | 15.0 |  | Quanto o modelo segue a imagem de entrada. |
| `seed` | Semente | int | -1 | -1 | 2147483647 |  | Mesmo número = mesmo resultado. -1 sorteia uma nova a cada geração. |

## TRELLIS (`trellis`)

Forma e cor a partir de uma ou de várias fotos do mesmo objeto (frente, lados, costas). Com várias fotos, junta todas num modelo só.

| Parâmetro | Nome na tela | Tipo | Padrão | Mín. | Máx. | Opções | Ajuda |
|---|---|---|---|---|---|---|---|
| `steps` | Passos | int | 12 | 4 | 50 |  | Mais passos dão mais detalhe e levam mais tempo. |
| `seed` | Semente | int | -1 | -1 | 2147483647 |  | Mesmo número = mesmo resultado. -1 sorteia uma nova a cada geração. |

## MapAnything (`mapanything`)

Fotos reais do mesmo objeto, de qualquer ângulo, viram a forma medida das fotos (não inventada). O lado que nenhuma foto mostra sai liso; com fotos de todos os lados, a forma segue o objeto.

| Parâmetro | Nome na tela | Tipo | Padrão | Mín. | Máx. | Opções | Ajuda |
|---|---|---|---|---|---|---|---|
| `detail` | Detalhe da superfície | int | 9 | 6 | 11 |  | Profundidade da reconstrução: mais alto segue detalhes menores e leva mais tempo. |
| `known_sides` | Usar o lado de cada foto | bool | True |  |  |  | Diz ao modelo que as fotos são frente, esquerda, costas e direita (90° entre elas). Desligue se as fotos foram tiradas em ângulos diferentes desses. |

## InstantMesh (`instantmesh`)

De uma foto, desenha 6 vistas do objeto em volta dele (Zero123++) e junta as 6 numa malha com cor. Bom para objetos com detalhes dos lados.

**Licença:** Os pesos do Zero123++, que desenha as vistas, só podem ser usados para fins não comerciais (a UNet do InstantMesh é derivada deles). Confira a licença antes de usar os modelos gerados num trabalho pago.

| Parâmetro | Nome na tela | Tipo | Padrão | Mín. | Máx. | Opções | Ajuda |
|---|---|---|---|---|---|---|---|
| `steps` | Passos | int | 75 | 20 | 100 |  | Passos do desenho das 6 vistas: mais passos dão vistas mais limpas e levam mais tempo. |
| `seed` | Semente | int | -1 | -1 | 2147483647 |  | Mesmo número = mesmo resultado. -1 sorteia uma nova a cada geração. |

## TRELLIS texto XL (`trellis-text-xl`)

Forma e cor direto de uma descrição, sem foto.

**Dica para a descrição:** Um objeto só, descrito em inglês: o CLIP, que lê o texto para o TRELLIS, só entende inglês.

| Parâmetro | Nome na tela | Tipo | Padrão | Mín. | Máx. | Opções | Ajuda |
|---|---|---|---|---|---|---|---|
| `steps` | Passos | int | 25 | 4 | 50 |  | Mais passos dão mais detalhe e levam mais tempo. |
| `seed` | Semente | int | -1 | -1 | 2147483647 |  | Mesmo número = mesmo resultado. -1 sorteia uma nova a cada geração. |

## TRELLIS texto (`trellis-text-large`)

Forma e cor direto de uma descrição, sem foto; menor e um pouco menos detalhado que o XL.

**Dica para a descrição:** Um objeto só, descrito em inglês: o CLIP, que lê o texto para o TRELLIS, só entende inglês.

| Parâmetro | Nome na tela | Tipo | Padrão | Mín. | Máx. | Opções | Ajuda |
|---|---|---|---|---|---|---|---|
| `steps` | Passos | int | 25 | 4 | 50 |  | Mais passos dão mais detalhe e levam mais tempo. |
| `seed` | Semente | int | -1 | -1 | 2147483647 |  | Mesmo número = mesmo resultado. -1 sorteia uma nova a cada geração. |

## BLIP-3D texto (`blip3d-text`)

Forma e cor direto de uma descrição, com o TRELLIS.2 e um leitor de texto maior que o CLIP. Mais lento que o TRELLIS texto. Só para uso não comercial.

**Licença:** O código e os pesos do BLIP-3D só podem ser usados para fins não comerciais. Confira a licença antes de usar os modelos gerados com ele em um trabalho pago.

**Dica para a descrição:** Um objeto só. O modelo aprendeu com descrições em inglês, que funcionam melhor.

| Parâmetro | Nome na tela | Tipo | Padrão | Mín. | Máx. | Opções | Ajuda |
|---|---|---|---|---|---|---|---|
| `steps` | Passos | int | 24 | 4 | 50 |  | Passos de cada uma das três etapas. Mais passos dão mais detalhe e levam mais tempo. |
| `seed` | Semente | int | -1 | -1 | 2147483647 |  | Mesmo número = mesmo resultado. -1 sorteia uma nova a cada geração. |

## TripoSR (`triposr`)

Modelo leve, com cor por vértice. Roda na placa de vídeo em segundos ou no processador em cerca de um minuto.

| Parâmetro | Nome na tela | Tipo | Padrão | Mín. | Máx. | Opções | Ajuda |
|---|---|---|---|---|---|---|---|
| `mc_resolution` | Resolução da malha | choice | 256 |  |  | 128, 192, 256, 320, 384, 512, 768, 1024, 1536, 2048 | Resoluções maiores capturam detalhes finos. Acima de 512 a forma é extraída em blocos: leva mais tempo e a malha original fica pesada (em 2048 passa de 10 milhões de faces). |
| `foreground_ratio` | Ocupação do objeto | float | 0.85 | 0.5 | 1.0 |  | Quanto do quadro o objeto ocupa antes de gerar. |
| `threshold` | Limiar da superfície | float | 25.0 | 5.0 | 50.0 |  | Valores menores engordam o modelo; maiores afinam. |
| `chunk_size` | Tamanho do bloco | int | 8192 | 1024 | 65536 |  | Valores menores usam menos memória. |

## Hunyuan3D-Paint 2.0 Turbo (`hunyuan3d-paint`)

Pinta a textura do modelo a partir da foto, e pode tirar a luz e a sombra da foto antes. Funciona com qualquer motor 3D.

**Licença:** Não vale na União Europeia, no Reino Unido e na Coreia do Sul. Produtos com mais de 1 milhão de usuários por mês precisam de licença da Tencent.

## Z-Image Turbo (`z-image-turbo`)

Cria a imagem do objeto a partir de um texto, para depois virar 3D.

| Parâmetro | Nome na tela | Tipo | Padrão | Mín. | Máx. | Opções | Ajuda |
|---|---|---|---|---|---|---|---|
| `steps` | Passos | int | 9 | 4 | 20 |  | O modo Turbo foi feito para 9 passos. |
| `seed` | Semente | int | -1 | -1 | 2147483647 |  | Mesmo número = mesmo resultado. -1 sorteia uma nova a cada geração. |
