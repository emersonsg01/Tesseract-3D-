# Portado do BLIP-3D (Salesforce, CC BY-NC 4.0; commit a9a4fa5) pelo Tesseract 3D Studio em 2026-12-15.
# Uso não comercial. De blip3d/cond/prompts.py e da leitura do texto pelo Qwen3-VL na preparação dos dados.
#
# Mudanças: só o caminho do texto (sem imagens); encode_text junta o que o original faz em duas etapas
# (guarda os estados do Qwen com a máscara dos tokens de conversa e os filtra ao montar a condição): aqui os
# tokens de conversa saem logo, o que dá a mesma condição (ver tests/test_blip3d.py).
from __future__ import annotations

from typing import Set

import torch

PREFIX = "[3D Gen] "
TEXT_TEMPLATES = ("Generate a 3D asset: {c}", "Create a 3D model of: {c}", "Make this in 3D: {c}")
_STRUCTURAL = ("<|im_start|>", "<|im_end|>", "<|vision_start|>", "<|vision_end|>", "<think>", "</think>")
_ROLES = ("user", "assistant")


def text_prompt(caption: str, template: int = 0) -> str:
    """O pedido como o BLIP-3D treinou; na geração o original usa o primeiro modelo de frase."""
    return PREFIX + TEXT_TEMPLATES[template % len(TEXT_TEMPLATES)].format(c=caption)


def chat_text(processor, prompt: str) -> str:
    return processor.apply_chat_template([{"role": "user", "content": prompt}],
                                         tokenize=False, add_generation_prompt=True)


def structural_token_ids(tokenizer) -> Set[int]:
    """As marcas da conversa e os papéis ("user", "assistant"), que não entram na condição."""
    ids: Set[int] = set()
    for name in _STRUCTURAL:
        tid = tokenizer.convert_tokens_to_ids(name)
        if isinstance(tid, int) and tid >= 0:
            ids.add(tid)
    for role in _ROLES:
        ids.update(tokenizer(role, add_special_tokens=False).input_ids)
    return ids


@torch.no_grad()
def encode_text(qwen, processor, caption: str, device) -> torch.Tensor:
    """Os estados da última camada do Qwen3-VL para a descrição, sem os tokens de conversa: [tokens, 2048] fp16."""
    chat = chat_text(processor, text_prompt(caption))
    ids = processor(text=[chat], return_tensors="pt")["input_ids"].to(device)
    hidden = qwen.model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).last_hidden_state[0]
    drop = torch.tensor(sorted(structural_token_ids(processor.tokenizer)), dtype=ids.dtype, device=ids.device)
    keep = ~torch.isin(ids[0], drop)
    return hidden[keep].to(torch.float16)
