"""Texto → imagem com o Z-Image Turbo, testado com um pipeline falso."""
from __future__ import annotations

import pytest
from PIL import Image

from tesseract3d.engines import catalog
from tesseract3d.engines.base import EngineError
from tesseract3d.engines.text2image import OBJECT_SUFFIX, ZImageGenerator, object_prompt


class FakePipeline:
    def __init__(self):
        self.calls = []

    def __call__(self, **kw):
        self.calls.append(kw)
        for step in range(kw["num_inference_steps"]):
            kw["callback_on_step_end"](self, step, 0, {})
        return type("Out", (), {"images": [Image.new("RGB", (kw["width"], kw["height"]), "white")]})()


def _generator():
    gen = ZImageGenerator(catalog.get_engine_info("z-image-turbo"), "unused")
    gen.pipe = FakePipeline()
    return gen


def test_the_description_gets_the_whole_object_on_white_suffix_in_english():
    assert object_prompt("a red chair") == "a red chair, " + OBJECT_SUFFIX
    assert object_prompt("  a red chair.  ") == "a red chair, " + OBJECT_SUFFIX
    assert "white background" in OBJECT_SUFFIX and "centered" in OBJECT_SUFFIX


def test_seed_size_and_steps_reach_the_pipeline():
    gen = _generator()
    steps = []
    img = gen.generate_image("a lamp", {"seed": 42, "width": 768, "height": 1024, "steps": 6},
                             lambda f, m: steps.append(m))
    call = gen.pipe.calls[0]
    assert img.size == (768, 1024) and gen.last_seed == 42
    assert call["prompt"] == object_prompt("a lamp") and call["width"] == 768 and call["height"] == 1024
    assert call["num_inference_steps"] == 6 and call["guidance_scale"] == 0.0
    assert call["generator"].initial_seed() == 42
    assert steps[-1] == "Passo 6 de 6"


def test_the_same_seed_gives_the_same_generator_and_steps_default_to_the_turbo_nine():
    gen = _generator()
    gen.generate_image("a lamp", {"seed": 5}, lambda f, m: None)
    gen.generate_image("a lamp", {"seed": 5}, lambda f, m: None)
    first, second = gen.pipe.calls
    assert first["generator"].initial_seed() == second["generator"].initial_seed() == 5
    assert first["num_inference_steps"] == 9 and (first["width"], first["height"]) == (1024, 1024)


def test_sizes_are_rounded_to_what_the_model_accepts():
    gen = _generator()
    img = gen.generate_image("a lamp", {"seed": 1, "width": 1000, "height": 70}, lambda f, m: None)
    assert img.size == (1008, 256)


def test_it_refuses_the_cpu():
    with pytest.raises(EngineError):
        ZImageGenerator(catalog.get_engine_info("z-image-turbo"), "unused").load("cpu", lambda f, m: None)
