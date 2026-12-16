"""Mensagens de erro dos motores: curtas e úteis para quem usa o programa."""
from __future__ import annotations

from tesseract3d.engines.base import EngineError, friendly_error


def test_long_error_is_cut_to_one_short_line():
    exc = RuntimeError("deu ruim em " + ", ".join(f"camada{i}" for i in range(2000)))
    message = friendly_error(exc)
    assert len(message) <= 300
    assert message.startswith("RuntimeError: deu ruim em camada0")
    assert message.endswith("…")


def test_multiline_error_keeps_first_line_and_points_to_log():
    message = friendly_error(ValueError("primeira linha\nsegunda linha"))
    assert "segunda" not in message
    assert message.startswith("ValueError: primeira linha")
    assert "worker.log" in message


def test_weights_that_do_not_match_the_libraries_get_a_clear_message():
    exc = RuntimeError(
        "Error(s) in loading state_dict for SingleImageEncoder:\n\tMissing key(s) in state_dict: "
        + ", ".join(f'"layer.{i}.q_proj.weight"' for i in range(500))
    )
    message = friendly_error(exc)
    assert len(message) <= 300
    assert "SingleImageEncoder" in message
    assert "setup.ps1" in message


def test_engine_errors_pass_through():
    assert friendly_error(EngineError("Imagem vazia.")) == "Imagem vazia."
