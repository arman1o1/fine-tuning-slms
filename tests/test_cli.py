"""Tests for the `ft-slm` command-line interface."""

from __future__ import annotations

import json

import pytest

from fine_tuning_slms.cli import main


def test_cli_presets_json(capsys: pytest.CaptureFixture[str]) -> None:
    code = main(["presets", "--json"])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert "bert-pytorch" in payload
    assert "roberta-pytorch" in payload
    assert "roberta-trainer" in payload


def test_cli_presets_plain_text(capsys: pytest.CaptureFixture[str]) -> None:
    code = main(["presets"])
    assert code == 0
    out = capsys.readouterr().out
    assert "bert-base-cased" in out
    assert "FacebookAI/roberta-base" in out


def test_cli_info_json(capsys: pytest.CaptureFixture[str]) -> None:
    code = main(["info", "--json"])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["package"] == "fine-tuning-slms"
    assert "dependencies" in payload
    assert "torch" in payload["dependencies"]


def test_cli_train_dry_run_applies_overrides(capsys: pytest.CaptureFixture[str]) -> None:
    code = main(
        [
            "train",
            "--preset",
            "bert-pytorch",
            "--epochs",
            "5",
            "--batch-size",
            "32",
            "--max-train-samples",
            "500",
            "--dry-run",
        ]
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["model_checkpoint"] == "bert-base-cased"
    assert payload["epochs"] == 5
    assert payload["batch_size"] == 32
    assert payload["max_train_samples"] == 500
    assert payload["backend"] == "pytorch"


def test_cli_version_exits_zero(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert "ft-slm" in capsys.readouterr().out


def test_cli_invalid_train_config_returns_exit_2(capsys: pytest.CaptureFixture[str]) -> None:
    code = main(["train", "--lr", "nan", "--dry-run"])
    assert code == 2
    assert "error:" in capsys.readouterr().err


def test_cli_safe_print_survives_cp1252_console(monkeypatch: pytest.MonkeyPatch) -> None:
    from fine_tuning_slms import cli

    captured: list[str] = []

    class _Cp1252Out:
        encoding = "cp1252"

        def write(self, data: str) -> int:
            data.encode("cp1252")
            captured.append(data)
            return len(data)

        def flush(self) -> None:
            pass

    monkeypatch.setattr("sys.stdout", _Cp1252Out())
    cli._safe_print("Result: caf\u00e9 \u2192 \u2603")
    assert any("caf" in chunk for chunk in captured)
