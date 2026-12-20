"""Unit tests for eval/local_llm_draft.py (H36, zero network/GPU required)."""

from __future__ import annotations

import json
import os
import urllib.error
from pathlib import Path
from typing import Self
from unittest.mock import patch

import pytest

from eval import local_llm_draft as mod


class _FakeResponse:
    def __init__(self, payload: dict) -> None:
        self._data = json.dumps(payload, ensure_ascii=False).encode("utf-8")

    def read(self) -> bytes:
        return self._data

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> bool:
        return False


@pytest.mark.parametrize(
    "endpoint",
    [
        "http://127.0.0.1:11434",
        "http://localhost:11434/",
        "http://[::1]:11434",
    ],
)
def test_validate_local_endpoint_accepts_loopback(endpoint: str) -> None:
    assert mod.validate_local_endpoint(endpoint).startswith("http://")


@pytest.mark.parametrize(
    "endpoint",
    [
        "https://api.openai.com",
        "http://192.168.0.10:11434",
        "http://user:pass@127.0.0.1:11434",
        "ftp://localhost:11434",
        "http://localhost:11434?x=1",
    ],
)
def test_validate_local_endpoint_rejects_unsafe(endpoint: str) -> None:
    with pytest.raises(ValueError):
        mod.validate_local_endpoint(endpoint)


@pytest.mark.parametrize(
    "model",
    ["glm-4.7:cloud", "qwen3-coder:cloud", "foo:cloud-latest", "bar-cloud", ""],
)
def test_validate_local_model_rejects_cloud_or_empty(model: str) -> None:
    with pytest.raises(ValueError):
        mod.validate_local_model(model)


def test_validate_local_model_accepts_local_tags() -> None:
    assert mod.validate_local_model("vic-coder") == "vic-coder"
    assert mod.validate_local_model("qwen2.5-coder:3b") == "qwen2.5-coder:3b"
    assert mod.validate_local_model("gemma3:4b") == "gemma3:4b"


@pytest.mark.parametrize(
    "bad_name",
    [
        "Civ6Debug.sqlite",
        "game.civ6save",
        "Units.xml",
        "GameCore.dll",
        ".env",
        "api_key.txt",
    ],
)
def test_validate_input_path_blocks_raw_or_secret_files(bad_name: str) -> None:
    with pytest.raises(ValueError):
        mod.validate_input_path(Path(bad_name))


def test_truncate_text_marks_omitted_chars() -> None:
    out = mod.truncate_text("a" * 120, 50)
    assert out.startswith("a" * 50)
    assert "[TRUNCATED: 70 chars omitted]" in out


def test_dry_run_log_summary_does_not_call_http(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    summary = tmp_path / "summary.md"
    summary.write_text(
        "| 지표 | 값 |\n|---|---:|\n| 평가 횟수 | 70 |\n", encoding="utf-8"
    )
    with patch("urllib.request.urlopen") as mocked:
        code = mod.main(["log-summary", "--log-file", str(summary), "--dry-run"])
    assert code == 0
    mocked.assert_not_called()
    payload = json.loads(capsys.readouterr().out)
    assert payload["model"] == mod.DEFAULT_DOCS_MODEL
    assert payload["options"]["num_ctx"] == mod.DEFAULT_DOCS_NUM_CTX
    assert "평가 횟수 | 70" in payload["messages"][1]["content"]


def test_log_summary_appends_banner_and_verbatim_table(tmp_path: Path) -> None:
    summary = tmp_path / "summary.md"
    out_file = tmp_path / "draft.md"
    raw_table = "| 지표 | 값 |\n|---|---:|\n| 최고 fitness | 0.3125 |"
    summary.write_text(raw_table, encoding="utf-8")
    fake = _FakeResponse({"message": {"content": "요약 초안입니다."}})
    with patch("urllib.request.urlopen", return_value=fake):
        code = mod.main(
            ["log-summary", "--log-file", str(summary), "--out", str(out_file)]
        )
    assert code == 0
    text = out_file.read_text(encoding="utf-8")
    assert "로컬 LLM 자동 초안" in text
    assert "요약 초안입니다." in text
    assert raw_table in text


def test_log_summary_invokes_rl_log_summary_for_jsonl(tmp_path: Path) -> None:
    jsonl = tmp_path / "train.jsonl"
    jsonl.write_text("{}\n", encoding="utf-8")
    with patch.object(mod, "_run_subprocess", return_value="| 지표 | 값 |\n") as runner:
        out = mod.load_log_summary_text(jsonl, None, tmp_path / "archive.json")
    assert out == "| 지표 | 값 |"
    cmd = runner.call_args.args[0]
    assert "-m" in cmd and "rl.log_summary" in cmd and "--archive" in cmd


def test_pr_draft_and_handoff_dry_run(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    diff_file = tmp_path / "change.diff"
    diff_file.write_text("diff --git a/x.py b/x.py\n+pass\n", encoding="utf-8")
    code = mod.main(
        ["pr-draft", "--task-id", "H37", "--diff-file", str(diff_file), "--dry-run"]
    )
    assert code == 0
    pr_payload = json.loads(capsys.readouterr().out)
    assert pr_payload["model"] == mod.DEFAULT_CODER_MODEL
    assert "H37: ..." in pr_payload["messages"][1]["content"]

    code = mod.main(
        [
            "handoff-draft",
            "--task-id",
            "A33",
            "--owner",
            "astra",
            "--branch",
            "a33-test",
            "--base-ref",
            "origin/main",
            "--allowed",
            "rl/",
            "--forbidden",
            "sim/",
            "--context",
            "24차 완료",
            "--files",
            "AGENTS.md",
            "--verify",
            "pytest -q tests/rl",
            "--dry-run",
        ]
    )
    assert code == 0
    h_payload = json.loads(capsys.readouterr().out)
    content = h_payload["messages"][1]["content"]
    assert "1) 역할·범위" in content
    assert "5) 완료·제출 규칙" in content


def test_status_warns_when_model_loaded(capsys: pytest.CaptureFixture) -> None:
    responses = [
        _FakeResponse({"models": [{"name": "vic-coder:latest", "size": 2 * 1024**3}]}),
        _FakeResponse(
            {"models": [{"name": "vic-coder:latest", "size_vram": 2100 * 1024**2}]}
        ),
    ]
    with patch("urllib.request.urlopen", side_effect=responses):
        code = mod.main(["status"])
    assert code == 0
    out = capsys.readouterr().out
    assert "WARNING:" in out
    assert "ollama stop" in out


def test_status_clean_when_nothing_loaded(capsys: pytest.CaptureFixture) -> None:
    responses = [
        _FakeResponse({"models": [{"name": "vic-docs:latest", "size": 3 * 1024**3}]}),
        _FakeResponse({"models": []}),
    ]
    with patch("urllib.request.urlopen", side_effect=responses):
        code = mod.main(["status"])
    assert code == 0
    assert "OK:" in capsys.readouterr().out


def test_ollama_unreachable_returns_nonzero(capsys: pytest.CaptureFixture) -> None:
    err = urllib.error.URLError("connection refused")
    with patch("urllib.request.urlopen", side_effect=err):
        code = mod.main(["status"])
    assert code == 1
    assert "unreachable" in capsys.readouterr().err


def test_cloud_model_rejected_via_cli(capsys: pytest.CaptureFixture) -> None:
    code = mod.main(
        ["ask", "--model", "qwen3-coder:cloud", "--prompt", "hi", "--dry-run"]
    )
    assert code == 1
    assert "disallowed" in capsys.readouterr().err


def test_run_subprocess_forces_utf8_child_env() -> None:
    fake = mod.subprocess.CompletedProcess(
        args=["dummy"], returncode=0, stdout="ok", stderr=""
    )
    with patch.object(mod.subprocess, "run", return_value=fake) as mocked:
        assert mod._run_subprocess(["dummy"], "dummy") == "ok"
    env = mocked.call_args.kwargs["env"]
    assert env["PYTHONUTF8"] == "1"
    assert env["PYTHONIOENCODING"] == "utf-8"


def test_log_summary_jsonl_preserves_korean_without_parent_utf8_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture,
) -> None:
    monkeypatch.delenv("PYTHONUTF8", raising=False)
    monkeypatch.delenv("PYTHONIOENCODING", raising=False)
    jsonl = tmp_path / "train.jsonl"
    jsonl.write_text(
        json.dumps(
            {
                "iteration": 1,
                "evaluated": True,
                "fitness": 0.25,
                "best_fitness": 0.25,
                "worker_torch": [False],
                "rss_bytes": 1024,
                "cuda_peak_reserved": 0,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    code = mod.main(["log-summary", "--log-file", str(jsonl), "--dry-run"])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    content = payload["messages"][1]["content"]
    assert "지표" in content and "값" in content
    assert "\ufffd" not in content


def test_detect_task_id_and_owner_follow_agents_rules() -> None:
    assert mod.detect_task_id("a33-timeout-bootstrap") == "A33"
    assert mod.detect_task_id("s34-v04-cli") == "S34"
    assert mod.detect_task_id("h38-stage35-audit") == "H38"
    assert mod.detect_task_id("main") == "MAIN"
    assert mod.detect_owner("S34") == "claude"
    assert mod.detect_owner("A33") == "astra"
    assert mod.detect_owner("H38") == "gemini"


def test_detect_latest_log_and_last_summary_use_real_keys(tmp_path: Path) -> None:
    old_log = tmp_path / "run_old" / "train.jsonl"
    new_log = tmp_path / "run_new" / "train.jsonl"
    old_log.parent.mkdir()
    new_log.parent.mkdir()
    old_log.write_text('{"iteration": 1}\n', encoding="utf-8")
    new_log.write_text(
        json.dumps(
            {
                "iteration": 70,
                "fitness": 0.281,
                "best_ppo_fitness": 0.3125,
                "survival_rate": 0.97,
                "sil_min_score": 0.46,
                "sil_pending_dropped_steps": 17,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    os.utime(old_log, (1000, 1000))
    os.utime(new_log, (2000, 2000))
    latest = mod.detect_latest_log(tmp_path)
    assert latest == new_log
    summary = mod.detect_last_log_summary(latest)
    assert "run_new:" in summary
    assert "iteration=70" in summary
    assert "best_ppo_fitness=0.3125" in summary
    assert "sil_pending_dropped_steps=17" in summary


def test_handoff_draft_zero_args_dry_run_auto_populates(
    capsys: pytest.CaptureFixture,
) -> None:
    with (
        patch.object(mod, "detect_branch", return_value="a34-auto-test"),
        patch.object(mod, "detect_base_ref", return_value="abc123def456"),
        patch.object(mod, "detect_latest_log", return_value=None),
    ):
        code = mod.main(["handoff-draft", "--dry-run"])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    content = payload["messages"][1]["content"]
    assert "과제 ID: A34" in content
    assert "담당: astra" in content
    assert "작업 브랜치: a34-auto-test" in content
    assert "기준 ref/커밋: abc123def456" in content
    assert "수정 허용: rl/, tests/rl/" in content
    assert "직전 로그 없음" in content


def test_resolve_defaults_auto_sets_out_only_when_not_dry_run(
    tmp_path: Path,
) -> None:
    sample_log = tmp_path / "run_a" / "train.jsonl"
    sample_log.parent.mkdir()
    sample_log.write_text('{"iteration": 1}\n', encoding="utf-8")
    parser = mod.build_parser()
    with patch.object(mod, "detect_latest_log", return_value=sample_log):
        args_dry = mod.resolve_defaults(parser.parse_args(["log-summary", "--dry-run"]))
        assert args_dry.log_file == sample_log
        assert args_dry.out is None

        args_real = mod.resolve_defaults(parser.parse_args(["log-summary"]))
        assert args_real.log_file == sample_log
        assert args_real.out is not None
        assert args_real.out.name.startswith("log_summary_")
        assert args_real.out.suffix == ".md"


def test_pr_draft_zero_args_auto_detects_task_and_base(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    diff_file = tmp_path / "d.diff"
    diff_file.write_text("+pass\n", encoding="utf-8")
    with (
        patch.object(mod, "detect_branch", return_value="h39-auto-pr"),
        patch.object(mod, "detect_base_ref", return_value="1234567890ab"),
    ):
        code = mod.main(["pr-draft", "--diff-file", str(diff_file), "--dry-run"])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert "H39: ..." in payload["messages"][1]["content"]


def test_log_summary_prompt_includes_rtx3050_budget_baselines() -> None:
    _sys, user = mod._build_log_summary_prompt("| 지표 | 값 |", "train.jsonl", 4000)
    assert "2560 MiB" in user
    assert "4096 MiB" in user
    assert "worker_torch=false" in user
    assert "zero_city_rate=0" in user
    assert "sil_unique_seeds=0" in user
