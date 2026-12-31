"""Unit tests for eval.kaggle_runner (credential privacy, staging, safe tar ingest, auto-cleanup)."""

from __future__ import annotations

import io
import json
import tarfile
from pathlib import Path
from unittest import mock

import pytest

from eval import kaggle_runner


def _make_kaggle_tar(
    tar_path: Path,
    *,
    run_dir: str = "kaggle_b5_k16_v06ab1_k1_s42",
    ckpt_bytes: bytes = b"trained-pt-weights",
    train_rows: list[dict[str, object]] | None = None,
) -> Path:
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    rows = train_rows or [
        {"iteration": 5, "best_iteration": 5, "best_ppo_fitness": 0.25, "arch": "v8"},
        {
            "iteration": 20,
            "best_iteration": 15,
            "best_ppo_fitness": 0.50,
            "arch": "v8",
            "obs_cities_columns": 16,
            "local_secret_path": r"C:\Users\PrivateName\secret.txt",
        },
    ]
    jsonl_bytes = ("\n".join(json.dumps(r) for r in rows) + "\n").encode("utf-8")
    with tarfile.open(tar_path, mode="w:gz") as tf:
        ti_pt = tarfile.TarInfo(f"runs/{run_dir}/best_ppo.pt")
        ti_pt.size = len(ckpt_bytes)
        tf.addfile(ti_pt, io.BytesIO(ckpt_bytes))

        ti_log = tarfile.TarInfo(f"runs/{run_dir}/train.jsonl")
        ti_log.size = len(jsonl_bytes)
        tf.addfile(ti_log, io.BytesIO(jsonl_bytes))
    return tar_path


def test_resolve_username_never_exposes_secret_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_dir = tmp_path / ".kaggle"
    cfg_dir.mkdir()
    secret_key = "SUPER_SECRET_KAGGLE_KEY_999"
    (cfg_dir / "kaggle.json").write_text(
        json.dumps({"username": "civ_researcher", "key": secret_key}),
        encoding="utf-8",
    )
    monkeypatch.setenv("KAGGLE_CONFIG_DIR", str(cfg_dir))
    monkeypatch.delenv("KAGGLE_USERNAME", raising=False)
    monkeypatch.delenv("KAGGLE_KEY", raising=False)
    monkeypatch.delenv("KAGGLE_API_TOKEN", raising=False)

    has_creds, src = kaggle_runner.has_kaggle_credentials(tmp_path)
    assert has_creds and src == "file:kaggle.json"
    user = kaggle_runner.resolve_kaggle_username(home_dir=tmp_path)
    assert user == "civ_researcher"

    jobs_dir = tmp_path / "jobs"
    rc = kaggle_runner.main(
        ["push", "--track", "b5", "--jobs-dir", str(jobs_dir), "--dry-run"]
    )
    assert rc == 0
    staged = jobs_dir / "vic666-b5-v06ab1-seq"
    meta_raw = (staged / "kernel-metadata.json").read_text(encoding="utf-8")
    script_raw = (staged / "script.py").read_text(encoding="utf-8")
    assert secret_key not in meta_raw
    assert secret_key not in script_raw
    meta = json.loads(meta_raw)
    assert meta["id"] == "civ_researcher/vic666-b5-v06ab1-seq"
    assert meta["enable_gpu"] is False
    assert meta["enable_internet"] is True
    assert meta["is_private"] is True
    assert 'Path("/tmp/vic666reg")' in script_raw
    assert "vic666_b5_v06ab1_k1_seq_s42.tar.gz" in script_raw

    rc_b6 = kaggle_runner.main(
        ["push", "--track", "b6", "--jobs-dir", str(jobs_dir), "--dry-run"]
    )
    assert rc_b6 == 0
    b6_script = (jobs_dir / "vic666-b6-v06ab1-sil-k48" / "script.py").read_text(
        encoding="utf-8"
    )
    assert "--sil-coef 0.10" in b6_script
    assert "--sil-eviction episode_uniform" in b6_script
    assert "turns-before-capture 16,24,36,48" in b6_script

    rc_b7 = kaggle_runner.main(
        ["push", "--track", "b7", "--jobs-dir", str(jobs_dir), "--dry-run"]
    )
    assert rc_b7 == 0
    b7_script = (jobs_dir / "vic666-b7-v06ab1-t1-bridge" / "script.py").read_text(
        encoding="utf-8"
    )
    assert "--release-tag ckpt-b6 --aliases b6_k48" in b7_script
    assert "--relay-ratio 0.50" in b7_script
    assert "--relay-ratio 0.20" in b7_script

    rc_b8b = kaggle_runner.main(
        ["push", "--track", "b8b", "--jobs-dir", str(jobs_dir), "--dry-run"]
    )
    assert rc_b8b == 0
    b8b_script = (jobs_dir / "vic666-b8b-v06ab1-t1-sharp20c" / "script.py").read_text(
        encoding="utf-8"
    )
    assert "--obs-cities-columns 20" in b8b_script
    assert "--entropy-coef 0.0002" in b8b_script
    assert "--eval-seeds 64" in b8b_script
    assert "--seed-start 200000" in b8b_script
    assert "b8b_eval128.json" in b8b_script
    assert "finally:\n        pack_outputs()" in b8b_script

    rc_b9 = kaggle_runner.main(
        ["push", "--track", "b9", "--jobs-dir", str(jobs_dir), "--dry-run"]
    )
    assert rc_b9 == 0
    b9_script = (jobs_dir / "vic666-b9-v06ab1-t1-temp16" / "script.py").read_text(
        encoding="utf-8"
    )
    assert "--rollout-temperature 0.7" in b9_script
    assert "--seed-start 200000" in b9_script
    assert "b9_eval128.json" in b9_script

    rc_b9b = kaggle_runner.main(
        ["push", "--track", "b9b", "--jobs-dir", str(jobs_dir), "--dry-run"]
    )
    assert rc_b9b == 0
    b9b_script = (jobs_dir / "vic666-b9b-v06ab1-t1-u18c20" / "script.py").read_text(
        encoding="utf-8"
    )
    assert "--obs-units-columns 18" in b9b_script
    assert "--obs-cities-columns 20" in b9b_script
    assert "--rollout-temperature 0.7" in b9b_script
    assert "--seed-start 200000" in b9b_script
    assert "b9b_eval128.json" in b9b_script

    rc_b10 = kaggle_runner.main(
        ["push", "--track", "b10", "--jobs-dir", str(jobs_dir), "--dry-run"]
    )
    assert rc_b10 == 0
    b10_script = (jobs_dir / "vic666-b10-v06ab1-t1-dp16" / "script.py").read_text(
        encoding="utf-8"
    )
    assert "--mode conquest_draw_penalty --draw-penalty -0.25" in b10_script
    assert "--rollout-temperature 1.0 --rollout-temperature-end 0.7" in b10_script
    assert "--relay-ratio 0.50 --relay-ratio-end 0.20" in b10_script
    assert "--release-tag ckpt-b9 --aliases b9_t1" in b10_script
    assert "b10_eval128.json" in b10_script
    assert "b10_anatomy32.json" in b10_script

    rc_b10b = kaggle_runner.main(
        ["push", "--track", "b10b", "--jobs-dir", str(jobs_dir), "--dry-run"]
    )
    assert rc_b10b == 0
    b10b_script = (jobs_dir / "vic666-b10b-v06ab1-t1-dpu18c20" / "script.py").read_text(
        encoding="utf-8"
    )
    assert "--obs-units-columns 18 --obs-cities-columns 20" in b10b_script
    assert "--mode conquest_draw_penalty --draw-penalty -0.25" in b10b_script
    assert "--rollout-temperature 1.0 --rollout-temperature-end 0.7" in b10b_script
    assert "b10b_anatomy32.json" in b10b_script

    rc_b11 = kaggle_runner.main(
        ["push", "--track", "b11", "--jobs-dir", str(jobs_dir), "--dry-run"]
    )
    assert rc_b11 == 0
    b11_script = (jobs_dir / "vic666-b11-v06ab1-t1-dp40" / "script.py").read_text(
        encoding="utf-8"
    )
    assert "--draw-penalty -0.40 --eval-score-mode draw_penalty" in b11_script
    assert "--save-best-conquest" in b11_script
    assert "--relay-ratio 0.30 --relay-ratio-end 0.00" in b11_script
    assert "best_conquest.pt" in b11_script

    rc_b11b = kaggle_runner.main(
        ["push", "--track", "b11b", "--jobs-dir", str(jobs_dir), "--dry-run"]
    )
    assert rc_b11b == 0
    b11b_script = (jobs_dir / "vic666-b11b-v06b5-t1-u18c20" / "script.py").read_text(
        encoding="utf-8"
    )
    assert "--peace-treaty --loyalty --amenities --war-weariness" in b11b_script
    assert "--obs-units-columns 18 --obs-cities-columns 20" in b11b_script
    assert "--eval-score-mode draw_penalty --save-best-conquest" in b11b_script
    assert "--release-tag ckpt-b9 --aliases b9_t1" in b11b_script

    rc_b12 = kaggle_runner.main(
        ["push", "--track", "b12", "--jobs-dir", str(jobs_dir), "--dry-run"]
    )
    assert rc_b12 == 0
    b12_script = (jobs_dir / "vic666-b12-v06ab1-t1-pw1cont" / "script.py").read_text(
        encoding="utf-8"
    )
    assert "--target pre_war_countdown" in b12_script
    assert "--turns-before-war 1 --max-seeds 3000" in b12_script
    assert "--release-tag ckpt-b11 --aliases b11_t1" in b12_script
    assert "b12_eval128.json" in b12_script

    rc_b12b = kaggle_runner.main(
        ["push", "--track", "b12b", "--jobs-dir", str(jobs_dir), "--dry-run"]
    )
    assert rc_b12b == 0
    b12b_script = (
        jobs_dir / "vic666-b12b-v06b5-t1-dp40u18c20" / "script.py"
    ).read_text(encoding="utf-8")
    assert "--draw-penalty -0.40 --eval-score-mode draw_penalty" in b12b_script
    assert "--peace-treaty --loyalty --amenities --war-weariness" in b12b_script
    assert "--release-tag ckpt-b11 --aliases b11_t1,b11b_t1" in b12b_script
    assert "b12b_eval128.json" in b12b_script

    rc_b13 = kaggle_runner.main(
        ["push", "--track", "b13", "--jobs-dir", str(jobs_dir), "--dry-run"]
    )
    assert rc_b13 == 0
    b13_script = (jobs_dir / "vic666-b13-v06ab1-t1-pure200" / "script.py").read_text(
        encoding="utf-8"
    )
    assert "--release-tag ckpt-b12 --aliases b12_t1" in b13_script
    assert "--episodes 200" in b13_script
    assert "--strategy-card-out /kaggle/working/b13_strategy_card.md" in b13_script
    assert "b13_eval200.json" in b13_script

    rc_b13b = kaggle_runner.main(
        ["push", "--track", "b13b", "--jobs-dir", str(jobs_dir), "--dry-run"]
    )
    assert rc_b13b == 0
    b13b_script = (jobs_dir / "vic666-b13b-king-b1-k48-bridge" / "script.py").read_text(
        encoding="utf-8"
    )
    assert "--difficulty king" in b13b_script
    assert "--turns-before-capture 24,36,48 --max-seeds 3200" in b13b_script
    assert "b13b_king_eval128.json" in b13b_script

    rc_b14 = kaggle_runner.main(
        ["push", "--track", "b14", "--jobs-dir", str(jobs_dir), "--dry-run"]
    )
    assert rc_b14 == 0
    b14_script = (jobs_dir / "vic666-b14-v06ab1-t1-pw0push" / "script.py").read_text(
        encoding="utf-8"
    )
    assert "--release-tag ckpt-b13 --aliases b13_conq" in b14_script
    assert "--target pre_war_countdown" in b14_script
    assert "--turns-before-war 0 --max-seeds 1280" in b14_script
    assert "--relay-ratio 0.15 --relay-ratio-end 0.00" in b14_script
    assert "--episodes 200" in b14_script
    assert "--card-seeds 32" in b14_script
    assert "b14_eval200.json" in b14_script
    assert "b14_conq_anatomy64.json" in b14_script

    rc_b14b = kaggle_runner.main(
        ["push", "--track", "b14b", "--jobs-dir", str(jobs_dir), "--dry-run"]
    )
    assert rc_b14b == 0
    b14b_script = (
        jobs_dir / "vic666-b14b-king-b1-siege-k4k24" / "script.py"
    ).read_text(encoding="utf-8")
    assert "--release-tag ckpt-b13 --aliases b13_conq" in b14b_script
    assert "--difficulty king" in b14b_script
    assert "--turns-before-capture 4,8,12,16,24 --max-seeds 3840" in b14b_script
    assert "b14b_king_eval64.json" in b14b_script
    assert "b14b_king_anatomy32.json" in b14b_script

    rc_b15 = kaggle_runner.main(
        ["push", "--track", "b15", "--jobs-dir", str(jobs_dir), "--dry-run"]
    )
    assert rc_b15 == 0
    b15_script = (
        jobs_dir / "vic666-b15-v06ab1-t1-teacherbeat400" / "script.py"
    ).read_text(encoding="utf-8")
    assert "--release-tag ckpt-b14 --aliases b14_conq" in b15_script
    assert "--episodes 400" in b15_script
    assert "--card-seeds 64" in b15_script
    assert "--turns-before-war 0 --max-seeds 1280" in b15_script
    assert "b15_eval400.json" in b15_script

    rc_b15b = kaggle_runner.main(
        ["push", "--track", "b15b", "--jobs-dir", str(jobs_dir), "--dry-run"]
    )
    assert rc_b15b == 0
    b15b_script = (
        jobs_dir / "vic666-b15b-king-b1-k20k36-siege" / "script.py"
    ).read_text(encoding="utf-8")
    assert "--release-tag ckpt-b14 --aliases b14_conq,b14b_s2_k16" in b15b_script
    assert "--turns-before-capture 16,20,24,36 --max-seeds 3840" in b15b_script
    assert "b15b_king_eval64.json" in b15b_script
    assert "b15b_king_strategy_card.md" in b15b_script

    rc_b16 = kaggle_runner.main(
        ["push", "--track", "b16", "--jobs-dir", str(jobs_dir), "--dry-run"]
    )
    assert rc_b16 == 0
    b16_script = (jobs_dir / "vic666-b16-king-b1-k20-t1push" / "script.py").read_text(
        encoding="utf-8"
    )
    assert "--release-tag ckpt-b15 --aliases b15b_k20" in b16_script
    assert "--turns-before-war 0 --max-seeds 3000" in b16_script
    assert "--episodes 128" in b16_script
    assert "b16_king_eval128.json" in b16_script

    rc_b16b = kaggle_runner.main(
        ["push", "--track", "b16b", "--jobs-dir", str(jobs_dir), "--dry-run"]
    )
    assert rc_b16b == 0
    b16b_script = (jobs_dir / "vic666-b16b-prince-walls-t1mix" / "script.py").read_text(
        encoding="utf-8"
    )
    assert "--ai-capital-walls" in b16b_script
    assert "--rules-on ai_capital_walls" in b16b_script
    assert "b16b_pwalls_eval64.json" in b16b_script
    assert "b16b_king_xfer64.json" in b16b_script

    rc_b17 = kaggle_runner.main(
        ["push", "--track", "b17", "--jobs-dir", str(jobs_dir), "--dry-run"]
    )
    assert rc_b17 == 0
    b17_script = (jobs_dir / "vic666-b17-pwalls-walled-k16k24" / "script.py").read_text(
        encoding="utf-8"
    )
    assert "--require-walled-target" in b17_script
    assert "--release-tag ckpt-b16 --aliases b16b_conq" in b17_script
    assert "b17_walled_tactical.json" in b17_script
    assert "b17_pwalls_eval64.json" in b17_script

    rc_b17b = kaggle_runner.main(
        ["push", "--track", "b17b", "--jobs-dir", str(jobs_dir), "--dry-run"]
    )
    assert rc_b17b == 0
    b17b_script = (jobs_dir / "vic666-b17b-king-walled-k24k48" / "script.py").read_text(
        encoding="utf-8"
    )
    assert "--require-walled-target" in b17b_script
    assert "--turns-before-capture 36,48" in b17b_script
    assert "b17b_king_eval128.json" in b17b_script

    rc_b18 = kaggle_runner.main(
        ["push", "--track", "b18", "--jobs-dir", str(jobs_dir), "--dry-run"]
    )
    assert rc_b18 == 0
    b18_script = (jobs_dir / "vic666-b18-pwalls-rearmarch-pw0" / "script.py").read_text(
        encoding="utf-8"
    )
    assert "--min-rear-unit-dist 9 --min-rear-unit-frac 0.5" in b18_script
    assert "--release-tag ckpt-b17 --aliases b17_s1" in b18_script
    assert "--turns-before-war 0" in b18_script
    assert "--strategy-card-policy b18_b16b_conq" in b18_script
    assert "b18_b16b_anatomy64.json" in b18_script
    assert "b18_b17s1_anatomy64.json" in b18_script

    rc_b18b = kaggle_runner.main(
        ["push", "--track", "b18b", "--jobs-dir", str(jobs_dir), "--dry-run"]
    )
    assert rc_b18b == 0
    b18b_script = (jobs_dir / "vic666-b18b-king-rearmarch-pw0" / "script.py").read_text(
        encoding="utf-8"
    )
    assert "--min-rear-unit-dist 9 --min-rear-unit-frac 0.5" in b18b_script
    assert "--require-walled-target" in b18b_script
    assert "--turns-before-war 0" in b18b_script
    assert "--strategy-card-policy b18b_conq" in b18b_script
    assert "b18b_king_eval128.json" in b18b_script

    rc_b19 = kaggle_runner.main(
        [
            "push",
            "--track",
            "b19",
            "--git-ref",
            "7d93b3e1234567890abcdef",
            "--jobs-dir",
            str(jobs_dir),
            "--dry-run",
        ]
    )
    assert rc_b19 == 0
    b19_script = (jobs_dir / "vic666-b19-pw0-ablation-b17s1" / "script.py").read_text(
        encoding="utf-8"
    )
    assert "7d93b3e1234567890abcdef" in b19_script
    assert "run_meta.json" in b19_script
    assert "--seed-start 5950000" in b19_script
    assert "--seed-start 210000" in b19_script
    assert "--min-rear-unit-dist 9" in b19_script
    assert "b19_indep_tactical32.json" in b19_script

    rc_b19b = kaggle_runner.main(
        ["push", "--track", "b19b", "--jobs-dir", str(jobs_dir), "--dry-run"]
    )
    assert rc_b19b == 0
    b19b_script = (
        jobs_dir / "vic666-b19b-indep-dev128-and-lowrelay" / "script.py"
    ).read_text(encoding="utf-8")
    assert "--episodes 128 --seed-start 210000" in b19b_script
    assert "--relay-ratio 0.15 --relay-ratio-end 0.00" in b19b_script
    assert "b19b_pwalls_dev128.json" in b19b_script
    assert "b19b_king_dev128.json" in b19b_script

    exp_md = kaggle_runner.format_experiment_table(["b19", "b19b"])
    assert "`B19`" in exp_md and "`B19b`" in exp_md

    # All built-in track titles must slugify cleanly to their exact slug (prevent Kaggle slug mismatch)
    for name, spec in kaggle_runner.BUILTIN_TRACKS.items():
        slugified_title = "-".join(spec.title.lower().split())
        assert slugified_title == spec.slug, (
            f"Track {name!r} title {spec.title!r} slugifies to {slugified_title!r} != {spec.slug!r}"
        )


def test_parse_kernel_status_variants() -> None:
    assert (
        kaggle_runner.parse_kernel_status(
            'u/vic666-b5 has status "KernelWorkerStatus.COMPLETE"'
        )
        == "complete"
    )
    assert (
        kaggle_runner.parse_kernel_status('u/vic666-b5 has status "running"')
        == "running"
    )
    assert (
        kaggle_runner.parse_kernel_status('u/vic666-b5 has status "queued"') == "queued"
    )
    assert (
        kaggle_runner.parse_kernel_status('u/vic666-b5 has status "error"') == "error"
    )


def test_process_downloaded_outputs_extracts_pt_strips_paths_and_deletes_tar(
    tmp_path: Path,
) -> None:
    out_dir = tmp_path / "outputs" / "vic666-b5-v06ab1-seq"
    tar_path = _make_kaggle_tar(out_dir / "vic666_b5_v06ab1_k1_seq_s42.tar.gz")
    ckpt_dest = tmp_path / "imported"

    summary = kaggle_runner.process_downloaded_outputs(
        out_dir,
        ckpt_dest=ckpt_dest,
        keep_tar=False,
    )
    assert not tar_path.exists(), ".tar.gz must be auto-deleted by default"
    assert summary["removed_archives"] == ["vic666_b5_v06ab1_k1_seq_s42.tar.gz"]
    assert len(summary["checkpoints"]) == 1
    assert summary["checkpoints"][0]["alias"] == "kaggle_b5_k16_v06ab1_k1_s42"
    extracted_pt = ckpt_dest / "kaggle_b5_k16_v06ab1_k1_s42" / "best_ppo.pt"
    assert extracted_pt.read_bytes() == b"trained-pt-weights"

    summary_raw = (out_dir / "summary.json").read_text(encoding="utf-8")
    assert "PrivateName" not in summary_raw
    assert summary["runs"][0]["best_ppo_fitness"] == 0.50
    assert summary["runs"][0]["logged_updates"] == 2

    md = kaggle_runner.format_summary_markdown("user/vic666-b5", summary)
    assert "kaggle_b5_k16_v06ab1_k1_s42" in md
    assert "0.5" in md


def test_pull_waits_and_collects_via_mocked_kaggle_cli(tmp_path: Path) -> None:
    out_root = tmp_path / "kaggle_outputs"
    ckpt_root = tmp_path / "imported_ckpts"
    slug = kaggle_runner.BUILTIN_TRACKS["b5"].slug
    calls: list[list[str]] = []

    def fake_run_kaggle(kaggle_bin: str, args: list[str]):
        calls.append(args)
        if args[:2] == ["kernels", "status"]:
            status_str = "running" if len(calls) == 1 else "complete"
            return mock.Mock(
                returncode=0, stdout=f'u/{slug} has status "{status_str}"', stderr=""
            )
        if args[:2] == ["kernels", "output"]:
            dest = Path(args[args.index("-p") + 1])
            _make_kaggle_tar(dest / "vic666_b5_v06ab1_k1_seq_s42.tar.gz")
            return mock.Mock(returncode=0, stdout="Downloaded output", stderr="")
        raise AssertionError(f"unexpected args: {args}")

    with (
        mock.patch.object(
            kaggle_runner, "find_kaggle_cli", return_value="/fake/kaggle"
        ),
        mock.patch.object(kaggle_runner, "_run_kaggle", side_effect=fake_run_kaggle),
    ):
        rc = kaggle_runner.main(
            [
                "pull",
                "--track",
                "b5",
                "--username",
                "civ_user",
                "--wait",
                "--poll-seconds",
                "0",
                "--out-dir",
                str(out_root),
                "--ckpt-dest",
                str(ckpt_root),
            ]
        )
    assert rc == 0
    assert len(calls) == 3
    assert (ckpt_root / slug / "kaggle_b5_k16_v06ab1_k1_s42" / "best_ppo.pt").is_file()
    assert not (out_root / slug / "vic666_b5_v06ab1_k1_seq_s42.tar.gz").exists()


def test_p14_process_outputs_extracts_single_non_duplicate_diverse_elite_and_run_meta(
    tmp_path: Path,
) -> None:
    """P1-4 & P0-3 (H75): Extract max-BD-distance archive elite without duplicating best_ppo, and record git SHA."""
    out_dir = tmp_path / "outputs" / "vic666-b19-pw0-ablation-b17s1"
    out_dir.mkdir(parents=True)
    (out_dir / "run_meta.json").write_text(
        json.dumps(
            {
                "requested_git_ref": "abc1234567890",
                "resolved_git_sha": "abc1234567890abcdef",
            }
        ),
        encoding="utf-8",
    )
    run_dir = "kaggle_b19_pw0_30pct_s42"
    best_bytes = b"best-ppo-weights"
    div_bytes = b"diverse-elite-weights"
    low_bytes = b"low-fitness-elite"
    archive = {
        "axes": [0, 1],
        "bins": 8,
        "elites": [
            {
                "descriptor": [0.1, 0.9, 0.0, 0.5],
                "fitness": 0.40,
                "checkpoint": f"runs/{run_dir}/best_ppo.pt",
            },
            {
                "descriptor": [0.7, 0.4, 0.3, 0.6],
                "fitness": 0.32,
                "checkpoint": f"runs/{run_dir}/elites/e_diverse.pt",
            },
            {
                "descriptor": [0.9, 0.1, 0.9, 0.1],
                "fitness": 0.10,  # below 0.40 - 0.15 margin
                "checkpoint": f"runs/{run_dir}/elites/e_low.pt",
            },
        ],
    }
    tar_path = out_dir / "vic666_b19_s42.tar.gz"
    with tarfile.open(tar_path, mode="w:gz") as tf:
        for arc, raw in (
            (f"runs/{run_dir}/best_ppo.pt", best_bytes),
            (f"runs/{run_dir}/elites/e_diverse.pt", div_bytes),
            (f"runs/{run_dir}/elites/e_low.pt", low_bytes),
            (f"runs/{run_dir}/archive.json", json.dumps(archive).encode("utf-8")),
        ):
            ti = tarfile.TarInfo(arc)
            ti.size = len(raw)
            tf.addfile(ti, io.BytesIO(raw))

    ckpt_dest = tmp_path / "imported"
    summary = kaggle_runner.process_downloaded_outputs(out_dir, ckpt_dest=ckpt_dest)
    assert summary["run_meta"]["resolved_git_sha"] == "abc1234567890abcdef"
    assert len(summary["diverse_elites"]) == 1
    assert summary["diverse_elites"][0]["fitness"] == 0.32
    assert (ckpt_dest / run_dir / "best_diverse.pt").read_bytes() == div_bytes
    md = kaggle_runner.format_summary_markdown("u/vic666-b19", summary)
    assert "abc123456789" in md
    assert "다양성 엘리트" in md


def test_b20_and_b20b_single_variable_draw_penalty_ablations_and_seed_hygiene() -> None:
    """P1-2, P1-3, P2-1 (H76): Verify B-20/B-20b single-variable symmetry, A67 flags, and sealed-seed isolation."""
    for name in ("b20", "b20b"):
        spec = kaggle_runner.BUILTIN_TRACKS[name]
        assert kaggle_runner.SLUG_RE.match(spec.slug)
        assert spec.experiment is not None
        ppo_cmds = [c for c in spec.commands if " -m rl.ppo " in c]
        assert len(ppo_cmds) == 2
        arm_a, arm_b = ppo_cmds
        assert "--draw-penalty -0.40" in arm_a
        assert "--draw-penalty -0.75" in arm_b
        # Strip only the single varied flag and output directory; everything else must be identical.
        norm_a = arm_a.replace("--draw-penalty -0.40", "--draw-penalty X").split(
            "--out "
        )[0]
        norm_b = arm_b.replace("--draw-penalty -0.75", "--draw-penalty X").split(
            "--out "
        )[0]
        assert norm_a == norm_b
        for cmd in spec.commands:
            assert "250000" not in cmd, "Never peek at sealed final_test seeds"

    b20_cmds = "\n".join(kaggle_runner.BUILTIN_TRACKS["b20"].commands)
    assert "--siege-no-move-and-fire" in b20_cmds
    assert "--baseline-units-layout nearest_14_10" in b20_cmds
    assert "--baseline-cities-layout cap_reserve_1" in b20_cmds

    table = kaggle_runner.format_experiment_table(["b20", "b20b"])
    assert "| `B20` (`b20`) |" in table
    assert "| `B20b` (`b20b`) |" in table


def test_b21_and_b21b_single_variable_selfrelay_and_wrear_and_seed_hygiene() -> None:
    """P1-2, P1-3, P1-4, P2-1 (H77): Verify B-21 (self vs teacher relay) & B-21b (wcd16 vs wrear24) symmetry and seed hygiene."""
    for name in ("b21", "b21b"):
        spec = kaggle_runner.BUILTIN_TRACKS[name]
        assert kaggle_runner.SLUG_RE.match(spec.slug)
        assert spec.experiment is not None
        ppo_cmds = [c for c in spec.commands if " -m rl.ppo " in c]
        assert len(ppo_cmds) == 2
        arm_a, arm_b = ppo_cmds
        for arm in (arm_a, arm_b):
            assert "--archive-axes 0,3" in arm
            assert "--archive-bins 8" in arm
            assert "--draw-penalty -0.40" in arm
        # Strip only --relay-pool <...> and --out <...>; every other PPO hyperparameter must match identically.
        norm_a = (
            arm_a.split("--relay-pool ")[0]
            + arm_a.split("--relay-ratio ")[1].split("--out ")[0]
        )
        norm_b = (
            arm_b.split("--relay-pool ")[0]
            + arm_b.split("--relay-ratio ")[1].split("--out ")[0]
        )
        assert norm_a == norm_b
        for cmd in spec.commands:
            assert "--seed-start 25" not in cmd, "Never peek at sealed final_test seeds"

    b21_cmds = "\n".join(kaggle_runner.BUILTIN_TRACKS["b21"].commands)
    assert "--checkpoint runs/synced_ckpts/b16b_conq.pt" in b21_cmds
    assert "--checkpoint-eval-policy greedy" in b21_cmds
    assert "--turns-before-capture 16,24" in b21_cmds

    b21b_cmds = "\n".join(kaggle_runner.BUILTIN_TRACKS["b21b"].commands)
    assert "--require-walled-target" in b21b_cmds
    assert "--min-rear-unit-dist 9" in b21b_cmds
    assert "--min-rear-unit-frac 0.5" in b21b_cmds

    table = kaggle_runner.format_experiment_table(["b21", "b21b"])
    assert "| `B21` (`b21`) |" in table
    assert "| `B21b` (`b21b`) |" in table


def test_b22_and_b22b_single_variable_rsiege_and_king_wcd16_and_seed_hygiene() -> None:
    """P1-2, P1-3, P2-1 (H78): Verify B-22 (wcd16 vs A69 rsiege16) & B-22b (king b15b vs b16b) symmetry and seed hygiene."""
    for name in ("b22", "b22b"):
        spec = kaggle_runner.BUILTIN_TRACKS[name]
        assert kaggle_runner.SLUG_RE.match(spec.slug)
        assert spec.experiment is not None
        ppo_cmds = [c for c in spec.commands if " -m rl.ppo " in c]
        assert len(ppo_cmds) == 2
        for arm in ppo_cmds:
            assert "--archive-axes 0,3" in arm
            assert "--archive-bins 8" in arm
            assert "--draw-penalty -0.40" in arm
        for cmd in spec.commands:
            assert "--seed-start 25" not in cmd, "Never peek at sealed final_test seeds"

    b22_a, b22_b = [
        c for c in kaggle_runner.BUILTIN_TRACKS["b22"].commands if " -m rl.ppo " in c
    ]
    assert (
        b22_a.split("--relay-pool ")[0]
        + b22_a.split("--relay-ratio ")[1].split("--out ")[0]
        == b22_b.split("--relay-pool ")[0]
        + b22_b.split("--relay-ratio ")[1].split("--out ")[0]
    )
    b22_cmds = "\n".join(kaggle_runner.BUILTIN_TRACKS["b22"].commands)
    assert "--min-rear-siege-dist 5" in b22_cmds
    assert "--min-rear-siege-dist 9" in b22_cmds

    b22b_a, b22b_b = [
        c for c in kaggle_runner.BUILTIN_TRACKS["b22b"].commands if " -m rl.ppo " in c
    ]
    assert (
        b22b_a.split("--init-weights ")[0]
        + b22b_a.split("--env-seed-start ")[1].split("--out ")[0]
        == b22b_b.split("--init-weights ")[0]
        + b22b_b.split("--env-seed-start ")[1].split("--out ")[0]
    )

    table = kaggle_runner.format_experiment_table(["b22", "b22b"])
    assert "| `B22` (`b22`) |" in table
    assert "| `B22b` (`b22b`) |" in table


def test_b23_and_b23b_single_variable_selfmix_and_king_ovf_rsiege_and_seed_hygiene() -> (
    None
):
    """P1-2, P1-3, P2-1 (H79): Verify B-23 (rsiege vs rsiege+self50) & B-23b (king overflow_cap wcd12 vs rsiege12) symmetry and seed hygiene."""
    for name in ("b23", "b23b"):
        spec = kaggle_runner.BUILTIN_TRACKS[name]
        assert kaggle_runner.SLUG_RE.match(spec.slug)
        assert spec.experiment is not None
        ppo_cmds = [c for c in spec.commands if " -m rl.ppo " in c]
        assert len(ppo_cmds) == 2
        arm_a, arm_b = ppo_cmds
        for arm in (arm_a, arm_b):
            assert "--archive-axes 0,3" in arm
            assert "--archive-bins 8" in arm
            assert "--draw-penalty -0.40" in arm
            assert "--eval-seeds 128" in arm
        assert (
            arm_a.split("--relay-pool ")[0]
            + arm_a.split("--relay-ratio ")[1].split("--out ")[0]
            == arm_b.split("--relay-pool ")[0]
            + arm_b.split("--relay-ratio ")[1].split("--out ")[0]
        )
        for cmd in spec.commands:
            assert "--seed-start 25" not in cmd, "Never peek at sealed final_test seeds"
            assert "--seed-start 6250000" not in cmd, (
                "Do not reuse A70 diagnostic seeds"
            )

    b23_cmds = "\n".join(kaggle_runner.BUILTIN_TRACKS["b23"].commands)
    assert "--min-rear-siege-dist 5" in b23_cmds
    assert "--checkpoint runs/synced_ckpts/b16b_conq.pt" in b23_cmds
    assert "--checkpoint-eval-policy greedy" in b23_cmds
    assert "--relay-pool-weights 0.50,0.50" in b23_cmds
    assert "sim.t1_anatomy --pool-file " in b23_cmds

    b23b_cmds = "\n".join(kaggle_runner.BUILTIN_TRACKS["b23b"].commands)
    assert "--ai-capital-wall-overflow-cap" in b23b_cmds
    assert "--min-rear-siege-dist 5" in b23b_cmds
    assert "--rules-on ai_capital_wall_overflow_cap" in b23b_cmds
    assert "--seed-start 200000" in b23b_cmds
    assert "--seed-start 210000" in b23b_cmds
    assert "b15b_k20=runs/synced_ckpts/b15b_k20.pt" in b23b_cmds

    table = kaggle_runner.format_experiment_table(["b23", "b23b"])
    assert "| `B23` (`b23`) |" in table
    assert "| `B23b` (`b23b`) |" in table


def test_b24_and_b24b_single_variable_shaping_ab_and_fast_selfmix_and_seed_hygiene() -> (
    None
):
    """P1-2, P1-3, P2-1 (H80): Verify B-24 & B-24b single-variable shaping_coef 0.05 vs 0.0, A71 batched --jobs 4 self-relay, and seed hygiene."""
    for name in ("b24", "b24b"):
        spec = kaggle_runner.BUILTIN_TRACKS[name]
        assert kaggle_runner.SLUG_RE.match(spec.slug)
        assert spec.experiment is not None
        ppo_cmds = [c for c in spec.commands if " -m rl.ppo " in c]
        assert len(ppo_cmds) == 2
        arm_a, arm_b = ppo_cmds
        assert "--shaping-coef 0.05" in arm_a
        assert "--shaping-coef 0.0 " in arm_b
        assert (
            arm_a.replace("--shaping-coef 0.05", "--shaping-coef X").split("--out ")[0]
            == arm_b.replace("--shaping-coef 0.0", "--shaping-coef X").split("--out ")[
                0
            ]
        )
        for arm in (arm_a, arm_b):
            assert "--eval-seeds 128" in arm
            assert "--archive-axes 0,3" in arm
            assert "--archive-bins 8" in arm
            assert "--relay-pool-weights 0.50,0.50" in arm
        relay_self = [
            c for c in spec.commands if " -m rl.relay " in c and "--checkpoint " in c
        ]
        assert len(relay_self) == 1
        assert "--jobs 4" in relay_self[0], "Use A71 multi-worker batched self-relay"
        for cmd in spec.commands:
            assert "--seed-start 25" not in cmd, "Never peek at sealed final_test seeds"
            assert "--seed-start 6250000" not in cmd, (
                "Do not reuse A70 diagnostic seeds"
            )
            assert "--seed-start 6350000" not in cmd, (
                "Do not reuse A71 diagnostic seeds"
            )

    b24_cmds = "\n".join(kaggle_runner.BUILTIN_TRACKS["b24"].commands)
    assert "--min-rear-siege-dist 5" in b24_cmds
    assert "sim.t1_anatomy --pool-file " in b24_cmds

    b24b_cmds = "\n".join(kaggle_runner.BUILTIN_TRACKS["b24b"].commands)
    assert "--ai-capital-wall-overflow-cap" in b24b_cmds
    assert "--min-rear-siege-dist 5" in b24b_cmds
    assert "--rules-on ai_capital_wall_overflow_cap" in b24b_cmds

    table = kaggle_runner.format_experiment_table(["b24", "b24b"])
    assert "| `B24` (`b24`) |" in table
    assert "| `B24b` (`b24b`) |" in table
