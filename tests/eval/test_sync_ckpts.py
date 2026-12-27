"""Unit tests for eval.sync_ckpts (AGENTS.md §1.3 allowlist, discovery, manifest, SHA-256)."""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path
from unittest import mock

import pytest

from eval import sync_ckpts


def _write_fake_pt(path: Path, payload: bytes = b"fake-pt-weights") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return path


def test_validate_checkpoint_blocks_forbidden_and_non_pt(tmp_path: Path) -> None:
    for bad_name in (
        "game.sqlite",
        "save.civ6save",
        "rules.xml",
        "kaggle.json",
        "kaggle_api.pt",
        "kaggle_key.pt",
        "secret_weights.pt",
        "api_key.pt",
        "train.jsonl",
        "screen.png",
    ):
        p = tmp_path / bad_name
        p.write_bytes(b"data")
        with pytest.raises(ValueError):
            sync_ckpts.validate_checkpoint_path(p)

    empty = tmp_path / "empty.pt"
    empty.write_bytes(b"")
    with pytest.raises(ValueError, match="empty"):
        sync_ckpts.validate_checkpoint_path(empty)

    good = _write_fake_pt(tmp_path / "best_ppo.pt")
    assert sync_ckpts.validate_checkpoint_path(good) == good


def test_discover_latest_checkpoints_orders_stages_and_picks_newest(
    tmp_path: Path,
) -> None:
    runs = tmp_path / "runs"
    old_k8 = _write_fake_pt(runs / "g20_s128_v32_k8_old_tag" / "best_ppo.pt", b"old")
    new_k8 = _write_fake_pt(runs / "g20_s128_v32_k8_new_tag" / "best_ppo.pt", b"nk8")
    new_cnt = _write_fake_pt(
        runs / "g20_s128_v32_contact_new_tag" / "best_ppo.pt", b"ncnt"
    )
    new_asm = _write_fake_pt(
        runs / "g20_s128_v32_assembly_new_tag" / "best_ppo.pt", b"nasm"
    )
    os.utime(old_k8, (1_000_000, 1_000_000))
    os.utime(new_k8, (2_000_000, 2_000_000))
    os.utime(new_asm, (2_000_010, 2_000_010))
    os.utime(new_cnt, (2_000_020, 2_000_020))

    tag, items = sync_ckpts.discover_latest_checkpoints(runs)
    assert tag == "new_tag"
    assert [alias for alias, _, _ in items] == ["k8", "assembly", "contact"]

    tag2, items2 = sync_ckpts.discover_latest_checkpoints(
        runs, run_tag="new_tag", stages=("assembly", "contact")
    )
    assert tag2 == "new_tag"
    assert [alias for alias, _, _ in items2] == ["assembly", "contact"]


def test_build_manifest_strips_host_paths_and_reads_safe_summary(
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "g20_s128_v32_k8_r36"
    pt = _write_fake_pt(run_dir / "best_ppo.pt", b"weights-v7")
    (run_dir / "train.jsonl").write_text(
        json.dumps(
            {
                "arch": "v7",
                "best_iteration": 15,
                "best_ppo_fitness": 0.40625,
                "obs_units_layout": "nearest_14_10",
                "obs_cities_layout": "cap_reserve_1",
                "relay_pool": r"C:\Users\SecretUser\vic666reg\runs\pool.jsonl",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    manifest = sync_ckpts.build_manifest(
        [("k8", "k8", pt)], run_tag="r36", repo="owner/repo"
    )
    raw = json.dumps(manifest)
    assert "SecretUser" not in raw
    assert str(tmp_path) not in raw
    entry = manifest["checkpoints"][0]
    assert entry["alias"] == "k8"
    assert entry["asset"] == "k8.pt"
    assert entry["arch"] == "v7"
    assert entry["best_ppo_fitness"] == 0.40625
    assert entry["sha256"] == sync_ckpts.sha256_file(pt)


def test_pull_verifies_sha256_and_skips_cached(tmp_path: Path) -> None:
    payload = b"verified-model-bytes"
    src_pt = _write_fake_pt(tmp_path / "src" / "best_ppo.pt", payload)
    manifest = sync_ckpts.build_manifest([("k8", "k8", src_pt)], run_tag="r36")
    remote = {
        sync_ckpts.release_asset_url(
            sync_ckpts.DEFAULT_REPO, sync_ckpts.DEFAULT_RELEASE_TAG, "manifest.json"
        ): json.dumps(manifest).encode("utf-8"),
        sync_ckpts.release_asset_url(
            sync_ckpts.DEFAULT_REPO, sync_ckpts.DEFAULT_RELEASE_TAG, "k8.pt"
        ): payload,
    }
    downloads: list[str] = []

    def fake_download(url: str, dst: Path, timeout: int = 120) -> None:
        downloads.append(url)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(remote[url])

    dest = tmp_path / "pulled"
    with mock.patch.object(sync_ckpts, "_download_file", side_effect=fake_download):
        m1, pulled1 = sync_ckpts.pull_checkpoints(dest)
        assert m1["run_tag"] == "r36"
        assert len(pulled1) == 1 and pulled1[0][1].read_bytes() == payload
        assert len(downloads) == 2

        # Second pull re-fetches manifest only; cached .pt matches SHA-256.
        _, pulled2 = sync_ckpts.pull_checkpoints(dest)
        assert pulled2 == pulled1
        assert len(downloads) == 3

    # Corrupted download must fail and delete the corrupt target.
    corrupt_dest = tmp_path / "corrupt"
    remote[
        sync_ckpts.release_asset_url(
            sync_ckpts.DEFAULT_REPO, sync_ckpts.DEFAULT_RELEASE_TAG, "k8.pt"
        )
    ] = b"tampered"
    with (
        mock.patch.object(sync_ckpts, "_download_file", side_effect=fake_download),
        pytest.raises(ValueError, match="SHA-256 mismatch"),
    ):
        sync_ckpts.pull_checkpoints(corrupt_dest)
    assert not (corrupt_dest / "k8.pt").exists()


def test_run_and_push_uploads_even_on_nonzero_gate_exit(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    _write_fake_pt(runs / "g20_s128_v32_contact_r37" / "best_ppo.pt", b"ckpt37")
    rc = sync_ckpts.main(
        [
            "run-and-push",
            "--runs-dir",
            str(runs),
            "--run-tag",
            "r37",
            "--dry-run",
            "--",
            sys.executable,
            "-c",
            "raise SystemExit(1)",
        ]
    )
    assert rc == 1

    rc_ok = sync_ckpts.main(
        [
            "run-and-push",
            "--runs-dir",
            str(runs),
            "--run-tag",
            "r37",
            "--dry-run",
            "--",
            sys.executable,
            "-c",
            "print('ok')",
        ]
    )
    assert rc_ok == 0


def test_push_dry_run_never_invokes_gh(tmp_path: Path) -> None:
    pt = _write_fake_pt(tmp_path / "g20_s128_v32_k8_t1" / "best_ppo.pt")
    with mock.patch.object(
        subprocess, "run", side_effect=AssertionError("gh must not run on --dry-run")
    ):
        rc = sync_ckpts.main(
            ["push", "--runs-dir", str(tmp_path), "--run-tag", "t1", "--dry-run"]
        )
    assert rc == 0
    assert pt.is_file()


def test_kaggle_eval_v06_passthrough_opt_in(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    src_pt = _write_fake_pt(tmp_path / "best_ppo.pt", b"v06-ckpt")
    manifest = sync_ckpts.build_manifest([("cand", "cand", src_pt)], run_tag="r39")
    pulled = [("cand", src_pt)]

    with mock.patch.object(
        sync_ckpts, "pull_checkpoints", return_value=(manifest, pulled)
    ):
        rc_default = sync_ckpts.main(
            ["kaggle-eval", "--dest", str(tmp_path / "dest"), "--dry-run"]
        )
    assert rc_default == 0
    out_default = capsys.readouterr().out
    assert "--continue-after-capital" not in out_default
    assert "--conquest-edge-fixes" not in out_default
    assert "--peace-treaty" not in out_default
    assert "--loyalty" not in out_default
    assert "--amenities" not in out_default
    assert "--war-weariness" not in out_default
    assert "--max-turns" not in out_default
    assert "--obs-units-columns" not in out_default
    assert "--obs-cities-columns" not in out_default
    assert "--victory-capitals" not in out_default

    with mock.patch.object(
        sync_ckpts, "pull_checkpoints", return_value=(manifest, pulled)
    ):
        rc_v06 = sync_ckpts.main(
            [
                "kaggle-eval",
                "--dest",
                str(tmp_path / "dest"),
                "--ai-noncapital-walls",
                "--continue-after-capital",
                "--victory-capitals",
                "1",
                "--timeout-reward-mode",
                "yield_gap",
                "--conquest-edge-fixes",
                "--rome-capture-effects",
                "--peace-treaty",
                "--loyalty",
                "--amenities",
                "--war-weariness",
                "--max-turns",
                "120",
                "--obs-units-columns",
                "18",
                "--obs-cities-columns",
                "20",
                "--dry-run",
            ]
        )
    assert rc_v06 == 0
    out_v06 = capsys.readouterr().out
    for flag in (
        "--ai-noncapital-walls",
        "--continue-after-capital",
        "--victory-capitals 1",
        "--timeout-reward-mode yield_gap",
        "--conquest-edge-fixes",
        "--rome-capture-effects",
        "--peace-treaty",
        "--loyalty",
        "--amenities",
        "--war-weariness",
        "--max-turns 120",
        "--obs-units-columns 18",
        "--obs-cities-columns 20",
    ):
        assert flag in out_v06


def _add_tar_bytes(tf: tarfile.TarFile, name: str, data: bytes) -> None:
    info = tarfile.TarInfo(name=name)
    info.size = len(data)
    tf.addfile(info, io.BytesIO(data))


def test_import_tar_extracts_only_whitelisted_pt_and_dry_runs_push(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    archive = tmp_path / "vic666_v8_sweep.tar.gz"
    with tarfile.open(archive, "w:gz") as tf:
        _add_tar_bytes(tf, "runs/g20_s128_v32_k8_kag1/best_ppo.pt", b"k8-weights")
        _add_tar_bytes(tf, "runs/g20_s128_v32_contact_kag1/best_ppo.pt", b"ct-weights")
        _add_tar_bytes(tf, "runs/g20_s128_v32_k8_kag1/train.jsonl", b"{}\n")
        _add_tar_bytes(tf, "runs/g20_s128_v32_k8_kag1/latest.pt", b"skip-latest")
        sym = tarfile.TarInfo(name="runs/g20_s128_v32_assembly_kag1/best_ppo.pt")
        sym.type = tarfile.SYMTYPE
        sym.linkname = "/etc/passwd"
        tf.addfile(sym)

    dest = tmp_path / "imported"
    with mock.patch.object(
        subprocess, "run", side_effect=AssertionError("gh must not run on --dry-run")
    ):
        rc = sync_ckpts.main(
            [
                "import-tar",
                str(archive),
                "--dest",
                str(dest),
                "--push",
                "--run-tag",
                "kag_v8_s42",
                "--dry-run",
            ]
        )
    assert rc == 0
    assert (dest / "g20_s128_v32_k8_kag1" / "best_ppo.pt").read_bytes() == b"k8-weights"
    assert (
        dest / "g20_s128_v32_contact_kag1" / "best_ppo.pt"
    ).read_bytes() == b"ct-weights"
    assert not (dest / "g20_s128_v32_k8_kag1" / "train.jsonl").exists()
    assert not (dest / "g20_s128_v32_k8_kag1" / "latest.pt").exists()
    assert not (dest / "g20_s128_v32_assembly_kag1").exists()
    out = capsys.readouterr().out
    assert "[IMPORTED]" in out
    assert "[DRY-RUN]" in out


def test_import_tar_rejects_traversal_and_empty_pt(tmp_path: Path) -> None:
    bad_trav = tmp_path / "traversal.tar.gz"
    with tarfile.open(bad_trav, "w:gz") as tf:
        _add_tar_bytes(tf, "runs/../evil/best_ppo.pt", b"oops")
    with pytest.raises(ValueError, match="unsafe archive member path"):
        sync_ckpts.import_tar_checkpoints(bad_trav, tmp_path / "d1")

    bad_empty = tmp_path / "empty.tar.gz"
    with tarfile.open(bad_empty, "w:gz") as tf:
        _add_tar_bytes(tf, "runs/g20_s128_v32_k8_bad/best_ppo.pt", b"")
    with pytest.raises(ValueError, match="empty checkpoint"):
        sync_ckpts.import_tar_checkpoints(bad_empty, tmp_path / "d2")


def test_import_tar_allows_kaggle_run_dir_name(tmp_path: Path) -> None:
    archive = tmp_path / "vic666_v06ab1_k1_s42.tar.gz"
    with tarfile.open(archive, "w:gz") as tf:
        _add_tar_bytes(tf, "runs/kaggle_v06ab1_k1_s42/best_ppo.pt", b"b2-weights")
    extracted = sync_ckpts.import_tar_checkpoints(archive, tmp_path / "d3")
    assert len(extracted) == 1
    alias, path = extracted[0]
    assert alias == "kaggle_v06ab1_k1_s42"
    assert path.read_bytes() == b"b2-weights"
