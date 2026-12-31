"""Zero-browser Kaggle kernel submission, status polling, output collection, and cleanup.

Automates the manual browser copy-paste -> Save & Run All -> .tar.gz download -> cleanup loop
using the official free `kaggle` CLI while strictly enforcing AGENTS.md §1.3:
- Never stores, logs, or commits Kaggle credentials (`username`/`key` stay in `~/.kaggle/` or env)
- Stages generated kernel files only under gitignored `runs/kaggle_jobs/`
- Safely extracts only `.pt` checkpoints (via `eval.sync_ckpts.import_tar_checkpoints`) and
  sanitized scalar summaries from `train.jsonl`, then auto-deletes bulky `.tar.gz` archives.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from eval import sync_ckpts

SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9-]{2,49}$")
USERNAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,49}$")

SUMMARY_SCALAR_KEYS: tuple[str, ...] = (
    "iteration",
    "updates",
    "best_iteration",
    "best_ppo_fitness",
    "eval_fitness",
    "eval_reward",
    "conquest_rate",
    "eval_pass_rate",
    "eval_fortify_rate",
    "eval_declare_war_rate",
    "sps",
    "max_rss_gb",
    "arch",
    "obs_units_layout",
    "obs_cities_layout",
    "obs_units_columns",
    "obs_cities_columns",
    "rollout_temperature",
    "eval_score_mode",
    "eval_sparse_fitness",
    "best_conquest_rate",
    "best_conquest_iteration",
)


@dataclass(frozen=True)
class ExperimentSpec:
    """Declarative single-source experiment metadata (P2-1 / H75)."""

    experiment_id: str
    parent_checkpoint: str
    difficulty: str
    hypothesis: str
    changed_variable: str
    fixed_conditions: str
    primary_metric: str
    eval_seed_zone: str = "regression(200000) + dev(210000)"


@dataclass(frozen=True)
class TrackSpec:
    slug: str
    title: str
    commands: tuple[str, ...]
    tar_name: str | None = None
    tar_paths: tuple[str, ...] = ()
    experiment: ExperimentSpec | None = None


B5_PPO_FLAGS = (
    "--env sim --profile local_rtx3050 --workers 4 --envs-per-worker 3 --steps 1024 "
    "--mode sparse --arch v8 --obs-units-layout nearest_14_10 --obs-cities-layout cap_reserve_1 "
    "--gamma-mode turn --gamma 0.995 --gae-lambda-mode turn --gae-lambda 0.97 "
    "--no-bootstrap-on-truncation --critic-warmup-updates 3 --entropy-coef 0.002 "
    "--logit-mean-l2-coef 0.01 --logit-l2-coef 0.0002 --eval-at-start --sil-coef 0 "
    "--shaping-coef 0.05 --weight-decay 0.0001 --lr 1e-4 --lr-schedule adaptive "
    "--lr-max 1.5e-4 --target-kl 0.02 --eval-jobs 4 --eval-interval 5 --eval-seeds 32 "
    "--eval-policy greedy --compact-log --min-stage-updates 15 --updates 50 --seed 42"
)

B6_PPO_FLAGS = (
    "--env sim --profile local_rtx3050 --workers 4 --envs-per-worker 3 --steps 1024 "
    "--mode sparse --arch v8 --obs-units-layout nearest_14_10 --obs-cities-layout cap_reserve_1 "
    "--gamma-mode turn --gamma 0.995 --gae-lambda-mode turn --gae-lambda 0.97 "
    "--no-bootstrap-on-truncation --critic-warmup-updates 3 --entropy-coef 0.002 "
    "--logit-mean-l2-coef 0.01 --logit-l2-coef 0.0002 --eval-at-start "
    "--sil-coef 0.10 --sil-eviction episode_uniform --sil-balance-pools "
    "--sil-max-per-episode 64 --sil-max-per-seed 4 "
    "--shaping-coef 0.05 --weight-decay 0.0001 --lr 1e-4 --lr-schedule adaptive "
    "--lr-max 1.5e-4 --target-kl 0.02 --eval-jobs 4 --eval-interval 5 --eval-seeds 32 "
    "--eval-policy greedy --compact-log --min-stage-updates 15 --updates 50 --seed 42"
)

B8_PPO_FLAGS = (
    "--env sim --profile local_rtx3050 --workers 4 --envs-per-worker 3 --steps 1024 "
    "--mode sparse --arch v8 --obs-units-layout nearest_14_10 --obs-cities-layout cap_reserve_1 "
    "--gamma-mode turn --gamma 0.995 --gae-lambda-mode turn --gae-lambda 0.97 "
    "--no-bootstrap-on-truncation --critic-warmup-updates 3 --entropy-coef 0.0002 "
    "--logit-mean-l2-coef 0.001 --logit-l2-coef 0.00005 --eval-at-start "
    "--sil-coef 0.15 --sil-eviction episode_uniform --sil-balance-pools "
    "--sil-max-per-episode 64 --sil-max-per-seed 4 "
    "--shaping-coef 0.05 --weight-decay 0.0001 --lr 5e-5 --lr-schedule adaptive "
    "--lr-max 7.5e-5 --target-kl 0.015 --eval-jobs 4 --eval-interval 5 --eval-seeds 64 "
    "--eval-policy greedy --compact-log --min-stage-updates 15 --updates 80 --seed 42"
)

B9_PPO_FLAGS = f"{B8_PPO_FLAGS} --rollout-temperature 0.7"

B10_COMMON = (
    "--stage medieval --max-turns 120 --difficulty prince "
    "--continue-after-capital --victory-capitals 1 "
    "--conquest-edge-fixes --rome-capture-effects"
)

B10_PPO_FLAGS = (
    "--env sim --profile local_rtx3050 --workers 4 --envs-per-worker 3 --steps 1024 "
    "--mode conquest_draw_penalty --draw-penalty -0.25 --arch v8 "
    "--obs-units-layout nearest_14_10 --obs-cities-layout cap_reserve_1 "
    "--gamma-mode turn --gamma 0.995 --gae-lambda-mode turn --gae-lambda 0.97 "
    "--no-bootstrap-on-truncation --critic-warmup-updates 3 --entropy-coef 0.0005 "
    "--logit-mean-l2-coef 0.002 --logit-l2-coef 0.0001 --eval-at-start "
    "--sil-coef 0.15 --sil-eviction episode_uniform --sil-balance-pools "
    "--sil-max-per-episode 64 --sil-max-per-seed 4 "
    "--shaping-coef 0.05 --weight-decay 0.0001 --lr 5e-5 --lr-schedule adaptive "
    "--lr-max 7.5e-5 --target-kl 0.015 --eval-jobs 4 --eval-interval 5 --eval-seeds 64 "
    "--eval-policy greedy --compact-log --min-stage-updates 15 --updates 80 --seed 42 "
    "--rollout-temperature 1.0 --rollout-temperature-end 0.7"
)

B11_B5_COMMON = (
    f"{B10_COMMON} --obs-units-columns 18 --obs-cities-columns 20 "
    "--peace-treaty --loyalty --amenities --war-weariness --ai-noncapital-walls"
)

B11_PPO_FLAGS = (
    "--env sim --profile local_rtx3050 --workers 4 --envs-per-worker 3 --steps 1024 "
    "--mode conquest_draw_penalty --draw-penalty -0.40 --eval-score-mode draw_penalty "
    "--save-best-conquest --arch v8 "
    "--obs-units-layout nearest_14_10 --obs-cities-layout cap_reserve_1 "
    "--gamma-mode turn --gamma 0.995 --gae-lambda-mode turn --gae-lambda 0.97 "
    "--no-bootstrap-on-truncation --critic-warmup-updates 3 --entropy-coef 0.001 "
    "--logit-mean-l2-coef 0.003 --logit-l2-coef 0.0001 --eval-at-start "
    "--sil-coef 0.15 --sil-eviction episode_uniform --sil-balance-pools "
    "--sil-max-per-episode 64 --sil-max-per-seed 4 "
    "--shaping-coef 0.05 --weight-decay 0.0001 --lr 5e-5 --lr-schedule adaptive "
    "--lr-max 7.5e-5 --target-kl 0.015 --eval-jobs 4 --eval-interval 5 --eval-seeds 64 "
    "--eval-policy greedy --compact-log --min-stage-updates 15 --updates 80 --seed 42 "
    "--rollout-temperature 1.0 --rollout-temperature-end 0.75"
)

B11B_PPO_FLAGS = f"{B10_PPO_FLAGS} --eval-score-mode draw_penalty --save-best-conquest"

B12_PPO_FLAGS = (
    "--env sim --profile local_rtx3050 --workers 4 --envs-per-worker 3 --steps 1024 "
    "--mode conquest_draw_penalty --draw-penalty -0.40 --eval-score-mode draw_penalty "
    "--save-best-conquest --arch v8 "
    "--obs-units-layout nearest_14_10 --obs-cities-layout cap_reserve_1 "
    "--gamma-mode turn --gamma 0.995 --gae-lambda-mode turn --gae-lambda 0.97 "
    "--no-bootstrap-on-truncation --critic-warmup-updates 3 --entropy-coef 0.001 "
    "--logit-mean-l2-coef 0.003 --logit-l2-coef 0.0001 --eval-at-start "
    "--sil-coef 0.15 --sil-eviction episode_uniform --sil-balance-pools "
    "--sil-max-per-episode 64 --sil-max-per-seed 4 "
    "--shaping-coef 0.05 --weight-decay 0.0001 --lr 4e-5 --lr-schedule adaptive "
    "--lr-max 6e-5 --target-kl 0.015 --eval-jobs 4 --eval-interval 5 --eval-seeds 64 "
    "--eval-policy greedy --compact-log --min-stage-updates 15 --updates 80 --seed 42 "
    "--rollout-temperature 0.90 --rollout-temperature-end 0.70"
)

B13_PURE_T1_FLAGS = (
    "--env sim --profile local_rtx3050 --workers 4 --envs-per-worker 3 --steps 1024 "
    "--mode conquest_draw_penalty --draw-penalty -0.40 --eval-score-mode draw_penalty "
    "--save-best-conquest --arch v8 "
    "--obs-units-layout nearest_14_10 --obs-cities-layout cap_reserve_1 "
    "--gamma-mode turn --gamma 0.995 --gae-lambda-mode turn --gae-lambda 0.97 "
    "--no-bootstrap-on-truncation --critic-warmup-updates 3 --entropy-coef 0.0008 "
    "--logit-mean-l2-coef 0.002 --logit-l2-coef 0.0001 --eval-at-start "
    "--sil-coef 0.20 --sil-eviction episode_uniform "
    "--sil-max-per-episode 64 --sil-max-per-seed 4 "
    "--shaping-coef 0.05 --weight-decay 0.0001 --lr 2e-5 --lr-schedule adaptive "
    "--lr-max 3e-5 --target-kl 0.015 --eval-jobs 4 --eval-interval 5 --eval-seeds 64 "
    "--eval-policy greedy --compact-log --min-stage-updates 15 --updates 100 --seed 42 "
    "--rollout-temperature 0.85 --rollout-temperature-end 0.65"
)

B13B_KING_COMMON = (
    "--stage medieval --max-turns 120 --difficulty king "
    "--continue-after-capital --victory-capitals 1 "
    "--conquest-edge-fixes --rome-capture-effects"
)

B13B_KING_S1_FLAGS = (
    "--env sim --profile local_rtx3050 --workers 4 --envs-per-worker 3 --steps 1024 "
    "--mode conquest_draw_penalty --draw-penalty -0.40 --eval-score-mode draw_penalty "
    "--save-best-conquest --arch v8 "
    "--obs-units-layout nearest_14_10 --obs-cities-layout cap_reserve_1 "
    "--gamma-mode turn --gamma 0.995 --gae-lambda-mode turn --gae-lambda 0.97 "
    "--no-bootstrap-on-truncation --critic-warmup-updates 3 --entropy-coef 0.001 "
    "--logit-mean-l2-coef 0.003 --logit-l2-coef 0.0001 --eval-at-start "
    "--sil-coef 0.15 --sil-eviction episode_uniform --sil-balance-pools "
    "--sil-max-per-episode 64 --sil-max-per-seed 4 "
    "--shaping-coef 0.05 --weight-decay 0.0001 --lr 5e-5 --lr-schedule adaptive "
    "--lr-max 7.5e-5 --target-kl 0.015 --eval-jobs 4 --eval-interval 5 --eval-seeds 32 "
    "--eval-policy greedy --compact-log --min-stage-updates 10 --updates 40 --seed 42 "
    "--rollout-temperature 1.0 --rollout-temperature-end 0.80"
)

B13B_KING_S2_FLAGS = (
    "--env sim --profile local_rtx3050 --workers 4 --envs-per-worker 3 --steps 1024 "
    "--mode conquest_draw_penalty --draw-penalty -0.40 --eval-score-mode draw_penalty "
    "--save-best-conquest --arch v8 "
    "--obs-units-layout nearest_14_10 --obs-cities-layout cap_reserve_1 "
    "--gamma-mode turn --gamma 0.995 --gae-lambda-mode turn --gae-lambda 0.97 "
    "--no-bootstrap-on-truncation --critic-warmup-updates 3 --entropy-coef 0.001 "
    "--logit-mean-l2-coef 0.003 --logit-l2-coef 0.0001 --eval-at-start "
    "--sil-coef 0.15 --sil-eviction episode_uniform --sil-balance-pools "
    "--sil-max-per-episode 64 --sil-max-per-seed 4 "
    "--shaping-coef 0.05 --weight-decay 0.0001 --lr 4e-5 --lr-schedule adaptive "
    "--lr-max 6e-5 --target-kl 0.015 --eval-jobs 4 --eval-interval 5 --eval-seeds 64 "
    "--eval-policy greedy --compact-log --min-stage-updates 15 --updates 60 --seed 42 "
    "--rollout-temperature 0.95 --rollout-temperature-end 0.70"
)

B14_PW0_PUSH_FLAGS = (
    "--env sim --profile local_rtx3050 --workers 4 --envs-per-worker 3 --steps 1024 "
    "--mode conquest_draw_penalty --draw-penalty -0.40 --eval-score-mode draw_penalty "
    "--save-best-conquest --arch v8 "
    "--obs-units-layout nearest_14_10 --obs-cities-layout cap_reserve_1 "
    "--gamma-mode turn --gamma 0.995 --gae-lambda-mode turn --gae-lambda 0.97 "
    "--no-bootstrap-on-truncation --critic-warmup-updates 3 --entropy-coef 0.0006 "
    "--logit-mean-l2-coef 0.002 --logit-l2-coef 0.0001 --eval-at-start "
    "--sil-coef 0.20 --sil-eviction episode_uniform --sil-balance-pools "
    "--sil-max-per-episode 64 --sil-max-per-seed 4 "
    "--shaping-coef 0.05 --weight-decay 0.0001 --lr 1.5e-5 --lr-schedule adaptive "
    "--lr-max 2.5e-5 --target-kl 0.015 --eval-jobs 4 --eval-interval 5 --eval-seeds 64 "
    "--eval-policy greedy --compact-log --min-stage-updates 15 --updates 100 --seed 42 "
    "--rollout-temperature 0.80 --rollout-temperature-end 0.60"
)

B14B_KING_S1_FLAGS = (
    "--env sim --profile local_rtx3050 --workers 4 --envs-per-worker 3 --steps 1024 "
    "--mode conquest_draw_penalty --draw-penalty -0.40 --eval-score-mode draw_penalty "
    "--save-best-conquest --arch v8 "
    "--obs-units-layout nearest_14_10 --obs-cities-layout cap_reserve_1 "
    "--gamma-mode turn --gamma 0.995 --gae-lambda-mode turn --gae-lambda 0.97 "
    "--no-bootstrap-on-truncation --critic-warmup-updates 3 --entropy-coef 0.002 "
    "--logit-mean-l2-coef 0.003 --logit-l2-coef 0.0001 --eval-at-start "
    "--sil-coef 0.15 --sil-eviction episode_uniform --sil-balance-pools "
    "--sil-max-per-episode 64 --sil-max-per-seed 4 "
    "--shaping-coef 0.05 --weight-decay 0.0001 --lr 6e-5 --lr-schedule adaptive "
    "--lr-max 9e-5 --target-kl 0.015 --eval-jobs 4 --eval-interval 5 --eval-seeds 32 "
    "--eval-policy greedy --compact-log --min-stage-updates 10 --updates 40 --seed 42 "
    "--rollout-temperature 1.0 --rollout-temperature-end 0.85"
)

B14B_KING_S23_FLAGS = (
    "--env sim --profile local_rtx3050 --workers 4 --envs-per-worker 3 --steps 1024 "
    "--mode conquest_draw_penalty --draw-penalty -0.40 --eval-score-mode draw_penalty "
    "--save-best-conquest --arch v8 "
    "--obs-units-layout nearest_14_10 --obs-cities-layout cap_reserve_1 "
    "--gamma-mode turn --gamma 0.995 --gae-lambda-mode turn --gae-lambda 0.97 "
    "--no-bootstrap-on-truncation --critic-warmup-updates 3 --entropy-coef 0.0015 "
    "--logit-mean-l2-coef 0.003 --logit-l2-coef 0.0001 --eval-at-start "
    "--sil-coef 0.15 --sil-eviction episode_uniform --sil-balance-pools "
    "--sil-max-per-episode 64 --sil-max-per-seed 4 "
    "--shaping-coef 0.05 --weight-decay 0.0001 --lr 5e-5 --lr-schedule adaptive "
    "--lr-max 7.5e-5 --target-kl 0.015 --eval-jobs 4 --eval-interval 5 --eval-seeds 32 "
    "--eval-policy greedy --compact-log --min-stage-updates 15 --updates 50 --seed 42 "
    "--rollout-temperature 0.95 --rollout-temperature-end 0.75"
)

B15_POLISH_FLAGS = (
    "--env sim --profile local_rtx3050 --workers 4 --envs-per-worker 3 --steps 1024 "
    "--mode conquest_draw_penalty --draw-penalty -0.40 --eval-score-mode draw_penalty "
    "--save-best-conquest --arch v8 "
    "--obs-units-layout nearest_14_10 --obs-cities-layout cap_reserve_1 "
    "--gamma-mode turn --gamma 0.995 --gae-lambda-mode turn --gae-lambda 0.97 "
    "--no-bootstrap-on-truncation --critic-warmup-updates 3 --entropy-coef 0.0005 "
    "--logit-mean-l2-coef 0.002 --logit-l2-coef 0.0001 --eval-at-start "
    "--sil-coef 0.25 --sil-eviction episode_uniform --sil-balance-pools "
    "--sil-max-per-episode 64 --sil-max-per-seed 4 "
    "--shaping-coef 0.05 --weight-decay 0.0001 --lr 1e-5 --lr-schedule adaptive "
    "--lr-max 1.5e-5 --target-kl 0.015 --eval-jobs 4 --eval-interval 5 --eval-seeds 64 "
    "--eval-policy greedy --compact-log --min-stage-updates 10 --updates 60 --seed 42 "
    "--rollout-temperature 0.75 --rollout-temperature-end 0.55"
)

B15B_KING_SIEGE_FLAGS = (
    "--env sim --profile local_rtx3050 --workers 4 --envs-per-worker 3 --steps 1024 "
    "--mode conquest_draw_penalty --draw-penalty -0.40 --eval-score-mode draw_penalty "
    "--save-best-conquest --arch v8 "
    "--obs-units-layout nearest_14_10 --obs-cities-layout cap_reserve_1 "
    "--gamma-mode turn --gamma 0.995 --gae-lambda-mode turn --gae-lambda 0.97 "
    "--no-bootstrap-on-truncation --critic-warmup-updates 3 --entropy-coef 0.0012 "
    "--logit-mean-l2-coef 0.003 --logit-l2-coef 0.0001 --eval-at-start "
    "--sil-coef 0.20 --sil-eviction episode_uniform --sil-balance-pools "
    "--sil-max-per-episode 64 --sil-max-per-seed 4 "
    "--shaping-coef 0.05 --weight-decay 0.0001 --lr 2e-5 --lr-schedule adaptive "
    "--lr-max 3e-5 --target-kl 0.015 --eval-jobs 4 --eval-interval 5 --eval-seeds 32 "
    "--eval-policy greedy --compact-log --min-stage-updates 10 --updates 50 --seed 42 "
    "--rollout-temperature 0.85 --rollout-temperature-end 0.65"
)

B16_KING_T1_PUSH_FLAGS = (
    "--env sim --profile local_rtx3050 --workers 4 --envs-per-worker 3 --steps 1024 "
    "--mode conquest_draw_penalty --draw-penalty -0.40 --eval-score-mode draw_penalty "
    "--save-best-conquest --arch v8 "
    "--obs-units-layout nearest_14_10 --obs-cities-layout cap_reserve_1 "
    "--gamma-mode turn --gamma 0.995 --gae-lambda-mode turn --gae-lambda 0.97 "
    "--no-bootstrap-on-truncation --critic-warmup-updates 3 --entropy-coef 0.001 "
    "--logit-mean-l2-coef 0.002 --logit-l2-coef 0.0001 --eval-at-start "
    "--sil-coef 0.25 --sil-eviction episode_uniform --sil-balance-pools "
    "--sil-max-per-episode 64 --sil-max-per-seed 4 "
    "--shaping-coef 0.05 --weight-decay 0.0001 --lr 1.5e-5 --lr-schedule adaptive "
    "--lr-max 2.5e-5 --target-kl 0.015 --eval-jobs 4 --eval-interval 5 --eval-seeds 64 "
    "--eval-policy greedy --compact-log --min-stage-updates 15 --updates 80 --seed 42 "
    "--rollout-temperature 0.85 --rollout-temperature-end 0.65"
)

B16B_PRINCE_WALLS_COMMON = f"{B10_COMMON} --ai-capital-walls"

B16B_PRINCE_WALLS_FLAGS = (
    "--env sim --profile local_rtx3050 --workers 4 --envs-per-worker 3 --steps 1024 "
    "--mode conquest_draw_penalty --draw-penalty -0.40 --eval-score-mode draw_penalty "
    "--save-best-conquest --arch v8 "
    "--obs-units-layout nearest_14_10 --obs-cities-layout cap_reserve_1 "
    "--gamma-mode turn --gamma 0.995 --gae-lambda-mode turn --gae-lambda 0.97 "
    "--no-bootstrap-on-truncation --critic-warmup-updates 3 --entropy-coef 0.0012 "
    "--logit-mean-l2-coef 0.002 --logit-l2-coef 0.0001 --eval-at-start "
    "--sil-coef 0.25 --sil-eviction episode_uniform --sil-balance-pools "
    "--sil-max-per-episode 64 --sil-max-per-seed 4 "
    "--shaping-coef 0.05 --weight-decay 0.0001 --lr 2e-5 --lr-schedule adaptive "
    "--lr-max 3e-5 --target-kl 0.015 --eval-jobs 4 --eval-interval 5 --eval-seeds 64 "
    "--eval-policy greedy --compact-log --min-stage-updates 15 --updates 80 --seed 42 "
    "--rollout-temperature 0.85 --rollout-temperature-end 0.65"
)

B17_WALLED_S1_FLAGS = (
    "--env sim --profile local_rtx3050 --workers 4 --envs-per-worker 3 --steps 1024 "
    "--mode conquest_draw_penalty --draw-penalty -0.40 --eval-score-mode draw_penalty "
    "--save-best-conquest --arch v8 "
    "--obs-units-layout nearest_14_10 --obs-cities-layout cap_reserve_1 "
    "--gamma-mode turn --gamma 0.995 --gae-lambda-mode turn --gae-lambda 0.97 "
    "--no-bootstrap-on-truncation --critic-warmup-updates 3 --entropy-coef 0.0015 "
    "--logit-mean-l2-coef 0.002 --logit-l2-coef 0.0001 --eval-at-start "
    "--sil-coef 0.25 --sil-eviction episode_uniform --sil-balance-pools "
    "--sil-max-per-episode 64 --sil-max-per-seed 4 "
    "--shaping-coef 0.05 --weight-decay 0.0001 --lr 2e-5 --lr-schedule adaptive "
    "--lr-max 3e-5 --target-kl 0.015 --eval-jobs 4 --eval-interval 5 --eval-seeds 16 "
    "--eval-policy greedy --compact-log --min-stage-updates 10 --updates 50 --seed 42 "
    "--rollout-temperature 0.85 --rollout-temperature-end 0.65"
)

B17_WALLED_S2_FLAGS = (
    "--env sim --profile local_rtx3050 --workers 4 --envs-per-worker 3 --steps 1024 "
    "--mode conquest_draw_penalty --draw-penalty -0.40 --eval-score-mode draw_penalty "
    "--save-best-conquest --arch v8 "
    "--obs-units-layout nearest_14_10 --obs-cities-layout cap_reserve_1 "
    "--gamma-mode turn --gamma 0.995 --gae-lambda-mode turn --gae-lambda 0.97 "
    "--no-bootstrap-on-truncation --critic-warmup-updates 3 --entropy-coef 0.001 "
    "--logit-mean-l2-coef 0.002 --logit-l2-coef 0.0001 --eval-at-start "
    "--sil-coef 0.25 --sil-eviction episode_uniform --sil-balance-pools "
    "--sil-max-per-episode 64 --sil-max-per-seed 4 "
    "--shaping-coef 0.05 --weight-decay 0.0001 --lr 1.5e-5 --lr-schedule adaptive "
    "--lr-max 2.5e-5 --target-kl 0.015 --eval-jobs 4 --eval-interval 5 --eval-seeds 64 "
    "--eval-policy greedy --compact-log --min-stage-updates 10 --updates 50 --seed 42 "
    "--rollout-temperature 0.80 --rollout-temperature-end 0.60"
)

B18_REAR_PW0_FLAGS = (
    "--env sim --profile local_rtx3050 --workers 4 --envs-per-worker 3 --steps 1024 "
    "--mode conquest_draw_penalty --draw-penalty -0.40 --eval-score-mode draw_penalty "
    "--save-best-conquest --arch v8 "
    "--obs-units-layout nearest_14_10 --obs-cities-layout cap_reserve_1 "
    "--gamma-mode turn --gamma 0.995 --gae-lambda-mode turn --gae-lambda 0.97 "
    "--no-bootstrap-on-truncation --critic-warmup-updates 3 --entropy-coef 0.0012 "
    "--logit-mean-l2-coef 0.002 --logit-l2-coef 0.0001 --eval-at-start "
    "--sil-coef 0.25 --sil-eviction episode_uniform --sil-balance-pools "
    "--sil-max-per-episode 64 --sil-max-per-seed 4 "
    "--shaping-coef 0.05 --weight-decay 0.0001 --lr 2e-5 --lr-schedule adaptive "
    "--lr-max 3e-5 --target-kl 0.015 --eval-jobs 4 --eval-interval 5 --eval-seeds 64 "
    "--eval-policy greedy --compact-log --min-stage-updates 10 --updates 60 --seed 42 "
    "--rollout-temperature 0.85 --rollout-temperature-end 0.65"
)

B18_RESCUE_FLAGS = (
    "--env sim --profile local_rtx3050 --workers 4 --envs-per-worker 3 --steps 1024 "
    "--mode conquest_draw_penalty --draw-penalty -0.40 --eval-score-mode draw_penalty "
    "--save-best-conquest --arch v8 "
    "--obs-units-layout nearest_14_10 --obs-cities-layout cap_reserve_1 "
    "--gamma-mode turn --gamma 0.995 --gae-lambda-mode turn --gae-lambda 0.97 "
    "--no-bootstrap-on-truncation --critic-warmup-updates 3 --entropy-coef 0.0015 "
    "--logit-mean-l2-coef 0.002 --logit-l2-coef 0.0001 --eval-at-start "
    "--sil-coef 0.25 --sil-eviction episode_uniform --sil-balance-pools "
    "--sil-max-per-episode 64 --sil-max-per-seed 4 "
    "--shaping-coef 0.05 --weight-decay 0.0001 --lr 2e-5 --lr-schedule adaptive "
    "--lr-max 3e-5 --target-kl 0.015 --eval-jobs 4 --eval-interval 5 --eval-seeds 64 "
    "--eval-policy greedy --compact-log --min-stage-updates 10 --updates 50 --seed 42 "
    "--rollout-temperature 0.85 --rollout-temperature-end 0.65"
)

B18B_KING_REAR_PW0_FLAGS = (
    "--env sim --profile local_rtx3050 --workers 4 --envs-per-worker 3 --steps 1024 "
    "--mode conquest_draw_penalty --draw-penalty -0.40 --eval-score-mode draw_penalty "
    "--save-best-conquest --arch v8 "
    "--obs-units-layout nearest_14_10 --obs-cities-layout cap_reserve_1 "
    "--gamma-mode turn --gamma 0.995 --gae-lambda-mode turn --gae-lambda 0.97 "
    "--no-bootstrap-on-truncation --critic-warmup-updates 3 --entropy-coef 0.0012 "
    "--logit-mean-l2-coef 0.002 --logit-l2-coef 0.0001 --eval-at-start "
    "--sil-coef 0.25 --sil-eviction episode_uniform --sil-balance-pools "
    "--sil-max-per-episode 64 --sil-max-per-seed 4 "
    "--shaping-coef 0.05 --weight-decay 0.0001 --lr 2e-5 --lr-schedule adaptive "
    "--lr-max 3e-5 --target-kl 0.015 --eval-jobs 4 --eval-interval 5 --eval-seeds 64 "
    "--eval-policy greedy --compact-log --min-stage-updates 15 --updates 80 --seed 42 "
    "--rollout-temperature 0.85 --rollout-temperature-end 0.65"
)

B19_PW0_ABLATION_FLAGS = (
    "--env sim --profile local_rtx3050 --workers 4 --envs-per-worker 3 --steps 1024 "
    "--mode conquest_draw_penalty --draw-penalty -0.40 --eval-score-mode draw_penalty "
    "--save-best-conquest --arch v8 "
    "--obs-units-layout nearest_14_10 --obs-cities-layout cap_reserve_1 "
    "--gamma-mode turn --gamma 0.995 --gae-lambda-mode turn --gae-lambda 0.97 "
    "--no-bootstrap-on-truncation --critic-warmup-updates 3 --entropy-coef 0.0012 "
    "--logit-mean-l2-coef 0.002 --logit-l2-coef 0.0001 --eval-at-start "
    "--sil-coef 0.25 --sil-eviction episode_uniform --sil-balance-pools "
    "--sil-max-per-episode 64 --sil-max-per-seed 4 "
    "--shaping-coef 0.05 --weight-decay 0.0001 --lr 2e-5 --lr-schedule adaptive "
    "--lr-max 3e-5 --target-kl 0.015 --eval-jobs 4 --eval-interval 5 --eval-seeds 64 "
    "--eval-policy greedy --compact-log --min-stage-updates 10 --updates 40 --seed 42 "
    "--rollout-temperature 0.85 --rollout-temperature-end 0.65"
)

B19B_LOWRELAY_PW0_FLAGS = (
    "--env sim --profile local_rtx3050 --workers 4 --envs-per-worker 3 --steps 1024 "
    "--mode conquest_draw_penalty --draw-penalty -0.40 --eval-score-mode draw_penalty "
    "--save-best-conquest --arch v8 "
    "--obs-units-layout nearest_14_10 --obs-cities-layout cap_reserve_1 "
    "--gamma-mode turn --gamma 0.995 --gae-lambda-mode turn --gae-lambda 0.97 "
    "--no-bootstrap-on-truncation --critic-warmup-updates 3 --entropy-coef 0.0008 "
    "--logit-mean-l2-coef 0.002 --logit-l2-coef 0.0001 --eval-at-start "
    "--sil-coef 0.20 --sil-eviction episode_uniform --sil-balance-pools "
    "--sil-max-per-episode 64 --sil-max-per-seed 4 "
    "--shaping-coef 0.05 --weight-decay 0.0001 --lr 1.5e-5 --lr-schedule adaptive "
    "--lr-max 2.5e-5 --target-kl 0.015 --eval-jobs 4 --eval-interval 5 --eval-seeds 64 "
    "--eval-policy greedy --compact-log --min-stage-updates 10 --updates 40 --seed 42 "
    "--rollout-temperature 0.80 --rollout-temperature-end 0.60"
)

B20_LOWRELAY_BASE_FLAGS = (
    "--env sim --profile local_rtx3050 --workers 4 --envs-per-worker 3 --steps 1024 "
    "--mode conquest_draw_penalty --eval-score-mode draw_penalty "
    "--save-best-conquest --arch v8 "
    "--obs-units-layout nearest_14_10 --obs-cities-layout cap_reserve_1 "
    "--gamma-mode turn --gamma 0.995 --gae-lambda-mode turn --gae-lambda 0.97 "
    "--no-bootstrap-on-truncation --critic-warmup-updates 3 --entropy-coef 0.0008 "
    "--logit-mean-l2-coef 0.002 --logit-l2-coef 0.0001 --eval-at-start "
    "--sil-coef 0.20 --sil-eviction episode_uniform --sil-balance-pools "
    "--sil-max-per-episode 64 --sil-max-per-seed 4 "
    "--shaping-coef 0.05 --weight-decay 0.0001 --lr 1.5e-5 --lr-schedule adaptive "
    "--lr-max 2.5e-5 --target-kl 0.015 --eval-jobs 4 --eval-interval 5 --eval-seeds 64 "
    "--eval-policy greedy --compact-log --min-stage-updates 10 --updates 40 --seed 42 "
    "--rollout-temperature 0.80 --rollout-temperature-end 0.60"
)

B21_BASE_FLAGS = f"{B20_LOWRELAY_BASE_FLAGS} --draw-penalty -0.40 --archive-axes 0,3 --archive-bins 8"

B23_KING_OVF_COMMON = f"{B13B_KING_COMMON} --ai-capital-wall-overflow-cap"

B23_BASE_FLAGS = B21_BASE_FLAGS.replace("--eval-seeds 64", "--eval-seeds 128")

B24_NO_SHAPING_FLAGS = B23_BASE_FLAGS.replace(
    "--shaping-coef 0.05", "--shaping-coef 0.0"
)

B5_COMMON = (
    "--stage medieval --max-turns 120 --difficulty prince "
    "--continue-after-capital --victory-capitals 1 --timeout-reward-mode yield_gap "
    "--conquest-edge-fixes --rome-capture-effects"
)

B5B_COMMON = (
    "--stage medieval --max-turns 120 --difficulty prince --obs-cities-columns 20 "
    "--continue-after-capital --victory-capitals 1 --timeout-reward-mode yield_gap "
    "--conquest-edge-fixes --rome-capture-effects --peace-treaty --loyalty "
    "--amenities --war-weariness --ai-noncapital-walls"
)

BUILTIN_TRACKS: dict[str, TrackSpec] = {
    "b5": TrackSpec(
        slug="vic666-b5-v06ab1-seq",
        title="vic666 B5 v06ab1 seq",
        commands=(
            "python -m eval.sync_ckpts pull --aliases k8 --dest runs/synced_ckpts",
            f"python -m rl.relay {B5_COMMON} --jobs 4 --target capture_countdown --policies conquest --size 128 --seed-start 4700000 --turns-before-capture 8,16,24,36 --max-seeds 2560 --output-prefix runs/b5_tr_cd",
            f"python -m rl.relay {B5_COMMON} --jobs 4 --target capture_countdown --policies conquest --size 32 --seed-start 4750000 --turns-before-capture 16,24,36 --max-seeds 1000 --output-prefix runs/b5_va_cd",
            f"python -m rl.ppo {B5_COMMON} {B5_PPO_FLAGS} --relay-pool runs/b5_tr_cd_k16.jsonl,runs/b5_tr_cd_k8.jsonl --relay-pool-weights 0.80,0.20 --relay-ratio 1.0 --relay-max-turns 32 --eval-relay-pool runs/b5_va_cd_k16.jsonl --init-weights runs/synced_ckpts/k8.pt --stop-best-fitness 0.45 --env-seed-start 73000000 --out runs/kaggle_b5_k16_v06ab1_k1_s42",
            f"python -m rl.ppo {B5_COMMON} {B5_PPO_FLAGS} --relay-pool runs/b5_tr_cd_k24.jsonl,runs/b5_tr_cd_k16.jsonl --relay-pool-weights 0.80,0.20 --relay-ratio 1.0 --relay-max-turns 48 --eval-relay-pool runs/b5_va_cd_k24.jsonl --init-weights runs/kaggle_b5_k16_v06ab1_k1_s42/best_ppo.pt --stop-best-fitness 0.35 --env-seed-start 74000000 --out runs/kaggle_b5_k24_v06ab1_k1_s42",
            f"python -m rl.ppo {B5_COMMON} {B5_PPO_FLAGS} --relay-pool runs/b5_tr_cd_k36.jsonl,runs/b5_tr_cd_k24.jsonl --relay-pool-weights 0.80,0.20 --relay-ratio 1.0 --relay-max-turns 72 --eval-relay-pool runs/b5_va_cd_k36.jsonl --init-weights runs/kaggle_b5_k24_v06ab1_k1_s42/best_ppo.pt --stop-best-fitness 0.25 --env-seed-start 75000000 --out runs/kaggle_b5_k36_v06ab1_k1_s42",
        ),
        tar_name="vic666_b5_v06ab1_k1_seq_s42.tar.gz",
        tar_paths=(
            "runs/kaggle_b5_*_v06ab1_k1_s42",
            "runs/b5_tr_cd_*.jsonl",
            "runs/b5_va_cd_*.jsonl",
        ),
    ),
    "b5b": TrackSpec(
        slug="vic666-b5b-v06b5-seq",
        title="vic666 B5b v06b5 seq",
        commands=(
            "python -m eval.sync_ckpts pull --aliases k8 --dest runs/synced_ckpts",
            f"python -m rl.relay {B5B_COMMON} --jobs 4 --target capture_countdown --policies conquest --size 128 --seed-start 4800000 --turns-before-capture 8,16,24,36 --max-seeds 2560 --output-prefix runs/b5b_tr_cd",
            f"python -m rl.relay {B5B_COMMON} --jobs 4 --target capture_countdown --policies conquest --size 32 --seed-start 4850000 --turns-before-capture 16,24,36 --max-seeds 1000 --output-prefix runs/b5b_va_cd",
            f"python -m rl.ppo {B5B_COMMON} {B5_PPO_FLAGS} --relay-pool runs/b5b_tr_cd_k16.jsonl,runs/b5b_tr_cd_k8.jsonl --relay-pool-weights 0.80,0.20 --relay-ratio 1.0 --relay-max-turns 32 --eval-relay-pool runs/b5b_va_cd_k16.jsonl --init-weights runs/synced_ckpts/k8.pt --stop-best-fitness 0.40 --env-seed-start 76000000 --out runs/kaggle_b5b_k16_v06b5_k1_s42",
            f"python -m rl.ppo {B5B_COMMON} {B5_PPO_FLAGS} --relay-pool runs/b5b_tr_cd_k24.jsonl,runs/b5b_tr_cd_k16.jsonl --relay-pool-weights 0.80,0.20 --relay-ratio 1.0 --relay-max-turns 48 --eval-relay-pool runs/b5b_va_cd_k24.jsonl --init-weights runs/kaggle_b5b_k16_v06b5_k1_s42/best_ppo.pt --stop-best-fitness 0.30 --env-seed-start 77000000 --out runs/kaggle_b5b_k24_v06b5_k1_s42",
            f"python -m rl.ppo {B5B_COMMON} {B5_PPO_FLAGS} --relay-pool runs/b5b_tr_cd_k36.jsonl,runs/b5b_tr_cd_k24.jsonl --relay-pool-weights 0.80,0.20 --relay-ratio 1.0 --relay-max-turns 72 --eval-relay-pool runs/b5b_va_cd_k36.jsonl --init-weights runs/kaggle_b5b_k24_v06b5_k1_s42/best_ppo.pt --stop-best-fitness 0.20 --env-seed-start 78000000 --out runs/kaggle_b5b_k36_v06b5_k1_s42",
        ),
        tar_name="vic666_b5b_v06b5_k1_seq_s42.tar.gz",
        tar_paths=(
            "runs/kaggle_b5b_*_v06b5_k1_s42",
            "runs/b5b_tr_cd_*.jsonl",
            "runs/b5b_va_cd_*.jsonl",
        ),
    ),
    "b6": TrackSpec(
        slug="vic666-b6-v06ab1-sil-k48",
        title="vic666 B6 v06ab1 SIL k48",
        commands=(
            "python -m eval.sync_ckpts pull --release-tag ckpt-b5 --aliases b5_k16 --dest runs/synced_ckpts",
            f"python -m rl.relay {B5_COMMON} --jobs 4 --target capture_countdown --policies conquest --size 128 --seed-start 4700000 --turns-before-capture 16,24,36,48 --max-seeds 3840 --output-prefix runs/b6_tr_cd",
            f"python -m rl.relay {B5_COMMON} --jobs 4 --target capture_countdown --policies conquest --size 32 --seed-start 4800000 --turns-before-capture 24,36,48 --max-seeds 1500 --output-prefix runs/b6_va_cd",
            f"python -m rl.ppo {B5_COMMON} {B6_PPO_FLAGS} --relay-pool runs/b6_tr_cd_k24.jsonl,runs/b6_tr_cd_k16.jsonl --relay-pool-weights 0.80,0.20 --relay-ratio 1.0 --relay-max-turns 48 --eval-relay-pool runs/b6_va_cd_k24.jsonl --init-weights runs/synced_ckpts/b5_k16.pt --stop-best-fitness 0.35 --env-seed-start 79000000 --out runs/kaggle_b6_k24_v06ab1_k1_s42",
            f"python -m rl.ppo {B5_COMMON} {B6_PPO_FLAGS} --relay-pool runs/b6_tr_cd_k36.jsonl,runs/b6_tr_cd_k24.jsonl --relay-pool-weights 0.80,0.20 --relay-ratio 1.0 --relay-max-turns 72 --eval-relay-pool runs/b6_va_cd_k36.jsonl --init-weights runs/kaggle_b6_k24_v06ab1_k1_s42/best_ppo.pt --stop-best-fitness 0.25 --env-seed-start 80000000 --out runs/kaggle_b6_k36_v06ab1_k1_s42",
            f"python -m rl.ppo {B5_COMMON} {B6_PPO_FLAGS} --relay-pool runs/b6_tr_cd_k48.jsonl,runs/b6_tr_cd_k36.jsonl --relay-pool-weights 0.80,0.20 --relay-ratio 1.0 --relay-max-turns 96 --eval-relay-pool runs/b6_va_cd_k48.jsonl --init-weights runs/kaggle_b6_k36_v06ab1_k1_s42/best_ppo.pt --stop-best-fitness 0.15 --env-seed-start 81000000 --out runs/kaggle_b6_k48_v06ab1_k1_s42",
        ),
        tar_name="vic666_b6_v06ab1_sil_k48_s42.tar.gz",
        tar_paths=(
            "runs/kaggle_b6_*_v06ab1_k1_s42",
            "runs/b6_va_cd_*.jsonl",
        ),
    ),
    "b6b": TrackSpec(
        slug="vic666-b6b-v06b5-sil-k48",
        title="vic666 B6b v06b5 SIL k48",
        commands=(
            "python -m eval.sync_ckpts pull --release-tag ckpt-b5 --aliases b5b_k16 --dest runs/synced_ckpts",
            f"python -m rl.relay {B5B_COMMON} --jobs 4 --target capture_countdown --policies conquest --size 128 --seed-start 4900000 --turns-before-capture 16,24,36,48 --max-seeds 3840 --output-prefix runs/b6b_tr_cd",
            f"python -m rl.relay {B5B_COMMON} --jobs 4 --target capture_countdown --policies conquest --size 32 --seed-start 5000000 --turns-before-capture 24,36,48 --max-seeds 1500 --output-prefix runs/b6b_va_cd",
            f"python -m rl.ppo {B5B_COMMON} {B6_PPO_FLAGS} --relay-pool runs/b6b_tr_cd_k24.jsonl,runs/b6b_tr_cd_k16.jsonl --relay-pool-weights 0.80,0.20 --relay-ratio 1.0 --relay-max-turns 48 --eval-relay-pool runs/b6b_va_cd_k24.jsonl --init-weights runs/synced_ckpts/b5b_k16.pt --stop-best-fitness 0.30 --env-seed-start 82000000 --out runs/kaggle_b6b_k24_v06b5_k1_s42",
            f"python -m rl.ppo {B5B_COMMON} {B6_PPO_FLAGS} --relay-pool runs/b6b_tr_cd_k36.jsonl,runs/b6b_tr_cd_k24.jsonl --relay-pool-weights 0.80,0.20 --relay-ratio 1.0 --relay-max-turns 72 --eval-relay-pool runs/b6b_va_cd_k36.jsonl --init-weights runs/kaggle_b6b_k24_v06b5_k1_s42/best_ppo.pt --stop-best-fitness 0.20 --env-seed-start 83000000 --out runs/kaggle_b6b_k36_v06b5_k1_s42",
            f"python -m rl.ppo {B5B_COMMON} {B6_PPO_FLAGS} --relay-pool runs/b6b_tr_cd_k48.jsonl,runs/b6b_tr_cd_k36.jsonl --relay-pool-weights 0.80,0.20 --relay-ratio 1.0 --relay-max-turns 96 --eval-relay-pool runs/b6b_va_cd_k48.jsonl --init-weights runs/kaggle_b6b_k36_v06b5_k1_s42/best_ppo.pt --stop-best-fitness 0.15 --env-seed-start 84000000 --out runs/kaggle_b6b_k48_v06b5_k1_s42",
        ),
        tar_name="vic666_b6b_v06b5_sil_k48_s42.tar.gz",
        tar_paths=(
            "runs/kaggle_b6b_*_v06b5_k1_s42",
            "runs/b6b_va_cd_*.jsonl",
        ),
    ),
    "b7": TrackSpec(
        slug="vic666-b7-v06ab1-t1-bridge",
        title="vic666 B7 v06ab1 T1 bridge",
        commands=(
            "python -m eval.sync_ckpts pull --release-tag ckpt-b6 --aliases b6_k48 --dest runs/synced_ckpts",
            f"python -m rl.relay {B5_COMMON} --jobs 4 --target capture_countdown --policies conquest --size 128 --seed-start 4700000 --turns-before-capture 36,48 --max-seeds 3840 --output-prefix runs/b7_tr_cd",
            f"python -m rl.ppo {B5_COMMON} {B6_PPO_FLAGS} --relay-pool runs/b7_tr_cd_k48.jsonl,runs/b7_tr_cd_k36.jsonl --relay-pool-weights 0.80,0.20 --relay-ratio 0.50 --relay-max-turns 120 --init-weights runs/synced_ckpts/b6_k48.pt --stop-best-fitness 0.25 --env-seed-start 85000000 --out runs/kaggle_b7_t1mix50_v06ab1_k1_s42",
            f"python -m rl.ppo {B5_COMMON} {B6_PPO_FLAGS} --relay-pool runs/b7_tr_cd_k48.jsonl,runs/b7_tr_cd_k36.jsonl --relay-pool-weights 0.80,0.20 --relay-ratio 0.20 --relay-max-turns 120 --init-weights runs/kaggle_b7_t1mix50_v06ab1_k1_s42/best_ppo.pt --stop-best-fitness 0.35 --env-seed-start 86000000 --out runs/kaggle_b7_t1mix20_v06ab1_k1_s42",
        ),
        tar_name="vic666_b7_v06ab1_t1_s42.tar.gz",
        tar_paths=("runs/kaggle_b7_*_v06ab1_k1_s42",),
    ),
    "b7b": TrackSpec(
        slug="vic666-b7b-v06b5-t1-bridge",
        title="vic666 B7b v06b5 T1 bridge",
        commands=(
            "python -m eval.sync_ckpts pull --release-tag ckpt-b6 --aliases b6b_k48 --dest runs/synced_ckpts",
            f"python -m rl.relay {B5B_COMMON} --jobs 4 --target capture_countdown --policies conquest --size 128 --seed-start 4900000 --turns-before-capture 36,48 --max-seeds 3840 --output-prefix runs/b7b_tr_cd",
            f"python -m rl.relay {B5B_COMMON} --jobs 4 --target capture_countdown --policies conquest --size 32 --seed-start 5000000 --turns-before-capture 48 --max-seeds 1500 --output-prefix runs/b7b_va_cd",
            f"python -m rl.ppo {B5B_COMMON} {B6_PPO_FLAGS} --relay-pool runs/b7b_tr_cd_k48.jsonl,runs/b7b_tr_cd_k36.jsonl --relay-pool-weights 0.80,0.20 --relay-ratio 1.0 --relay-max-turns 96 --eval-relay-pool runs/b7b_va_cd_k48.jsonl --init-weights runs/synced_ckpts/b6b_k48.pt --stop-best-fitness 0.45 --env-seed-start 87000000 --out runs/kaggle_b7b_k48full_v06b5_k1_s42",
            f"python -m rl.ppo {B5B_COMMON} {B6_PPO_FLAGS} --relay-pool runs/b7b_tr_cd_k48.jsonl,runs/b7b_tr_cd_k36.jsonl --relay-pool-weights 0.80,0.20 --relay-ratio 0.50 --relay-max-turns 120 --init-weights runs/kaggle_b7b_k48full_v06b5_k1_s42/best_ppo.pt --stop-best-fitness 0.25 --env-seed-start 88000000 --out runs/kaggle_b7b_t1mix50_v06b5_k1_s42",
        ),
        tar_name="vic666_b7b_v06b5_t1_s42.tar.gz",
        tar_paths=(
            "runs/kaggle_b7b_*_v06b5_k1_s42",
            "runs/b7b_va_cd_*.jsonl",
        ),
    ),
    "b8": TrackSpec(
        slug="vic666-b8-v06ab1-t1-sharp16",
        title="vic666 b8 v06ab1 t1 sharp16",
        commands=(
            "python -m eval.sync_ckpts pull --release-tag ckpt-b6 --aliases b6_k48 --dest runs/synced_ckpts",
            f"python -m rl.relay {B5_COMMON} --jobs 4 --target capture_countdown --policies conquest --size 128 --seed-start 4700000 --turns-before-capture 36,48 --max-seeds 3840 --output-prefix runs/b8_tr_cd",
            f"python -m rl.ppo {B5_COMMON} {B8_PPO_FLAGS} --relay-pool runs/b8_tr_cd_k48.jsonl,runs/b8_tr_cd_k36.jsonl --relay-pool-weights 0.80,0.20 --relay-ratio 0.50 --relay-max-turns 120 --init-weights runs/synced_ckpts/b6_k48.pt --stop-best-fitness 0.30 --env-seed-start 89000000 --out runs/kaggle_b8_t1sharp16_v06ab1_k1_s42",
            f"python -m rl.eval_compare {B5_COMMON} --env sim --episodes 128 --seed-start 200000 --eval-policy greedy --jobs 4 --extra-checkpoints b6_k48=runs/synced_ckpts/b6_k48.pt,b8_best=runs/kaggle_b8_t1sharp16_v06ab1_k1_s42/best_ppo.pt --output /kaggle/working/b8_eval128.json",
        ),
        tar_name="vic666_b8_v06ab1_t1_sharp16_s42.tar.gz",
        tar_paths=("runs/kaggle_b8_*_v06ab1_k1_s42",),
    ),
    "b8b": TrackSpec(
        slug="vic666-b8b-v06ab1-t1-sharp20c",
        title="vic666 b8b v06ab1 t1 sharp20c",
        commands=(
            "python -m eval.sync_ckpts pull --release-tag ckpt-b6 --aliases b6_k48 --dest runs/synced_ckpts",
            f"python -m rl.relay {B5_COMMON} --obs-cities-columns 20 --jobs 4 --target capture_countdown --policies conquest --size 128 --seed-start 4700000 --turns-before-capture 36,48 --max-seeds 3840 --output-prefix runs/b8b_tr_cd",
            f"python -m rl.ppo {B5_COMMON} --obs-cities-columns 20 {B8_PPO_FLAGS} --relay-pool runs/b8b_tr_cd_k48.jsonl,runs/b8b_tr_cd_k36.jsonl --relay-pool-weights 0.80,0.20 --relay-ratio 0.50 --relay-max-turns 120 --init-weights runs/synced_ckpts/b6_k48.pt --stop-best-fitness 0.30 --env-seed-start 90000000 --out runs/kaggle_b8b_t1sharp20c_v06ab1_k1_s42",
            f"python -m rl.eval_compare {B5_COMMON} --obs-cities-columns 20 --env sim --episodes 128 --seed-start 200000 --eval-policy greedy --jobs 4 --extra-checkpoints b8b_best=runs/kaggle_b8b_t1sharp20c_v06ab1_k1_s42/best_ppo.pt --output /kaggle/working/b8b_eval128.json",
        ),
        tar_name="vic666_b8b_v06ab1_t1_sharp20c_s42.tar.gz",
        tar_paths=("runs/kaggle_b8b_*_v06ab1_k1_s42",),
    ),
    "b9": TrackSpec(
        slug="vic666-b9-v06ab1-t1-temp16",
        title="vic666 b9 v06ab1 t1 temp16",
        commands=(
            "python -m eval.sync_ckpts pull --release-tag ckpt-b6 --aliases b6_k48 --dest runs/synced_ckpts",
            f"python -m rl.relay {B5_COMMON} --jobs 4 --target capture_countdown --policies conquest --size 128 --seed-start 4700000 --turns-before-capture 36,48 --max-seeds 3840 --output-prefix runs/b9_tr_cd",
            f"python -m rl.ppo {B5_COMMON} {B9_PPO_FLAGS} --relay-pool runs/b9_tr_cd_k48.jsonl,runs/b9_tr_cd_k36.jsonl --relay-pool-weights 0.80,0.20 --relay-ratio 0.50 --relay-max-turns 120 --init-weights runs/synced_ckpts/b6_k48.pt --stop-best-fitness 0.35 --env-seed-start 91000000 --out runs/kaggle_b9_t1temp16_v06ab1_k1_s42",
            f"python -m rl.eval_compare {B5_COMMON} --env sim --episodes 128 --seed-start 200000 --eval-policy greedy --jobs 4 --extra-checkpoints b6_k48=runs/synced_ckpts/b6_k48.pt,b9_best=runs/kaggle_b9_t1temp16_v06ab1_k1_s42/best_ppo.pt --output /kaggle/working/b9_eval128.json",
        ),
        tar_name="vic666_b9_v06ab1_t1_temp16_s42.tar.gz",
        tar_paths=("runs/kaggle_b9_*_v06ab1_k1_s42",),
    ),
    "b9b": TrackSpec(
        slug="vic666-b9b-v06ab1-t1-u18c20",
        title="vic666 b9b v06ab1 t1 u18c20",
        commands=(
            "python -m eval.sync_ckpts pull --release-tag ckpt-b6 --aliases b6_k48 --dest runs/synced_ckpts",
            f"python -m rl.relay {B5_COMMON} --obs-units-columns 18 --obs-cities-columns 20 --jobs 4 --target capture_countdown --policies conquest --size 128 --seed-start 4700000 --turns-before-capture 36,48 --max-seeds 3840 --output-prefix runs/b9b_tr_cd",
            f"python -m rl.ppo {B5_COMMON} --obs-units-columns 18 --obs-cities-columns 20 {B9_PPO_FLAGS} --relay-pool runs/b9b_tr_cd_k48.jsonl,runs/b9b_tr_cd_k36.jsonl --relay-pool-weights 0.80,0.20 --relay-ratio 0.50 --relay-max-turns 120 --init-weights runs/synced_ckpts/b6_k48.pt --stop-best-fitness 0.35 --env-seed-start 92000000 --out runs/kaggle_b9b_t1u18c20_v06ab1_k1_s42",
            f"python -m rl.eval_compare {B5_COMMON} --obs-units-columns 18 --obs-cities-columns 20 --env sim --episodes 128 --seed-start 200000 --eval-policy greedy --jobs 4 --extra-checkpoints b9b_best=runs/kaggle_b9b_t1u18c20_v06ab1_k1_s42/best_ppo.pt --output /kaggle/working/b9b_eval128.json",
        ),
        tar_name="vic666_b9b_v06ab1_t1_u18c20_s42.tar.gz",
        tar_paths=("runs/kaggle_b9b_*_v06ab1_k1_s42",),
    ),
    "b10": TrackSpec(
        slug="vic666-b10-v06ab1-t1-dp16",
        title="vic666 b10 v06ab1 t1 dp16",
        commands=(
            "python -m eval.sync_ckpts pull --release-tag ckpt-b6 --aliases b6_k48 --dest runs/synced_ckpts",
            "python -m eval.sync_ckpts pull --release-tag ckpt-b9 --aliases b9_t1 --dest runs/synced_ckpts",
            f"python -m rl.relay {B10_COMMON} --jobs 4 --target capture_countdown --policies conquest --size 128 --seed-start 4700000 --turns-before-capture 36,48 --max-seeds 3840 --output-prefix runs/b10_tr_cd",
            f"python -m rl.ppo {B10_COMMON} {B10_PPO_FLAGS} --relay-pool runs/b10_tr_cd_k48.jsonl,runs/b10_tr_cd_k36.jsonl --relay-pool-weights 0.80,0.20 --relay-ratio 0.50 --relay-ratio-end 0.20 --relay-max-turns 120 --init-weights runs/synced_ckpts/b9_t1.pt --stop-best-fitness 0.40 --env-seed-start 93000000 --out runs/kaggle_b10_t1dp16_v06ab1_k1_s42",
            f"python -m rl.eval_compare {B10_COMMON} --env sim --episodes 128 --seed-start 200000 --eval-policy greedy --jobs 4 --extra-checkpoints b6_k48=runs/synced_ckpts/b6_k48.pt,b9_t1=runs/synced_ckpts/b9_t1.pt,b10_best=runs/kaggle_b10_t1dp16_v06ab1_k1_s42/best_ppo.pt --output /kaggle/working/b10_eval128.json",
            "python -m sim.t1_anatomy --policy checkpoint --checkpoint runs/kaggle_b10_t1dp16_v06ab1_k1_s42/best_ppo.pt --v06-preset b1 --difficulty prince --seed-start 200000 --episodes 32 --jobs 4 --json-out /kaggle/working/b10_anatomy32.json",
        ),
        tar_name="vic666_b10_v06ab1_t1_dp16_s42.tar.gz",
        tar_paths=("runs/kaggle_b10_*_v06ab1_k1_s42",),
    ),
    "b10b": TrackSpec(
        slug="vic666-b10b-v06ab1-t1-dpu18c20",
        title="vic666 b10b v06ab1 t1 dpu18c20",
        commands=(
            "python -m eval.sync_ckpts pull --release-tag ckpt-b6 --aliases b6_k48 --dest runs/synced_ckpts",
            f"python -m rl.relay {B10_COMMON} --obs-units-columns 18 --obs-cities-columns 20 --jobs 4 --target capture_countdown --policies conquest --size 128 --seed-start 4700000 --turns-before-capture 36,48 --max-seeds 3840 --output-prefix runs/b10b_tr_cd",
            f"python -m rl.ppo {B10_COMMON} --obs-units-columns 18 --obs-cities-columns 20 {B10_PPO_FLAGS} --relay-pool runs/b10b_tr_cd_k48.jsonl,runs/b10b_tr_cd_k36.jsonl --relay-pool-weights 0.80,0.20 --relay-ratio 0.50 --relay-ratio-end 0.20 --relay-max-turns 120 --init-weights runs/synced_ckpts/b6_k48.pt --stop-best-fitness 0.40 --env-seed-start 94000000 --out runs/kaggle_b10b_t1dpu18c20_v06ab1_k1_s42",
            f"python -m rl.eval_compare {B10_COMMON} --obs-units-columns 18 --obs-cities-columns 20 --env sim --episodes 128 --seed-start 200000 --eval-policy greedy --jobs 4 --extra-checkpoints b10b_best=runs/kaggle_b10b_t1dpu18c20_v06ab1_k1_s42/best_ppo.pt --output /kaggle/working/b10b_eval128.json",
            "python -m sim.t1_anatomy --policy checkpoint --checkpoint runs/kaggle_b10b_t1dpu18c20_v06ab1_k1_s42/best_ppo.pt --v06-preset b1 --difficulty prince --obs-units-columns 18 --obs-cities-columns 20 --seed-start 200000 --episodes 32 --jobs 4 --json-out /kaggle/working/b10b_anatomy32.json",
        ),
        tar_name="vic666_b10b_v06ab1_t1_dpu18c20_s42.tar.gz",
        tar_paths=("runs/kaggle_b10b_*_v06ab1_k1_s42",),
    ),
    "b11": TrackSpec(
        slug="vic666-b11-v06ab1-t1-dp40",
        title="vic666 b11 v06ab1 t1 dp40",
        commands=(
            "python -m eval.sync_ckpts pull --release-tag ckpt-b9 --aliases b9_t1 --dest runs/synced_ckpts",
            f"python -m rl.relay {B10_COMMON} --jobs 4 --target capture_countdown --policies conquest --size 128 --seed-start 4700000 --turns-before-capture 36,48 --max-seeds 3840 --output-prefix runs/b11_tr_cd",
            f"python -m rl.ppo {B10_COMMON} {B11_PPO_FLAGS} --relay-pool runs/b11_tr_cd_k48.jsonl,runs/b11_tr_cd_k36.jsonl --relay-pool-weights 0.80,0.20 --relay-ratio 0.30 --relay-ratio-end 0.00 --relay-max-turns 120 --init-weights runs/synced_ckpts/b9_t1.pt --env-seed-start 95000000 --out runs/kaggle_b11_t1dp40_v06ab1_k1_s42",
            f"python -m rl.eval_compare {B10_COMMON} --env sim --episodes 128 --seed-start 200000 --eval-policy greedy --jobs 4 --extra-checkpoints b9_t1=runs/synced_ckpts/b9_t1.pt,b11_best=runs/kaggle_b11_t1dp40_v06ab1_k1_s42/best_ppo.pt,b11_conq=runs/kaggle_b11_t1dp40_v06ab1_k1_s42/best_conquest.pt --output /kaggle/working/b11_eval128.json",
            "python -m sim.t1_anatomy --policy checkpoint --checkpoint runs/kaggle_b11_t1dp40_v06ab1_k1_s42/best_ppo.pt --label B11-best --v06-preset b1 --difficulty prince --seed-start 200000 --episodes 32 --jobs 4 --json-out /kaggle/working/b11_best_anatomy32.json",
            "python -m sim.t1_anatomy --policy checkpoint --checkpoint runs/kaggle_b11_t1dp40_v06ab1_k1_s42/best_conquest.pt --label B11-conq --v06-preset b1 --difficulty prince --seed-start 200000 --episodes 32 --jobs 4 --json-out /kaggle/working/b11_conq_anatomy32.json",
        ),
        tar_name="vic666_b11_v06ab1_t1_dp40_s42.tar.gz",
        tar_paths=("runs/kaggle_b11_*_v06ab1_k1_s42",),
    ),
    "b11b": TrackSpec(
        slug="vic666-b11b-v06b5-t1-u18c20",
        title="vic666 b11b v06b5 t1 u18c20",
        commands=(
            "python -m eval.sync_ckpts pull --release-tag ckpt-b9 --aliases b9_t1 --dest runs/synced_ckpts",
            f"python -m rl.relay {B11_B5_COMMON} --jobs 4 --target capture_countdown --policies conquest --size 128 --seed-start 4900000 --turns-before-capture 36,48 --max-seeds 3840 --output-prefix runs/b11b_tr_cd",
            f"python -m rl.ppo {B11_B5_COMMON} {B11B_PPO_FLAGS} --relay-pool runs/b11b_tr_cd_k48.jsonl,runs/b11b_tr_cd_k36.jsonl --relay-pool-weights 0.80,0.20 --relay-ratio 0.50 --relay-ratio-end 0.20 --relay-max-turns 120 --init-weights runs/synced_ckpts/b9_t1.pt --env-seed-start 96000000 --out runs/kaggle_b11b_t1u18c20_v06b5_k1_s42",
            f"python -m rl.eval_compare {B11_B5_COMMON} --env sim --episodes 128 --seed-start 200000 --eval-policy greedy --jobs 4 --extra-checkpoints b11b_best=runs/kaggle_b11b_t1u18c20_v06b5_k1_s42/best_ppo.pt,b11b_conq=runs/kaggle_b11b_t1u18c20_v06b5_k1_s42/best_conquest.pt --output /kaggle/working/b11b_eval128.json",
            "python -m sim.t1_anatomy --policy checkpoint --checkpoint runs/kaggle_b11b_t1u18c20_v06b5_k1_s42/best_ppo.pt --label B11b-best --v06-preset b5 --difficulty prince --obs-units-columns 18 --obs-cities-columns 20 --seed-start 200000 --episodes 32 --jobs 4 --json-out /kaggle/working/b11b_best_anatomy32.json",
            "python -m sim.t1_anatomy --policy checkpoint --checkpoint runs/kaggle_b11b_t1u18c20_v06b5_k1_s42/best_conquest.pt --label B11b-conq --v06-preset b5 --difficulty prince --obs-units-columns 18 --obs-cities-columns 20 --seed-start 200000 --episodes 32 --jobs 4 --json-out /kaggle/working/b11b_conq_anatomy32.json",
        ),
        tar_name="vic666_b11b_v06b5_t1_u18c20_s42.tar.gz",
        tar_paths=("runs/kaggle_b11b_*_v06b5_k1_s42",),
    ),
    "b12": TrackSpec(
        slug="vic666-b12-v06ab1-t1-pw1cont",
        title="vic666 b12 v06ab1 t1 pw1cont",
        commands=(
            "python -m eval.sync_ckpts pull --release-tag ckpt-b11 --aliases b11_t1 --dest runs/synced_ckpts",
            f"python -m rl.relay {B10_COMMON} --jobs 4 --target pre_war_countdown --policies conquest --size 128 --seed-start 4600000 --turns-before-war 1 --max-seeds 3000 --output-prefix runs/b12_tr_pw",
            f"python -m rl.relay {B10_COMMON} --jobs 4 --target capture_countdown --policies conquest --size 128 --seed-start 4700000 --turns-before-capture 48 --max-seeds 3840 --output-prefix runs/b12_tr_cd",
            f"python -m rl.ppo {B10_COMMON} {B12_PPO_FLAGS} --relay-pool runs/b12_tr_pw_pw1.jsonl,runs/b12_tr_cd_k48.jsonl --relay-pool-weights 0.60,0.40 --relay-ratio 0.25 --relay-ratio-end 0.00 --relay-max-turns 120 --init-weights runs/synced_ckpts/b11_t1.pt --env-seed-start 97000000 --out runs/kaggle_b12_t1pw1cont_v06ab1_k1_s42",
            f"python -m rl.eval_compare {B10_COMMON} --env sim --episodes 128 --seed-start 200000 --eval-policy greedy --jobs 4 --extra-checkpoints b11_t1=runs/synced_ckpts/b11_t1.pt,b12_best=runs/kaggle_b12_t1pw1cont_v06ab1_k1_s42/best_ppo.pt,b12_conq=runs/kaggle_b12_t1pw1cont_v06ab1_k1_s42/best_conquest.pt --output /kaggle/working/b12_eval128.json",
            "python -m sim.t1_anatomy --policy checkpoint --checkpoint runs/kaggle_b12_t1pw1cont_v06ab1_k1_s42/best_ppo.pt --label B12-best --v06-preset b1 --difficulty prince --seed-start 200000 --episodes 32 --jobs 4 --json-out /kaggle/working/b12_best_anatomy32.json",
            "python -m sim.t1_anatomy --policy checkpoint --checkpoint runs/kaggle_b12_t1pw1cont_v06ab1_k1_s42/best_conquest.pt --label B12-conq --v06-preset b1 --difficulty prince --seed-start 200000 --episodes 32 --jobs 4 --json-out /kaggle/working/b12_conq_anatomy32.json",
        ),
        tar_name="vic666_b12_v06ab1_t1_pw1cont_s42.tar.gz",
        tar_paths=("runs/kaggle_b12_*_v06ab1_k1_s42",),
    ),
    "b12b": TrackSpec(
        slug="vic666-b12b-v06b5-t1-dp40u18c20",
        title="vic666 b12b v06b5 t1 dp40u18c20",
        commands=(
            "python -m eval.sync_ckpts pull --release-tag ckpt-b11 --aliases b11_t1,b11b_t1 --dest runs/synced_ckpts",
            f"python -m rl.relay {B11_B5_COMMON} --jobs 4 --target capture_countdown --policies conquest --size 128 --seed-start 4900000 --turns-before-capture 36,48 --max-seeds 3840 --output-prefix runs/b12b_tr_cd",
            f"python -m rl.ppo {B11_B5_COMMON} {B11_PPO_FLAGS} --relay-pool runs/b12b_tr_cd_k48.jsonl,runs/b12b_tr_cd_k36.jsonl --relay-pool-weights 0.80,0.20 --relay-ratio 0.30 --relay-ratio-end 0.00 --relay-max-turns 120 --init-weights runs/synced_ckpts/b11_t1.pt --env-seed-start 98000000 --out runs/kaggle_b12b_t1dp40u18c20_v06b5_k1_s42",
            f"python -m rl.eval_compare {B11_B5_COMMON} --env sim --episodes 128 --seed-start 200000 --eval-policy greedy --jobs 4 --extra-checkpoints b11b_t1=runs/synced_ckpts/b11b_t1.pt,b12b_best=runs/kaggle_b12b_t1dp40u18c20_v06b5_k1_s42/best_ppo.pt,b12b_conq=runs/kaggle_b12b_t1dp40u18c20_v06b5_k1_s42/best_conquest.pt --output /kaggle/working/b12b_eval128.json",
            "python -m sim.t1_anatomy --policy checkpoint --checkpoint runs/kaggle_b12b_t1dp40u18c20_v06b5_k1_s42/best_ppo.pt --label B12b-best --v06-preset b5 --difficulty prince --obs-units-columns 18 --obs-cities-columns 20 --seed-start 200000 --episodes 32 --jobs 4 --json-out /kaggle/working/b12b_best_anatomy32.json",
            "python -m sim.t1_anatomy --policy checkpoint --checkpoint runs/kaggle_b12b_t1dp40u18c20_v06b5_k1_s42/best_conquest.pt --label B12b-conq --v06-preset b5 --difficulty prince --obs-units-columns 18 --obs-cities-columns 20 --seed-start 200000 --episodes 32 --jobs 4 --json-out /kaggle/working/b12b_conq_anatomy32.json",
        ),
        tar_name="vic666_b12b_v06b5_t1_dp40u18c20_s42.tar.gz",
        tar_paths=("runs/kaggle_b12b_*_v06b5_k1_s42",),
    ),
    "b13": TrackSpec(
        slug="vic666-b13-v06ab1-t1-pure200",
        title="vic666 b13 v06ab1 t1 pure200",
        commands=(
            "python -m eval.sync_ckpts pull --release-tag ckpt-b12 --aliases b12_t1 --dest runs/synced_ckpts",
            f"python -m rl.ppo {B10_COMMON} {B13_PURE_T1_FLAGS} --init-weights runs/synced_ckpts/b12_t1.pt --env-seed-start 99000000 --out runs/kaggle_b13_t1pure_v06ab1_k1_s42",
            f"python -m rl.eval_compare {B10_COMMON} --env sim --episodes 200 --seed-start 200000 --eval-policy greedy --jobs 4 --extra-checkpoints b12_t1=runs/synced_ckpts/b12_t1.pt,b13_best=runs/kaggle_b13_t1pure_v06ab1_k1_s42/best_ppo.pt,b13_conq=runs/kaggle_b13_t1pure_v06ab1_k1_s42/best_conquest.pt --strategy-card-out /kaggle/working/b13_strategy_card.md --output /kaggle/working/b13_eval200.json",
            "python -m sim.t1_anatomy --policy checkpoint --checkpoint runs/kaggle_b13_t1pure_v06ab1_k1_s42/best_ppo.pt --label B13-best --v06-preset b1 --difficulty prince --seed-start 200000 --episodes 64 --jobs 4 --json-out /kaggle/working/b13_best_anatomy64.json",
        ),
        tar_name="vic666_b13_v06ab1_t1_pure200_s42.tar.gz",
        tar_paths=("runs/kaggle_b13_*_v06ab1_k1_s42",),
    ),
    "b13b": TrackSpec(
        slug="vic666-b13b-king-b1-k48-bridge",
        title="vic666 b13b king b1 k48 bridge",
        commands=(
            "python -m eval.sync_ckpts pull --release-tag ckpt-b12 --aliases b12_t1 --dest runs/synced_ckpts",
            f"python -m rl.relay {B13B_KING_COMMON} --jobs 4 --target capture_countdown --policies conquest --size 128 --seed-start 5100000 --turns-before-capture 24,36,48 --max-seeds 3200 --output-prefix runs/b13b_king_tr_cd",
            f"python -m rl.relay {B13B_KING_COMMON} --jobs 4 --target capture_countdown --policies conquest --size 32 --seed-start 5200000 --turns-before-capture 36 --max-seeds 1000 --output-prefix runs/b13b_king_va_cd",
            f"python -m rl.ppo {B13B_KING_COMMON} {B13B_KING_S1_FLAGS} --relay-pool runs/b13b_king_tr_cd_k36.jsonl,runs/b13b_king_tr_cd_k24.jsonl --relay-pool-weights 0.60,0.40 --relay-ratio 1.0 --relay-max-turns 72 --eval-relay-pool runs/b13b_king_va_cd_k36.jsonl --init-weights runs/synced_ckpts/b12_t1.pt --env-seed-start 100000000 --out runs/kaggle_b13b_king_s1_k36_s42",
            f"python -m rl.ppo {B13B_KING_COMMON} {B13B_KING_S2_FLAGS} --relay-pool runs/b13b_king_tr_cd_k48.jsonl,runs/b13b_king_tr_cd_k36.jsonl --relay-pool-weights 0.60,0.40 --relay-ratio 0.50 --relay-ratio-end 0.15 --relay-max-turns 120 --init-weights runs/kaggle_b13b_king_s1_k36_s42/best_ppo.pt --env-seed-start 101000000 --out runs/kaggle_b13b_king_s2_t1_s42",
            f"python -m rl.eval_compare {B13B_KING_COMMON} --env sim --episodes 128 --seed-start 200000 --eval-policy greedy --jobs 4 --extra-checkpoints b12_king0=runs/synced_ckpts/b12_t1.pt,b13b_best=runs/kaggle_b13b_king_s2_t1_s42/best_ppo.pt,b13b_conq=runs/kaggle_b13b_king_s2_t1_s42/best_conquest.pt --output /kaggle/working/b13b_king_eval128.json",
            "python -m sim.t1_anatomy --policy checkpoint --checkpoint runs/kaggle_b13b_king_s2_t1_s42/best_ppo.pt --label B13b-king-best --v06-preset b1 --difficulty king --seed-start 200000 --episodes 32 --jobs 4 --json-out /kaggle/working/b13b_king_anatomy32.json",
        ),
        tar_name="vic666_b13b_king_b1_k48_bridge_s42.tar.gz",
        tar_paths=("runs/kaggle_b13b_king_*_s42",),
    ),
    "b14": TrackSpec(
        slug="vic666-b14-v06ab1-t1-pw0push",
        title="vic666 b14 v06ab1 t1 pw0push",
        commands=(
            "python -m eval.sync_ckpts pull --release-tag ckpt-b13 --aliases b13_conq --dest runs/synced_ckpts",
            f"python -m rl.relay {B10_COMMON} --jobs 4 --target pre_war_countdown --policies conquest --size 128 --seed-start 4600000 --turns-before-war 0 --max-seeds 1280 --output-prefix runs/b14_tr_pw",
            f"python -m rl.ppo {B10_COMMON} {B14_PW0_PUSH_FLAGS} --relay-pool runs/b14_tr_pw_pw0.jsonl --relay-ratio 0.15 --relay-ratio-end 0.00 --relay-max-turns 120 --init-weights runs/synced_ckpts/b13_conq.pt --env-seed-start 102000000 --out runs/kaggle_b14_t1pw0push_v06ab1_k1_s42",
            f"python -m rl.eval_compare {B10_COMMON} --env sim --episodes 200 --seed-start 200000 --eval-policy greedy --jobs 4 --extra-checkpoints b13_conq=runs/synced_ckpts/b13_conq.pt,b14_best=runs/kaggle_b14_t1pw0push_v06ab1_k1_s42/best_ppo.pt,b14_conq=runs/kaggle_b14_t1pw0push_v06ab1_k1_s42/best_conquest.pt --card-seeds 32 --strategy-card-out /kaggle/working/b14_strategy_card.md --output /kaggle/working/b14_eval200.json",
            "python -m sim.t1_anatomy --policy checkpoint --checkpoint runs/kaggle_b14_t1pw0push_v06ab1_k1_s42/best_conquest.pt --label B14-conq --v06-preset b1 --difficulty prince --seed-start 200000 --episodes 64 --jobs 4 --json-out /kaggle/working/b14_conq_anatomy64.json",
        ),
        tar_name="vic666_b14_v06ab1_t1_pw0push_s42.tar.gz",
        tar_paths=("runs/kaggle_b14_*_v06ab1_k1_s42",),
    ),
    "b14b": TrackSpec(
        slug="vic666-b14b-king-b1-siege-k4k24",
        title="vic666 b14b king b1 siege k4k24",
        commands=(
            "python -m eval.sync_ckpts pull --release-tag ckpt-b13 --aliases b13_conq --dest runs/synced_ckpts",
            f"python -m rl.relay {B13B_KING_COMMON} --jobs 4 --target capture_countdown --policies conquest --size 128 --seed-start 5100000 --turns-before-capture 4,8,12,16,24 --max-seeds 3840 --output-prefix runs/b14b_king_tr_cd",
            f"python -m rl.relay {B13B_KING_COMMON} --jobs 4 --target capture_countdown --policies conquest --size 32 --seed-start 5200000 --turns-before-capture 8,16,24 --max-seeds 1200 --output-prefix runs/b14b_king_va_cd",
            f"python -m rl.ppo {B13B_KING_COMMON} {B14B_KING_S1_FLAGS} --relay-pool runs/b14b_king_tr_cd_k8.jsonl,runs/b14b_king_tr_cd_k4.jsonl --relay-pool-weights 0.70,0.30 --relay-ratio 1.0 --relay-max-turns 24 --eval-relay-pool runs/b14b_king_va_cd_k8.jsonl --init-weights runs/synced_ckpts/b13_conq.pt --stop-best-fitness 0.45 --env-seed-start 103000000 --out runs/kaggle_b14b_king_s1_k8_s42",
            f"python -m rl.ppo {B13B_KING_COMMON} {B14B_KING_S23_FLAGS} --relay-pool runs/b14b_king_tr_cd_k16.jsonl,runs/b14b_king_tr_cd_k12.jsonl --relay-pool-weights 0.70,0.30 --relay-ratio 1.0 --relay-max-turns 40 --eval-relay-pool runs/b14b_king_va_cd_k16.jsonl --init-weights runs/kaggle_b14b_king_s1_k8_s42/best_ppo.pt --stop-best-fitness 0.30 --env-seed-start 104000000 --out runs/kaggle_b14b_king_s2_k16_s42",
            f"python -m rl.ppo {B13B_KING_COMMON} {B14B_KING_S23_FLAGS} --relay-pool runs/b14b_king_tr_cd_k24.jsonl,runs/b14b_king_tr_cd_k16.jsonl --relay-pool-weights 0.70,0.30 --relay-ratio 1.0 --relay-max-turns 56 --eval-relay-pool runs/b14b_king_va_cd_k24.jsonl --init-weights runs/kaggle_b14b_king_s2_k16_s42/best_ppo.pt --stop-best-fitness 0.20 --env-seed-start 105000000 --out runs/kaggle_b14b_king_s3_k24_s42",
            f"python -m rl.eval_compare {B13B_KING_COMMON} --env sim --episodes 64 --seed-start 200000 --eval-policy greedy --jobs 4 --extra-checkpoints b13_king0=runs/synced_ckpts/b13_conq.pt,b14b_s1_k8=runs/kaggle_b14b_king_s1_k8_s42/best_ppo.pt,b14b_s2_k16=runs/kaggle_b14b_king_s2_k16_s42/best_ppo.pt,b14b_s3_best=runs/kaggle_b14b_king_s3_k24_s42/best_ppo.pt,b14b_s3_conq=runs/kaggle_b14b_king_s3_k24_s42/best_conquest.pt --output /kaggle/working/b14b_king_eval64.json",
            "python -m sim.t1_anatomy --policy checkpoint --checkpoint runs/kaggle_b14b_king_s3_k24_s42/best_conquest.pt --label B14b-king-k24 --v06-preset b1 --difficulty king --seed-start 200000 --episodes 32 --jobs 4 --json-out /kaggle/working/b14b_king_anatomy32.json",
        ),
        tar_name="vic666_b14b_king_b1_siege_k4k24_s42.tar.gz",
        tar_paths=(
            "runs/kaggle_b14b_king_*_s42",
            "runs/b14b_king_va_cd_*.jsonl",
        ),
    ),
    "b15": TrackSpec(
        slug="vic666-b15-v06ab1-t1-teacherbeat400",
        title="vic666 b15 v06ab1 t1 teacherbeat400",
        commands=(
            "python -m eval.sync_ckpts pull --release-tag ckpt-b14 --aliases b14_conq --dest runs/synced_ckpts",
            f"python -m rl.relay {B10_COMMON} --jobs 4 --target pre_war_countdown --policies conquest --size 128 --seed-start 4600000 --turns-before-war 0 --max-seeds 1280 --output-prefix runs/b15_tr_pw",
            f"python -m rl.ppo {B10_COMMON} {B15_POLISH_FLAGS} --relay-pool runs/b15_tr_pw_pw0.jsonl --relay-ratio 0.10 --relay-ratio-end 0.00 --relay-max-turns 120 --init-weights runs/synced_ckpts/b14_conq.pt --env-seed-start 106000000 --out runs/kaggle_b15_t1polish_v06ab1_k1_s42",
            f"python -m rl.eval_compare {B10_COMMON} --env sim --episodes 400 --seed-start 200000 --eval-policy greedy --jobs 4 --extra-checkpoints b14_conq=runs/synced_ckpts/b14_conq.pt,b15_best=runs/kaggle_b15_t1polish_v06ab1_k1_s42/best_ppo.pt,b15_conq=runs/kaggle_b15_t1polish_v06ab1_k1_s42/best_conquest.pt --card-seeds 64 --strategy-card-out /kaggle/working/b15_strategy_card.md --output /kaggle/working/b15_eval400.json",
            "python -m sim.t1_anatomy --policy checkpoint --checkpoint runs/kaggle_b15_t1polish_v06ab1_k1_s42/best_conquest.pt --label B15-conq --v06-preset b1 --difficulty prince --seed-start 200000 --episodes 64 --jobs 4 --json-out /kaggle/working/b15_conq_anatomy64.json",
        ),
        tar_name="vic666_b15_v06ab1_t1_teacherbeat400_s42.tar.gz",
        tar_paths=("runs/kaggle_b15_*_v06ab1_k1_s42",),
    ),
    "b15b": TrackSpec(
        slug="vic666-b15b-king-b1-k20k36-siege",
        title="vic666 b15b king b1 k20k36 siege",
        commands=(
            "python -m eval.sync_ckpts pull --release-tag ckpt-b14 --aliases b14_conq,b14b_s2_k16 --dest runs/synced_ckpts",
            f"python -m rl.relay {B13B_KING_COMMON} --jobs 4 --target capture_countdown --policies conquest --size 128 --seed-start 5100000 --turns-before-capture 16,20,24,36 --max-seeds 3840 --output-prefix runs/b15b_king_tr_cd",
            f"python -m rl.relay {B13B_KING_COMMON} --jobs 4 --target capture_countdown --policies conquest --size 32 --seed-start 5200000 --turns-before-capture 20,24,36 --max-seeds 1200 --output-prefix runs/b15b_king_va_cd",
            f"python -m rl.ppo {B13B_KING_COMMON} {B15B_KING_SIEGE_FLAGS} --relay-pool runs/b15b_king_tr_cd_k20.jsonl,runs/b15b_king_tr_cd_k16.jsonl --relay-pool-weights 0.60,0.40 --relay-ratio 1.0 --relay-max-turns 48 --eval-relay-pool runs/b15b_king_va_cd_k20.jsonl --init-weights runs/synced_ckpts/b14b_s2_k16.pt --stop-best-fitness 0.30 --env-seed-start 107000000 --out runs/kaggle_b15b_king_s1_k20_s42",
            f"python -m rl.ppo {B13B_KING_COMMON} {B15B_KING_SIEGE_FLAGS} --relay-pool runs/b15b_king_tr_cd_k24.jsonl,runs/b15b_king_tr_cd_k20.jsonl --relay-pool-weights 0.60,0.40 --relay-ratio 1.0 --relay-max-turns 60 --eval-relay-pool runs/b15b_king_va_cd_k24.jsonl --init-weights runs/kaggle_b15b_king_s1_k20_s42/best_ppo.pt --stop-best-fitness 0.25 --env-seed-start 108000000 --out runs/kaggle_b15b_king_s2_k24_s42",
            f"python -m rl.ppo {B13B_KING_COMMON} {B15B_KING_SIEGE_FLAGS} --relay-pool runs/b15b_king_tr_cd_k36.jsonl,runs/b15b_king_tr_cd_k24.jsonl --relay-pool-weights 0.60,0.40 --relay-ratio 1.0 --relay-max-turns 84 --eval-relay-pool runs/b15b_king_va_cd_k36.jsonl --init-weights runs/kaggle_b15b_king_s2_k24_s42/best_ppo.pt --stop-best-fitness 0.15 --env-seed-start 109000000 --out runs/kaggle_b15b_king_s3_k36_s42",
            f"python -m rl.eval_compare {B13B_KING_COMMON} --env sim --episodes 64 --seed-start 200000 --eval-policy greedy --jobs 4 --extra-checkpoints b14_king0=runs/synced_ckpts/b14_conq.pt,b14b_k16=runs/synced_ckpts/b14b_s2_k16.pt,b15b_k20=runs/kaggle_b15b_king_s1_k20_s42/best_ppo.pt,b15b_k24=runs/kaggle_b15b_king_s2_k24_s42/best_ppo.pt,b15b_k36_best=runs/kaggle_b15b_king_s3_k36_s42/best_ppo.pt,b15b_k36_conq=runs/kaggle_b15b_king_s3_k36_s42/best_conquest.pt --card-seeds 32 --strategy-card-out /kaggle/working/b15b_king_strategy_card.md --output /kaggle/working/b15b_king_eval64.json",
            "python -m sim.t1_anatomy --policy checkpoint --checkpoint runs/kaggle_b15b_king_s3_k36_s42/best_conquest.pt --label B15b-king-k36 --v06-preset b1 --difficulty king --seed-start 200000 --episodes 32 --jobs 4 --json-out /kaggle/working/b15b_king_anatomy32.json",
        ),
        tar_name="vic666_b15b_king_b1_k20k36_siege_s42.tar.gz",
        tar_paths=(
            "runs/kaggle_b15b_king_*_s42",
            "runs/b15b_king_va_cd_*.jsonl",
        ),
    ),
    "b16": TrackSpec(
        slug="vic666-b16-king-b1-k20-t1push",
        title="vic666 b16 king b1 k20 t1push",
        commands=(
            "python -m eval.sync_ckpts pull --release-tag ckpt-b15 --aliases b15b_k20 --dest runs/synced_ckpts",
            f"python -m rl.relay {B13B_KING_COMMON} --jobs 4 --target capture_countdown --policies conquest --size 128 --seed-start 5100000 --turns-before-capture 20 --max-seeds 3840 --output-prefix runs/b16_king_tr_cd",
            f"python -m rl.relay {B13B_KING_COMMON} --jobs 4 --target pre_war_countdown --policies conquest --size 128 --seed-start 5150000 --turns-before-war 0 --max-seeds 3000 --output-prefix runs/b16_king_tr_pw",
            f"python -m rl.ppo {B13B_KING_COMMON} {B16_KING_T1_PUSH_FLAGS} --relay-pool runs/b16_king_tr_cd_k20.jsonl,runs/b16_king_tr_pw_pw0.jsonl --relay-pool-weights 0.60,0.40 --relay-ratio 0.40 --relay-ratio-end 0.05 --relay-max-turns 120 --init-weights runs/synced_ckpts/b15b_k20.pt --env-seed-start 110000000 --out runs/kaggle_b16_king_t1push_s42",
            f"python -m rl.eval_compare {B13B_KING_COMMON} --env sim --episodes 128 --seed-start 200000 --eval-policy greedy --jobs 4 --extra-checkpoints b15b_k20=runs/synced_ckpts/b15b_k20.pt,b16_best=runs/kaggle_b16_king_t1push_s42/best_ppo.pt,b16_conq=runs/kaggle_b16_king_t1push_s42/best_conquest.pt --card-seeds 32 --strategy-card-out /kaggle/working/b16_king_strategy_card.md --output /kaggle/working/b16_king_eval128.json",
            "python -m sim.t1_anatomy --policy checkpoint --checkpoint runs/kaggle_b16_king_t1push_s42/best_conquest.pt --label B16-king-conq --v06-preset b1 --difficulty king --seed-start 200000 --episodes 64 --jobs 4 --json-out /kaggle/working/b16_king_anatomy64.json",
        ),
        tar_name="vic666_b16_king_b1_k20_t1push_s42.tar.gz",
        tar_paths=("runs/kaggle_b16_king_*_s42",),
    ),
    "b16b": TrackSpec(
        slug="vic666-b16b-prince-walls-t1mix",
        title="vic666 b16b prince walls t1mix",
        commands=(
            "python -m eval.sync_ckpts pull --release-tag ckpt-b14 --aliases b14_conq --dest runs/synced_ckpts",
            "python -m eval.sync_ckpts pull --release-tag ckpt-b15 --aliases b15b_k20 --dest runs/synced_ckpts",
            f"python -m rl.relay {B16B_PRINCE_WALLS_COMMON} --jobs 4 --target capture_countdown --policies conquest --size 128 --seed-start 5300000 --turns-before-capture 16,24 --max-seeds 3840 --output-prefix runs/b16b_pwalls_tr_cd",
            f"python -m rl.relay {B16B_PRINCE_WALLS_COMMON} --jobs 4 --target pre_war_countdown --policies conquest --size 128 --seed-start 5350000 --turns-before-war 0 --max-seeds 2560 --output-prefix runs/b16b_pwalls_tr_pw",
            f"python -m rl.ppo {B16B_PRINCE_WALLS_COMMON} {B16B_PRINCE_WALLS_FLAGS} --relay-pool runs/b16b_pwalls_tr_cd_k16.jsonl,runs/b16b_pwalls_tr_cd_k24.jsonl,runs/b16b_pwalls_tr_pw_pw0.jsonl --relay-pool-weights 0.40,0.35,0.25 --relay-ratio 0.50 --relay-ratio-end 0.10 --relay-max-turns 120 --init-weights runs/synced_ckpts/b15b_k20.pt --env-seed-start 111000000 --out runs/kaggle_b16b_pwalls_t1mix_s42",
            f"python -m rl.eval_compare {B16B_PRINCE_WALLS_COMMON} --env sim --episodes 64 --seed-start 200000 --eval-policy greedy --jobs 4 --extra-checkpoints b14_walls0=runs/synced_ckpts/b14_conq.pt,b15b_k20_walls0=runs/synced_ckpts/b15b_k20.pt,b16b_best=runs/kaggle_b16b_pwalls_t1mix_s42/best_ppo.pt,b16b_conq=runs/kaggle_b16b_pwalls_t1mix_s42/best_conquest.pt --card-seeds 32 --strategy-card-out /kaggle/working/b16b_pwalls_strategy_card.md --output /kaggle/working/b16b_pwalls_eval64.json",
            "python -m sim.t1_anatomy --policy checkpoint --checkpoint runs/kaggle_b16b_pwalls_t1mix_s42/best_conquest.pt --label B16b-pwalls-conq --v06-preset b1 --rules-on ai_capital_walls --difficulty prince --seed-start 200000 --episodes 64 --jobs 4 --json-out /kaggle/working/b16b_pwalls_anatomy64.json",
            f"python -m rl.eval_compare {B13B_KING_COMMON} --env sim --episodes 64 --seed-start 200000 --eval-policy greedy --jobs 4 --extra-checkpoints b15b_k20=runs/synced_ckpts/b15b_k20.pt,b16b_king_xfer=runs/kaggle_b16b_pwalls_t1mix_s42/best_conquest.pt --output /kaggle/working/b16b_king_xfer64.json",
        ),
        tar_name="vic666_b16b_prince_walls_t1mix_s42.tar.gz",
        tar_paths=("runs/kaggle_b16b_pwalls_*_s42",),
    ),
    "b17": TrackSpec(
        slug="vic666-b17-pwalls-walled-k16k24",
        title="vic666 b17 pwalls walled k16k24",
        commands=(
            "python -m eval.sync_ckpts pull --release-tag ckpt-b16 --aliases b16b_conq --dest runs/synced_ckpts",
            "python -m eval.sync_ckpts pull --release-tag ckpt-b15 --aliases b15b_k20 --dest runs/synced_ckpts",
            f"python -m rl.relay {B16B_PRINCE_WALLS_COMMON} --jobs 4 --target capture_countdown --policies conquest --size 64 --seed-start 5400000 --turns-before-capture 16,24 --require-walled-target --max-seeds 2560 --output-prefix runs/b17_pwalls_tr_cd",
            f"python -m rl.relay {B16B_PRINCE_WALLS_COMMON} --jobs 4 --target capture_countdown --policies conquest --size 16 --seed-start 5450000 --turns-before-capture 16 --require-walled-target --max-seeds 1024 --output-prefix runs/b17_pwalls_va_cd",
            f"python -m rl.ppo {B16B_PRINCE_WALLS_COMMON} {B17_WALLED_S1_FLAGS} --relay-pool runs/b17_pwalls_tr_cd_k16.jsonl,runs/b17_pwalls_tr_cd_k24.jsonl --relay-pool-weights 0.50,0.50 --relay-ratio 1.0 --relay-max-turns 56 --eval-relay-pool runs/b17_pwalls_va_cd_k16.jsonl --init-weights runs/synced_ckpts/b16b_conq.pt --env-seed-start 112000000 --out runs/kaggle_b17_pwalls_s1_walled_s42",
            f"python -m rl.ppo {B16B_PRINCE_WALLS_COMMON} {B17_WALLED_S2_FLAGS} --relay-pool runs/b17_pwalls_tr_cd_k24.jsonl,runs/b17_pwalls_tr_cd_k16.jsonl --relay-pool-weights 0.60,0.40 --relay-ratio 0.50 --relay-ratio-end 0.15 --relay-max-turns 120 --init-weights runs/kaggle_b17_pwalls_s1_walled_s42/best_ppo.pt --env-seed-start 113000000 --out runs/kaggle_b17_pwalls_s2_t1_s42",
            "python -m rl.tactical_eval --difficulty prince --ai-capital-walls --stage k16 --max-turns 120 --pool-file runs/b17_pwalls_va_cd_k16.jsonl --checkpoints b16b_conq=runs/synced_ckpts/b16b_conq.pt,b17_s1=runs/kaggle_b17_pwalls_s1_walled_s42/best_ppo.pt,b17_s2=runs/kaggle_b17_pwalls_s2_t1_s42/best_conquest.pt --jobs 4 --json /kaggle/working/b17_walled_tactical.json",
            f"python -m rl.eval_compare {B16B_PRINCE_WALLS_COMMON} --env sim --episodes 64 --seed-start 200000 --eval-policy greedy --jobs 4 --extra-checkpoints b16b_conq=runs/synced_ckpts/b16b_conq.pt,b17_s1=runs/kaggle_b17_pwalls_s1_walled_s42/best_ppo.pt,b17_s2_best=runs/kaggle_b17_pwalls_s2_t1_s42/best_ppo.pt,b17_s2_conq=runs/kaggle_b17_pwalls_s2_t1_s42/best_conquest.pt --card-seeds 32 --strategy-card-out /kaggle/working/b17_pwalls_strategy_card.md --output /kaggle/working/b17_pwalls_eval64.json",
            "python -m sim.t1_anatomy --policy checkpoint --checkpoint runs/kaggle_b17_pwalls_s2_t1_s42/best_conquest.pt --label B17-pwalls-conq --v06-preset b1 --rules-on ai_capital_walls --difficulty prince --seed-start 200000 --episodes 64 --jobs 4 --json-out /kaggle/working/b17_pwalls_anatomy64.json",
            f"python -m rl.eval_compare {B13B_KING_COMMON} --env sim --episodes 64 --seed-start 200000 --eval-policy greedy --jobs 4 --extra-checkpoints b15b_k20=runs/synced_ckpts/b15b_k20.pt,b17_king_xfer=runs/kaggle_b17_pwalls_s2_t1_s42/best_conquest.pt --output /kaggle/working/b17_king_xfer64.json",
        ),
        tar_name="vic666_b17_pwalls_walled_k16k24_s42.tar.gz",
        tar_paths=("runs/kaggle_b17_pwalls_*_s42",),
    ),
    "b17b": TrackSpec(
        slug="vic666-b17b-king-walled-k24k48",
        title="vic666 b17b king walled k24k48",
        commands=(
            "python -m eval.sync_ckpts pull --release-tag ckpt-b15 --aliases b15b_k20 --dest runs/synced_ckpts",
            f"python -m rl.relay {B13B_KING_COMMON} --jobs 4 --target capture_countdown --policies conquest --size 32 --seed-start 5500000 --turns-before-capture 16,24 --require-walled-target --max-seeds 3840 --output-prefix runs/b17b_king_tr_wcd",
            f"python -m rl.relay {B13B_KING_COMMON} --jobs 4 --target capture_countdown --policies conquest --size 16 --seed-start 5550000 --turns-before-capture 24 --require-walled-target --max-seeds 2048 --output-prefix runs/b17b_king_va_wcd",
            f"python -m rl.relay {B13B_KING_COMMON} --jobs 4 --target capture_countdown --policies conquest --size 64 --seed-start 5600000 --turns-before-capture 36,48 --max-seeds 2560 --output-prefix runs/b17b_king_tr_long",
            f"python -m rl.ppo {B13B_KING_COMMON} {B17_WALLED_S1_FLAGS} --relay-pool runs/b17b_king_tr_wcd_k16.jsonl,runs/b17b_king_tr_wcd_k24.jsonl,runs/b17b_king_tr_long_k36.jsonl --relay-pool-weights 0.35,0.35,0.30 --relay-ratio 1.0 --relay-max-turns 72 --eval-relay-pool runs/b17b_king_va_wcd_k24.jsonl --init-weights runs/synced_ckpts/b15b_k20.pt --env-seed-start 114000000 --out runs/kaggle_b17b_king_s1_wlong_s42",
            f"python -m rl.ppo {B13B_KING_COMMON} {B17_WALLED_S2_FLAGS} --relay-pool runs/b17b_king_tr_wcd_k24.jsonl,runs/b17b_king_tr_long_k36.jsonl,runs/b17b_king_tr_long_k48.jsonl --relay-pool-weights 0.40,0.35,0.25 --relay-ratio 0.65 --relay-ratio-end 0.30 --relay-max-turns 120 --init-weights runs/kaggle_b17b_king_s1_wlong_s42/best_ppo.pt --env-seed-start 115000000 --out runs/kaggle_b17b_king_s2_t1_s42",
            f"python -m rl.eval_compare {B13B_KING_COMMON} --env sim --episodes 128 --seed-start 200000 --eval-policy greedy --jobs 4 --extra-checkpoints b15b_k20=runs/synced_ckpts/b15b_k20.pt,b17b_s1=runs/kaggle_b17b_king_s1_wlong_s42/best_ppo.pt,b17b_s2_best=runs/kaggle_b17b_king_s2_t1_s42/best_ppo.pt,b17b_s2_conq=runs/kaggle_b17b_king_s2_t1_s42/best_conquest.pt --card-seeds 32 --strategy-card-out /kaggle/working/b17b_king_strategy_card.md --output /kaggle/working/b17b_king_eval128.json",
            "python -m sim.t1_anatomy --policy checkpoint --checkpoint runs/kaggle_b17b_king_s2_t1_s42/best_conquest.pt --label B17b-king-conq --v06-preset b1 --difficulty king --seed-start 200000 --episodes 64 --jobs 4 --json-out /kaggle/working/b17b_king_anatomy64.json",
        ),
        tar_name="vic666_b17b_king_walled_k24k48_s42.tar.gz",
        tar_paths=("runs/kaggle_b17b_king_*_s42",),
    ),
    "b18": TrackSpec(
        slug="vic666-b18-pwalls-rearmarch-pw0",
        title="vic666 b18 pwalls rearmarch pw0",
        commands=(
            "python -m eval.sync_ckpts pull --release-tag ckpt-b16 --aliases b16b_conq --dest runs/synced_ckpts",
            "python -m eval.sync_ckpts pull --release-tag ckpt-b17 --aliases b17_s1 --dest runs/synced_ckpts",
            "python -m eval.sync_ckpts pull --release-tag ckpt-b15 --aliases b15b_k20 --dest runs/synced_ckpts",
            f"python -m rl.relay {B16B_PRINCE_WALLS_COMMON} --jobs 4 --target capture_countdown --policies conquest --size 32 --seed-start 5700000 --turns-before-capture 24 --min-rear-unit-dist 9 --min-rear-unit-frac 0.5 --max-seeds 4096 --output-prefix runs/b18_pwalls_tr_rear",
            f"python -m rl.relay {B16B_PRINCE_WALLS_COMMON} --jobs 4 --target capture_countdown --policies conquest --size 16 --seed-start 5720000 --turns-before-capture 24 --require-walled-target --min-rear-unit-dist 9 --min-rear-unit-frac 0.5 --max-seeds 6400 --output-prefix runs/b18_pwalls_tr_wrear",
            f"python -m rl.relay {B16B_PRINCE_WALLS_COMMON} --jobs 4 --target capture_countdown --policies conquest --size 48 --seed-start 5400000 --turns-before-capture 16 --require-walled-target --max-seeds 2560 --output-prefix runs/b18_pwalls_tr_wcd",
            f"python -m rl.relay {B16B_PRINCE_WALLS_COMMON} --jobs 4 --target capture_countdown --policies conquest --size 16 --seed-start 5450000 --turns-before-capture 16 --require-walled-target --max-seeds 1024 --output-prefix runs/b18_pwalls_va_wcd",
            f"python -m rl.relay {B16B_PRINCE_WALLS_COMMON} --jobs 4 --target pre_war_countdown --policies conquest --size 96 --seed-start 5750000 --turns-before-war 0 --max-seeds 2560 --output-prefix runs/b18_pwalls_tr_pw",
            f"python -m rl.ppo {B16B_PRINCE_WALLS_COMMON} {B18_REAR_PW0_FLAGS} --relay-pool runs/b18_pwalls_tr_pw_pw0.jsonl,runs/b18_pwalls_tr_rear_k24.jsonl,runs/b18_pwalls_tr_wrear_k24.jsonl,runs/b18_pwalls_tr_wcd_k16.jsonl --relay-pool-weights 0.30,0.25,0.20,0.25 --relay-ratio 0.65 --relay-ratio-end 0.25 --relay-max-turns 120 --init-weights runs/synced_ckpts/b16b_conq.pt --env-seed-start 116000000 --out runs/kaggle_b18_pwalls_from_b16b_s42",
            f"python -m rl.ppo {B16B_PRINCE_WALLS_COMMON} {B18_RESCUE_FLAGS} --relay-pool runs/b18_pwalls_tr_pw_pw0.jsonl,runs/b18_pwalls_tr_rear_k24.jsonl,runs/b18_pwalls_tr_wrear_k24.jsonl,runs/b18_pwalls_tr_wcd_k16.jsonl --relay-pool-weights 0.45,0.20,0.15,0.20 --relay-ratio 0.65 --relay-ratio-end 0.20 --relay-max-turns 120 --init-weights runs/synced_ckpts/b17_s1.pt --env-seed-start 117000000 --out runs/kaggle_b18_pwalls_rescue_b17s1_s42",
            "python -m rl.tactical_eval --difficulty prince --ai-capital-walls --stage k16 --max-turns 120 --pool-file runs/b18_pwalls_va_wcd_k16.jsonl --checkpoints b16b_conq=runs/synced_ckpts/b16b_conq.pt,b17_s1=runs/synced_ckpts/b17_s1.pt,b18_b16b_conq=runs/kaggle_b18_pwalls_from_b16b_s42/best_conquest.pt,b18_b17s1_conq=runs/kaggle_b18_pwalls_rescue_b17s1_s42/best_conquest.pt --jobs 4 --json /kaggle/working/b18_walled_tactical.json",
            f"python -m rl.eval_compare {B16B_PRINCE_WALLS_COMMON} --env sim --episodes 64 --seed-start 200000 --eval-policy greedy --jobs 4 --extra-checkpoints b16b_conq=runs/synced_ckpts/b16b_conq.pt,b18_b16b_best=runs/kaggle_b18_pwalls_from_b16b_s42/best_ppo.pt,b18_b16b_conq=runs/kaggle_b18_pwalls_from_b16b_s42/best_conquest.pt,b18_b17s1_best=runs/kaggle_b18_pwalls_rescue_b17s1_s42/best_ppo.pt,b18_b17s1_conq=runs/kaggle_b18_pwalls_rescue_b17s1_s42/best_conquest.pt --card-seeds 32 --strategy-card-policy b18_b16b_conq --strategy-card-out /kaggle/working/b18_pwalls_strategy_card.md --output /kaggle/working/b18_pwalls_eval64.json",
            "python -m sim.t1_anatomy --policy checkpoint --checkpoint runs/kaggle_b18_pwalls_from_b16b_s42/best_conquest.pt --label B18-from-b16b --v06-preset b1 --rules-on ai_capital_walls --difficulty prince --seed-start 200000 --episodes 64 --jobs 4 --json-out /kaggle/working/b18_b16b_anatomy64.json",
            "python -m sim.t1_anatomy --policy checkpoint --checkpoint runs/kaggle_b18_pwalls_rescue_b17s1_s42/best_conquest.pt --label B18-rescue-b17s1 --v06-preset b1 --rules-on ai_capital_walls --difficulty prince --seed-start 200000 --episodes 64 --jobs 4 --json-out /kaggle/working/b18_b17s1_anatomy64.json",
            f"python -m rl.eval_compare {B13B_KING_COMMON} --env sim --episodes 64 --seed-start 200000 --eval-policy greedy --jobs 4 --extra-checkpoints b15b_k20=runs/synced_ckpts/b15b_k20.pt,b18_b16b_xfer=runs/kaggle_b18_pwalls_from_b16b_s42/best_conquest.pt,b18_b17s1_xfer=runs/kaggle_b18_pwalls_rescue_b17s1_s42/best_conquest.pt --output /kaggle/working/b18_king_xfer64.json",
        ),
        tar_name="vic666_b18_pwalls_rearmarch_pw0_s42.tar.gz",
        tar_paths=("runs/kaggle_b18_pwalls_*_s42",),
    ),
    "b18b": TrackSpec(
        slug="vic666-b18b-king-rearmarch-pw0",
        title="vic666 b18b king rearmarch pw0",
        commands=(
            "python -m eval.sync_ckpts pull --release-tag ckpt-b15 --aliases b15b_k20 --dest runs/synced_ckpts",
            f"python -m rl.relay {B13B_KING_COMMON} --jobs 4 --target capture_countdown --policies conquest --size 32 --seed-start 5800000 --turns-before-capture 24 --min-rear-unit-dist 9 --min-rear-unit-frac 0.5 --max-seeds 6400 --output-prefix runs/b18b_king_tr_rear",
            f"python -m rl.relay {B13B_KING_COMMON} --jobs 4 --target capture_countdown --policies conquest --size 32 --seed-start 5500000 --turns-before-capture 16,24 --require-walled-target --max-seeds 3840 --output-prefix runs/b18b_king_tr_wcd",
            f"python -m rl.relay {B13B_KING_COMMON} --jobs 4 --target pre_war_countdown --policies conquest --size 96 --seed-start 5850000 --turns-before-war 0 --max-seeds 3000 --output-prefix runs/b18b_king_tr_pw",
            f"python -m rl.relay {B13B_KING_COMMON} --jobs 4 --target capture_countdown --policies conquest --size 48 --seed-start 5600000 --turns-before-capture 36 --max-seeds 2048 --output-prefix runs/b18b_king_tr_long",
            f"python -m rl.ppo {B13B_KING_COMMON} {B18B_KING_REAR_PW0_FLAGS} --relay-pool runs/b18b_king_tr_pw_pw0.jsonl,runs/b18b_king_tr_rear_k24.jsonl,runs/b18b_king_tr_wcd_k16.jsonl,runs/b18b_king_tr_wcd_k24.jsonl,runs/b18b_king_tr_long_k36.jsonl --relay-pool-weights 0.35,0.25,0.15,0.15,0.10 --relay-ratio 0.65 --relay-ratio-end 0.25 --relay-max-turns 120 --init-weights runs/synced_ckpts/b15b_k20.pt --env-seed-start 118000000 --out runs/kaggle_b18b_king_rearpw0_s42",
            f"python -m rl.eval_compare {B13B_KING_COMMON} --env sim --episodes 128 --seed-start 200000 --eval-policy greedy --jobs 4 --extra-checkpoints b15b_k20=runs/synced_ckpts/b15b_k20.pt,b18b_best=runs/kaggle_b18b_king_rearpw0_s42/best_ppo.pt,b18b_conq=runs/kaggle_b18b_king_rearpw0_s42/best_conquest.pt --card-seeds 32 --strategy-card-policy b18b_conq --strategy-card-out /kaggle/working/b18b_king_strategy_card.md --output /kaggle/working/b18b_king_eval128.json",
            "python -m sim.t1_anatomy --policy checkpoint --checkpoint runs/kaggle_b18b_king_rearpw0_s42/best_conquest.pt --label B18b-king-conq --v06-preset b1 --difficulty king --seed-start 200000 --episodes 64 --jobs 4 --json-out /kaggle/working/b18b_king_anatomy64.json",
        ),
        tar_name="vic666_b18b_king_rearmarch_pw0_s42.tar.gz",
        tar_paths=("runs/kaggle_b18b_king_*_s42",),
    ),
    "b19": TrackSpec(
        slug="vic666-b19-pw0-ablation-b17s1",
        title="vic666 b19 pw0 ablation b17s1",
        commands=(
            "python -m eval.sync_ckpts pull --release-tag ckpt-b16 --aliases b16b_conq --dest runs/synced_ckpts",
            "python -m eval.sync_ckpts pull --release-tag ckpt-b17 --aliases b17_s1 --dest runs/synced_ckpts",
            f"python -m rl.relay {B16B_PRINCE_WALLS_COMMON} --jobs 4 --target capture_countdown --policies conquest --size 48 --seed-start 5900000 --turns-before-capture 16,24 --require-walled-target --max-seeds 3072 --output-prefix runs/b19_pwalls_tr_wcd",
            f"python -m rl.relay {B16B_PRINCE_WALLS_COMMON} --jobs 4 --target pre_war_countdown --policies conquest --size 96 --seed-start 5920000 --turns-before-war 0 --max-seeds 2560 --output-prefix runs/b19_pwalls_tr_pw",
            f"python -m rl.relay {B16B_PRINCE_WALLS_COMMON} --jobs 4 --target capture_countdown --policies conquest --size 32 --seed-start 5950000 --turns-before-capture 16 --require-walled-target --max-seeds 2560 --output-prefix runs/b19_pwalls_test_wcd",
            f"python -m rl.ppo {B16B_PRINCE_WALLS_COMMON} {B19_PW0_ABLATION_FLAGS} --relay-pool runs/b19_pwalls_tr_wcd_k16.jsonl,runs/b19_pwalls_tr_wcd_k24.jsonl --relay-pool-weights 0.50,0.50 --relay-ratio 0.50 --relay-ratio-end 0.20 --relay-max-turns 120 --init-weights runs/synced_ckpts/b17_s1.pt --env-seed-start 120000000 --out runs/kaggle_b19_pw0_0pct_s42",
            f"python -m rl.ppo {B16B_PRINCE_WALLS_COMMON} {B19_PW0_ABLATION_FLAGS} --relay-pool runs/b19_pwalls_tr_pw_pw0.jsonl,runs/b19_pwalls_tr_wcd_k16.jsonl,runs/b19_pwalls_tr_wcd_k24.jsonl --relay-pool-weights 0.30,0.35,0.35 --relay-ratio 0.50 --relay-ratio-end 0.20 --relay-max-turns 120 --init-weights runs/synced_ckpts/b17_s1.pt --env-seed-start 120000000 --out runs/kaggle_b19_pw0_30pct_s42",
            "python -m rl.tactical_eval --difficulty prince --ai-capital-walls --stage k16 --max-turns 120 --min-rear-unit-dist 9 --min-rear-unit-frac 0.5 --pool-file runs/b19_pwalls_test_wcd_k16.jsonl --checkpoints b16b_conq=runs/synced_ckpts/b16b_conq.pt,b17_s1=runs/synced_ckpts/b17_s1.pt,b19_pw0_0=runs/kaggle_b19_pw0_0pct_s42/best_conquest.pt,b19_pw0_30=runs/kaggle_b19_pw0_30pct_s42/best_conquest.pt --jobs 4 --json /kaggle/working/b19_indep_tactical32.json",
            f"python -m rl.eval_compare {B16B_PRINCE_WALLS_COMMON} --env sim --episodes 64 --seed-start 200000 --eval-policy greedy --jobs 4 --extra-checkpoints b16b_conq=runs/synced_ckpts/b16b_conq.pt,b17_s1=runs/synced_ckpts/b17_s1.pt,b19_pw0_0_conq=runs/kaggle_b19_pw0_0pct_s42/best_conquest.pt,b19_pw0_30_conq=runs/kaggle_b19_pw0_30pct_s42/best_conquest.pt --output /kaggle/working/b19_reg_eval64.json",
            f"python -m rl.eval_compare {B16B_PRINCE_WALLS_COMMON} --env sim --episodes 64 --seed-start 210000 --eval-policy greedy --jobs 4 --extra-checkpoints b16b_conq=runs/synced_ckpts/b16b_conq.pt,b17_s1=runs/synced_ckpts/b17_s1.pt,b19_pw0_0_conq=runs/kaggle_b19_pw0_0pct_s42/best_conquest.pt,b19_pw0_30_conq=runs/kaggle_b19_pw0_30pct_s42/best_conquest.pt --card-seeds 32 --strategy-card-policy b19_pw0_30_conq --strategy-card-out /kaggle/working/b19_dev_strategy_card.md --output /kaggle/working/b19_dev_eval64.json",
            "python -m sim.t1_anatomy --policy checkpoint --checkpoint runs/kaggle_b19_pw0_30pct_s42/best_conquest.pt --label B19-pw0-30 --v06-preset b1 --rules-on ai_capital_walls --difficulty prince --seed-start 210000 --episodes 64 --jobs 4 --json-out /kaggle/working/b19_pw0_30_anatomy64.json",
        ),
        tar_name="vic666_b19_pw0_ablation_b17s1_s42.tar.gz",
        tar_paths=("runs/kaggle_b19_pw0_*_s42",),
        experiment=ExperimentSpec(
            experiment_id="B19",
            parent_checkpoint="b17_s1 (ckpt-b17)",
            difficulty="prince + ai_capital_walls",
            hypothesis="Adding pw0=30% restores T1 declaration & conquest while preserving walled k16 siege skill",
            changed_variable="pw0 relay share: 0% (Arm A) vs 30% (Arm B)",
            fixed_conditions="init=b17_s1, updates=40, lr=2e-5, seed=42, env_seed=120000000, relay 0.50->0.20, k16:k24=1:1",
            primary_metric="T1 conquest rate & eval_declare_war_rate (reg 200000 + dev 210000) & indep k16 tactical (5950000)",
            eval_seed_zone="indep_k16(5950000) + reg(200000) + dev(210000)",
        ),
    ),
    "b19b": TrackSpec(
        slug="vic666-b19b-indep-dev128-and-lowrelay",
        title="vic666 b19b indep dev128 and lowrelay",
        commands=(
            "python -m eval.sync_ckpts pull --release-tag ckpt-b14 --aliases b14_conq --dest runs/synced_ckpts",
            "python -m eval.sync_ckpts pull --release-tag ckpt-b15 --aliases b15b_k20 --dest runs/synced_ckpts",
            "python -m eval.sync_ckpts pull --release-tag ckpt-b16 --aliases b16b_conq --dest runs/synced_ckpts",
            "python -m eval.sync_ckpts pull --release-tag ckpt-b17 --aliases b17_s1,b17b_s2_conq --dest runs/synced_ckpts",
            "python -m eval.sync_ckpts pull --release-tag ckpt-b18 --aliases b18_b16b_conq --dest runs/synced_ckpts",
            f"python -m rl.eval_compare {B16B_PRINCE_WALLS_COMMON} --env sim --episodes 128 --seed-start 210000 --eval-policy greedy --jobs 4 --extra-checkpoints b14_conq=runs/synced_ckpts/b14_conq.pt,b15b_k20=runs/synced_ckpts/b15b_k20.pt,b16b_conq=runs/synced_ckpts/b16b_conq.pt,b17_s1=runs/synced_ckpts/b17_s1.pt,b18_b16b_conq=runs/synced_ckpts/b18_b16b_conq.pt --output /kaggle/working/b19b_pwalls_dev128.json",
            f"python -m rl.eval_compare {B13B_KING_COMMON} --env sim --episodes 128 --seed-start 210000 --eval-policy greedy --jobs 4 --extra-checkpoints b14_conq=runs/synced_ckpts/b14_conq.pt,b15b_k20=runs/synced_ckpts/b15b_k20.pt,b16b_conq=runs/synced_ckpts/b16b_conq.pt,b17b_s2_conq=runs/synced_ckpts/b17b_s2_conq.pt --output /kaggle/working/b19b_king_dev128.json",
            f"python -m rl.relay {B16B_PRINCE_WALLS_COMMON} --jobs 4 --target pre_war_countdown --policies conquest --size 96 --seed-start 5960000 --turns-before-war 0 --max-seeds 2560 --output-prefix runs/b19b_pwalls_tr_pw",
            f"python -m rl.ppo {B16B_PRINCE_WALLS_COMMON} {B19B_LOWRELAY_PW0_FLAGS} --relay-pool runs/b19b_pwalls_tr_pw_pw0.jsonl --relay-ratio 0.15 --relay-ratio-end 0.00 --relay-max-turns 120 --init-weights runs/synced_ckpts/b16b_conq.pt --env-seed-start 121000000 --out runs/kaggle_b19b_pwalls_lowrelay_pw0_s42",
            f"python -m rl.eval_compare {B16B_PRINCE_WALLS_COMMON} --env sim --episodes 64 --seed-start 210000 --eval-policy greedy --jobs 4 --extra-checkpoints b16b_conq=runs/synced_ckpts/b16b_conq.pt,b19b_low_best=runs/kaggle_b19b_pwalls_lowrelay_pw0_s42/best_ppo.pt,b19b_low_conq=runs/kaggle_b19b_pwalls_lowrelay_pw0_s42/best_conquest.pt --card-seeds 32 --strategy-card-policy b19b_low_conq --strategy-card-out /kaggle/working/b19b_dev_strategy_card.md --output /kaggle/working/b19b_lowrelay_dev64.json",
            f"python -m rl.eval_compare {B16B_PRINCE_WALLS_COMMON} --env sim --episodes 64 --seed-start 200000 --eval-policy greedy --jobs 4 --extra-checkpoints b16b_conq=runs/synced_ckpts/b16b_conq.pt,b19b_low_best=runs/kaggle_b19b_pwalls_lowrelay_pw0_s42/best_ppo.pt,b19b_low_conq=runs/kaggle_b19b_pwalls_lowrelay_pw0_s42/best_conquest.pt --output /kaggle/working/b19b_lowrelay_reg64.json",
            "python -m sim.t1_anatomy --policy checkpoint --checkpoint runs/kaggle_b19b_pwalls_lowrelay_pw0_s42/best_conquest.pt --label B19b-lowrelay-pw0 --v06-preset b1 --rules-on ai_capital_walls --difficulty prince --seed-start 210000 --episodes 64 --jobs 4 --json-out /kaggle/working/b19b_lowrelay_anatomy64.json",
        ),
        tar_name="vic666_b19b_indep_dev128_lowrelay_s42.tar.gz",
        tar_paths=("runs/kaggle_b19b_pwalls_*_s42",),
        experiment=ExperimentSpec(
            experiment_id="B19b",
            parent_checkpoint="b16b_conq (ckpt-b16) + indep champion eval",
            difficulty="prince + ai_capital_walls & king b1",
            hypothesis="1) Independent dev-seed 210000 (128ep) verifies true champion ranking; 2) B-14 style low relay (0.15->0.00, pw0 only) avoids PASS inflation & siege forgetting",
            changed_variable="relay_ratio 0.15->0.00 pure pw0 (vs B-18 0.65->0.25 mixed war relays)",
            fixed_conditions="init=b16b_conq, updates=40, lr=1.5e-5, seed=42, draw_penalty=-0.40",
            primary_metric="T1 conquest rate, eval_pass_rate, eval_declare_war_rate on unseen dev(210000)",
            eval_seed_zone="dev(210000..210127) + reg(200000..200063)",
        ),
    ),
    "b20": TrackSpec(
        slug="vic666-b20-pwalls-dp-ablation",
        title="vic666 b20 pwalls dp ablation",
        commands=(
            "python -m eval.sync_ckpts pull --release-tag ckpt-b16 --aliases b16b_conq --dest runs/synced_ckpts",
            f"python -m rl.relay {B16B_PRINCE_WALLS_COMMON} --jobs 4 --target pre_war_countdown --policies conquest --size 96 --seed-start 6000000 --turns-before-war 0 --max-seeds 2560 --output-prefix runs/b20_pwalls_tr_pw",
            f"python -m rl.ppo {B16B_PRINCE_WALLS_COMMON} {B20_LOWRELAY_BASE_FLAGS} --draw-penalty -0.40 --relay-pool runs/b20_pwalls_tr_pw_pw0.jsonl --relay-ratio 0.15 --relay-ratio-end 0.00 --relay-max-turns 120 --init-weights runs/synced_ckpts/b16b_conq.pt --env-seed-start 122000000 --out runs/kaggle_b20_pwalls_dp40_s42",
            f"python -m rl.ppo {B16B_PRINCE_WALLS_COMMON} {B20_LOWRELAY_BASE_FLAGS} --draw-penalty -0.75 --relay-pool runs/b20_pwalls_tr_pw_pw0.jsonl --relay-ratio 0.15 --relay-ratio-end 0.00 --relay-max-turns 120 --init-weights runs/synced_ckpts/b16b_conq.pt --env-seed-start 122000000 --out runs/kaggle_b20_pwalls_dp75_s42",
            f"python -m rl.eval_compare {B16B_PRINCE_WALLS_COMMON} --env sim --episodes 128 --seed-start 210000 --eval-policy greedy --jobs 4 --extra-checkpoints b16b_conq=runs/synced_ckpts/b16b_conq.pt,b20_dp40_best=runs/kaggle_b20_pwalls_dp40_s42/best_ppo.pt,b20_dp40_conq=runs/kaggle_b20_pwalls_dp40_s42/best_conquest.pt,b20_dp75_best=runs/kaggle_b20_pwalls_dp75_s42/best_ppo.pt,b20_dp75_conq=runs/kaggle_b20_pwalls_dp75_s42/best_conquest.pt --card-seeds 32 --strategy-card-policy b20_dp75_conq --strategy-card-out /kaggle/working/b20_dp75_dev_strategy_card.md --output /kaggle/working/b20_pwalls_dev128.json",
            f"python -m rl.eval_compare {B16B_PRINCE_WALLS_COMMON} --env sim --episodes 64 --seed-start 200000 --eval-policy greedy --jobs 4 --extra-checkpoints b16b_conq=runs/synced_ckpts/b16b_conq.pt,b20_dp40_conq=runs/kaggle_b20_pwalls_dp40_s42/best_conquest.pt,b20_dp75_best=runs/kaggle_b20_pwalls_dp75_s42/best_ppo.pt,b20_dp75_conq=runs/kaggle_b20_pwalls_dp75_s42/best_conquest.pt --output /kaggle/working/b20_pwalls_reg64.json",
            f"python -m rl.eval_compare {B16B_PRINCE_WALLS_COMMON} --siege-no-move-and-fire --baseline-units-layout nearest_14_10 --baseline-cities-layout cap_reserve_1 --env sim --episodes 64 --seed-start 210000 --eval-policy greedy --jobs 4 --extra-checkpoints b16b_conq=runs/synced_ckpts/b16b_conq.pt,b20_dp40_conq=runs/kaggle_b20_pwalls_dp40_s42/best_conquest.pt,b20_dp75_conq=runs/kaggle_b20_pwalls_dp75_s42/best_conquest.pt --output /kaggle/working/b20_pwalls_siege_nmf_dev64.json",
            "python -m sim.t1_anatomy --policy checkpoint --checkpoint runs/kaggle_b20_pwalls_dp75_s42/best_conquest.pt --label B20-dp75-conq --v06-preset b1 --rules-on ai_capital_walls --difficulty prince --seed-start 210000 --episodes 64 --jobs 4 --json-out /kaggle/working/b20_dp75_anatomy64.json",
        ),
        tar_name="vic666_b20_pwalls_dp_ablation_s42.tar.gz",
        tar_paths=("runs/kaggle_b20_pwalls_*_s42",),
        experiment=ExperimentSpec(
            experiment_id="B20",
            parent_checkpoint="b16b_conq (ckpt-b16)",
            difficulty="prince + ai_capital_walls",
            hypothesis="Strengthening draw_penalty (-0.40 -> -0.75) prevents eval_declare_war_rate decay under low-relay pure pw0, lifting pWarW and T1 conquest without PASS inflation or siege forgetting",
            changed_variable="draw_penalty: -0.40 (Arm A) vs -0.75 (Arm B)",
            fixed_conditions="init=b16b_conq, 40u, lr=1.5e-5, seed=42, env_seed=122000000, relay 0.15->0.00 pure pw0(96)",
            primary_metric="dev(210000..210127) 128ep T1 conquest rate, pWarW, eval_declare_war_rate, fitness",
            eval_seed_zone="dev(210000..210127) + reg(200000..200063) + siege_nmf_dev64(210000)",
        ),
    ),
    "b20b": TrackSpec(
        slug="vic666-b20b-king-b16b-dp-ablation",
        title="vic666 b20b king b16b dp ablation",
        commands=(
            "python -m eval.sync_ckpts pull --release-tag ckpt-b15 --aliases b15b_k20 --dest runs/synced_ckpts",
            "python -m eval.sync_ckpts pull --release-tag ckpt-b16 --aliases b16b_conq --dest runs/synced_ckpts",
            f"python -m rl.relay {B13B_KING_COMMON} --jobs 4 --target pre_war_countdown --policies conquest --size 96 --seed-start 6010000 --turns-before-war 0 --max-seeds 3000 --output-prefix runs/b20b_king_tr_pw",
            f"python -m rl.ppo {B13B_KING_COMMON} {B20_LOWRELAY_BASE_FLAGS} --draw-penalty -0.40 --relay-pool runs/b20b_king_tr_pw_pw0.jsonl --relay-ratio 0.15 --relay-ratio-end 0.00 --relay-max-turns 120 --init-weights runs/synced_ckpts/b16b_conq.pt --env-seed-start 123000000 --out runs/kaggle_b20b_king_dp40_s42",
            f"python -m rl.ppo {B13B_KING_COMMON} {B20_LOWRELAY_BASE_FLAGS} --draw-penalty -0.75 --relay-pool runs/b20b_king_tr_pw_pw0.jsonl --relay-ratio 0.15 --relay-ratio-end 0.00 --relay-max-turns 120 --init-weights runs/synced_ckpts/b16b_conq.pt --env-seed-start 123000000 --out runs/kaggle_b20b_king_dp75_s42",
            f"python -m rl.eval_compare {B13B_KING_COMMON} --env sim --episodes 128 --seed-start 210000 --eval-policy greedy --jobs 4 --extra-checkpoints b15b_k20=runs/synced_ckpts/b15b_k20.pt,b16b_conq=runs/synced_ckpts/b16b_conq.pt,b20b_dp40_best=runs/kaggle_b20b_king_dp40_s42/best_ppo.pt,b20b_dp40_conq=runs/kaggle_b20b_king_dp40_s42/best_conquest.pt,b20b_dp75_best=runs/kaggle_b20b_king_dp75_s42/best_ppo.pt,b20b_dp75_conq=runs/kaggle_b20b_king_dp75_s42/best_conquest.pt --card-seeds 32 --strategy-card-policy b20b_dp75_conq --strategy-card-out /kaggle/working/b20b_dp75_king_strategy_card.md --output /kaggle/working/b20b_king_dev128.json",
            f"python -m rl.eval_compare {B13B_KING_COMMON} --env sim --episodes 128 --seed-start 200000 --eval-policy greedy --jobs 4 --extra-checkpoints b15b_k20=runs/synced_ckpts/b15b_k20.pt,b16b_conq=runs/synced_ckpts/b16b_conq.pt,b20b_dp40_conq=runs/kaggle_b20b_king_dp40_s42/best_conquest.pt,b20b_dp75_best=runs/kaggle_b20b_king_dp75_s42/best_ppo.pt,b20b_dp75_conq=runs/kaggle_b20b_king_dp75_s42/best_conquest.pt --output /kaggle/working/b20b_king_reg128.json",
            "python -m sim.t1_anatomy --policy checkpoint --checkpoint runs/kaggle_b20b_king_dp75_s42/best_conquest.pt --label B20b-king-dp75 --v06-preset b1 --difficulty king --seed-start 210000 --episodes 64 --jobs 4 --json-out /kaggle/working/b20b_dp75_king_anatomy64.json",
        ),
        tar_name="vic666_b20b_king_b16b_dp_ablation_s42.tar.gz",
        tar_paths=("runs/kaggle_b20b_king_*_s42",),
        experiment=ExperimentSpec(
            experiment_id="B20b",
            parent_checkpoint="b16b_conq (ckpt-b16, dev128 8/128 on king)",
            difficulty="king b1",
            hypothesis="Transferring b16b_conq (2x b15b_k20 wins on king dev128) with low-relay pw0 + draw_penalty=-0.75 lifts king T1 conquest above both b15b_k20 and conquest teacher",
            changed_variable="draw_penalty: -0.40 (Arm A) vs -0.75 (Arm B) on king b1",
            fixed_conditions="init=b16b_conq, 40u, lr=1.5e-5, seed=42, env_seed=123000000, relay 0.15->0.00 pure pw0(96)",
            primary_metric="king dev(210000..210127) & reg(200000..200127) 128ep conquest rate & fitness",
            eval_seed_zone="dev(210000..210127) + reg(200000..200127)",
        ),
    ),
    "b21": TrackSpec(
        slug="vic666-b21-pwalls-selfrelay-ab",
        title="vic666 b21 pwalls selfrelay ab",
        commands=(
            "python -m eval.sync_ckpts pull --release-tag ckpt-b16 --aliases b16b_conq --dest runs/synced_ckpts",
            f"python -m rl.relay {B16B_PRINCE_WALLS_COMMON} --jobs 4 --target capture_countdown --policies conquest --size 32 --seed-start 6100000 --turns-before-capture 16,24 --max-seeds 1536 --output-prefix runs/b21_pwalls_teacher_cd",
            f"python -m rl.relay {B16B_PRINCE_WALLS_COMMON} --target capture_countdown --checkpoint runs/synced_ckpts/b16b_conq.pt --checkpoint-eval-policy greedy --size 32 --seed-start 6100000 --turns-before-capture 16,24 --max-seeds 1536 --output-prefix runs/b21_pwalls_self_cd",
            f"python -m rl.ppo {B16B_PRINCE_WALLS_COMMON} {B21_BASE_FLAGS} --relay-pool runs/b21_pwalls_teacher_cd_k16.jsonl,runs/b21_pwalls_teacher_cd_k24.jsonl --relay-pool-weights 0.50,0.50 --relay-ratio 0.25 --relay-ratio-end 0.00 --relay-max-turns 120 --init-weights runs/synced_ckpts/b16b_conq.pt --env-seed-start 124000000 --out runs/kaggle_b21_pwalls_teacher_s42",
            f"python -m rl.ppo {B16B_PRINCE_WALLS_COMMON} {B21_BASE_FLAGS} --relay-pool runs/b21_pwalls_self_cd_k16.jsonl,runs/b21_pwalls_self_cd_k24.jsonl --relay-pool-weights 0.50,0.50 --relay-ratio 0.25 --relay-ratio-end 0.00 --relay-max-turns 120 --init-weights runs/synced_ckpts/b16b_conq.pt --env-seed-start 124000000 --out runs/kaggle_b21_pwalls_self_s42",
            f"python -m rl.eval_compare {B16B_PRINCE_WALLS_COMMON} --env sim --episodes 128 --seed-start 210000 --eval-policy greedy --jobs 4 --extra-checkpoints b16b_conq=runs/synced_ckpts/b16b_conq.pt,b21_teacher_best=runs/kaggle_b21_pwalls_teacher_s42/best_ppo.pt,b21_teacher_conq=runs/kaggle_b21_pwalls_teacher_s42/best_conquest.pt,b21_self_best=runs/kaggle_b21_pwalls_self_s42/best_ppo.pt,b21_self_conq=runs/kaggle_b21_pwalls_self_s42/best_conquest.pt --card-seeds 32 --strategy-card-policy b21_self_conq --strategy-card-out /kaggle/working/b21_self_dev_strategy_card.md --output /kaggle/working/b21_pwalls_dev128.json",
            f"python -m rl.eval_compare {B16B_PRINCE_WALLS_COMMON} --env sim --episodes 64 --seed-start 200000 --eval-policy greedy --jobs 4 --extra-checkpoints b16b_conq=runs/synced_ckpts/b16b_conq.pt,b21_teacher_conq=runs/kaggle_b21_pwalls_teacher_s42/best_conquest.pt,b21_self_best=runs/kaggle_b21_pwalls_self_s42/best_ppo.pt,b21_self_conq=runs/kaggle_b21_pwalls_self_s42/best_conquest.pt --output /kaggle/working/b21_pwalls_reg64.json",
            "python -m sim.t1_anatomy --policy checkpoint --checkpoint runs/kaggle_b21_pwalls_teacher_s42/best_conquest.pt --label B21-teacher-conq --v06-preset b1 --rules-on ai_capital_walls --difficulty prince --seed-start 210000 --episodes 64 --jobs 4 --json-out /kaggle/working/b21_teacher_anatomy64.json",
            "python -m sim.t1_anatomy --policy checkpoint --checkpoint runs/kaggle_b21_pwalls_self_s42/best_conquest.pt --label B21-self-conq --v06-preset b1 --rules-on ai_capital_walls --difficulty prince --seed-start 210000 --episodes 64 --jobs 4 --json-out /kaggle/working/b21_self_anatomy64.json",
        ),
        tar_name="vic666_b21_pwalls_selfrelay_ab_s42.tar.gz",
        tar_paths=("runs/kaggle_b21_pwalls_*_s42",),
        experiment=ExperimentSpec(
            experiment_id="B21",
            parent_checkpoint="b16b_conq (ckpt-b16)",
            difficulty="prince + ai_capital_walls",
            hypothesis="Replacing teacher k16/k24 snapshots with b16b_conq self-generated k16/k24 snapshots (A68) removes distribution shift, preserves catapults & decl, lifts dev128 T1 conquest, and activates multi-cell MAP-Elites (axes 0,3)",
            changed_variable="Relay source: teacher conquest k16/k24 (Arm A) vs self b16b_conq greedy k16/k24 (Arm B)",
            fixed_conditions="init=b16b_conq, 40u, lr=1.5e-5, dp=-0.40, relay 0.25->0.00 (k16:k24=1:1), seed=42, env_seed=124000000, archive-axes=0,3 bins=8",
            primary_metric="dev(210000..210127) 128ep T1 conquest & fitness, S68 siege_diag FORTIFY, MAP-Elites best_diverse.pt",
            eval_seed_zone="dev(210000..210127) + reg(200000..200063) + anatomy64(210000)",
        ),
    ),
    "b21b": TrackSpec(
        slug="vic666-b21b-pwalls-lowrelay-wrear",
        title="vic666 b21b pwalls lowrelay wrear",
        commands=(
            "python -m eval.sync_ckpts pull --release-tag ckpt-b16 --aliases b16b_conq --dest runs/synced_ckpts",
            "python -m eval.sync_ckpts pull --release-tag ckpt-b17 --aliases b17_s1 --dest runs/synced_ckpts",
            f"python -m rl.relay {B16B_PRINCE_WALLS_COMMON} --jobs 4 --target capture_countdown --policies conquest --size 16 --seed-start 6120000 --turns-before-capture 16 --require-walled-target --max-seeds 2560 --output-prefix runs/b21b_pwalls_tr_wcd",
            f"python -m rl.relay {B16B_PRINCE_WALLS_COMMON} --jobs 4 --target capture_countdown --policies conquest --size 16 --seed-start 6120000 --turns-before-capture 24 --require-walled-target --min-rear-unit-dist 9 --min-rear-unit-frac 0.5 --max-seeds 6400 --output-prefix runs/b21b_pwalls_tr_wrear",
            f"python -m rl.relay {B16B_PRINCE_WALLS_COMMON} --jobs 4 --target capture_countdown --policies conquest --size 32 --seed-start 5950000 --turns-before-capture 16 --require-walled-target --max-seeds 2560 --output-prefix runs/b21b_pwalls_test_wcd",
            f"python -m rl.ppo {B16B_PRINCE_WALLS_COMMON} {B21_BASE_FLAGS} --relay-pool runs/b21b_pwalls_tr_wcd_k16.jsonl --relay-ratio 0.20 --relay-ratio-end 0.00 --relay-max-turns 120 --init-weights runs/synced_ckpts/b16b_conq.pt --env-seed-start 125000000 --out runs/kaggle_b21b_pwalls_wcd16_s42",
            f"python -m rl.ppo {B16B_PRINCE_WALLS_COMMON} {B21_BASE_FLAGS} --relay-pool runs/b21b_pwalls_tr_wrear_k24.jsonl --relay-ratio 0.20 --relay-ratio-end 0.00 --relay-max-turns 120 --init-weights runs/synced_ckpts/b16b_conq.pt --env-seed-start 125000000 --out runs/kaggle_b21b_pwalls_wrear24_s42",
            "python -m rl.tactical_eval --difficulty prince --ai-capital-walls --stage k16 --max-turns 120 --min-rear-unit-dist 9 --min-rear-unit-frac 0.5 --pool-file runs/b21b_pwalls_test_wcd_k16.jsonl --checkpoints b16b_conq=runs/synced_ckpts/b16b_conq.pt,b17_s1=runs/synced_ckpts/b17_s1.pt,b21b_wcd16=runs/kaggle_b21b_pwalls_wcd16_s42/best_conquest.pt,b21b_wrear24=runs/kaggle_b21b_pwalls_wrear24_s42/best_conquest.pt --jobs 4 --json /kaggle/working/b21b_indep_tactical32.json",
            f"python -m rl.eval_compare {B16B_PRINCE_WALLS_COMMON} --env sim --episodes 128 --seed-start 210000 --eval-policy greedy --jobs 4 --extra-checkpoints b16b_conq=runs/synced_ckpts/b16b_conq.pt,b21b_wcd16_best=runs/kaggle_b21b_pwalls_wcd16_s42/best_ppo.pt,b21b_wcd16_conq=runs/kaggle_b21b_pwalls_wcd16_s42/best_conquest.pt,b21b_wrear24_best=runs/kaggle_b21b_pwalls_wrear24_s42/best_ppo.pt,b21b_wrear24_conq=runs/kaggle_b21b_pwalls_wrear24_s42/best_conquest.pt --card-seeds 32 --strategy-card-policy b21b_wrear24_conq --strategy-card-out /kaggle/working/b21b_wrear24_dev_strategy_card.md --output /kaggle/working/b21b_pwalls_dev128.json",
            f"python -m rl.eval_compare {B16B_PRINCE_WALLS_COMMON} --env sim --episodes 64 --seed-start 200000 --eval-policy greedy --jobs 4 --extra-checkpoints b16b_conq=runs/synced_ckpts/b16b_conq.pt,b21b_wcd16_conq=runs/kaggle_b21b_pwalls_wcd16_s42/best_conquest.pt,b21b_wrear24_conq=runs/kaggle_b21b_pwalls_wrear24_s42/best_conquest.pt --output /kaggle/working/b21b_pwalls_reg64.json",
            "python -m sim.t1_anatomy --policy checkpoint --checkpoint runs/kaggle_b21b_pwalls_wcd16_s42/best_conquest.pt --label B21b-wcd16-conq --v06-preset b1 --rules-on ai_capital_walls --difficulty prince --seed-start 210000 --episodes 64 --jobs 4 --json-out /kaggle/working/b21b_wcd16_anatomy64.json",
            "python -m sim.t1_anatomy --policy checkpoint --checkpoint runs/kaggle_b21b_pwalls_wrear24_s42/best_conquest.pt --label B21b-wrear24-conq --v06-preset b1 --rules-on ai_capital_walls --difficulty prince --seed-start 210000 --episodes 64 --jobs 4 --json-out /kaggle/working/b21b_wrear24_anatomy64.json",
        ),
        tar_name="vic666_b21b_pwalls_lowrelay_wrear_s42.tar.gz",
        tar_paths=("runs/kaggle_b21b_pwalls_*_s42",),
        experiment=ExperimentSpec(
            experiment_id="B21b",
            parent_checkpoint="b16b_conq (ckpt-b16)",
            difficulty="prince + ai_capital_walls",
            hypothesis="Under safe low-relay (0.20->0.00), walled rear-march k24 starts reduce S68 catapult open_actions.FORTIFY (82.7%) and lift front reach & T1 conquest better than close-range walled k16 without PASS inflation",
            changed_variable="Walled relay start distance: close k16 (Arm A) vs rear-march k24 dist>=9 frac>=0.5 (Arm B)",
            fixed_conditions="init=b16b_conq, 40u, lr=1.5e-5, dp=-0.40, relay 0.20->0.00, size=16, seed=42, env_seed=125000000, archive-axes=0,3 bins=8",
            primary_metric="S68 siege_diag open_actions.FORTIFY & fate.reached_front, dev(210000) 128ep T1 conquest, indep k16 tactical(5950000)",
            eval_seed_zone="indep_k16(5950000) + dev(210000..210127) + reg(200000..200063)",
        ),
    ),
    "b22": TrackSpec(
        slug="vic666-b22-pwalls-rsiege16-ab",
        title="vic666 b22 pwalls rsiege16 ab",
        commands=(
            "python -m eval.sync_ckpts pull --release-tag ckpt-b16 --aliases b16b_conq --dest runs/synced_ckpts",
            "python -m eval.sync_ckpts pull --release-tag ckpt-b17 --aliases b17_s1 --dest runs/synced_ckpts",
            f"python -m rl.relay {B16B_PRINCE_WALLS_COMMON} --jobs 4 --target capture_countdown --policies conquest --size 16 --seed-start 6200000 --turns-before-capture 16 --require-walled-target --max-seeds 2560 --output-prefix runs/b22_pwalls_tr_wcd",
            f"python -m rl.relay {B16B_PRINCE_WALLS_COMMON} --jobs 4 --target capture_countdown --policies conquest --size 16 --seed-start 6200000 --turns-before-capture 16 --require-walled-target --min-rear-siege-dist 5 --max-seeds 1024 --output-prefix runs/b22_pwalls_tr_rsiege",
            f"python -m rl.relay {B16B_PRINCE_WALLS_COMMON} --jobs 4 --target capture_countdown --policies conquest --size 32 --seed-start 5950000 --turns-before-capture 16 --require-walled-target --max-seeds 2560 --output-prefix runs/b22_pwalls_test_wcd",
            f"python -m rl.ppo {B16B_PRINCE_WALLS_COMMON} {B21_BASE_FLAGS} --relay-pool runs/b22_pwalls_tr_wcd_k16.jsonl --relay-ratio 0.20 --relay-ratio-end 0.00 --relay-max-turns 120 --init-weights runs/synced_ckpts/b16b_conq.pt --env-seed-start 126000000 --out runs/kaggle_b22_pwalls_wcd16_s42",
            f"python -m rl.ppo {B16B_PRINCE_WALLS_COMMON} {B21_BASE_FLAGS} --relay-pool runs/b22_pwalls_tr_rsiege_k16.jsonl --relay-ratio 0.20 --relay-ratio-end 0.00 --relay-max-turns 120 --init-weights runs/synced_ckpts/b16b_conq.pt --env-seed-start 126000000 --out runs/kaggle_b22_pwalls_rsiege16_s42",
            "python -m rl.tactical_eval --difficulty prince --ai-capital-walls --stage k16 --max-turns 120 --min-rear-unit-dist 9 --min-rear-unit-frac 0.5 --min-rear-siege-dist 9 --pool-file runs/b22_pwalls_test_wcd_k16.jsonl --checkpoints b16b_conq=runs/synced_ckpts/b16b_conq.pt,b17_s1=runs/synced_ckpts/b17_s1.pt,b22_wcd16=runs/kaggle_b22_pwalls_wcd16_s42/best_conquest.pt,b22_rsiege16=runs/kaggle_b22_pwalls_rsiege16_s42/best_conquest.pt --jobs 4 --json /kaggle/working/b22_indep_tactical32.json",
            f"python -m rl.eval_compare {B16B_PRINCE_WALLS_COMMON} --env sim --episodes 128 --seed-start 210000 --eval-policy greedy --jobs 4 --extra-checkpoints b16b_conq=runs/synced_ckpts/b16b_conq.pt,b22_wcd16_best=runs/kaggle_b22_pwalls_wcd16_s42/best_ppo.pt,b22_wcd16_conq=runs/kaggle_b22_pwalls_wcd16_s42/best_conquest.pt,b22_rsiege16_best=runs/kaggle_b22_pwalls_rsiege16_s42/best_ppo.pt,b22_rsiege16_conq=runs/kaggle_b22_pwalls_rsiege16_s42/best_conquest.pt --card-seeds 32 --strategy-card-policy b22_rsiege16_conq --strategy-card-out /kaggle/working/b22_rsiege16_dev_strategy_card.md --output /kaggle/working/b22_pwalls_dev128.json",
            f"python -m rl.eval_compare {B16B_PRINCE_WALLS_COMMON} --env sim --episodes 64 --seed-start 200000 --eval-policy greedy --jobs 4 --extra-checkpoints b16b_conq=runs/synced_ckpts/b16b_conq.pt,b22_wcd16_conq=runs/kaggle_b22_pwalls_wcd16_s42/best_conquest.pt,b22_rsiege16_conq=runs/kaggle_b22_pwalls_rsiege16_s42/best_conquest.pt --output /kaggle/working/b22_pwalls_reg64.json",
            "python -m sim.t1_anatomy --policy checkpoint --checkpoint runs/kaggle_b22_pwalls_wcd16_s42/best_conquest.pt --label B22-wcd16-conq --v06-preset b1 --rules-on ai_capital_walls --difficulty prince --seed-start 210000 --episodes 64 --jobs 4 --json-out /kaggle/working/b22_wcd16_anatomy64.json",
            "python -m sim.t1_anatomy --policy checkpoint --checkpoint runs/kaggle_b22_pwalls_rsiege16_s42/best_conquest.pt --label B22-rsiege16-conq --v06-preset b1 --rules-on ai_capital_walls --difficulty prince --seed-start 210000 --episodes 64 --jobs 4 --json-out /kaggle/working/b22_rsiege16_anatomy64.json",
        ),
        tar_name="vic666_b22_pwalls_rsiege16_ab_s42.tar.gz",
        tar_paths=("runs/kaggle_b22_pwalls_*_s42",),
        experiment=ExperimentSpec(
            experiment_id="B22",
            parent_checkpoint="b16b_conq (ckpt-b16)",
            difficulty="prince + ai_capital_walls",
            hypothesis="Adding A69 --min-rear-siege-dist 5 to B-21b's winning low-relay walled k16 recipe breaks BATTERING_RAM open_actions.FORTIFY (100%) on top of CATAPULT FORTIFY (53.9%) and lifts dev128 T1 conquest & indep k16 tactical win rate",
            changed_variable="Walled k16 relay filter: standard walled k16 (Arm A) vs A69 --min-rear-siege-dist 5 (Arm B)",
            fixed_conditions="init=b16b_conq, 40u, lr=1.5e-5, dp=-0.40, relay 0.20->0.00, size=16, seed=42, env_seed=126000000, archive-axes=0,3 bins=8",
            primary_metric="BATTERING_RAM & CATAPULT open_actions.FORTIFY, dev(210000) 128ep T1 conquest & fitness, indep k16 rear_siege(5950000)",
            eval_seed_zone="indep_k16(5950000) + dev(210000..210127) + reg(200000..200063)",
        ),
    ),
    "b22b": TrackSpec(
        slug="vic666-b22b-king-lowrelay-wcd16",
        title="vic666 b22b king lowrelay wcd16",
        commands=(
            "python -m eval.sync_ckpts pull --release-tag ckpt-b15 --aliases b15b_k20 --dest runs/synced_ckpts",
            "python -m eval.sync_ckpts pull --release-tag ckpt-b16 --aliases b16b_conq --dest runs/synced_ckpts",
            f"python -m rl.relay {B13B_KING_COMMON} --jobs 4 --target capture_countdown --policies conquest --size 16 --seed-start 6220000 --turns-before-capture 16 --require-walled-target --max-seeds 4096 --output-prefix runs/b22b_king_tr_wcd",
            f"python -m rl.ppo {B13B_KING_COMMON} {B21_BASE_FLAGS} --relay-pool runs/b22b_king_tr_wcd_k16.jsonl --relay-ratio 0.20 --relay-ratio-end 0.00 --relay-max-turns 120 --init-weights runs/synced_ckpts/b15b_k20.pt --env-seed-start 127000000 --out runs/kaggle_b22b_king_from_b15b_s42",
            f"python -m rl.ppo {B13B_KING_COMMON} {B21_BASE_FLAGS} --relay-pool runs/b22b_king_tr_wcd_k16.jsonl --relay-ratio 0.20 --relay-ratio-end 0.00 --relay-max-turns 120 --init-weights runs/synced_ckpts/b16b_conq.pt --env-seed-start 127000000 --out runs/kaggle_b22b_king_from_b16b_s42",
            f"python -m rl.eval_compare {B13B_KING_COMMON} --env sim --episodes 128 --seed-start 210000 --eval-policy greedy --jobs 4 --extra-checkpoints b15b_k20=runs/synced_ckpts/b15b_k20.pt,b16b_conq=runs/synced_ckpts/b16b_conq.pt,b22b_b15b_best=runs/kaggle_b22b_king_from_b15b_s42/best_ppo.pt,b22b_b15b_conq=runs/kaggle_b22b_king_from_b15b_s42/best_conquest.pt,b22b_b16b_best=runs/kaggle_b22b_king_from_b16b_s42/best_ppo.pt,b22b_b16b_conq=runs/kaggle_b22b_king_from_b16b_s42/best_conquest.pt --card-seeds 32 --strategy-card-policy b22b_b16b_conq --strategy-card-out /kaggle/working/b22b_king_dev_strategy_card.md --output /kaggle/working/b22b_king_dev128.json",
            f"python -m rl.eval_compare {B13B_KING_COMMON} --env sim --episodes 128 --seed-start 200000 --eval-policy greedy --jobs 4 --extra-checkpoints b15b_k20=runs/synced_ckpts/b15b_k20.pt,b16b_conq=runs/synced_ckpts/b16b_conq.pt,b22b_b15b_conq=runs/kaggle_b22b_king_from_b15b_s42/best_conquest.pt,b22b_b16b_conq=runs/kaggle_b22b_king_from_b16b_s42/best_conquest.pt --output /kaggle/working/b22b_king_reg128.json",
            "python -m sim.t1_anatomy --policy checkpoint --checkpoint runs/kaggle_b22b_king_from_b15b_s42/best_conquest.pt --label B22b-king-b15b --v06-preset b1 --difficulty king --seed-start 210000 --episodes 64 --jobs 4 --json-out /kaggle/working/b22b_b15b_king_anatomy64.json",
            "python -m sim.t1_anatomy --policy checkpoint --checkpoint runs/kaggle_b22b_king_from_b16b_s42/best_conquest.pt --label B22b-king-b16b --v06-preset b1 --difficulty king --seed-start 210000 --episodes 64 --jobs 4 --json-out /kaggle/working/b22b_b16b_king_anatomy64.json",
        ),
        tar_name="vic666_b22b_king_lowrelay_wcd16_s42.tar.gz",
        tar_paths=("runs/kaggle_b22b_king_*_s42",),
        experiment=ExperimentSpec(
            experiment_id="B22b",
            parent_checkpoint="b15b_k20 (ckpt-b15) vs b16b_conq (ckpt-b16)",
            difficulty="king b1",
            hypothesis="Applying B-21b's winning low-relay walled k16 recipe (0.20->0.00, dp=-0.40) on king b1 cracks king siege FORTIFY (78.5~86.4%) and lifts king T1 conquest above both b15b_k20 and conquest teacher without PASS collapse",
            changed_variable="Parent checkpoint on king b1: b15b_k20 (Arm A) vs b16b_conq (Arm B)",
            fixed_conditions="king b1, 40u, lr=1.5e-5, dp=-0.40, relay 0.20->0.00 walled k16(size=16), seed=42, env_seed=127000000, archive-axes=0,3 bins=8",
            primary_metric="king dev(210000..210127) & reg(200000..200127) 128ep T1 conquest & fitness, S68 siege_diag FORTIFY",
            eval_seed_zone="dev(210000..210127) + reg(200000..200127) + anatomy64(210000)",
        ),
    ),
    "b23": TrackSpec(
        slug="vic666-b23-pwalls-rsiege-selfmix",
        title="vic666 b23 pwalls rsiege selfmix",
        commands=(
            "python -m eval.sync_ckpts pull --release-tag ckpt-b16 --aliases b16b_conq --dest runs/synced_ckpts",
            "python -m eval.sync_ckpts pull --release-tag ckpt-b17 --aliases b17_s1 --dest runs/synced_ckpts",
            f"python -m rl.relay {B16B_PRINCE_WALLS_COMMON} --jobs 4 --target capture_countdown --policies conquest --size 16 --seed-start 6300000 --turns-before-capture 16 --require-walled-target --min-rear-siege-dist 5 --max-seeds 1024 --output-prefix runs/b23_pwalls_tr_rsiege",
            f"python -m rl.relay {B16B_PRINCE_WALLS_COMMON} --target capture_countdown --checkpoint runs/synced_ckpts/b16b_conq.pt --checkpoint-eval-policy greedy --size 16 --seed-start 6310000 --turns-before-capture 16 --max-seeds 768 --output-prefix runs/b23_pwalls_tr_self",
            f"python -m rl.relay {B16B_PRINCE_WALLS_COMMON} --jobs 4 --target capture_countdown --policies conquest --size 32 --seed-start 5950000 --turns-before-capture 16 --require-walled-target --max-seeds 2560 --output-prefix runs/b23_pwalls_test_wcd",
            f"python -m rl.ppo {B16B_PRINCE_WALLS_COMMON} {B23_BASE_FLAGS} --relay-pool runs/b23_pwalls_tr_rsiege_k16.jsonl --relay-ratio 0.20 --relay-ratio-end 0.00 --relay-max-turns 120 --init-weights runs/synced_ckpts/b16b_conq.pt --env-seed-start 128000000 --out runs/kaggle_b23_pwalls_rsiege_only_s42",
            f"python -m rl.ppo {B16B_PRINCE_WALLS_COMMON} {B23_BASE_FLAGS} --relay-pool runs/b23_pwalls_tr_rsiege_k16.jsonl,runs/b23_pwalls_tr_self_k16.jsonl --relay-pool-weights 0.50,0.50 --relay-ratio 0.20 --relay-ratio-end 0.00 --relay-max-turns 120 --init-weights runs/synced_ckpts/b16b_conq.pt --env-seed-start 128000000 --out runs/kaggle_b23_pwalls_rsiege_self50_s42",
            "python -m rl.tactical_eval --difficulty prince --ai-capital-walls --stage k16 --max-turns 120 --min-rear-unit-dist 9 --min-rear-unit-frac 0.5 --min-rear-siege-dist 9 --pool-file runs/b23_pwalls_test_wcd_k16.jsonl --checkpoints b16b_conq=runs/synced_ckpts/b16b_conq.pt,b17_s1=runs/synced_ckpts/b17_s1.pt,b23_rsiege_only=runs/kaggle_b23_pwalls_rsiege_only_s42/best_conquest.pt,b23_self50=runs/kaggle_b23_pwalls_rsiege_self50_s42/best_conquest.pt --jobs 4 --json /kaggle/working/b23_indep_tactical32.json",
            f"python -m rl.eval_compare {B16B_PRINCE_WALLS_COMMON} --env sim --episodes 128 --seed-start 210000 --eval-policy greedy --jobs 4 --extra-checkpoints b16b_conq=runs/synced_ckpts/b16b_conq.pt,b23_rsiege_best=runs/kaggle_b23_pwalls_rsiege_only_s42/best_ppo.pt,b23_rsiege_conq=runs/kaggle_b23_pwalls_rsiege_only_s42/best_conquest.pt,b23_self50_best=runs/kaggle_b23_pwalls_rsiege_self50_s42/best_ppo.pt,b23_self50_conq=runs/kaggle_b23_pwalls_rsiege_self50_s42/best_conquest.pt --card-seeds 32 --strategy-card-policy b23_self50_conq --strategy-card-out /kaggle/working/b23_self50_dev_strategy_card.md --output /kaggle/working/b23_pwalls_dev128.json",
            f"python -m rl.eval_compare {B16B_PRINCE_WALLS_COMMON} --env sim --episodes 64 --seed-start 200000 --eval-policy greedy --jobs 4 --extra-checkpoints b16b_conq=runs/synced_ckpts/b16b_conq.pt,b23_rsiege_conq=runs/kaggle_b23_pwalls_rsiege_only_s42/best_conquest.pt,b23_self50_conq=runs/kaggle_b23_pwalls_rsiege_self50_s42/best_conquest.pt --output /kaggle/working/b23_pwalls_reg64.json",
            "python -m sim.t1_anatomy --policy checkpoint --checkpoint runs/kaggle_b23_pwalls_rsiege_only_s42/best_conquest.pt --label B23-rsiege-only --v06-preset b1 --rules-on ai_capital_walls --difficulty prince --seed-start 210000 --episodes 64 --jobs 4 --json-out /kaggle/working/b23_rsiege_only_anatomy64.json",
            "python -m sim.t1_anatomy --policy checkpoint --checkpoint runs/kaggle_b23_pwalls_rsiege_self50_s42/best_conquest.pt --label B23-rsiege-self50 --v06-preset b1 --rules-on ai_capital_walls --difficulty prince --seed-start 210000 --episodes 64 --jobs 4 --json-out /kaggle/working/b23_rsiege_self50_anatomy64.json",
            "python -m sim.t1_anatomy --pool-file runs/b23_pwalls_test_wcd_k16.jsonl --pool-max-turns 32 --policy checkpoint --checkpoint runs/kaggle_b23_pwalls_rsiege_only_s42/best_conquest.pt --label B23-rsiege-only-k16 --jobs 4 --json-out /kaggle/working/b23_rsiege_only_pool32.json",
            "python -m sim.t1_anatomy --pool-file runs/b23_pwalls_test_wcd_k16.jsonl --pool-max-turns 32 --policy checkpoint --checkpoint runs/kaggle_b23_pwalls_rsiege_self50_s42/best_conquest.pt --label B23-rsiege-self50-k16 --jobs 4 --json-out /kaggle/working/b23_rsiege_self50_pool32.json",
        ),
        tar_name="vic666_b23_pwalls_rsiege_selfmix_s42.tar.gz",
        tar_paths=("runs/kaggle_b23_pwalls_*_s42",),
        experiment=ExperimentSpec(
            experiment_id="B23",
            parent_checkpoint="b16b_conq (ckpt-b16)",
            difficulty="prince + ai_capital_walls",
            hypothesis="Mixing 50% self b16b_conq k16 relay with 50% teacher rsiege_k16 under --eval-seeds 128 preserves B-22's catapult FORTIFY breakthrough (39.0%) and indep k16 jump (62.5%) while preventing teacher-only decl collapse (25%) and PASS spike (28.5%)",
            changed_variable="Relay pool mix: 100% teacher rsiege_k16 (Arm A) vs 50% teacher rsiege_k16 + 50% self b16b_conq greedy k16 (Arm B)",
            fixed_conditions="init=b16b_conq, 40u, lr=1.5e-5, dp=-0.40, eval-seeds=128, relay 0.20->0.00, size=16, seed=42, env_seed=128000000, archive-axes=0,3 bins=8",
            primary_metric="dev(210000) 128ep T1 conquest, decl & PASS, CATAPULT/RAM open_actions.FORTIFY, S70 --pool-file indep k16(5950000)",
            eval_seed_zone="indep_k16(5950000)+pool_anatomy + dev(210000..210127) + reg(200000..200063)",
        ),
    ),
    "b23b": TrackSpec(
        slug="vic666-b23b-king-ovf-rsiege-ab",
        title="vic666 b23b king ovf rsiege ab",
        commands=(
            "python -m eval.sync_ckpts pull --release-tag ckpt-b15 --aliases b15b_k20 --dest runs/synced_ckpts",
            "python -m eval.sync_ckpts pull --release-tag ckpt-b16 --aliases b16b_conq --dest runs/synced_ckpts",
            f"python -m rl.relay {B23_KING_OVF_COMMON} --jobs 4 --target capture_countdown --policies conquest --size 12 --seed-start 6320000 --turns-before-capture 16 --require-walled-target --max-seeds 2560 --output-prefix runs/b23b_king_ovf_tr_wcd",
            f"python -m rl.relay {B23_KING_OVF_COMMON} --jobs 4 --target capture_countdown --policies conquest --size 12 --seed-start 6320000 --turns-before-capture 16 --require-walled-target --min-rear-siege-dist 5 --max-seeds 1280 --output-prefix runs/b23b_king_ovf_tr_rsiege",
            f"python -m rl.ppo {B23_KING_OVF_COMMON} {B23_BASE_FLAGS} --relay-pool runs/b23b_king_ovf_tr_wcd_k16.jsonl --relay-ratio 0.20 --relay-ratio-end 0.00 --relay-max-turns 120 --init-weights runs/synced_ckpts/b16b_conq.pt --env-seed-start 129000000 --out runs/kaggle_b23b_king_ovf_wcd12_s42",
            f"python -m rl.ppo {B23_KING_OVF_COMMON} {B23_BASE_FLAGS} --relay-pool runs/b23b_king_ovf_tr_rsiege_k16.jsonl --relay-ratio 0.20 --relay-ratio-end 0.00 --relay-max-turns 120 --init-weights runs/synced_ckpts/b16b_conq.pt --env-seed-start 129000000 --out runs/kaggle_b23b_king_ovf_rsiege12_s42",
            f"python -m rl.eval_compare {B23_KING_OVF_COMMON} --env sim --episodes 128 --seed-start 210000 --eval-policy greedy --jobs 4 --extra-checkpoints b15b_k20=runs/synced_ckpts/b15b_k20.pt,b16b_conq=runs/synced_ckpts/b16b_conq.pt,b23b_wcd12_best=runs/kaggle_b23b_king_ovf_wcd12_s42/best_ppo.pt,b23b_wcd12_conq=runs/kaggle_b23b_king_ovf_wcd12_s42/best_conquest.pt,b23b_rsiege12_best=runs/kaggle_b23b_king_ovf_rsiege12_s42/best_ppo.pt,b23b_rsiege12_conq=runs/kaggle_b23b_king_ovf_rsiege12_s42/best_conquest.pt --card-seeds 32 --strategy-card-policy b23b_rsiege12_conq --strategy-card-out /kaggle/working/b23b_king_ovf_dev_strategy_card.md --output /kaggle/working/b23b_king_ovf_dev128.json",
            f"python -m rl.eval_compare {B23_KING_OVF_COMMON} --env sim --episodes 128 --seed-start 200000 --eval-policy greedy --jobs 4 --extra-checkpoints b15b_k20=runs/synced_ckpts/b15b_k20.pt,b16b_conq=runs/synced_ckpts/b16b_conq.pt,b23b_wcd12_conq=runs/kaggle_b23b_king_ovf_wcd12_s42/best_conquest.pt,b23b_rsiege12_conq=runs/kaggle_b23b_king_ovf_rsiege12_s42/best_conquest.pt --output /kaggle/working/b23b_king_ovf_reg128.json",
            "python -m sim.t1_anatomy --policy checkpoint --checkpoint runs/kaggle_b23b_king_ovf_wcd12_s42/best_conquest.pt --label B23b-king-ovf-wcd12 --v06-preset b1 --rules-on ai_capital_wall_overflow_cap --difficulty king --seed-start 210000 --episodes 64 --jobs 4 --json-out /kaggle/working/b23b_wcd12_king_anatomy64.json",
            "python -m sim.t1_anatomy --policy checkpoint --checkpoint runs/kaggle_b23b_king_ovf_rsiege12_s42/best_conquest.pt --label B23b-king-ovf-rsiege12 --v06-preset b1 --rules-on ai_capital_wall_overflow_cap --difficulty king --seed-start 210000 --episodes 64 --jobs 4 --json-out /kaggle/working/b23b_rsiege12_king_anatomy64.json",
        ),
        tar_name="vic666_b23b_king_ovf_rsiege_s42.tar.gz",
        tar_paths=("runs/kaggle_b23b_king_ovf_*_s42",),
        experiment=ExperimentSpec(
            experiment_id="B23b",
            parent_checkpoint="b16b_conq (ckpt-b16)",
            difficulty="king b1 + ai_capital_wall_overflow_cap",
            hypothesis="Under S70-recommended ai_capital_wall_overflow_cap=ON (0 one-turn walls) and --eval-seeds 128 from king best parent b16b_conq, adding A69/A70 --min-rear-siege-dist 5 improves king catapult march and lifts dev128 & reg128 T1 conquest over standard wcd12",
            changed_variable="Walled k16 relay filter on king overflow_cap=ON: standard wcd12 (Arm A) vs A69/A70 --min-rear-siege-dist 5 rsiege12 (Arm B)",
            fixed_conditions="king b1 + wall_overflow_cap, init=b16b_conq, 40u, lr=1.5e-5, dp=-0.40, eval-seeds=128, relay 0.20->0.00, size=12, seed=42, env_seed=129000000, archive-axes=0,3 bins=8",
            primary_metric="king overflow_cap=ON dev(210000) & reg(200000) 128ep T1 conquest & fitness, S68 siege_diag FORTIFY",
            eval_seed_zone="dev(210000..210127) + reg(200000..200127) + anatomy64(210000)",
        ),
    ),
    "b24": TrackSpec(
        slug="vic666-b24-pwalls-shaping-ab",
        title="vic666 b24 pwalls shaping ab",
        commands=(
            "python -m eval.sync_ckpts pull --release-tag ckpt-b16 --aliases b16b_conq --dest runs/synced_ckpts",
            "python -m eval.sync_ckpts pull --release-tag ckpt-b17 --aliases b17_s1 --dest runs/synced_ckpts",
            f"python -m rl.relay {B16B_PRINCE_WALLS_COMMON} --jobs 4 --target capture_countdown --policies conquest --size 16 --seed-start 6400000 --turns-before-capture 16 --require-walled-target --min-rear-siege-dist 5 --max-seeds 1024 --output-prefix runs/b24_pwalls_tr_rsiege",
            f"python -m rl.relay {B16B_PRINCE_WALLS_COMMON} --jobs 4 --target capture_countdown --checkpoint runs/synced_ckpts/b16b_conq.pt --checkpoint-eval-policy greedy --size 16 --seed-start 6410000 --turns-before-capture 16 --max-seeds 768 --output-prefix runs/b24_pwalls_tr_self",
            f"python -m rl.relay {B16B_PRINCE_WALLS_COMMON} --jobs 4 --target capture_countdown --policies conquest --size 32 --seed-start 5950000 --turns-before-capture 16 --require-walled-target --max-seeds 2560 --output-prefix runs/b24_pwalls_test_wcd",
            f"python -m rl.ppo {B16B_PRINCE_WALLS_COMMON} {B23_BASE_FLAGS} --relay-pool runs/b24_pwalls_tr_rsiege_k16.jsonl,runs/b24_pwalls_tr_self_k16.jsonl --relay-pool-weights 0.50,0.50 --relay-ratio 0.20 --relay-ratio-end 0.00 --relay-max-turns 120 --init-weights runs/synced_ckpts/b16b_conq.pt --env-seed-start 130000000 --out runs/kaggle_b24_pwalls_s005_s42",
            f"python -m rl.ppo {B16B_PRINCE_WALLS_COMMON} {B24_NO_SHAPING_FLAGS} --relay-pool runs/b24_pwalls_tr_rsiege_k16.jsonl,runs/b24_pwalls_tr_self_k16.jsonl --relay-pool-weights 0.50,0.50 --relay-ratio 0.20 --relay-ratio-end 0.00 --relay-max-turns 120 --init-weights runs/synced_ckpts/b16b_conq.pt --env-seed-start 130000000 --out runs/kaggle_b24_pwalls_s000_s42",
            "python -m rl.tactical_eval --difficulty prince --ai-capital-walls --stage k16 --max-turns 120 --min-rear-unit-dist 9 --min-rear-unit-frac 0.5 --min-rear-siege-dist 9 --pool-file runs/b24_pwalls_test_wcd_k16.jsonl --checkpoints b16b_conq=runs/synced_ckpts/b16b_conq.pt,b17_s1=runs/synced_ckpts/b17_s1.pt,b24_s005=runs/kaggle_b24_pwalls_s005_s42/best_conquest.pt,b24_s000=runs/kaggle_b24_pwalls_s000_s42/best_conquest.pt --jobs 4 --json /kaggle/working/b24_indep_tactical32.json",
            f"python -m rl.eval_compare {B16B_PRINCE_WALLS_COMMON} --env sim --episodes 128 --seed-start 210000 --eval-policy greedy --jobs 4 --extra-checkpoints b16b_conq=runs/synced_ckpts/b16b_conq.pt,b24_s005_best=runs/kaggle_b24_pwalls_s005_s42/best_ppo.pt,b24_s005_conq=runs/kaggle_b24_pwalls_s005_s42/best_conquest.pt,b24_s000_best=runs/kaggle_b24_pwalls_s000_s42/best_ppo.pt,b24_s000_conq=runs/kaggle_b24_pwalls_s000_s42/best_conquest.pt --card-seeds 32 --strategy-card-policy b24_s000_conq --strategy-card-out /kaggle/working/b24_s000_dev_strategy_card.md --output /kaggle/working/b24_pwalls_dev128.json",
            f"python -m rl.eval_compare {B16B_PRINCE_WALLS_COMMON} --env sim --episodes 64 --seed-start 200000 --eval-policy greedy --jobs 4 --extra-checkpoints b16b_conq=runs/synced_ckpts/b16b_conq.pt,b24_s005_conq=runs/kaggle_b24_pwalls_s005_s42/best_conquest.pt,b24_s000_conq=runs/kaggle_b24_pwalls_s000_s42/best_conquest.pt --output /kaggle/working/b24_pwalls_reg64.json",
            "python -m sim.t1_anatomy --policy checkpoint --checkpoint runs/kaggle_b24_pwalls_s005_s42/best_conquest.pt --label B24-s005 --v06-preset b1 --rules-on ai_capital_walls --difficulty prince --seed-start 210000 --episodes 64 --jobs 4 --json-out /kaggle/working/b24_s005_anatomy64.json",
            "python -m sim.t1_anatomy --policy checkpoint --checkpoint runs/kaggle_b24_pwalls_s000_s42/best_conquest.pt --label B24-s000 --v06-preset b1 --rules-on ai_capital_walls --difficulty prince --seed-start 210000 --episodes 64 --jobs 4 --json-out /kaggle/working/b24_s000_anatomy64.json",
            "python -m sim.t1_anatomy --pool-file runs/b24_pwalls_test_wcd_k16.jsonl --pool-max-turns 32 --policy checkpoint --checkpoint runs/kaggle_b24_pwalls_s005_s42/best_conquest.pt --label B24-s005-k16 --jobs 4 --json-out /kaggle/working/b24_s005_pool32.json",
            "python -m sim.t1_anatomy --pool-file runs/b24_pwalls_test_wcd_k16.jsonl --pool-max-turns 32 --policy checkpoint --checkpoint runs/kaggle_b24_pwalls_s000_s42/best_conquest.pt --label B24-s000-k16 --jobs 4 --json-out /kaggle/working/b24_s000_pool32.json",
        ),
        tar_name="vic666_b24_pwalls_shaping_ab_s42.tar.gz",
        tar_paths=("runs/kaggle_b24_pwalls_*_s42",),
        experiment=ExperimentSpec(
            experiment_id="B24",
            parent_checkpoint="b16b_conq (ckpt-b16)",
            difficulty="prince + ai_capital_walls",
            hypothesis="Disabling legacy shaping (coef 0.05->0.0) removes S71's 3.6x non-attack phantom shaping noise (2.956 vs 0.820), halting PASS/decl collapse and lifting dev128 & reg64 conquest under 50:50 rsiege+self mix",
            changed_variable="shaping_coef: 0.05 legacy obs_min (Arm A) vs 0.0 pure sparse terminal reward (Arm B)",
            fixed_conditions="init=b16b_conq, 40u, lr=1.5e-5, dp=-0.40, eval-seeds=128, relay 0.20->0.00 (50% rsiege16 + 50% self16 via A71 --jobs 4), seed=42, env_seed=130000000, archive-axes=0,3 bins=8",
            primary_metric="dev(210000) 128ep T1 conquest, fitness, decl & PASS, CATAPULT FORTIFY, S70 --pool-file",
            eval_seed_zone="indep_k16(5950000)+pool_anatomy + dev(210000..210127) + reg(200000..200063)",
        ),
    ),
    "b24b": TrackSpec(
        slug="vic666-b24b-king-ovf-selfmix-shaping",
        title="vic666 b24b king ovf selfmix shaping",
        commands=(
            "python -m eval.sync_ckpts pull --release-tag ckpt-b15 --aliases b15b_k20 --dest runs/synced_ckpts",
            "python -m eval.sync_ckpts pull --release-tag ckpt-b16 --aliases b16b_conq --dest runs/synced_ckpts",
            f"python -m rl.relay {B23_KING_OVF_COMMON} --jobs 4 --target capture_countdown --policies conquest --size 8 --seed-start 6420000 --turns-before-capture 16 --require-walled-target --min-rear-siege-dist 5 --max-seeds 640 --output-prefix runs/b24b_king_ovf_tr_rsiege",
            f"python -m rl.relay {B23_KING_OVF_COMMON} --jobs 4 --target capture_countdown --checkpoint runs/synced_ckpts/b16b_conq.pt --checkpoint-eval-policy greedy --size 8 --seed-start 6430000 --turns-before-capture 16 --max-seeds 640 --output-prefix runs/b24b_king_ovf_tr_self",
            f"python -m rl.ppo {B23_KING_OVF_COMMON} {B23_BASE_FLAGS} --relay-pool runs/b24b_king_ovf_tr_rsiege_k16.jsonl,runs/b24b_king_ovf_tr_self_k16.jsonl --relay-pool-weights 0.50,0.50 --relay-ratio 0.20 --relay-ratio-end 0.00 --relay-max-turns 120 --init-weights runs/synced_ckpts/b16b_conq.pt --env-seed-start 131000000 --out runs/kaggle_b24b_king_ovf_s005_s42",
            f"python -m rl.ppo {B23_KING_OVF_COMMON} {B24_NO_SHAPING_FLAGS} --relay-pool runs/b24b_king_ovf_tr_rsiege_k16.jsonl,runs/b24b_king_ovf_tr_self_k16.jsonl --relay-pool-weights 0.50,0.50 --relay-ratio 0.20 --relay-ratio-end 0.00 --relay-max-turns 120 --init-weights runs/synced_ckpts/b16b_conq.pt --env-seed-start 131000000 --out runs/kaggle_b24b_king_ovf_s000_s42",
            f"python -m rl.eval_compare {B23_KING_OVF_COMMON} --env sim --episodes 128 --seed-start 210000 --eval-policy greedy --jobs 4 --extra-checkpoints b15b_k20=runs/synced_ckpts/b15b_k20.pt,b16b_conq=runs/synced_ckpts/b16b_conq.pt,b24b_s005_best=runs/kaggle_b24b_king_ovf_s005_s42/best_ppo.pt,b24b_s005_conq=runs/kaggle_b24b_king_ovf_s005_s42/best_conquest.pt,b24b_s000_best=runs/kaggle_b24b_king_ovf_s000_s42/best_ppo.pt,b24b_s000_conq=runs/kaggle_b24b_king_ovf_s000_s42/best_conquest.pt --card-seeds 32 --strategy-card-policy b24b_s000_conq --strategy-card-out /kaggle/working/b24b_king_ovf_s000_strategy_card.md --output /kaggle/working/b24b_king_ovf_dev128.json",
            f"python -m rl.eval_compare {B23_KING_OVF_COMMON} --env sim --episodes 128 --seed-start 200000 --eval-policy greedy --jobs 4 --extra-checkpoints b15b_k20=runs/synced_ckpts/b15b_k20.pt,b16b_conq=runs/synced_ckpts/b16b_conq.pt,b24b_s005_conq=runs/kaggle_b24b_king_ovf_s005_s42/best_conquest.pt,b24b_s000_conq=runs/kaggle_b24b_king_ovf_s000_s42/best_conquest.pt --output /kaggle/working/b24b_king_ovf_reg128.json",
            "python -m sim.t1_anatomy --policy checkpoint --checkpoint runs/kaggle_b24b_king_ovf_s005_s42/best_conquest.pt --label B24b-king-s005 --v06-preset b1 --rules-on ai_capital_wall_overflow_cap --difficulty king --seed-start 210000 --episodes 64 --jobs 4 --json-out /kaggle/working/b24b_s005_king_anatomy64.json",
            "python -m sim.t1_anatomy --policy checkpoint --checkpoint runs/kaggle_b24b_king_ovf_s000_s42/best_conquest.pt --label B24b-king-s000 --v06-preset b1 --rules-on ai_capital_wall_overflow_cap --difficulty king --seed-start 210000 --episodes 64 --jobs 4 --json-out /kaggle/working/b24b_s000_king_anatomy64.json",
        ),
        tar_name="vic666_b24b_king_ovf_selfmix_shaping_s42.tar.gz",
        tar_paths=("runs/kaggle_b24b_king_ovf_*_s42",),
        experiment=ExperimentSpec(
            experiment_id="B24b",
            parent_checkpoint="b16b_conq (ckpt-b16)",
            difficulty="king b1 + ai_capital_wall_overflow_cap",
            hypothesis="Combining A71's recommended king 50:50 mix (8 rsiege + 8 self via --jobs 4) with --shaping-coef 0.0 stops B-23b's PASS/decl collapse and lifts king overflow_cap=ON dev128 & reg128 above b15b_k20 and b16b_conq",
            changed_variable="shaping_coef: 0.05 legacy obs_min (Arm A) vs 0.0 pure sparse terminal reward (Arm B) on king overflow_cap=ON 50:50 mix",
            fixed_conditions="king b1 + wall_overflow_cap, init=b16b_conq, 40u, lr=1.5e-5, dp=-0.40, eval-seeds=128, relay 0.20->0.00 (50% rsiege8 + 50% self8 via A71 --jobs 4), seed=42, env_seed=131000000, archive-axes=0,3 bins=8",
            primary_metric="king overflow_cap=ON dev(210000) & reg(200000) 128ep T1 conquest, fitness, decl & PASS",
            eval_seed_zone="dev(210000..210127) + reg(200000..200127) + anatomy64(210000)",
        ),
    ),
    "b1-eval": TrackSpec(
        slug="vic666-b1-v06b5-eval",
        title="vic666 B1 v06b5 eval",
        commands=(
            (
                "python -m eval.sync_ckpts kaggle-eval --stage medieval --max-turns 120 --difficulty prince "
                "--obs-cities-columns 20 --continue-after-capital --victory-capitals 1 "
                "--timeout-reward-mode yield_gap --conquest-edge-fixes --rome-capture-effects "
                "--peace-treaty --loyalty --amenities --war-weariness "
                "--seed-start 276000 --episodes 200 --eval-policy greedy --jobs 4 "
                "--output /kaggle/working/ab_v06b5_k1_s276000.json"
            ),
        ),
    ),
}


def find_kaggle_cli() -> str | None:
    """Locate `kaggle` executable, preferring the active Python environment's Scripts/bin."""
    exe_name = "kaggle.exe" if os.name == "nt" else "kaggle"
    venv_candidate = Path(sys.executable).resolve().parent / exe_name
    if venv_candidate.is_file():
        return str(venv_candidate)
    return shutil.which("kaggle")


def has_kaggle_credentials(home_dir: Path | None = None) -> tuple[bool, str]:
    """Detect whether Kaggle credentials exist without exposing secret values."""
    if os.environ.get("KAGGLE_API_TOKEN"):
        return True, "env:KAGGLE_API_TOKEN"
    if os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"):
        return True, "env:KAGGLE_USERNAME+KAGGLE_KEY"
    cfg_dir = Path(
        os.environ.get("KAGGLE_CONFIG_DIR") or ((home_dir or Path.home()) / ".kaggle")
    )
    if (cfg_dir / "kaggle.json").is_file():
        return True, "file:kaggle.json"
    if (cfg_dir / "access_token").is_file():
        return True, "file:access_token"
    return False, "missing"


def resolve_kaggle_username(
    explicit_username: str | None = None,
    *,
    home_dir: Path | None = None,
    kaggle_bin: str | None = None,
) -> str:
    """Resolve Kaggle username from flag, env, `~/.kaggle/kaggle.json`, or `kaggle config view`."""
    candidates: list[str] = []
    if explicit_username:
        candidates.append(explicit_username.strip())
    env_user = os.environ.get("KAGGLE_USERNAME", "").strip()
    if env_user:
        candidates.append(env_user)

    cfg_dir = Path(
        os.environ.get("KAGGLE_CONFIG_DIR") or ((home_dir or Path.home()) / ".kaggle")
    )
    kjson = cfg_dir / "kaggle.json"
    if kjson.is_file():
        try:
            raw = json.loads(kjson.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and raw.get("username"):
                candidates.append(str(raw["username"]).strip())
        except (OSError, json.JSONDecodeError):
            pass

    if not candidates and kaggle_bin:
        proc = subprocess.run(
            [kaggle_bin, "config", "view"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        m = re.search(r"username:\s*([A-Za-z0-9_-]+)", proc.stdout or "")
        if m and m.group(1).lower() not in ("none", "null"):
            candidates.append(m.group(1))

    for user in candidates:
        if USERNAME_RE.match(user):
            return user

    raise ValueError(
        "Could not resolve Kaggle username. Place kaggle.json in ~/.kaggle/kaggle.json "
        "or pass --username <kaggle_id> / set KAGGLE_USERNAME."
    )


def validate_slug(slug: str) -> str:
    norm = slug.strip().lower().replace("_", "-")
    if not SLUG_RE.match(norm):
        raise ValueError(
            f"Invalid kernel slug {slug!r}: expected 3..50 chars of [a-z0-9-]"
        )
    return norm


def build_kernel_script(
    *,
    repo: str,
    git_ref: str,
    commands: tuple[str, ...],
    tar_name: str | None = None,
    tar_paths: tuple[str, ...] = (),
) -> str:
    """Generate pure-Python `/kaggle/working` runner script (no IPython magic required)."""
    if not commands:
        raise ValueError("At least one command is required to build a Kaggle script")
    repo_url = f"https://github.com/{repo}.git"
    cmds_json = json.dumps(list(commands), indent=2)
    tar_paths_json = json.dumps(list(tar_paths))
    tar_name_json = json.dumps(tar_name)
    return f'''"""Auto-generated Kaggle batch runner for {repo}@{git_ref}."""

from __future__ import annotations

import glob
import json
import os
import shlex
import subprocess
import sys
import tarfile
import time
from pathlib import Path

WORK_ROOT = Path("/kaggle/working")
REPO_DIR = Path("/tmp/vic666reg")
REPO_URL = {repo_url!r}
GIT_REF = {git_ref!r}
COMMANDS = {cmds_json}
TAR_NAME = {tar_name_json}
TAR_GLOBS = {tar_paths_json}


def run(cmd: list[str], *, cwd: Path | None = None) -> None:
    t0 = time.time()
    print(f"[RUN] {{' '.join(cmd)}}", flush=True)
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=True)
    print(f"[DONE {{time.time() - t0:.1f}}s] {{cmd[0]}}", flush=True)


def pack_outputs() -> None:
    if not (TAR_NAME and TAR_GLOBS):
        return
    out_tar = WORK_ROOT / TAR_NAME
    matched: list[Path] = []
    for pattern in TAR_GLOBS:
        for hit in sorted(glob.glob(str(REPO_DIR / pattern))):
            matched.append(Path(hit))
    if not matched:
        print(f"[PACK SKIP] no paths matched {{TAR_GLOBS}}", flush=True)
        return
    with tarfile.open(out_tar, mode="w:gz") as tf:
        for item in matched:
            arcname = item.relative_to(REPO_DIR).as_posix()
            tf.add(item, arcname=arcname)
    size_mb = out_tar.stat().st_size / (1024 * 1024)
    print(f"[PACKED] {{out_tar}} ({{size_mb:.2f}} MiB, roots={{len(matched)}})", flush=True)


def main() -> None:
    if not (REPO_DIR / ".git").exists():
        run(["git", "clone", REPO_URL, str(REPO_DIR)])
    else:
        run(["git", "-C", str(REPO_DIR), "fetch", "origin"], cwd=REPO_DIR)
    run(["git", "-C", str(REPO_DIR), "checkout", GIT_REF], cwd=REPO_DIR)
    if GIT_REF == "main":
        run(["git", "-C", str(REPO_DIR), "pull", "--ff-only", "origin", "main"], cwd=REPO_DIR)
    run([sys.executable, "-m", "pip", "install", "-q", "gymnasium", "numpy", "psutil", "pytest", "ruff"])
    resolved_sha = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=str(REPO_DIR), text=True
    ).strip()
    print(f"[GIT SHA] requested={{GIT_REF}} resolved={{resolved_sha}}", flush=True)
    (WORK_ROOT / "run_meta.json").write_text(
        json.dumps(
            {{"repo_url": REPO_URL, "requested_git_ref": GIT_REF, "resolved_git_sha": resolved_sha}},
            indent=2,
        )
        + "\\n",
        encoding="utf-8",
    )
    run(["git", "log", "-n", "1", "--oneline"], cwd=REPO_DIR)

    try:
        for raw_cmd in COMMANDS:
            parts = shlex.split(raw_cmd)
            if parts and parts[0] == "python":
                parts[0] = sys.executable
            run(parts, cwd=REPO_DIR)
    finally:
        pack_outputs()


if __name__ == "__main__":
    main()
'''


def stage_kernel_job(
    job_root: Path,
    *,
    username: str,
    slug: str,
    title: str,
    repo: str,
    git_ref: str,
    commands: tuple[str, ...],
    enable_gpu: bool = False,
    is_private: bool = True,
    tar_name: str | None = None,
    tar_paths: tuple[str, ...] = (),
) -> Path:
    """Write `kernel-metadata.json` and `script.py` under `job_root / slug`."""
    clean_slug = validate_slug(slug)
    if not USERNAME_RE.match(username):
        raise ValueError(f"Invalid Kaggle username: {username!r}")
    job_dir = job_root / clean_slug
    job_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "id": f"{username}/{clean_slug}",
        "title": title.strip() or clean_slug.replace("-", " "),
        "code_file": "script.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": bool(is_private),
        "enable_gpu": bool(enable_gpu),
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    (job_dir / "kernel-metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (job_dir / "script.py").write_text(
        build_kernel_script(
            repo=repo,
            git_ref=git_ref,
            commands=commands,
            tar_name=tar_name,
            tar_paths=tar_paths,
        ),
        encoding="utf-8",
    )
    return job_dir


def parse_kernel_status(output: str) -> str:
    """Extract normalized state (`queued`|`running`|`complete`|`error`|`cancelled`|`unknown`)."""
    lower = output.lower()
    m = re.search(r'status\s+["\']?([a-z0-9_.]+)["\']?', lower)
    token = m.group(1) if m else lower
    if "complete" in token:
        return "complete"
    if "error" in token or "fail" in token:
        return "error"
    if "cancel" in token:
        return "cancelled"
    if "run" in token:
        return "running"
    if "queue" in token:
        return "queued"
    return "unknown"


def extract_safe_tar_summaries(tar_path: Path) -> list[dict[str, Any]]:
    """Read public scalar metrics from `*/train.jsonl` inside a Kaggle `.tar.gz` without extracting raw logs."""
    if not tar_path.is_file():
        raise FileNotFoundError(f"Archive not found: {tar_path}")
    summaries: list[dict[str, Any]] = []
    with tarfile.open(tar_path, mode="r:*") as tf:
        for member in tf.getmembers():
            if not member.isfile() or member.issym() or member.islnk():
                continue
            norm = member.name.replace("\\", "/")
            parts = [p for p in norm.split("/") if p not in ("", ".")]
            if not parts or ".." in parts or parts[-1] != "train.jsonl":
                continue
            if member.size <= 0 or member.size > 32 * 1024 * 1024:
                continue
            fobj = tf.extractfile(member)
            if fobj is None:
                continue
            run_dir = parts[-2] if len(parts) >= 2 else "root"
            rows = 0
            last_row: dict[str, Any] = {}
            best_fit: float | None = None
            with fobj:
                for raw_line in fobj:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line:
                        continue
                    try:
                        parsed = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(parsed, dict):
                        rows += 1
                        last_row = parsed
                        val = parsed.get("best_ppo_fitness")
                        if isinstance(val, (int, float)):
                            fval = float(val)
                            if best_fit is None or fval > best_fit:
                                best_fit = fval
            entry: dict[str, Any] = {"run_dir": run_dir, "logged_updates": rows}
            for key in SUMMARY_SCALAR_KEYS:
                if key in last_row and isinstance(
                    last_row[key], (int, float, str, bool)
                ):
                    entry[key] = last_row[key]
            if best_fit is not None and "best_ppo_fitness" not in entry:
                entry["best_ppo_fitness"] = best_fit
            summaries.append(entry)
    return summaries


def extract_diverse_elites_from_tar(
    tar_path: Path,
    ckpt_dest: Path,
    *,
    existing_hashes: set[str],
    fitness_margin: float = 0.15,
    overwrite: bool = True,
) -> list[dict[str, Any]]:
    """P1-4 (H75): Extract at most one non-duplicate high-BD-divergence elite per run from archive.json."""
    if not tar_path.is_file():
        return []
    extracted: list[dict[str, Any]] = []
    with tarfile.open(tar_path, mode="r:*") as tf:
        members = {
            m.name.replace("\\", "/").lstrip("./"): m
            for m in tf.getmembers()
            if m.isfile() and not m.issym() and not m.islnk()
        }
        for norm_name, member in members.items():
            parts = [p for p in norm_name.split("/") if p not in ("", ".")]
            if not parts or ".." in parts or parts[-1] != "archive.json":
                continue
            if member.size <= 0 or member.size > 16 * 1024 * 1024:
                continue
            fobj = tf.extractfile(member)
            if fobj is None:
                continue
            try:
                data = json.loads(fobj.read().decode("utf-8", errors="replace"))
            except json.JSONDecodeError:
                continue
            elites = data.get("elites") if isinstance(data, dict) else None
            if not isinstance(elites, list) or len(elites) < 2:
                continue
            valid = [
                e
                for e in elites
                if isinstance(e, dict)
                and isinstance(e.get("fitness"), (int, float))
                and isinstance(e.get("descriptor"), list)
                and len(e["descriptor"]) == 4
                and isinstance(e.get("checkpoint"), str)
            ]
            if len(valid) < 2:
                continue
            best_elite = max(valid, key=lambda e: float(e["fitness"]))
            best_fit = float(best_elite["fitness"])
            best_bd = [float(x) for x in best_elite["descriptor"]]
            run_dir = parts[-2] if len(parts) >= 2 else "root"
            run_prefix = "/".join(parts[:-1])

            candidates: list[tuple[float, float, dict[str, Any], tarfile.TarInfo]] = []
            for e in valid:
                fit = float(e["fitness"])
                if fit < best_fit - fitness_margin:
                    continue
                bd = [float(x) for x in e["descriptor"]]
                l2 = math.sqrt(
                    sum((a - b) ** 2 for a, b in zip(bd, best_bd, strict=True))
                )
                if l2 <= 1e-6:
                    continue
                raw_ckpt = str(e["checkpoint"]).replace("\\", "/").lstrip("./")
                ckpt_member = members.get(raw_ckpt)
                if ckpt_member is None:
                    rel_candidate = f"{run_prefix}/{Path(raw_ckpt).name}"
                    ckpt_member = members.get(rel_candidate)
                if ckpt_member is None:
                    for m_name, m_obj in members.items():
                        if m_name.startswith(f"{run_prefix}/") and m_name.endswith(
                            f"/{Path(raw_ckpt).name}"
                        ):
                            ckpt_member = m_obj
                            break
                if ckpt_member is not None and ckpt_member.size > 0:
                    candidates.append((l2, fit, e, ckpt_member))

            candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
            for l2, fit, elite, ckpt_member in candidates:
                cf = tf.extractfile(ckpt_member)
                if cf is None:
                    continue
                payload_bytes = cf.read()
                digest = hashlib.sha256(payload_bytes).hexdigest()
                if digest in existing_hashes:
                    continue
                out_path = ckpt_dest / run_dir / "best_diverse.pt"
                out_path.parent.mkdir(parents=True, exist_ok=True)
                if out_path.exists() and not overwrite:
                    break
                out_path.write_bytes(payload_bytes)
                existing_hashes.add(digest)
                extracted.append(
                    {
                        "alias": f"{run_dir[:40]}_diverse",
                        "file": out_path.name,
                        "run_dir": run_dir,
                        "size_bytes": len(payload_bytes),
                        "sha256": digest,
                        "fitness": fit,
                        "bd_l2_from_best": round(l2, 4),
                        "descriptor": [round(float(x), 4) for x in elite["descriptor"]],
                    }
                )
                break
    return extracted


def format_experiment_table(track_names: list[str] | None = None) -> str:
    """P2-1 (H75): Render declarative ExperimentSpec metadata for tracks as a Markdown table."""
    names = track_names or [
        k for k, spec in BUILTIN_TRACKS.items() if spec.experiment is not None
    ]
    lines = [
        "| 실험 ID | 부모 체크포인트 | 난이도 | 변경 변수 | 고정 조건 | 주 지표 | 평가 시드 구획 |",
        "|---|---|---|---|---|---|---|",
    ]
    for name in names:
        spec = BUILTIN_TRACKS.get(name)
        if spec is None or spec.experiment is None:
            continue
        e = spec.experiment
        lines.append(
            f"| `{e.experiment_id}` (`{name}`) | `{e.parent_checkpoint}` | {e.difficulty} "
            f"| {e.changed_variable} | {e.fixed_conditions} | {e.primary_metric} | `{e.eval_seed_zone}` |"
        )
    return "\n".join(lines)


def process_downloaded_outputs(
    out_dir: Path,
    *,
    ckpt_dest: Path,
    keep_tar: bool = False,
    overwrite_ckpts: bool = True,
) -> dict[str, Any]:
    """Extract `.pt` checkpoints + sanitized run summaries from `.tar.gz` outputs and remove archives."""
    archives = sorted(out_dir.glob("*.tar.gz"))
    all_ckpts: list[tuple[str, Path]] = []
    all_diverse: list[dict[str, Any]] = []
    all_summaries: list[dict[str, Any]] = []
    removed_archives: list[str] = []

    for tar_path in archives:
        all_summaries.extend(extract_safe_tar_summaries(tar_path))
        seen_hashes: set[str] = set()
        try:
            extracted = sync_ckpts.import_tar_checkpoints(
                tar_path,
                ckpt_dest,
                checkpoint_names=("best_ppo.pt", "best_conquest.pt"),
                overwrite=overwrite_ckpts,
            )
            for alias, path in extracted:
                norm_alias = (
                    f"{alias[:43]}_conq" if path.name == "best_conquest.pt" else alias
                )
                all_ckpts.append((norm_alias, path))
                seen_hashes.add(sync_ckpts.sha256_file(path))
        except ValueError as exc:
            if "No matching checkpoints" not in str(exc):
                raise
        all_diverse.extend(
            extract_diverse_elites_from_tar(
                tar_path,
                ckpt_dest,
                existing_hashes=seen_hashes,
                overwrite=overwrite_ckpts,
            )
        )
        if not keep_tar:
            tar_path.unlink(missing_ok=True)
            removed_archives.append(tar_path.name)

    stray_clone = out_dir / "vic666reg"
    if stray_clone.is_dir():
        shutil.rmtree(stray_clone, ignore_errors=True)

    run_meta_path = out_dir / "run_meta.json"
    run_meta: dict[str, Any] = {}
    if run_meta_path.is_file():
        try:
            loaded_meta = json.loads(run_meta_path.read_text(encoding="utf-8"))
            if isinstance(loaded_meta, dict):
                run_meta = {
                    k: v
                    for k, v in loaded_meta.items()
                    if k in ("requested_git_ref", "resolved_git_sha")
                    and isinstance(v, str)
                }
        except json.JSONDecodeError:
            run_meta = {}

    report_files = sorted(
        p.name
        for p in out_dir.iterdir()
        if p.is_file()
        and p.suffix.lower() in (".json", ".md", ".log")
        and p.name != "summary.json"
    )
    summary_payload = {
        "run_meta": run_meta,
        "checkpoints": [
            {
                "alias": alias,
                "file": path.name,
                "run_dir": path.parent.name,
                "size_bytes": path.stat().st_size,
                "sha256": sync_ckpts.sha256_file(path),
            }
            for alias, path in all_ckpts
        ],
        "diverse_elites": all_diverse,
        "runs": all_summaries,
        "report_files": report_files,
        "removed_archives": removed_archives,
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return summary_payload


def format_summary_markdown(kernel_ref: str, summary: dict[str, Any]) -> str:
    lines = [f"### Kaggle 회수 요약 (`{kernel_ref}`)"]
    run_meta = summary.get("run_meta") or {}
    if run_meta.get("resolved_git_sha"):
        lines.append(
            f"- 실행 커밋 SHA: `{run_meta['resolved_git_sha'][:12]}` "
            f"(요청 `{run_meta.get('requested_git_ref', '-')}`)"
        )
    runs = summary.get("runs") or []
    if runs:
        lines.extend(
            [
                "",
                "| 실행 디렉터리 | 업데이트 수 | `best_iteration` | `best_ppo_fitness` | 비고 |",
                "|---|---:|---:|---:|---|",
            ]
        )
        for r in runs:
            diag_bits = []
            if isinstance(r.get("eval_pass_rate"), (int, float)):
                diag_bits.append(f"pass={r['eval_pass_rate']:.2f}")
            if isinstance(r.get("eval_declare_war_rate"), (int, float)):
                diag_bits.append(f"decl={r['eval_declare_war_rate']:.2f}")
            diag_suffix = f", {', '.join(diag_bits)}" if diag_bits else ""
            lines.append(
                f"| `{r.get('run_dir', '-')}` | {r.get('logged_updates', 0)} "
                f"| {r.get('best_iteration', '-')} | {r.get('best_ppo_fitness', '-')} "
                f"| `arch={r.get('arch', '-')}`, `u={r.get('obs_units_columns', 16)}/c={r.get('obs_cities_columns', 16)}`{diag_suffix} |"
            )
    ckpts = summary.get("checkpoints") or []
    if ckpts:
        lines.append("")
        lines.append(
            "- 추출된 체크포인트: "
            + ", ".join(
                f"`{c['alias']}` (`{c['sha256'][:10]}`, {c['size_bytes'] / (1024 * 1024):.2f} MiB)"
                for c in ckpts
            )
        )
    diverse = summary.get("diverse_elites") or []
    if diverse:
        lines.append(
            "- 추출된 다양성 엘리트 (`P1-4`): "
            + ", ".join(
                f"`{d['alias']}` (fit={d['fitness']:.3f}, L2={d['bd_l2_from_best']:.3f}, `{d['sha256'][:10]}`)"
                for d in diverse
            )
        )
    if summary.get("removed_archives"):
        lines.append(
            "- 자동 정리된 대용량 압축파일: "
            + ", ".join(f"`{name}`" for name in summary["removed_archives"])
        )
    return "\n".join(lines)


def _resolve_track_and_commands(
    args: argparse.Namespace,
) -> tuple[str, str, tuple[str, ...], str | None, tuple[str, ...]]:
    track_name = getattr(args, "track", None)
    custom_cmds = tuple(getattr(args, "cmd", None) or ())
    if track_name and track_name != "custom":
        spec = BUILTIN_TRACKS[track_name]
        slug = validate_slug(args.slug or spec.slug)
        title = args.title or spec.title
        cmds = custom_cmds if custom_cmds else spec.commands
        tar_name = args.tar_name or spec.tar_name
        tar_paths = tuple(args.tar_glob or ()) or spec.tar_paths
        return slug, title, cmds, tar_name, tar_paths

    if not args.slug:
        raise ValueError(
            "--slug is required when --track custom (or no --track) is used"
        )
    if not custom_cmds:
        raise ValueError("Provide at least one --cmd '...' when using custom track")
    slug = validate_slug(args.slug)
    title = args.title or slug.replace("-", " ")
    return slug, title, custom_cmds, args.tar_name, tuple(args.tar_glob or ())


def _run_kaggle(kaggle_bin: str, args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [kaggle_bin, *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )


def cmd_doctor(args: argparse.Namespace) -> int:
    kaggle_bin = find_kaggle_cli()
    has_creds, cred_src = has_kaggle_credentials()
    print(
        f"- kaggle CLI: {'✅ 통과 (' + kaggle_bin + ')' if kaggle_bin else '❌ 실패 (미설치)'}"
    )
    print(
        f"- Kaggle 인증 토큰: {'✅ 통과 (' + cred_src + ')' if has_creds else '⚠️ 확인 필요 (~/.kaggle/kaggle.json 미감지)'}"
    )
    username = None
    try:
        username = resolve_kaggle_username(args.username, kaggle_bin=kaggle_bin)
        print(f"- Kaggle 사용자 ID: ✅ 통과 (`{username}`)")
    except ValueError:
        print("- Kaggle 사용자 ID: ⚠️ 확인 필요 (토큰 배치 후 자동 인식)")

    if not kaggle_bin or not has_creds or not username:
        print("\n[최초 1회 무료 설정 안내 (API 과금 0원)]")
        print(
            "1. https://www.kaggle.com/settings 접속 -> API 섹션 -> 'Create New Token' 클릭 (`kaggle.json` 다운로드)"
        )
        print(
            '2. PowerShell 1줄 실행: New-Item -ItemType Directory -Force "$HOME\\.kaggle" | Out-Null; '
            'Move-Item "$HOME\\Downloads\\kaggle.json" "$HOME\\.kaggle\\kaggle.json"'
        )
        return 1
    return 0


def cmd_push(args: argparse.Namespace) -> int:
    slug, title, cmds, tar_name, tar_paths = _resolve_track_and_commands(args)
    kaggle_bin = find_kaggle_cli()
    username = (
        args.username
        if (args.dry_run and args.username)
        else resolve_kaggle_username(args.username, kaggle_bin=kaggle_bin)
        if not args.dry_run
        else "dryrun-user"
    )
    if args.dry_run and not args.username:
        try:
            username = resolve_kaggle_username(None, kaggle_bin=kaggle_bin)
        except ValueError:
            username = "dryrun-user"

    job_dir = stage_kernel_job(
        args.jobs_dir,
        username=username,
        slug=slug,
        title=title,
        repo=args.repo,
        git_ref=args.git_ref,
        commands=cmds,
        enable_gpu=args.gpu,
        is_private=not args.public,
        tar_name=tar_name,
        tar_paths=tar_paths,
    )
    accel = "GPU" if args.gpu else "CPU-only (None, 대기열 없음)"
    print(
        f"[STAGED] {username}/{slug} -> {job_dir} (accelerator={accel}, steps={len(cmds)})"
    )
    if args.dry_run:
        print(f"[DRY-RUN] kaggle kernels push -p {job_dir}")
        return 0
    if not kaggle_bin:
        raise RuntimeError("kaggle CLI not found; install with `pip install kaggle`")
    res = _run_kaggle(kaggle_bin, ["kernels", "push", "-p", str(job_dir)])
    if res.returncode != 0:
        print((res.stderr or res.stdout).strip(), file=sys.stderr)
        return res.returncode or 1
    print(res.stdout.strip())
    return 0


def _resolve_kernel_ref(
    args: argparse.Namespace, kaggle_bin: str | None
) -> tuple[str, str]:
    if getattr(args, "track", None) and not getattr(args, "slug", None):
        slug = BUILTIN_TRACKS[args.track].slug
    elif getattr(args, "slug", None):
        slug = validate_slug(args.slug)
    else:
        raise ValueError("Specify --track {b5,b5b,b1-eval} or --slug <kernel-slug>")
    username = resolve_kaggle_username(args.username, kaggle_bin=kaggle_bin)
    return f"{username}/{slug}", slug


def cmd_status(args: argparse.Namespace) -> int:
    kaggle_bin = find_kaggle_cli()
    if not kaggle_bin:
        raise RuntimeError("kaggle CLI not found")
    kernel_ref, _ = _resolve_kernel_ref(args, kaggle_bin)
    res = _run_kaggle(kaggle_bin, ["kernels", "status", kernel_ref])
    if res.returncode != 0:
        print((res.stderr or res.stdout).strip(), file=sys.stderr)
        return res.returncode or 1
    state = parse_kernel_status(res.stdout)
    print(f"[{state.upper()}] {res.stdout.strip()}")
    return 0


def cmd_pull(args: argparse.Namespace) -> int:
    kaggle_bin = find_kaggle_cli()
    if not kaggle_bin:
        raise RuntimeError("kaggle CLI not found")
    kernel_ref, slug = _resolve_kernel_ref(args, kaggle_bin)

    if args.wait:
        deadline = time.monotonic() + args.timeout_minutes * 60
        while True:
            st = _run_kaggle(kaggle_bin, ["kernels", "status", kernel_ref])
            if st.returncode != 0:
                print((st.stderr or st.stdout).strip(), file=sys.stderr)
                return st.returncode or 1
            state = parse_kernel_status(st.stdout)
            print(f"[WAIT {state.upper()}] {st.stdout.strip()}", flush=True)
            if state == "complete":
                break
            if state in ("error", "cancelled"):
                return 1
            if time.monotonic() >= deadline:
                print(
                    f"[TIMEOUT] {kernel_ref} did not finish within {args.timeout_minutes} minutes",
                    file=sys.stderr,
                )
                return 2
            time.sleep(max(5, args.poll_seconds))

    out_dir = args.out_dir / slug
    out_dir.mkdir(parents=True, exist_ok=True)
    dl = _run_kaggle(kaggle_bin, ["kernels", "output", kernel_ref, "-p", str(out_dir)])
    if dl.returncode != 0:
        print((dl.stderr or dl.stdout).strip(), file=sys.stderr)
        return dl.returncode or 1
    print(dl.stdout.strip(), flush=True)

    ckpt_dest = args.ckpt_dest / slug
    summary = process_downloaded_outputs(
        out_dir,
        ckpt_dest=ckpt_dest,
        keep_tar=args.keep_tar,
    )
    print("\n" + format_summary_markdown(kernel_ref, summary), flush=True)

    if args.push_release and summary["checkpoints"]:
        items = [
            (
                str(c["alias"]),
                str(c["alias"]),
                ckpt_dest / str(c["run_dir"]) / str(c["file"]),
            )
            for c in summary["checkpoints"]
        ]
        manifest = sync_ckpts.push_checkpoints(
            items,
            repo=args.repo,
            release_tag=args.release_tag,
            run_tag=args.run_tag or slug,
            dry_run=args.dry_run,
        )
        print(
            f"[RELEASE SYNCED] {manifest['repo']}@{manifest['release_tag']} "
            f"(count={len(manifest['checkpoints'])})",
            flush=True,
        )
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    rc = cmd_push(args)
    if rc != 0 or args.dry_run:
        return rc
    args.wait = True
    return cmd_pull(args)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m eval.kaggle_runner",
        description="Submit, poll, download, sanitize, and clean up Kaggle runs without a browser.",
    )
    sub = parser.add_subparsers(dest="subcmd", required=True)

    p_doc = sub.add_parser(
        "doctor", help="Check local kaggle CLI & token setup (zero secret output)"
    )
    p_doc.add_argument("--username", help="Optional explicit Kaggle username")
    p_doc.set_defaults(func=cmd_doctor)

    def add_push_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("--track", choices=(*BUILTIN_TRACKS.keys(), "custom"))
        p.add_argument("--slug", help="Kernel slug (default: built-in track slug)")
        p.add_argument("--title", help="Kernel display title")
        p.add_argument(
            "--cmd",
            action="append",
            help="Command to execute inside /kaggle/working/vic666reg (repeatable)",
        )
        p.add_argument("--tar-name", help="Optional output .tar.gz filename")
        p.add_argument(
            "--tar-glob",
            action="append",
            help="Relative glob under repo to pack into --tar-name (repeatable)",
        )
        p.add_argument(
            "--username", help="Kaggle username (auto-read from ~/.kaggle/kaggle.json)"
        )
        p.add_argument("--repo", default=sync_ckpts.DEFAULT_REPO)
        p.add_argument("--git-ref", default="main")
        p.add_argument("--jobs-dir", type=Path, default=Path("runs/kaggle_jobs"))
        p.add_argument(
            "--gpu",
            action="store_true",
            help="Enable GPU (default: CPU-only, no queue)",
        )
        p.add_argument(
            "--public",
            action="store_true",
            help="Make kernel public (default: private)",
        )
        p.add_argument("--dry-run", action="store_true")

    def add_pull_args(
        p: argparse.ArgumentParser, *, include_target: bool = True
    ) -> None:
        if include_target:
            p.add_argument("--track", choices=tuple(BUILTIN_TRACKS.keys()))
            p.add_argument("--slug", help="Kernel slug")
            p.add_argument("--username", help="Kaggle username")
            p.add_argument("--repo", default=sync_ckpts.DEFAULT_REPO)
            p.add_argument("--dry-run", action="store_true")
        p.add_argument(
            "--wait", action="store_true", help="Poll until kernel completes"
        )
        p.add_argument("--poll-seconds", type=int, default=60)
        p.add_argument("--timeout-minutes", type=int, default=720)
        p.add_argument("--out-dir", type=Path, default=Path("runs/kaggle_outputs"))
        p.add_argument("--ckpt-dest", type=Path, default=Path("runs/imported_ckpts"))
        p.add_argument(
            "--keep-tar",
            action="store_true",
            help="Keep downloaded .tar.gz (default: auto-delete)",
        )
        p.add_argument(
            "--push-release",
            action="store_true",
            help="Auto-upload extracted .pt checkpoints to GitHub Release",
        )
        p.add_argument("--release-tag", default=sync_ckpts.DEFAULT_RELEASE_TAG)
        p.add_argument("--run-tag", help="Optional manifest run_tag for --push-release")

    p_push = sub.add_parser(
        "push", help="Generate kernel script and push to Kaggle background runner"
    )
    add_push_args(p_push)
    p_push.set_defaults(func=cmd_push)

    p_stat = sub.add_parser(
        "status", help="Check execution status of a pushed Kaggle kernel"
    )
    p_stat.add_argument("--track", choices=tuple(BUILTIN_TRACKS.keys()))
    p_stat.add_argument("--slug")
    p_stat.add_argument("--username")
    p_stat.set_defaults(func=cmd_status)

    p_pull = sub.add_parser(
        "pull",
        help="Download finished Kaggle outputs, extract .pt + summaries, and delete .tar.gz",
    )
    add_pull_args(p_pull, include_target=True)
    p_pull.set_defaults(func=cmd_pull)

    p_run = sub.add_parser(
        "run", help="One-shot push -> wait -> pull -> extract & clean up"
    )
    add_push_args(p_run)
    add_pull_args(p_run, include_target=False)
    p_run.set_defaults(func=cmd_run)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
