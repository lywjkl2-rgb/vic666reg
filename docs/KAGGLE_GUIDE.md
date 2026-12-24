# Kaggle 무료 클라우드 학습 · 대규모 검증 가이드 (docs/KAGGLE_GUIDE.md)

> **최신화 기준**: `PR #153 (A48)` · `PR #154 (H53-fix)` · `H54` (`import-tar` + `--peace-treaty` 패스스루 + **클라우드 주력 85:15 전환**) · `origin/main @ 0c87633` · 2026-12-25  
> **목적**: 실측 결과 우리 프로젝트는 **GPU 병목이 아닌 CPU 병목**(`VRAM 48~76 MiB`, `params 194k`)입니다. `contact` 70회 기준 Kaggle 무료 CPU-only(`~37분`)가 로컬 RTX 3050(`~28~30분`)과 단 **1.25배** 차이이며 2~3병렬 시 실질 **1.6~3.2배** 빠르므로, **본학습과 대규모 검증의 85%를 Kaggle 무료 백그라운드(12시간)로 이관**해 노트북 부하·발열·절전을 최소화합니다.

> [!IMPORTANT]
> 1. 아래 모든 셀은 **내 컴퓨터 PowerShell/CMD가 아니라**, 웹 브라우저에서 접속한 **https://www.kaggle.com → `+ Create` → `New Notebook`의 코드 셀**에 붙여넣고 실행합니다.
> 2. 장시간 실행(`A-1`, `A-2`, `B-2`)은 반드시 편집기에서 `▶`가 아니라 우측 상단 **`Save Version → Save & Run All (Commit)`** 으로 실행하세요! *(초안 대화형 세션은 창 최소화·유휴 시 `Kernel died unexpectedly`로 종료됩니다.)*

---

## 1. 환경 비교 및 역할 분담 (클라우드 85% : 로컬 15%)

| 환경 | 실측 사양 | 연속 실행 | 전담 역할 |
|---|---|---|---|
| **Kaggle Notebooks 무료** *(주력)* | **4 vCPU (`Intel Xeon @ 2.20GHz`)**, **31 GiB RAM** (`available 30 GiB`), GPU: T4×2 / P100 *(신규 계정은 GPU 일시 제한)* | **12시간 백그라운드 (`Save & Run All`)**, 노트북 2~3개 동시 병렬 가능 | ✅ **① 본학습 대타 투입 (`v8` 풀체인 2병렬)** · **② 대규모 검증(200~500시드)** (`col+ev` 로컬 **98.2% 동급**, RAM 절반 이하) · **③ T1→T120 야간 장기 학습** |
| **로컬 노트북 (RTX 3050)** *(보조)* | **Ryzen 5 5600H (6C/12T)**, 4GB VRAM, 16GB RAM | 무제한 | ✅ `git`/PR · `--dry-run` · L1 `pytest` · 3분 `rl.tactical_eval` · `eval.sync_ckpts` 회수·업로드 *(급한 단발 백업용으로만 GPU 학습)* |
| **Google Colab 무료** | **2 vCPU**, T4 16GB, 12GB RAM | ~2~4시간(유휴 끊김) | ⚠️ 비추천 (2 vCPU라 2~3배 느림) |

---

## 2. Kaggle 노트북 기본 세팅 (우측 `Session options` 패널)

1. **Accelerator**:
   - **CPU 전용 실행 / 신규 계정 GPU 제한 시**: **`None`** *(→ 아래 모든 셀에 `--no-amp` 또는 CPU `eval_compare` 반영됨)*
   - **GPU 해금 후 장기 학습**: **`GPU T4 x2`** 또는 **`GPU P100`** *(→ `rl.run_gate`에서 `--no-amp`만 제거)*
2. **Internet**: **`On`** (`git clone` 및 패키지·체크포인트 다운로드용)
3. **보안 주의 (`AGENTS.md §1.3`)**: 원본 게임 파일, 개인 API 키, 실제 플레이 원본 로그·세이브·DB는 절대 업로드하지 않습니다.

---

## 3. 트랙 A — 지금 당장 주력 투입 (`origin/main @ 0c87633`, `b1` 6플래그 즉시 사용 가능)

### 셀 A-1a. [주력 병렬 1 · `Save & Run All`, 약 1.7~2.2시간] `v8` 풀체인 `from scratch` (`lr 5e-5/1e-4`)
`H54` 절제 실증으로 `r36_k8(v7)` 계보 워밍업을 영구 중단했습니다. **`v8`을 `k1`부터 처음부터(`ml2=0.01 + l2=0.0002 + min_upd=20`)** 학습합니다.

```python
import os
if not os.path.exists("/kaggle/working/vic666reg/.git"):
    !git clone https://github.com/lywjkl2-rgb/vic666reg.git /kaggle/working/vic666reg
    !pip install -q gymnasium numpy psutil pytest ruff
else:
    !git -C /kaggle/working/vic666reg pull --ff-only
%cd /kaggle/working/vic666reg
!git log -n 1 --oneline
!python -m rl.run_gate --preset gate_g --train-size 128 --val-size 32 \
  --workers 4 --envs-per-worker 3 --eval-jobs 4 --no-amp \
  --arch v8 --gamma-mode turn --gamma 0.98 --gae-lambda-mode turn --gae-lambda 0.95 \
  --run-tag kag_v8_ml2_l2_lr5e5 --handover-weights best --min-stage-updates 20 \
  --steps 512 --updates 70 \
  --obs-units-layout nearest_14_10 --obs-cities-layout cap_reserve_1 \
  --no-bootstrap-on-truncation --critic-warmup-updates 3 --entropy-coef 0.002 \
  --logit-mean-l2-coef 0.01 --logit-l2-coef 0.0002 --eval-at-start \
  --sil-eviction episode_uniform --sil-max-per-episode 64 --sil-balance-pools \
  --sil-max-per-seed 4 --sil-coef 0 --shaping-coef 0.05 --weight-decay 0.0001 \
  --lr 5e-5 --lr-max 1e-4 --eval-policy greedy --stop-on-gate-pass
!tar -czf /kaggle/working/vic666_kag_v8_lr5e5.tar.gz runs/
```

### 셀 A-1b. [주력 병렬 2 · 별도 새 노트북에서 동시 `Save & Run All`] `v8` 풀체인 `from scratch` (`lr 1e-4/1.5e-4`)
노트북 1과 동시에 돌려 **더 빠른 `v8` 수렴 학습률**을 병렬 탐색합니다. *(`A49` 병합 후 `--eval-interval 10 --seed 101` 추가 가능)*

```python
import os
if not os.path.exists("/kaggle/working/vic666reg/.git"):
    !git clone https://github.com/lywjkl2-rgb/vic666reg.git /kaggle/working/vic666reg
    !pip install -q gymnasium numpy psutil pytest ruff
else:
    !git -C /kaggle/working/vic666reg pull --ff-only
%cd /kaggle/working/vic666reg
!git log -n 1 --oneline
!python -m rl.run_gate --preset gate_g --train-size 128 --val-size 32 \
  --workers 4 --envs-per-worker 3 --eval-jobs 4 --no-amp \
  --arch v8 --gamma-mode turn --gamma 0.98 --gae-lambda-mode turn --gae-lambda 0.95 \
  --run-tag kag_v8_ml2_l2_lr1e4 --handover-weights best --min-stage-updates 20 \
  --steps 512 --updates 70 \
  --obs-units-layout nearest_14_10 --obs-cities-layout cap_reserve_1 \
  --no-bootstrap-on-truncation --critic-warmup-updates 3 --entropy-coef 0.002 \
  --logit-mean-l2-coef 0.01 --logit-l2-coef 0.0002 --eval-at-start \
  --sil-eviction episode_uniform --sil-max-per-episode 64 --sil-balance-pools \
  --sil-max-per-seed 4 --sil-coef 0 --shaping-coef 0.05 --weight-decay 0.0001 \
  --lr 1e-4 --lr-max 1.5e-4 --eval-policy greedy --stop-on-gate-pass
!tar -czf /kaggle/working/vic666_kag_v8_lr1e4.tar.gz runs/
```

### 셀 A-2. [200시드 기준선 · `Save & Run All`, 약 20~30분] `v0.6a + b1` 1단계 (`prince · T120 · K=1 · yield_gap`)
`A48` 병합 완료로 **`b1` 2플래그(`--conquest-edge-fixes`, `--rome-capture-effects`)가 지금 바로 동작**합니다! *(`--peace-treaty`는 `A49` 병합 후 사용 가능)*

```python
import os
if not os.path.exists("/kaggle/working/vic666reg/.git"):
    !git clone https://github.com/lywjkl2-rgb/vic666reg.git /kaggle/working/vic666reg
    !pip install -q gymnasium numpy psutil pytest ruff
else:
    !git -C /kaggle/working/vic666reg pull --ff-only
%cd /kaggle/working/vic666reg
!git log -n 1 --oneline
!python -m eval.sync_ckpts kaggle-eval \
  --stage medieval --difficulty prince \
  --continue-after-capital --victory-capitals 1 --timeout-reward-mode yield_gap \
  --conquest-edge-fixes --rome-capture-effects \
  --seed-start 276000 --episodes 200 --eval-policy greedy --jobs 4 \
  --output /kaggle/working/ab_v06ab1_k1_s276000.json
```

---

## 4. 트랙 B — 자동 검증 및 `v0.6a + b1` 야간 12시간 장기 학습

### 셀 B-1. [고정 1셀 · `v0.4` 기본 200시드 자동 검증 (`eval.sync_ckpts kaggle-eval`)]
`ckpt-latest`에 올라온 최신 `.pt`를 SHA-256 검증 후 자동 다운로드해 `rl.eval_compare` + `eval.discovery_report`까지 1셀로 완주합니다.

```python
import os
if not os.path.exists("/kaggle/working/vic666reg/.git"):
    !git clone https://github.com/lywjkl2-rgb/vic666reg.git /kaggle/working/vic666reg
    !pip install -q gymnasium numpy psutil pytest ruff
else:
    !git -C /kaggle/working/vic666reg pull --ff-only
%cd /kaggle/working/vic666reg
!python -m eval.sync_ckpts kaggle-eval \
  --stage medieval --difficulty prince \
  --seed-start 276000 --episodes 200 --eval-policy greedy --jobs 4 \
  --output /kaggle/working/ab_latest.json
```

### 셀 B-2. [야간 12시간 · `Save & Run All`] `v0.6a + b1` 1단계 T1→T120 본게임 장기 학습
셀 A-1a/1b로 `Gate-G contact` 돌파 체크포인트가 확보·업로드(`import-tar --push`)된 뒤, 서로 다른 `--seed`로 2병렬 투입합니다.

```python
import os
if not os.path.exists("/kaggle/working/vic666reg/.git"):
    !git clone https://github.com/lywjkl2-rgb/vic666reg.git /kaggle/working/vic666reg
    !pip install -q gymnasium numpy psutil pytest ruff
else:
    !git -C /kaggle/working/vic666reg pull --ff-only
%cd /kaggle/working/vic666reg
!python -m eval.sync_ckpts pull --aliases contact --dest runs/synced_ckpts
!python -m rl.ppo --stage medieval --difficulty prince --env sim --profile local_rtx3050 \
  --continue-after-capital --victory-capitals 1 --timeout-reward-mode yield_gap \
  --conquest-edge-fixes --rome-capture-effects \
  --workers 4 --envs-per-worker 3 --steps 512 --mode sparse \
  --arch v8 --obs-units-layout nearest_14_10 --obs-cities-layout cap_reserve_1 \
  --init-weights runs/synced_ckpts/contact.pt \
  --gamma-mode turn --gamma 0.98 --gae-lambda-mode turn --gae-lambda 0.95 \
  --no-bootstrap-on-truncation --critic-warmup-updates 3 --entropy-coef 0.002 \
  --logit-mean-l2-coef 0.01 --logit-l2-coef 0.0002 --eval-at-start \
  --sil-coef 0 --weight-decay 0.0001 --lr 5e-5 --lr-schedule adaptive --lr-max 1e-4 --target-kl 0.02 \
  --eval-jobs 4 --eval-interval 10 --eval-seeds 32 --eval-policy greedy \
  --compact-log --updates 120 --env-seed-start 70000000 --seed 42 \
  --out runs/kaggle_v06ab1_k1_s42
!tar -czf /kaggle/working/vic666_v06ab1_k1_s42.tar.gz runs/kaggle_v06ab1_k1_s42/
```

---

## 5. 결과 회수 (`import-tar`) & 실측 비교

Kaggle **Output** 탭에서 `*.tar.gz`를 내려받은 뒤 로컬에서 **1줄로 안전하게 `.pt`만 추출·업로드**합니다(`AGENTS.md §1.3` 화이트리스트/경로탈출 차단):

```bat
rem 추출만 할 때
.venv\Scripts\python.exe -m eval.sync_ckpts import-tar Downloads\vic666_kag_v8_lr5e5.tar.gz --dest runs\imported_ckpts

rem 추출 + ckpt-latest 자동 승격 업로드까지 한 번에 할 때
.venv\Scripts\python.exe -m eval.sync_ckpts import-tar Downloads\vic666_kag_v8_lr5e5.tar.gz --dest runs\imported_ckpts --push --run-tag kag_v8_ml2_l2_lr5e5
```

| 구간 (`contact` 70회 기준) | 로컬 (`Ryzen 5 + RTX 3050`) | Kaggle 무료 CPU-only (`4 vCPU · 31 GiB`) | 비교 |
|---|---:|---:|---|
| **`collect`** | `620~655s` (`9.1s/iter`) | `~668s` (`9.5s/iter`) | 로컬의 **98%** |
| **`eval` (15회)** | `451~529s` (`~33s/eval`) | `~435s` (`~29s/eval`) | 로컬보다 **12% 빠름** |
| **`update + io`** | `583~661s` (`8.3~9.4s/iter`) | `~1,132s` (`16.2s/iter`) | `+6.7s/iter` 차이뿐 |
| **합계** | ~28~30분 *(발열·절전 위험)* | **~37분** *(노트북 부하 0%)* | **1.25배 · 2~3병렬 시 실질 1.6~3.2배** |

---

## 6. 자주 겪는 오류 (트러블슈팅)

| 오류 메시지 | 원인 | 해결 |
|---|---|---|
| `Kernel died unexpectedly` | 초안 대화형(`▶`) 세션의 유휴/최소화 끊김 | 우측 상단 **`Save Version → Save & Run All (Commit)`** 으로 실행 |
| `ValueError: Checkpoint not found: /kaggle/input/vic666-ckpt/best_ppo.pt` | 구버전 수동 Dataset 경로 사용 | `eval.sync_ckpts kaggle-eval` 사용 (GitHub Release `ckpt-latest` 자동 다운로드) |
| `unrecognized arguments: --peace-treaty` | `A49` 병합 전 `--peace-treaty` 실행 | `A49` 병합 후 `!git pull` 실행 |
| `No module named 'rl'` | 작업 디렉터리가 `/kaggle/working/vic666reg`가 아님 | 셀 상단에 `%cd /kaggle/working/vic666reg` 유지 |
| `Your account is too new to use accelerators` | 신규 계정의 일시 GPU 제한 | 오른쪽 `Session options → Accelerator`를 **`None`**으로 변경 후 CPU-only 셀(`--no-amp`) 실행 |
