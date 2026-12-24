# Kaggle 무료 클라우드 학습 · 대규모 검증 가이드 (docs/KAGGLE_GUIDE.md)

> **최신화 기준**: `PR #144 (A45)` · `PR #146 (H51-sync)` · `PR #147 (A46)` · `PR #150 (A47)` · `H53` (`kaggle-eval` `v0.6a/b1` 패스스루 + 트랙 A/B 실행 템플릿) 반영 · 2026-12-25  
> **목적**: 실측 결과 우리 프로젝트는 **GPU 병목이 아닌 CPU 병목**(`VRAM 48~76 MiB`, `params 194k`)입니다. 로컬 노트북을 점유하지 않고 **무료 백그라운드(최대 12시간)로 병렬 스윕 · 대규모 검증 · 장기 본게임 학습**을 수행하기 위한 실전 가이드입니다. (`AGENTS.md` 무API·보안 원칙 준수)

> [!IMPORTANT]
> 아래 모든 셀은 **내 컴퓨터 PowerShell/CMD가 아니라**, 웹 브라우저에서 접속한 **https://www.kaggle.com → `+ Create` → `New Notebook`의 코드 셀**에 붙여넣고 `Shift + Enter`(또는 `▶`)로 실행합니다.

---

## 1. 환경 비교 및 역할 분담 (로컬 vs Kaggle)

| 환경 | 실측 사양 | 연속 실행 | 전담 역할 |
|---|---|---|---|
| **로컬 노트북 (RTX 3050)** | **Ryzen 5 5600H (6C/12T)**, 4GB VRAM, 16GB RAM | 무제한 | ✅ **단기 핵심 돌파 학습** (15~45분 `GPU-37` 등) · 디버깅 · 전술 해부 · `eval.sync_ckpts push` |
| **Kaggle Notebooks 무료** | **4 vCPU (`Intel Xeon @ 2.20GHz`)**, **31 GiB RAM** (`available 30 GiB`), GPU: T4×2 / P100 *(신규 계정은 GPU 일시 제한)* | **12시간 백그라운드 (`Save & Run All`)**, 노트북 2~3개 동시 병렬 가능 | ✅ **① 대규모 검증(200~500시드)** (`col+ev` 로컬 **98.2% 동급**, RAM 절반 이하) · **② 하이퍼파라미터 병렬 스윕** · **③ T1→T120 야간 장기 학습** |
| **Google Colab 무료** | **2 vCPU**, T4 16GB, 12GB RAM | ~2~4시간(유휴 끊김) | ⚠️ 비추천 (2 vCPU라 노트북보다 2~3배 느림) |

---

## 2. Kaggle 노트북 기본 세팅 (우측 `Session options` 패널)

1. **Accelerator**:
   - **CPU 전용 실행 / 신규 계정 GPU 제한 시**: **`None`** *(→ 아래 트랙 A/B 모든 셀에 `--no-amp` 또는 CPU `eval_compare` 반영됨)*
   - **GPU 해금 후 장기 학습**: **`GPU T4 x2`** 또는 **`GPU P100`** *(→ `rl.run_gate`에서 `--no-amp`만 제거)*
2. **Internet**: **`On`** (`git clone` 및 패키지·체크포인트 다운로드용)
3. **보안 주의 (`AGENTS.md §1.3`)**: 원본 게임 파일, 개인 API 키, 실제 플레이 원본 로그·세이브·DB는 절대 업로드하지 않습니다.

---

## 3. 트랙 A — 지금 당장 병렬 투입 가능 (`main @ 5af3d39` 기준, 코드 대기 0)

### 셀 A-1. [병렬 스윕 · `Save & Run All`, 약 1.5~2시간] `v8` 풀체인 (`ml2=0.01 + l2=0.0002 + min_upd=20`)
`GPU-36`에서 확인된 `k2 u0` 단락과 `l2=0` 분산 팽창(`R +3.57`)을 보정한 대조군을 로컬 점유 없이 병렬 검증합니다.

```python
import os
if not os.path.exists("/kaggle/working/vic666reg/.git"):
    !git clone https://github.com/lywjkl2-rgb/vic666reg.git /kaggle/working/vic666reg
    !pip install -q gymnasium numpy psutil pytest ruff
else:
    !git -C /kaggle/working/vic666reg pull --ff-only
%cd /kaggle/working/vic666reg
!python -m rl.run_gate --preset gate_g --train-size 128 --val-size 32 \
  --workers 4 --envs-per-worker 3 --eval-jobs 4 --no-amp \
  --arch v8 --gamma-mode turn --gamma 0.98 --gae-lambda-mode turn --gae-lambda 0.95 \
  --run-tag kaggle_v8_ml2_l2_min20 --handover-weights best --min-stage-updates 20 \
  --steps 512 --updates 70 \
  --obs-units-layout nearest_14_10 --obs-cities-layout cap_reserve_1 \
  --no-bootstrap-on-truncation --critic-warmup-updates 3 --entropy-coef 0.002 \
  --logit-mean-l2-coef 0.01 --logit-l2-coef 0.0002 --eval-at-start \
  --sil-eviction episode_uniform --sil-max-per-episode 64 --sil-balance-pools \
  --sil-max-per-seed 4 --sil-coef 0 --shaping-coef 0.05 --weight-decay 0.0001 \
  --lr 5e-5 --lr-max 1e-4 --eval-policy greedy --stop-on-gate-pass
!tar -czf /kaggle/working/vic666_v8_sweep.tar.gz runs/
```

### 셀 A-2. [200시드 기준선 · 약 20~30분] `v0.6a` 1단계 (`prince · T120 · K=1 · yield_gap`)
`A46` 기병합으로 지금 바로 `ckpt-latest` 가중치 + `VIC-Classic` / `VIC-Classic-Conquest` 200시드 비교를 뽑을 수 있습니다. *(최신 로컬 체크포인트를 올릴 때는 로컬에서 `.venv\Scripts\python.exe -m eval.sync_ckpts push`)*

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
  --continue-after-capital --victory-capitals 1 --timeout-reward-mode yield_gap \
  --seed-start 276000 --episodes 200 --eval-policy greedy --jobs 4 \
  --output /kaggle/working/ab_v06a_k1_s276000.json
```

*(주의: `eval.sync_ckpts kaggle-eval`의 `--conquest-edge-fixes` · `--rome-capture-effects` 플래그는 **`A48` 병합 후** 사용 가능합니다.)*

---

## 4. 트랙 B — `A48` + `GPU-37` 이후 주력 자동 파이프라인

### 셀 B-1. [고정 1셀 · `v0.4` 기본 200시드 자동 검증 (`eval.sync_ckpts kaggle-eval`)]
로컬에서 `eval.sync_ckpts run-and-push` (또는 `push`)로 올려 둔 최신 `.pt`를 SHA-256 검증 후 자동 다운로드해 `rl.eval_compare` + `eval.discovery_report`까지 1셀로 완주합니다.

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

### 셀 B-2. [야간 12시간 · `Save & Run All`] `v0.6a` 1단계 T1→T120 본게임 장기 학습
`Gate-G contact` 돌파 체크포인트가 `ckpt-latest`에 올라간 뒤, Kaggle 무료 노트북 2개(예: 서로 다른 `--seed` · `--logit-l2-coef`)로 병렬 투입합니다. *(S47 `b1` 플래그는 `A48` 병합 후 추가)*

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
  --workers 4 --envs-per-worker 3 --steps 512 --mode sparse \
  --arch v8 --obs-units-layout nearest_14_10 --obs-cities-layout cap_reserve_1 \
  --init-weights runs/synced_ckpts/contact.pt \
  --gamma-mode turn --gamma 0.98 --gae-lambda-mode turn --gae-lambda 0.95 \
  --no-bootstrap-on-truncation --critic-warmup-updates 3 --entropy-coef 0.002 \
  --logit-mean-l2-coef 0.01 --logit-l2-coef 0.0002 --eval-at-start \
  --sil-coef 0 --weight-decay 0.0001 --lr 5e-5 --lr-schedule adaptive --lr-max 1e-4 --target-kl 0.02 \
  --eval-jobs 4 --eval-interval 10 --eval-seeds 32 --eval-policy greedy \
  --compact-log --updates 120 --env-seed-start 70000000 --seed 42 \
  --out runs/kaggle_v06a_k1_s42
!tar -czf /kaggle/working/vic666_v06a_k1_s42.tar.gz runs/kaggle_v06a_k1_s42/
```

*(팁: 장시간 작업 시 `Save Version → Save & Run All (Commit)`을 누르면 브라우저를 닫아도 최대 12시간 백그라운드로 완주됩니다.)*

---

## 5. 결과 회수 & 2026-12-24 Kaggle CPU-only 실측 기준

- 실행 완료 후 Kaggle 오른쪽 **Output** 탭에서 `*.json` · `*.md` · `*.tar.gz`를 다운로드해 로컬 `runs/`에서 분석합니다.

| 항목 | 로컬 (`Ryzen 5 5600H + RTX 3050`) | Kaggle 무료 CPU-only (`Xeon 2.20GHz · 4 vCPU`) | 해석 |
|---|---:|---:|---|
| **`collect` / `eval`** | `94.1s` / `6.5s` | **`95.4s` / `5.7s`** | **`collect+eval` 98.2% 동급** (평가 오히려 12% 빠름) |
| **평균 `sps`** | `655.9` | **`643.8`** | 거의 동일 |
| **최대 `RSS`** | `2,329.2 MiB` | **`1,098.1 MiB`** | 절반 이하 (`31 GiB` 중 3.5%) |
| **`update + io` / `ppo_wall`** | — (GPU 가속) | `161.7s` / `262.8s` | CPU 학습 70회 약 31분 *(무료 노트북 2~3개 병렬 운용 권장)* |

---

## 6. 자주 겪는 오류 (트러블슈팅)

| 오류 메시지 | 원인 | 해결 |
|---|---|---|
| `ValueError: Checkpoint not found: /kaggle/input/vic666-ckpt/best_ppo.pt` | 구버전 수동 Dataset 경로 사용 | `eval.sync_ckpts kaggle-eval` 사용 (GitHub Release `ckpt-latest` 자동 다운로드) |
| `unrecognized arguments: --conquest-edge-fixes` | `A48` 병합 전 `b1` 플래그 실행 | `A48` 병합 후 `!git pull` 실행하거나, 병합 전에는 `v0.6a` 4플래그까지만 사용 |
| `No module named 'rl'` | 작업 디렉터리가 `/kaggle/working/vic666reg`가 아님 | 셀 상단에 `%cd /kaggle/working/vic666reg` 유지 |
| `Your account is too new to use accelerators` | 신규 계정의 일시 GPU 제한 | 오른쪽 `Session options → Accelerator`를 **`None`**으로 변경 후 CPU-only 셀(`--no-amp`) 실행 |
