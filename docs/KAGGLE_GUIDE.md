# Kaggle 무료 클라우드 학습 · 대규모 검증 가이드 (docs/KAGGLE_GUIDE.md)

> **최신화 기준**: `H72` (**사상 최초 `king T1` 5% 관문 돌파!! `B-15b` (`b15b_k20`) 제로샷 `king b1` `6/64 (9.4%, 생존 96.9%, 피트니스 +0.0625 > 교사 -0.0469)` + `B-15` 400시드 공식 검증(`b14_conq` `134/400, +0.240`) → `B-16` [`king T1` 128시드 정복 도전] ∥ `B-16b` [최초 `prince + --ai-capital-walls` 성벽 특훈 + `king` 교차 전이] 투입**) · `origin/main` · 2026-12-29  
> **목적**: CPU 병목(`VRAM 48~116 MiB`, `params 194k`)인 우리 프로젝트는 **`Gate-G` (`prince`) · `Gate-H` (`king`) · `Gate-I` (`emperor`)** 를 모두 Kaggle 무료 CPU-only(`4 vCPU`, `RAM ≤ 1.30 GB`)로 돌파했습니다. `A52`의 **`--jobs 4`** 병렬화로 풀 생성도 **~3배 단축**되었습니다.

## 0. 무브라우저 CLI 자동 실행 (`eval.kaggle_runner` · 무료, 부가 비용 0원)

브라우저에서 노트북을 만들고 셀을 복붙하거나 `Downloads`에서 `.tar.gz`를 수동 정리할 필요 없이, 공식 무료 Kaggle API 토큰(`kaggle.json`) 1회만 연결해 두면 **제출 → 완료 대기 → 체크포인트·요약 추출 → GitHub Release 동기화 → `.tar.gz` 자동 삭제**까지 한 번에 처리됩니다.

1. **최초 1회 무료 토큰 배치 (30초, 유료 과금 0원)**:
   - https://www.kaggle.com/settings → **API → Create New Token** 클릭 (`kaggle.json` 다운로드)
   - 로컬 PowerShell에서 1회 실행:
     ```powershell
     New-Item -ItemType Directory -Force "$HOME\.kaggle" | Out-Null
     Move-Item "$HOME\Downloads\kaggle.json" "$HOME\.kaggle\kaggle.json"
     .\.venv\Scripts\python.exe -m eval.kaggle_runner doctor
     ```
2. **자동 제출 / 상태 확인 / 자동 회수·정리 (Gemini가 `eval.gh_merge intake` / `ship --merge-pr`로 단계당 최대 2회 일괄 대행)**:
   ```powershell
   # B-16 (b15b_k20 -> king b1 T1 + k20/pw0 80u + 128시드 king 공식 비교 + S62 64시드 성벽 해부)
   # B-16b (b15b_k20 -> prince + --ai-capital-walls k16/k24/pw0 + T1 80u + 64시드 성벽 해부 + king 교차 전이)
   .\.venv\Scripts\python.exe -m eval.kaggle_runner push --track b16
   .\.venv\Scripts\python.exe -m eval.kaggle_runner push --track b16b

   # 일괄 상태 확인·완료 시 자동 회수·PR 감사 (권한 창 최소화 1회 실행)
   .\.venv\Scripts\python.exe -m eval.gh_merge intake --kaggle-track b16 --kaggle-track b16b --pull-complete --fetch
   ```
   > **안정성 보장 (`H65`)**: 생성되는 `script.py`는 `try ... finally: pack_outputs()`로 감싸져 있어, 후속 평가 명령에서 예기치 못한 오류가 나더라도 이미 학습된 `best_ppo.pt`와 `train.jsonl`은 항상 `.tar.gz`로 보존됩니다. `rl.eval_compare` 시드도 held-out 구간(`--seed-start 200000`)으로 고정되었습니다.

> [!IMPORTANT]
> 수동 웹 브라우저 실행이 필요할 때만 아래 섹션 2~3의 코드 셀을 **https://www.kaggle.com → `+ Create` → `New Notebook`** 에 붙여넣고 우측 상단 **`Save Version → Save & Run All (Commit)`** (`Accelerator: None` 권장)으로 실행하세요.

---

## 1. 환경 비교 및 역할 분담 (클라우드 85% : 로컬 15%)

| 환경 | 실측 사양 | 연속 실행 | 전담 역할 |
|---|---|---|---|
| **Kaggle Notebooks 무료** *(주력)* | **4 vCPU (`Intel Xeon @ 2.20GHz`)**, **31 GiB RAM** | **12시간 백그라운드 (`Save & Run All`)**, 2~3병렬 가능 | ✅ **① 본학습(`B-5`·`B-5b` `k16→k24→k36`)** · **② 대규모 검증(200~500시드)** |
| **로컬 노트북 (RTX 3050)** *(보조)* | **Ryzen 5 5600H (6C/12T)**, 4GB VRAM, 16GB RAM | 무제한 | ✅ `git`/PR · `--dry-run` · L1 `pytest` · `rl.tactical_eval` · `eval.sync_ckpts` 회수·업로드 |
| **Google Colab 무료** | **2 vCPU**, T4 16GB, 12GB RAM | ~2~4시간 | ⚠️ 비추천 (2 vCPU라 2~3배 느림) |

---

## 2. 주력 트랙 (`B-5` · `fresh T1` 제거 + 순차 역방향 커리큘럼 `k16 → k24 → k36`)

> [!NOTE]
> **`B-4` X-Ray 교훈 (`H58`)**: 초반 10업데이트(`b4_e10`)는 `k8 93.8% / k16 50.0% / k24 31.2%`로 급등했으나, **50% 조기 혼합한 `fresh T1`** 에서 패배(`-1.0`)를 맞은 뒤 PPO가 **`FORTIFY 99.6% / PASS 78.7%`** 로 도피하며 기존 공성 능력까지 망각했습니다.  
> **`B-5` 해법**: **`relay_ratio = 1.0`** (`fresh T1` 조기 혼합 완전 제거) · **`k8.pt` (`I-1`, `pass 0.5%`) 출발** · **`k16 (80/20 k8) → k24 (80/20 k16) → k36 (80/20 k24)`** 3단계 순차 돌파! *(예상 소요: 풀 생성 ~2분 + 3단계 학습 ~1.5~2시간)*
> - **`A53` 단일 명령(`run_gate --preset gate_t120`) 안내**: `A53`(#170) 병합으로 수동 5줄 대신 `python -m rl.run_gate --preset gate_t120 --train-size 128 --val-size 32 --start-from-step t120_k16 --init-weights runs/synced_ckpts/k8.pt --relay-jobs 4 ...` 1줄 실행도 지원됩니다.
>   - **주의 1 (풀 경로 분리)**: `--run-tag`는 PPO 출력 디렉터리만 분리하므로, `b1`(16열)과 `b1~b5`(20열) 또는 기존 `T80`과 `T120` 풀을 같은 작업 디렉터리에 섞어 두지 마세요(별도 커널/작업 폴더 사용).
>   - **주의 2 (조기 통과 임계값 차이)**: `gate_t120` 프리셋은 `b1`·`b1~b5` 공통으로 `k16 0.45 / k24 0.35 / k36 0.25` 기준을 사용하며, 아래 수동 셀 `B-5b`(`eval.kaggle_runner --track b5b`)는 20열 내정·전쟁피로 난이도를 감안한 완화된 조기 종료선(`0.40 / 0.30 / 0.20`, 미달 시에도 50업데이트 완주 후 다음 단계로 `best_ppo.pt` 정상 인계)으로 실행됩니다.

### 셀 B-5. [트랙 1 · `v0.6a + b1 K=1` · `T120` 순차 `k16 → k24 → k36` · `Save & Run All`]
*(PR `#166 A52` · `#167 S52` · `H58` 병합 직후 실행)*

```python
import os
if not os.path.exists("/kaggle/working/vic666reg/.git"):
    !git clone https://github.com/lywjkl2-rgb/vic666reg.git /kaggle/working/vic666reg
    !pip install -q gymnasium numpy psutil pytest ruff
else:
    !git -C /kaggle/working/vic666reg pull --ff-only
%cd /kaggle/working/vic666reg
!git log -n 1 --oneline
!python -m eval.sync_ckpts pull --aliases k8 --dest runs/synced_ckpts

COMMON = "--stage medieval --max-turns 120 --difficulty prince --continue-after-capital --victory-capitals 1 --timeout-reward-mode yield_gap --conquest-edge-fixes --rome-capture-effects"
PPO_BASE = f"{COMMON} --env sim --profile local_rtx3050 --workers 4 --envs-per-worker 3 --steps 1024 --mode sparse --arch v8 --obs-units-layout nearest_14_10 --obs-cities-layout cap_reserve_1 --gamma-mode turn --gamma 0.995 --gae-lambda-mode turn --gae-lambda 0.97 --no-bootstrap-on-truncation --critic-warmup-updates 3 --entropy-coef 0.002 --logit-mean-l2-coef 0.01 --logit-l2-coef 0.0002 --eval-at-start --sil-coef 0 --shaping-coef 0.05 --weight-decay 0.0001 --lr 1e-4 --lr-schedule adaptive --lr-max 1.5e-4 --target-kl 0.02 --eval-jobs 4 --eval-interval 5 --eval-seeds 32 --eval-policy greedy --compact-log --min-stage-updates 15 --updates 50 --seed 42"

!python -m rl.relay {COMMON} --jobs 4 --target capture_countdown --policies conquest --size 128 --seed-start 4700000 --turns-before-capture 8,16,24,36 --max-seeds 2560 --output-prefix runs/b5_tr_cd
!python -m rl.relay {COMMON} --jobs 4 --target capture_countdown --policies conquest --size 32 --seed-start 4750000 --turns-before-capture 16,24,36 --max-seeds 1000 --output-prefix runs/b5_va_cd

# Stage 1: k16 (80/20 k8), gate >= 0.45
!python -m rl.ppo {PPO_BASE} --relay-pool runs/b5_tr_cd_k16.jsonl,runs/b5_tr_cd_k8.jsonl --relay-pool-weights 0.80,0.20 --relay-ratio 1.0 --relay-max-turns 32 --eval-relay-pool runs/b5_va_cd_k16.jsonl --init-weights runs/synced_ckpts/k8.pt --stop-best-fitness 0.45 --env-seed-start 73000000 --out runs/kaggle_b5_k16_v06ab1_k1_s42
# Stage 2: k24 (80/20 k16), gate >= 0.35
!python -m rl.ppo {PPO_BASE} --relay-pool runs/b5_tr_cd_k24.jsonl,runs/b5_tr_cd_k16.jsonl --relay-pool-weights 0.80,0.20 --relay-ratio 1.0 --relay-max-turns 48 --eval-relay-pool runs/b5_va_cd_k24.jsonl --init-weights runs/kaggle_b5_k16_v06ab1_k1_s42/best_ppo.pt --stop-best-fitness 0.35 --env-seed-start 74000000 --out runs/kaggle_b5_k24_v06ab1_k1_s42
# Stage 3: k36 (80/20 k24), gate >= 0.25
!python -m rl.ppo {PPO_BASE} --relay-pool runs/b5_tr_cd_k36.jsonl,runs/b5_tr_cd_k24.jsonl --relay-pool-weights 0.80,0.20 --relay-ratio 1.0 --relay-max-turns 72 --eval-relay-pool runs/b5_va_cd_k36.jsonl --init-weights runs/kaggle_b5_k24_v06ab1_k1_s42/best_ppo.pt --stop-best-fitness 0.25 --env-seed-start 75000000 --out runs/kaggle_b5_k36_v06ab1_k1_s42

!tar -czf /kaggle/working/vic666_b5_v06ab1_k1_seq_s42.tar.gz runs/kaggle_b5_*_v06ab1_k1_s42/ runs/b5_tr_cd_*.jsonl runs/b5_va_cd_*.jsonl
```

### 셀 B-5b. [트랙 2 · 병렬 선택 · `v0.6a + b1~b5 K=1` **20열** · `T120` 순차 `k16 → k24 → k36`]
*(동일 구조에 `b2~b5` + `--obs-cities-columns 20` 추가; `k8.pt` 16열→20열 무손실 자동 확장)*

```python
import os
if not os.path.exists("/kaggle/working/vic666reg/.git"):
    !git clone https://github.com/lywjkl2-rgb/vic666reg.git /kaggle/working/vic666reg
    !pip install -q gymnasium numpy psutil pytest ruff
else:
    !git -C /kaggle/working/vic666reg pull --ff-only
%cd /kaggle/working/vic666reg
!git log -n 1 --oneline
!python -m eval.sync_ckpts pull --aliases k8 --dest runs/synced_ckpts

COMMON = "--stage medieval --max-turns 120 --difficulty prince --obs-cities-columns 20 --continue-after-capital --victory-capitals 1 --timeout-reward-mode yield_gap --conquest-edge-fixes --rome-capture-effects --peace-treaty --loyalty --amenities --war-weariness --ai-noncapital-walls"
PPO_BASE = f"{COMMON} --env sim --profile local_rtx3050 --workers 4 --envs-per-worker 3 --steps 1024 --mode sparse --arch v8 --obs-units-layout nearest_14_10 --obs-cities-layout cap_reserve_1 --gamma-mode turn --gamma 0.995 --gae-lambda-mode turn --gae-lambda 0.97 --no-bootstrap-on-truncation --critic-warmup-updates 3 --entropy-coef 0.002 --logit-mean-l2-coef 0.01 --logit-l2-coef 0.0002 --eval-at-start --sil-coef 0 --shaping-coef 0.05 --weight-decay 0.0001 --lr 1e-4 --lr-schedule adaptive --lr-max 1.5e-4 --target-kl 0.02 --eval-jobs 4 --eval-interval 5 --eval-seeds 32 --eval-policy greedy --compact-log --min-stage-updates 15 --updates 50 --seed 42"

!python -m rl.relay {COMMON} --jobs 4 --target capture_countdown --policies conquest --size 128 --seed-start 4800000 --turns-before-capture 8,16,24,36 --max-seeds 2560 --output-prefix runs/b5b_tr_cd
!python -m rl.relay {COMMON} --jobs 4 --target capture_countdown --policies conquest --size 32 --seed-start 4850000 --turns-before-capture 16,24,36 --max-seeds 1000 --output-prefix runs/b5b_va_cd

!python -m rl.ppo {PPO_BASE} --relay-pool runs/b5b_tr_cd_k16.jsonl,runs/b5b_tr_cd_k8.jsonl --relay-pool-weights 0.80,0.20 --relay-ratio 1.0 --relay-max-turns 32 --eval-relay-pool runs/b5b_va_cd_k16.jsonl --init-weights runs/synced_ckpts/k8.pt --stop-best-fitness 0.40 --env-seed-start 76000000 --out runs/kaggle_b5b_k16_v06b5_k1_s42
!python -m rl.ppo {PPO_BASE} --relay-pool runs/b5b_tr_cd_k24.jsonl,runs/b5b_tr_cd_k16.jsonl --relay-pool-weights 0.80,0.20 --relay-ratio 1.0 --relay-max-turns 48 --eval-relay-pool runs/b5b_va_cd_k24.jsonl --init-weights runs/kaggle_b5b_k16_v06b5_k1_s42/best_ppo.pt --stop-best-fitness 0.30 --env-seed-start 77000000 --out runs/kaggle_b5b_k24_v06b5_k1_s42
!python -m rl.ppo {PPO_BASE} --relay-pool runs/b5b_tr_cd_k36.jsonl,runs/b5b_tr_cd_k24.jsonl --relay-pool-weights 0.80,0.20 --relay-ratio 1.0 --relay-max-turns 72 --eval-relay-pool runs/b5b_va_cd_k36.jsonl --init-weights runs/kaggle_b5b_k24_v06b5_k1_s42/best_ppo.pt --stop-best-fitness 0.20 --env-seed-start 78000000 --out runs/kaggle_b5b_k36_v06b5_k1_s42

!tar -czf /kaggle/working/vic666_b5b_v06b5_k1_seq_s42.tar.gz runs/kaggle_b5b_*_v06b5_k1_s42/ runs/b5b_tr_cd_*.jsonl runs/b5b_va_cd_*.jsonl
```

---

## 3. 보조 검증 셀 (200시드 자동 A/B 비교)

### 셀 B-1. [`v0.6a + b1~b5` 200시드 기준선 비교 (`eval.sync_ckpts kaggle-eval`)]
```python
import os
if not os.path.exists("/kaggle/working/vic666reg/.git"):
    !git clone https://github.com/lywjkl2-rgb/vic666reg.git /kaggle/working/vic666reg
    !pip install -q gymnasium numpy psutil pytest ruff
else:
    !git -C /kaggle/working/vic666reg pull --ff-only
%cd /kaggle/working/vic666reg
!python -m eval.sync_ckpts kaggle-eval \
  --stage medieval --max-turns 120 --difficulty prince --obs-cities-columns 20 \
  --continue-after-capital --victory-capitals 1 --timeout-reward-mode yield_gap \
  --conquest-edge-fixes --rome-capture-effects --peace-treaty --loyalty --amenities --war-weariness \
  --seed-start 276000 --episodes 200 --eval-policy greedy --jobs 4 \
  --output /kaggle/working/ab_v06b5_k1_s276000.json
```

---

## 4. [완료 기록] `Gate-G` · `Gate-H` · `Gate-I` 돌파 및 `B-2~B-4` 진단 (2026-12-26)

| 트랙 | 핵심 결과 | 판정 |
|---|---|---|
| **`50a1b` (`Gate-G prince`)** | `k1 0.906` · `k4 0.875` · `k8 0.625` · `asm 0.594` · **`contact 0.219 (@u20)`** (`RAM 1.26 GB`) | ✅ 통과 |
| **`H-1` (`Gate-H king`)** | `k1/k2 0.969` · `k4 0.875` · `k8 0.750` · **`hp150 0.594`** · `contact 0.094` (`h_hp150 15.6% > 교사 12.5%`) | ✅ 통과 |
| **`I-1` (`Gate-I emperor`)** | `k1 1.000` · `k2 0.969` · `k4 0.938` · `k8 0.625` · **`hp150 0.344 (@u20)`** (`i1_hp150 37.5% > 교사 31.2%`, `i1_k8 pass 0.5%`) | ✅ 통과 |
| `B-2` (`T1` 100%) | 내정 `+37.6%`, `rollout_conquests 0/414` | ❌ 실패 |
| `B-3` (`50:50 k8+T1`, `T80`) | `fresh` 정복 1건(`iter 3`), 검증 `0/32` (`pass 97%` 고착) | ❌ 실패 |
| `B-4` (`50:50 k24/16/8+T1`, `T120`) | `u10`에 `k8 93.8%/k16 50%/k24 31.2%` 급등 후 `fresh T1` 패배 충격으로 **`FT 99.6%/PASS 78.7%` 파국적 망각** | ❌ 실패 |

- *Downloads 정리*: 진단 완료된 `vic666_b4_v06ab1_k1_cd24_s42.tar.gz`는 **삭제 가능**합니다.

---

## 5. 자주 겪는 오류 (트러블슈팅)

| 오류 메시지 | 원인 | 해결 |
|---|---|---|
| `Queued...` 10분 이상 지속 | `Accelerator: GPU T4 x2` 무료 GPU 대기열 | **`Accelerator: None`** (CPU 전용, `--no-amp` 추가)으로 변경하면 즉시 시작 |
| `Gate-I` 풀 생성만 ~9시간 | 구버전 `rl.relay` 1코어 직렬 | `A52` 병합 후 **`--relay-jobs 4`** (또는 `rl.relay --jobs 4`) 사용 (~3배 단축) |
| `Kernel died unexpectedly` | 초안 대화형(`▶`) 세션 유휴 끊김 | 우측 상단 **`Save Version → Save & Run All (Commit)`** 사용 |
| `unrecognized arguments: --jobs` | `A52` 병합 전 실행 | PR `#166` 병합 후 `!git pull` 실행 |
