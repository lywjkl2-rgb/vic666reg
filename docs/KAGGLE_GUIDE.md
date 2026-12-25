# Kaggle 무료 클라우드 학습 · 대규모 검증 가이드 (docs/KAGGLE_GUIDE.md)

> **최신화 기준**: `PR #155 (S48)` · `PR #156 (H54)` · **`H55` (`50a1b` `Gate-G` 사상 최초 돌파 반영 + `Gate-H king` & `v0.6a+b1 T1→T120` 2트랙 신설 + `.tar.gz` 다운로드 절차 명시)** · `origin/main @ f977d84` · 2026-12-25  
> **목적**: 실측 결과 우리 프로젝트는 **GPU 병목이 아닌 CPU 병목**(`VRAM 48~76 MiB`, `params 194k`)입니다. `50a1b`(`v8` 처음부터, `lr 1e-4/1.5e-4`, `RAM ≤ 1.26 GB`)가 Kaggle 무료 CPU-only로 **`Gate-G` 6단계 전 구간을 단 120회(`u20×6`)만에 돌파(`contact 0.21875`)**했으므로, 주력 학습·대규모 검증 85%를 Kaggle 무료 백그라운드(`Save Version → Save & Run All`)로 운용합니다.

> [!IMPORTANT]
> 1. 아래 모든 셀은 **내 컴퓨터 PowerShell/CMD가 아니라**, 웹 브라우저에서 접속한 **https://www.kaggle.com → `+ Create` → `New Notebook`의 코드 셀**에 붙여넣고 실행합니다.
> 2. 장시간 실행은 반드시 편집기에서 `▶`가 아니라 우측 상단 **`Save Version → Save & Run All (Commit)`** 으로 실행하세요! *(초안 대화형 세션은 창 최소화·유휴 시 `Kernel died unexpectedly`로 종료됩니다.)*

---

## 1. 환경 비교 및 역할 분담 (클라우드 85% : 로컬 15%)

| 환경 | 실측 사양 | 연속 실행 | 전담 역할 |
|---|---|---|---|
| **Kaggle Notebooks 무료** *(주력)* | **4 vCPU (`Intel Xeon @ 2.20GHz`)**, **31 GiB RAM** (`available 30 GiB`), GPU: T4×2 / P100 *(신규 계정은 GPU 일시 제한)* | **12시간 백그라운드 (`Save & Run All`)**, 노트북 2~3개 동시 병렬 가능 | ✅ **① 본학습(`Gate-H king` · `v0.6a+b1 T1→T120`)** · **② 대규모 검증(200~500시드)** (`col+ev` 로컬 **98.2% 동급**, RAM 절반 이하) |
| **로컬 노트북 (RTX 3050)** *(보조)* | **Ryzen 5 5600H (6C/12T)**, 4GB VRAM, 16GB RAM | 무제한 | ✅ `git`/PR · `--dry-run` · L1 `pytest` · 3분 `rl.tactical_eval` · `eval.sync_ckpts` 회수·업로드 |
| **Google Colab 무료** | **2 vCPU**, T4 16GB, 12GB RAM | ~2~4시간(유휴 끊김) | ⚠️ 비추천 (2 vCPU라 2~3배 느림) |

---

## 2. Kaggle 노트북 기본 세팅 (우측 `Session options` 패널)

1. **Accelerator**: CPU 전용 **`None`** (`--no-amp` 포함) · GPU 해금 후에는 `GPU T4 x2` / `P100` (`--no-amp`만 제거)
2. **Internet**: **`On`** (`git clone` 및 패키지·체크포인트 다운로드용)
3. **보안 주의 (`AGENTS.md §1.3`)**: 원본 게임 파일, 개인 API 키, 실제 플레이 원본 로그·세이브·DB는 절대 업로드하지 않습니다.

---

## 3. [필수 선행] Kaggle Output `.tar.gz` 다운로드 & 로컬 `ckpt-latest` 승격 방법

`50a1b`가 전 단계 신기록(`k8 0.625`, `assembly 0.594`, `contact 0.219 @u20`)을 세웠으므로, 먼저 `contact.pt`를 GitHub Release `ckpt-latest`에 올려 다음 노트북들이 자동 내려받게 합니다.

1. **https://www.kaggle.com** 접속 → 왼쪽 메뉴 **`Code`** → **`Your Work`** 클릭.
2. 목록에서 완료된 노트북(예: **`50a1b`**)을 클릭해 **뷰어(Viewer)** 화면을 엽니다.
   - *(편집 화면이 열렸다면 우측 상단 `Save Version` 옆 숫자 배지 클릭 → 완료 버전 옆 `...` → **`Open in Viewer`** 클릭)*
3. 뷰어 화면의 **`Output`** 탭(상단 탭 또는 우측 패널)을 클릭합니다.
4. **`vic666_kag_v8_lr1e4.tar.gz`** 에 마우스를 올리고 오른쪽 **다운로드 아이콘(↓)** 클릭 → `C:\Users\User\Downloads\`에 저장.
5. 로컬 CMD/PowerShell에서 아래 **1줄**로 안전 추출 + SHA-256 `ckpt-latest` 자동 승격:
   ```bat
   cd /d C:\Users\User\vic666reg
   .venv\Scripts\python.exe -m eval.sync_ckpts import-tar C:\Users\User\Downloads\vic666_kag_v8_lr1e4.tar.gz --dest runs\imported_ckpts --push --run-tag kag_v8_ml2_l2_lr1e4
   ```
   *(추출만 할 때는 `--push --run-tag ...` 생략. `.tar.gz` 내부에서 화이트리스트 `.pt`만 안전 추출하며 경로 탈출·심링크·비 `.pt` 파일은 자동 차단됩니다.)*

---

## 4. 주력 트랙 (`Gate-G` 돌파 이후 · 2트랙 병렬 `Save & Run All`)

> [!NOTE]
> 아래 2셀은 위 3절의 **`import-tar --push`** 완료 직후 서로 다른 새 Kaggle 노트북에서 **동시 병렬 실행**합니다. (`A49` 병합 전이면 `--eval-interval 10` 줄만 빼고 실행하세요.)

### 셀 H-1. [트랙 1 · `Gate-H` `king` 난이도 돌파 · `Save & Run All`]
`50a1b`의 `contact.pt`에서 출발해 `king` 난이도 `k1..hp150..contact` 7단계를 검증합니다.

```python
import os
if not os.path.exists("/kaggle/working/vic666reg/.git"):
    !git clone https://github.com/lywjkl2-rgb/vic666reg.git /kaggle/working/vic666reg
    !pip install -q gymnasium numpy psutil pytest ruff
else:
    !git -C /kaggle/working/vic666reg pull --ff-only
%cd /kaggle/working/vic666reg
!git log -n 1 --oneline
!python -m eval.sync_ckpts pull --aliases contact --dest runs/synced_ckpts
!python -m rl.run_gate --preset gate_h --train-size 128 --val-size 32 \
  --workers 4 --envs-per-worker 3 --eval-jobs 4 --no-amp \
  --arch v8 --gamma-mode turn --gamma 0.98 --gae-lambda-mode turn --gae-lambda 0.95 \
  --init-weights runs/synced_ckpts/contact.pt \
  --run-tag kag_h_v8_ml2_l2_lr1e4 --handover-weights best --min-stage-updates 20 \
  --steps 512 --updates 70 \
  --obs-units-layout nearest_14_10 --obs-cities-layout cap_reserve_1 \
  --no-bootstrap-on-truncation --critic-warmup-updates 3 --entropy-coef 0.002 \
  --logit-mean-l2-coef 0.01 --logit-l2-coef 0.0002 --eval-at-start \
  --sil-eviction episode_uniform --sil-max-per-episode 64 --sil-balance-pools \
  --sil-max-per-seed 4 --sil-coef 0 --shaping-coef 0.05 --weight-decay 0.0001 \
  --lr 1e-4 --lr-max 1.5e-4 --eval-policy greedy --stop-on-gate-pass
!tar -czf /kaggle/working/vic666_kag_h_v8_lr1e4.tar.gz runs/
```

### 셀 B-2. [트랙 2 · `v0.6a + b1` 1단계 `T1→T120` `K=1` 본게임 통합 학습 · 야간 `Save & Run All`]
`50a1b`의 `contact.pt`에서 출발해 **T1부터 내정+확장+정복을 통합 학습**하여 `VIC-Classic` 기준선(`38.5%`)에 도전합니다.

```python
import os
if not os.path.exists("/kaggle/working/vic666reg/.git"):
    !git clone https://github.com/lywjkl2-rgb/vic666reg.git /kaggle/working/vic666reg
    !pip install -q gymnasium numpy psutil pytest ruff
else:
    !git -C /kaggle/working/vic666reg pull --ff-only
%cd /kaggle/working/vic666reg
!git log -n 1 --oneline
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
  --sil-coef 0 --weight-decay 0.0001 --lr 1e-4 --lr-schedule adaptive --lr-max 1.5e-4 --target-kl 0.02 \
  --eval-jobs 4 --eval-interval 10 --eval-seeds 32 --eval-policy greedy \
  --compact-log --updates 120 --env-seed-start 70000000 --seed 42 \
  --out runs/kaggle_v06ab1_k1_s42
!tar -czf /kaggle/working/vic666_v06ab1_k1_s42.tar.gz runs/kaggle_v06ab1_k1_s42/
```

---

## 5. 보조 검증 셀 (200시드 자동 A/B 비교)

### 셀 B-1. [`v0.6a + b1` 200시드 기준선 비교 (`eval.sync_ckpts kaggle-eval`)]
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
  --conquest-edge-fixes --rome-capture-effects \
  --seed-start 276000 --episodes 200 --eval-policy greedy --jobs 4 \
  --output /kaggle/working/ab_v06ab1_k1_s276000.json
```
*(참고: `--peace-treaty`는 `A49` 병합 후, `--loyalty`는 `A50` 병합 후 사용 가능)*

---

## 6. [완료 기록] `Gate-G` 돌파 실측 (`50a1a` vs `50a1b`, 2026-12-25)

| 노트북 | 학습률 | `k1` | `k2` | `k4` | **`k8`** | **`assembly`** | **`contact`** | 최대 RAM |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `a-1-v8` (`0c87633`) | `5e-5 / 1e-4` | `0.9375` | `0.84375` | `0.78125` | `0.59375` | `0.4375` | `0.1875` (`@u35`) | `1.27 GB` |
| `50a1a` (`f977d84`) | `5e-5 / 1e-4` | `0.9375` | `0.84375` | `0.78125` | `0.59375` | `0.4375` | `0.1875` (`@u35`) | `1.26 GB` |
| **`50a1b` (`f977d84`)** | **`1e-4 / 1.5e-4`** | `0.90625` | `0.84375` | **`0.8750`** | **`0.6250`** | **`0.59375`** | **`0.21875` (`@u20`)** | `1.26 GB` |

---

## 7. 자주 겪는 오류 (트러블슈팅)

| 오류 메시지 | 원인 | 해결 |
|---|---|---|
| `Kernel died unexpectedly` | 초안 대화형(`▶`) 세션의 유휴/최소화 끊김 | 우측 상단 **`Save Version → Save & Run All (Commit)`** 으로 실행 |
| `ValueError: Checkpoint not found: /kaggle/input/vic666-ckpt/best_ppo.pt` | 구버전 수동 Dataset 경로 사용 | `eval.sync_ckpts kaggle-eval` 사용 (GitHub Release `ckpt-latest` 자동 다운로드) |
| `unrecognized arguments: --peace-treaty` / `--loyalty` | `A49` / `A50` 병합 전 실행 | 각 PR 병합 후 `!git pull` 실행 |
| `No module named 'rl'` | 작업 디렉터리가 `/kaggle/working/vic666reg`가 아님 | 셀 상단에 `%cd /kaggle/working/vic666reg` 유지 |
| `Your account is too new to use accelerators` | 신규 계정의 일시 GPU 제한 | 오른쪽 `Session options → Accelerator`를 **`None`**으로 변경 후 CPU-only 셀 실행 |
