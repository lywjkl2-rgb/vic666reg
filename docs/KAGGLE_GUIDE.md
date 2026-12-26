# Kaggle 무료 클라우드 학습 · 대규모 검증 가이드 (docs/KAGGLE_GUIDE.md)

> **최신화 기준**: `H57` (**`Gate-I` `emperor` 5단계 전 단계 통과 돌파! `i1_hp150 37.5% > 교사 31.2%` + `i1_k8 pass 0.5%` 확보 · `B-3` 4시드 진단 반영 → `B-4` `T120` 장기 카운트다운 브릿지 신설**) · `origin/main` (PR #163 `A51` · #164 `S51` · `H57` 병합 후) · 2026-12-26  
> **목적**: 실측 결과 우리 프로젝트는 **GPU 병목이 아닌 CPU 병목**(`VRAM 48~116 MiB`, `params 194k`)입니다. Kaggle 무료 CPU-only(`4 vCPU`, `RAM ≤ 1.30 GB`)로 **`Gate-G` (`prince`) · `Gate-H` (`king`) · `Gate-I` (`emperor`)** 를 3연속 돌파했으므로, 주력 학습·대규모 검증 85%를 Kaggle 무료 백그라운드(`Save Version → Save & Run All`)로 운용합니다.

> [!IMPORTANT]
> 1. 아래 Kaggle 셀은 **내 컴퓨터 PowerShell/CMD가 아니라**, 웹 브라우저에서 접속한 **https://www.kaggle.com → `+ Create` → `New Notebook`의 코드 셀**에 붙여넣고 실행합니다.
> 2. 장시간 실행은 반드시 편집기에서 `▶`가 아니라 우측 상단 **`Save Version → Save & Run All (Commit)`** 으로 실행하세요! *(초안 대화형 세션은 창 최소화·유휴 시 `Kernel died unexpectedly`로 종료됩니다.)*

---

## 1. 환경 비교 및 역할 분담 (클라우드 85% : 로컬 15%)

| 환경 | 실측 사양 | 연속 실행 | 전담 역할 |
|---|---|---|---|
| **Kaggle Notebooks 무료** *(주력)* | **4 vCPU (`Intel Xeon @ 2.20GHz`)**, **31 GiB RAM** (`available 30 GiB`), GPU: T4×2 / P100 *(신규 계정은 GPU 일시 제한)* | **12시간 백그라운드 (`Save & Run All`)**, 노트북 2~3개 동시 병렬 가능 | ✅ **① 본학습(`B-4 T1→T120` · `v0.6b` 통합)** · **② 대규모 검증(200~500시드)** |
| **로컬 노트북 (RTX 3050)** *(보조)* | **Ryzen 5 5600H (6C/12T)**, 4GB VRAM, 16GB RAM | 무제한 | ✅ `git`/PR · `--dry-run` · L1 `pytest` · 3분 `rl.tactical_eval` · `eval.sync_ckpts` 회수·업로드 |
| **Google Colab 무료** | **2 vCPU**, T4 16GB, 12GB RAM | ~2~4시간(유휴 끊김) | ⚠️ 비추천 (2 vCPU라 2~3배 느림) |

---

## 2. Kaggle 노트북 기본 세팅 (우측 `Session options` 패널)

1. **Accelerator**: CPU 전용 **`None`** (`--no-amp` 포함) · GPU 해금 후에는 `GPU T4 x2` / `P100` (`--no-amp`만 제거)
2. **Internet**: **`On`** (`git clone` 및 패키지·체크포인트 다운로드용)
3. **보안 주의 (`AGENTS.md §1.3`)**: 원본 게임 파일, 개인 API 키, 실제 플레이 원본 로그·세이브·DB는 절대 업로드하지 않습니다.

---

## 3. [필수 선행 · 내 컴퓨터 CMD/PowerShell] `I-1` (`Gate-I emperor`) `ckpt-latest` 승격

`I-1`의 **`hp150.pt`** 가 `emperor va_hp150`에서 **`12/32 (37.5%)`** 로 교사(`31.2%`)를 추월했고, **`k8.pt`** 는 **`pass 0.4~0.9%`** 로 수동화가 전혀 없어 **`B-4` 출발 가중치**로 최적입니다. 아래 **1줄**을 **내 컴퓨터 CMD**에서 실행해 `ckpt-latest`에 올리세요.

```bat
cd /d C:\Users\User\vic666reg
.venv\Scripts\python.exe -m eval.sync_ckpts import-tar C:\Users\User\Downloads\vic666_kag_i_v8_lr1e4.tar.gz --dest runs\imported_ckpts --push --run-tag kag_i_v8_ml2_l2_lr1e4
```
*(위 승격 완료 후 Downloads의 `vic666_kag_i_v8_lr1e4.tar.gz`와 진단 완료된 `vic666_b3_v06ab1_k1_bridge_s42.tar.gz`는 삭제해도 됩니다. 참고: `i22_s128_v32_*` 풀 재사용이 필요하면 `vic666_kag_i_v8_lr1e4.tar.gz`만 보관하세요.)*

---

## 4. 주력 트랙 (`B-4` · `--max-turns 120` + `k8.pt` 출발 + 장기 카운트다운 브릿지)

> [!NOTE]
> **`B-3` 실패 교훈 (`H57` 4시드 해부)**: ① `k8 ↔ T1` 60턴 행동 단절로 `PASS` 로짓 고착(`pass 97%`), ② 출발 `h1_hp150` 초기 수동화(`pass 67.1%`), ③ `--max-turns 120` 누락(`T80` 기본 실행).  
> **`B-4` 해결책**: `A51` **`--max-turns 120`** + `I-1` **`k8.pt` (`pass 0.5%`) 출발** + **`k24/k16/k8` 장기 카운트다운 혼합 브릿지** (`A52`의 `rl.relay --jobs 4` 병합 후에는 `--jobs 4` 추가로 풀 생성 시간 ~3.5배 단축!).

### 셀 B-4. [`v0.6a + b1 K=1` · `T120` 장기 카운트다운(`k24/k16/k8`) 브릿지 · `Save & Run All`]
*(PR #163 `A51` · #164 `S51` · `H57` 병합 및 위 3절 `I-1` 승격 직후 실행 가능)*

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
!python -m rl.relay --stage medieval --max-turns 120 --difficulty prince \
  --continue-after-capital --victory-capitals 1 --timeout-reward-mode yield_gap \
  --conquest-edge-fixes --rome-capture-effects \
  --target capture_countdown --policies conquest --size 64 --seed-start 4600000 \
  --turns-before-capture 8,16,24 --max-seeds 2560 --output-prefix runs/b4_tr_cd
!python -m rl.ppo --stage medieval --max-turns 120 --difficulty prince --env sim --profile local_rtx3050 \
  --continue-after-capital --victory-capitals 1 --timeout-reward-mode yield_gap \
  --conquest-edge-fixes --rome-capture-effects \
  --relay-pool runs/b4_tr_cd_k24.jsonl,runs/b4_tr_cd_k16.jsonl,runs/b4_tr_cd_k8.jsonl \
  --relay-pool-weights 0.50,0.30,0.20 --relay-ratio 0.5 --relay-max-turns 48 \
  --workers 4 --envs-per-worker 3 --steps 1024 --mode sparse \
  --arch v8 --obs-units-layout nearest_14_10 --obs-cities-layout cap_reserve_1 \
  --init-weights runs/synced_ckpts/k8.pt \
  --gamma-mode turn --gamma 0.995 --gae-lambda-mode turn --gae-lambda 0.97 \
  --no-bootstrap-on-truncation --critic-warmup-updates 3 --entropy-coef 0.002 \
  --logit-mean-l2-coef 0.01 --logit-l2-coef 0.0002 --eval-at-start \
  --sil-coef 0 --shaping-coef 0.05 --weight-decay 0.0001 \
  --lr 1e-4 --lr-schedule adaptive --lr-max 1.5e-4 --target-kl 0.02 \
  --eval-jobs 4 --eval-interval 10 --eval-seeds 32 --eval-policy greedy \
  --compact-log --updates 120 --env-seed-start 72000000 --seed 42 \
  --out runs/kaggle_b4_v06ab1_k1_cd24_s42
!tar -czf /kaggle/working/vic666_b4_v06ab1_k1_cd24_s42.tar.gz runs/kaggle_b4_v06ab1_k1_cd24_s42/ runs/b4_tr_cd_*.jsonl
```
*(주의: `A51`에서 `--max-turns 120` 필수. `--eval-relay-pool` 생략 → **검증은 100% 순수 `T1→T120`**, `eval_reward`로 종료 보상 동시 추적! `A52` 병합 후에는 `rl.relay`에 `--jobs 4`를 추가하세요.)*

---

## 5. 보조 검증 셀 (200시드 자동 A/B 비교)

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
  --stage medieval --difficulty prince \
  --continue-after-capital --victory-capitals 1 --timeout-reward-mode yield_gap \
  --conquest-edge-fixes --rome-capture-effects \
  --seed-start 276000 --episodes 200 --eval-policy greedy --jobs 4 \
  --output /kaggle/working/ab_v06ab1_k1_s276000.json
```
*(옵트인 플래그 지원: `--peace-treaty` (`A49`) · `--loyalty`/`--obs-cities-columns 20` (`A50`) · `--amenities` (`A51`) · `--war-weariness`/`--max-turns 120` (`A52` 병합 후))*

---

## 6. [완료 기록] `Gate-G` · `Gate-H` · `Gate-I` 3연속 돌파 실측 (2026-12-26)

| 노트북 / 난이도 | `k1` | `k2` | `k4` | `k8` | `hp150` | `assembly` | `contact` | 최대 RAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`50a1b` (`Gate-G prince`)** | `0.90625` | `0.84375` | `0.8750` | `0.6250` | — | `0.59375` | **`0.21875 (@u20)`** | `1.26 GB` |
| **`H-1` (`Gate-H king`)** | `0.96875` | `0.96875` | `0.8750` | `0.7500` | **`0.59375`** | `0.40625` | **`0.09375 (@u55)`** | `1.30 GB` |
| **`I-1` (`Gate-I emperor`)** | **`1.0000`** | **`0.96875`** | **`0.9375`** | **`0.6250`** | **`0.34375 (@u20)`** | — | — | `1.30 GB` |

- **`H-1` `king contact` (32시드)**: **`h_hp150` `5/32 (15.6%)`** > `conquest` 교사 `4/32 (12.5%)`.
- **`I-1` `emperor va_hp150` (32시드)**: **`i1_hp150` `12/32 (37.5%)`** > `conquest` 교사 `10/32 (31.2%)` · **`i1_k8` `pass 0.4~0.9%`**.
- **`B-3` (`v0.6a+b1 K=1`, 50:50 `k8+T1`, `T80` 기본)**: 최초 `fresh` 롤아웃 정복 1건(`iter 3`), 순수 T1 검증 `0/32`(`pass 97%` 고착) → **`B-4` (`T120` + `k8.pt` + `k24/k16/k8`)** 로 대체.

---

## 7. 자주 겪는 오류 (트러블슈팅)

| 오류 메시지 | 원인 | 해결 |
|---|---|---|
| `Gate-I` 풀 생성만 **~9시간** 소요 | `rl/relay.py`가 **1코어 직렬** (`emperor` 예산 `max(n*130, 4200)`) | `A52` 병합 후 `--relay-jobs 4` 사용 또는 기존 `i22_s128_v32_*` 풀 재사용 |
| `Kernel died unexpectedly` | 초안 대화형(`▶`) 세션의 유휴/최소화 끊김 | 우측 상단 **`Save Version → Save & Run All (Commit)`** 으로 실행 |
| `unrecognized arguments: --war-weariness` | `A52` 병합 전 실행 | `A52` 병합 후 `!git pull` 실행 |
| `No module named 'rl'` | 작업 디렉터리가 `/kaggle/working/vic666reg`가 아님 | 셀 상단에 `%cd /kaggle/working/vic666reg` 유지 |
| `Your account is too new to use accelerators` | 신규 계정의 일시 GPU 제한 | 오른쪽 `Session options → Accelerator`를 **`None`**으로 변경 후 CPU-only 셀 실행 |
