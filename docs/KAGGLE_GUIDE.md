# Kaggle 무료 클라우드 학습 · 대규모 검증 가이드 (docs/KAGGLE_GUIDE.md)

> **최신화 기준**: `main @ 3da438b` (`A44` 병합 완료 · 2026-12-24 Kaggle 실기 사양 확인 반영)  
> **목적**: `GPU-32` 실측 결과 우리 프로젝트는 **GPU 병목이 아닌 CPU 병목**(`VRAM 72 MiB`, `params 193k`, `k8 collect 588.8s + eval 332.1s`)입니다. 노트북을 점유하지 않고 **무료 백그라운드(최대 12시간)로 야간 학습·검증**을 수행하기 위한 실전 가이드입니다. (`AGENTS.md` 무API·보안 원칙 준수)

> [!IMPORTANT]
> 아래 모든 셀은 **내 컴퓨터 PowerShell/CMD가 아니라**, 웹 브라우저에서 접속한 **https://www.kaggle.com → `+ Create` → `New Notebook`의 코드 셀**에 붙여넣고 `Shift + Enter`(또는 `▶`)로 실행합니다.

---

## 1. 환경 비교 (로컬 vs Kaggle 실측 사양)

| 환경 | 실측 사양 | 연속 실행 | 적합성 |
|---|---|---|---|
| **Google Colab 무료** | **2 vCPU**, T4 16GB, 12GB RAM | ~2~4시간(유휴 끊김) | ⚠️ 비추천 (2 vCPU라 노트북보다 2~3배 느림) |
| **Kaggle Notebooks 무료** | **4 vCPU (`Intel Xeon @ 2.20GHz`)**, **31 GiB RAM** (`available 30 GiB`), GPU: T4×2 / P100 *(신규 계정은 GPU 일시 제한)* | **12시간 백그라운드 (`Save & Run All`)**, 주 30시간 GPU | ✅ 야간 백그라운드 · CPU 전용 실행 가능 *(단, 2.2GHz 4 vCPU라 속도는 셀 2-B 실측 후 판단)* |
| **로컬 노트북 (RTX 3050)** | **Ryzen 5 5600H (6C/12T)**, 4GB VRAM, 16GB RAM | 무제한 | ✅ 빠른 실험·디버깅 1순위 (`GPU-32`: `sps 714~730`) |

---

## 2. Kaggle 노트북 기본 세팅 (우측 `Session options` 패널)

1. **Accelerator**:
   - **CPU 전용 실행 / 신규 계정 GPU 제한 시**: **`None`** *(→ 셀 2-A 또는 셀 2-B 사용; `rl.run_gate`는 내부 `--amp` 때문에 CPU 전용에서 에러남)*
   - **GPU 해금 후 장기 학습 (`rl.run_gate`)**: **`GPU T4 x2`** 또는 **`GPU P100`** *(→ 셀 2-C 사용)*
   - *(참고: 신규 계정에서 `Your account is too new to use accelerators` 경고가 뜨면 `None`으로 바꿔 CPU 전용으로 바로 실행할 수 있습니다.)*
2. **Internet**: **`On`** (`git clone` 및 패키지 설치용)
3. **보안 주의 (`AGENTS.md §1.3`)**: 원본 게임 파일, 개인 API 키, 실제 플레이 원본 로그·세이브·DB는 절대 업로드하지 않습니다.

---

## 3. 실행 셀 템플릿 (`main @ 3da438b` 실제 CLI 호환)

### 셀 1. 저장소 클론 · 패키지 설치 · 사양 확인 (공통)
```python
!git clone https://github.com/lywjkl2-rgb/vic666reg.git
%cd vic666reg
!pip install -q gymnasium numpy psutil pytest ruff
!lscpu | grep -E "Model name|CPU\(s\):"
!free -h
!nvidia-smi --query-gpu=name,memory.total --format=csv || echo "CPU-only session"
```

### 셀 2-A. [CPU 전용 · `None`] 체크포인트 비교 (`rl.eval_compare`)
> **현재 제약 (`eval_compare.py`)**: `--episodes` 인자는 **아직 미지원**(고정 30시드), `--jobs`는 최대 **6**(`choices=range(1, 7)`)입니다. 30시드를 넘는 대규모 검증은 추후 `rl/` PR 반영 전까지 아래처럼 `--seed-start`를 30씩 바꿔 여러 번 실행합니다.

```python
# 체크포인트를 Kaggle Dataset으로 업로드한 뒤 경로를 맞춰 실행
!python -m rl.eval_compare \
  --extra-checkpoints cand=/kaggle/input/vic666-ckpt/best_ppo.pt,base=/kaggle/input/vic666-ckpt/legacy_best.pt \
  --env sim --stage medieval --difficulty prince \
  --seed-start 276000 --eval-policy greedy --jobs 4 \
  --output /kaggle/working/ab_s276000.json
!python -m eval.discovery_report /kaggle/working/ab_s276000.json \
  --out /kaggle/working/ab_s276000.md
```

### 셀 2-B. [CPU 전용 · `None`] 속도 측정 · `A44` 반영 `k1` 직접 실행 (`rl.relay` + `rl.ppo`)
> `rl.run_gate`는 내부에서 `--amp`(CUDA 필수)를 켜므로, CPU 전용 세션에서는 **`--amp`를 뺀 `rl.ppo`를 직접 실행**합니다. (`ppo.py`가 자동으로 CPU를 선택하며 `--workers 4 --envs-per-worker 3`으로 Kaggle 4 vCPU에 맞춥니다.)  
> 속도 확인만 할 때는 `--updates 10`, 본격 학습 시에는 `--updates 70`으로 올리세요.

```python
!python -m rl.relay --stage medieval --difficulty prince --target capture_countdown \
  --policies conquest --size 128 --seed-start 4100000 --turns-before-capture 1,2,4,8 \
  --max-seeds 800 --output-prefix runs/k_tr_cd
!python -m rl.relay --stage medieval --difficulty prince --target capture_countdown \
  --policies conquest --size 32 --seed-start 4200000 --turns-before-capture 1,2,4,8 \
  --max-seeds 400 --output-prefix runs/k_va_cd
!python -m rl.ppo --stage medieval --difficulty prince --env sim --profile local_rtx3050 \
  --workers 4 --envs-per-worker 3 --steps 512 --mode sparse \
  --sil-coef 0.0 --sil-capacity 8192 --sil-updates 2 \
  --lr 5e-5 --lr-schedule adaptive --lr-max 1e-4 --target-kl 0.02 \
  --eval-jobs 4 --eval-interval 5 --eval-seeds 32 --compact-log --updates 10 \
  --env-seed-start 60000000 --out runs/k_bench_k1 \
  --relay-max-turns 4 --eval-relay-pool runs/k_va_cd_k1.jsonl --relay-pool runs/k_tr_cd_k1.jsonl \
  --no-bootstrap-on-truncation --sil-balance-pools --min-stage-updates 10 \
  --arch v7 --eval-policy greedy --obs-units-layout nearest_14_10 --obs-cities-layout cap_reserve_1 \
  --critic-warmup-updates 3 --sil-eviction episode_uniform --sil-max-per-episode 64 \
  --shaping-coef 0.05 --sil-max-per-seed 4 --weight-decay 0.0001 \
  --gamma-mode turn --gamma 0.98 --gae-lambda-mode turn --gae-lambda 0.95 \
  --handover-weights best --entropy-coef 0.002 --logit-l2-coef 0.001 --eval-at-start
!tar -czf /kaggle/working/vic666_cpu_bench.tar.gz runs/
```

### 셀 2-C. [GPU 해금 후 · `T4 x2` / `P100`] 장기 학습 (`rl.run_gate`, `A44` 반영)
> **현재 제약 (`run_gate.py`)**: `--workers`, `--envs-per-worker` 인자는 **미지원**(내부 고정 `6 / 2`)이므로 제거했습니다.

```python
!python -m rl.run_gate --preset gate_g --train-size 128 --val-size 32 \
  --arch v7 --gamma-mode turn --gamma 0.98 --gae-lambda-mode turn --gae-lambda 0.95 \
  --run-tag kaggle_v7_l2_long --handover-weights best --min-stage-updates 10 \
  --steps 512 --updates 150 \
  --obs-units-layout nearest_14_10 --obs-cities-layout cap_reserve_1 \
  --no-bootstrap-on-truncation --critic-warmup-updates 3 --entropy-coef 0.002 \
  --logit-l2-coef 0.001 --eval-at-start \
  --sil-eviction episode_uniform --sil-max-per-episode 64 --sil-balance-pools \
  --sil-max-per-seed 4 --sil-coef 0 --shaping-coef 0.05 --weight-decay 0.0001 \
  --lr 5e-5 --lr-max 1e-4 --eval-policy greedy --stop-on-gate-pass
!tar -czf /kaggle/working/vic666_runs.tar.gz runs/
```

*(팁: 장시간 작업 시 `Save Version → Save & Run All (Commit)`을 누르면 브라우저를 닫아도 최대 12시간 백그라운드로 완주됩니다.)*

---

## 4. 결과 회수

- 실행 완료 후 Kaggle 오른쪽 **Output** 탭에서 `vic666_runs.tar.gz` / `vic666_cpu_bench.tar.gz` (또는 `ab_s276000.json/.md`)를 다운로드해 로컬 `runs/`에 압축 해제하면 기존 `rl.tactical_eval` · `H*` 감사 스크립트로 그대로 분석할 수 있습니다.
- 속도 비교 시 **셀 2-B** 로그의 **`sps`**, **`col=...s`**, **`ev=...s`**를 로컬 기준(`GPU-32`: `sps 714~730`, `k8 col=588.8s, ev=332.1s`)과 대조해 무료 Kaggle 지속 사용 또는 고vCPU 시간제 클라우드(Vast.ai 등) 전환 여부를 결정합니다.

---

## 5. 추후 `rl/` 개선 시 해제되는 제약 (`A45` 예정 · 유료 고vCPU 클라우드 공용)

- `rl/eval_compare.py`: `--episodes` (기본 30) + `--jobs` 상한 완화 (`> 6`)
- `rl/run_gate.py`: 선택적 `--workers`, `--envs-per-worker`, `--eval-jobs`, `--no-amp` 오버라이드 허용
