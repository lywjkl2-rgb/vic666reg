# Kaggle 무료 클라우드 학습 · 대규모 검증 가이드 (docs/KAGGLE_GUIDE.md)

> **최신화 기준**: `PR #144 (A45)` · `H51-sync` (`eval.sync_ckpts` GitHub Release 자동 동기화) 반영 · 2026-12-24 Kaggle CPU-only 실측(`k1` 10회) 반영  
> **목적**: `GPU-32` 실측 결과 우리 프로젝트는 **GPU 병목이 아닌 CPU 병목**(`VRAM 72 MiB`, `params 193k`, `k8 collect 588.8s + eval 332.1s`)입니다. 노트북을 점유하지 않고 **무료 백그라운드(최대 12시간)로 야간 학습·검증**을 수행하기 위한 실전 가이드입니다. (`AGENTS.md` 무API·보안 원칙 준수)

> [!IMPORTANT]
> 아래 모든 셀은 **내 컴퓨터 PowerShell/CMD가 아니라**, 웹 브라우저에서 접속한 **https://www.kaggle.com → `+ Create` → `New Notebook`의 코드 셀**에 붙여넣고 `Shift + Enter`(또는 `▶`)로 실행합니다.

---

## 1. 환경 비교 (로컬 vs Kaggle 실측 사양)

| 환경 | 실측 사양 | 연속 실행 | 적합성 |
|---|---|---|---|
| **Google Colab 무료** | **2 vCPU**, T4 16GB, 12GB RAM | ~2~4시간(유휴 끊김) | ⚠️ 비추천 (2 vCPU라 노트북보다 2~3배 느림) |
| **Kaggle Notebooks 무료** | **4 vCPU (`Intel Xeon @ 2.20GHz`)**, **31 GiB RAM** (`available 30 GiB`), GPU: T4×2 / P100 *(신규 계정은 GPU 일시 제한)* | **12시간 백그라운드 (`Save & Run All`)**, 주 30시간 GPU | **✅ 무료 주력 추천** (`k1` 10회 실측: **`col 95.4s, ev 5.7s, avg_sps 643.8, RSS 1,098.1 MiB, ppo_wall 262.8s`** — 로컬과 `col+ev` **98.2% 동급**, RAM 절반 이하!) |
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

## 3. 실행 셀 템플릿 (`A45` + `H51-sync` 실제 CLI 호환)

### 셀 1. 사양 확인 전용 (선택 — 셀 2-A를 바로 실행하면 자동 클론·설치되므로 생략 가능)
```python
import os
if not os.path.exists("/kaggle/working/vic666reg/.git"):
    !git clone https://github.com/lywjkl2-rgb/vic666reg.git /kaggle/working/vic666reg
    !pip install -q gymnasium numpy psutil pytest ruff
else:
    !git -C /kaggle/working/vic666reg pull --ff-only
%cd /kaggle/working/vic666reg
!lscpu | grep -E "Model name|CPU\(s\):"
!free -h
!nvidia-smi --query-gpu=name,memory.total --format=csv || echo "CPU-only session"
```

### 셀 2-A. [CPU 전용 · `None` · 권장] 최신 체크포인트 자동 동기화 + 대규모 검증 (`eval.sync_ckpts kaggle-eval`)
> **수동 Dataset 업로드 불필요!** (이전의 `/kaggle/input/vic666-ckpt/best_ppo.pt` 예시 경로를 완전히 대체합니다.)  
> 로컬에서 `eval.sync_ckpts push` (또는 `run-and-push`)로 올려 둔 최신 `.pt` 가중치(`ckpt-latest` 릴리스)를 SHA-256 검증 후 자동 다운로드해 `rl.eval_compare` + `eval.discovery_report`까지 한 번에 실행합니다. **PR #146 병합 후에는 매 테스트마다 이 셀 1개만 그대로 다시 실행**하면 됩니다.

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

*(로컬에서 수동으로 최신 체크포인트만 올릴 때: `.venv\Scripts\python.exe -m eval.sync_ckpts push` — `.pt` 가중치만 화이트리스트로 허용, 원본 게임 파일·API 키·실기 로그 원천 차단.)*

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

### 셀 2-C. [CPU 전용(`--no-amp`) 또는 GPU 해금 후] 장기 학습 (`rl.run_gate`, `A45` 반영)
> **`A45` 반영**: `--workers 4 --envs-per-worker 3 --eval-jobs 4 --no-amp`를 지원하므로 CPU 전용(`None`)에서도 `rl.run_gate`를 바로 실행할 수 있습니다. (GPU `T4 x2` / `P100` 해금 시 `--no-amp`만 빼세요.)

```python
%cd /kaggle/working/vic666reg
!python -m rl.run_gate --preset gate_g --train-size 128 --val-size 32 \
  --workers 4 --envs-per-worker 3 --eval-jobs 4 --no-amp \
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

- 실행 완료 후 Kaggle 오른쪽 **Output** 탭에서 `ab_latest.json` · `ab_latest.md` (또는 학습 시 `vic666_runs.tar.gz` / `vic666_cpu_bench.tar.gz`)를 다운로드해 로컬 `runs/`에서 분석할 수 있습니다.
- 속도 비교 시 **셀 2-B** 로그의 **`sps`**, **`col=...s`**, **`ev=...s`**를 로컬 기준(`GPU-33 k1`: `sps 655.9`, `col 94.1s, ev 6.5s`)과 대조합니다.

---

## 5. 2026-12-24 Kaggle CPU-only 실측 요약 (`k1` 10회, 로컬 `GPU-33 k1` 대조)

| 항목 | 로컬 (`Ryzen 5 5600H + RTX 3050`) | Kaggle 무료 CPU-only (`Xeon 2.20GHz · 4 vCPU`) | 해석 |
|---|---:|---:|---|
| **`collect` / `eval`** | `94.1s` / `6.5s` | **`95.4s` / `5.7s`** | **`collect+eval` 98.2% 동급** (평가 오히려 12% 빠름) |
| **평균 `sps`** | `655.9` | **`643.8`** | 거의 동일 |
| **최대 `RSS`** | `2,329.2 MiB` | **`1,098.1 MiB`** | 절반 이하 (`31 GiB` 중 3.5%) |
| **`update + io` / `ppo_wall`** | — (GPU 가속) | `161.7s` / `262.8s` | CPU 학습 시 약 `16.2s/iter` 추가 *(무료 노트북 2~4개 병렬 운용 권장, 유료 클라우드 결제 보류)* |

- **`A45` 병합 후 `rl.run_gate` CPU-only 예시**: `python -m rl.run_gate --preset gate_g --train-size 128 --val-size 32 --workers 4 --envs-per-worker 3 --eval-jobs 4 --no-amp --arch v7 --logit-l2-coef 0.001 --eval-at-start --dry-run`

---

## 6. 자주 겪는 오류 (트러블슈팅)

| 오류 메시지 | 원인 | 해결 |
|---|---|---|
| `ValueError: Checkpoint not found: /kaggle/input/vic666-ckpt/best_ppo.pt` (및 `ab_s276000.json` `FileNotFoundError`) | 구버전 수동 Dataset 예시 경로를 체크포인트 업로드 없이 실행 | **PR #146 병합 후 셀 2-A(`eval.sync_ckpts kaggle-eval`)로 교체** — GitHub Release `ckpt-latest`에서 자동 다운로드하므로 수동 Dataset 업로드가 필요 없습니다 |
| `No module named 'rl'` | 작업 디렉터리가 `/kaggle/working/vic666reg`가 아님 | 셀 상단에 `%cd /kaggle/working/vic666reg` 포함(셀 2-A·2-C에 기본 내장) |
| `Your account is too new to use accelerators` | 신규 계정의 일시 GPU 제한 | 오른쪽 `Session options → Accelerator`를 **`None`**으로 변경 후 CPU-only 셀(2-A / 2-B / 2-C `--no-amp`) 실행 |
