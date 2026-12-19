# 로컬 노트북(RTX 3050 4GB) 장기 학습 실행 가이드 (docs/LOCAL_RTX3050_GUIDE.md)

> **최신화 기준**: `PR #46 (A15)` + `PR #47 (S15)` + `PR #48 (H16)` 병합 기준 (`CONTRACT v0.3.5` · 2026-12-19)  
> **대상 환경**: Windows 11 · Ryzen 5 5600H (6C/12T) · RAM 16 GB · RTX 3050 Laptop 4 GB (예산: **VRAM ≤ 2.5 GB**, **CPU RAM ≤ 4.0 GB**)

---

## 0. RTX 3050 Laptop 4GB 실기 실측 누적 기록 (1차~8차)

| 회차 | 실험 | VRAM (`reserved`) | Windows 피크 RAM | 핵심 성과 | 판정 |
|---|---|---|---|---|---|
| 1차 | `a02_sim` (고대 FP32) | `54.0 MiB` | `3.11 GB` (4w) | `best_ppo_fitness 0.6767` | ✅ 통과 |
| 2차 | `a03_ancient` (고대 AMP) | `74.0 MiB` | `3.31 GB` (4w) | MAP-Elites `6/64` (`qd_score +42%`) | ✅ 통과 |
| 3차 | `a05_rtx` (고전 512k · `A05`) | `54.0 MiB` | `1.89 GB` (`-43%`, 4w) | `VIC-Diversity (greedy)` `30/30` 동률 · 최초 군단병 | ✅ 통과 |
| 4차 | `a09_rtx` 트랙 A (고전 512k) | `54.0 MiB` | `2.10 GB` (4w) | `VIC-Zero (greedy)` `30/30` 생존 + `L2=0.624` | ✅ 통과 |
| 5차 | `a09_rtx_med` 트랙 B (중세 716.8k) | `54.0 MiB` | `2.10 GB` (4w) | **`VIC-Diversity (greedy)` 중세 신 `29/30 (96.7%)` · `VIC-Classic` (`28/30`) 첫 추월 + `L2=0.402`!** | ✅ 통과 (정복 ⬜) |
| 6차 | `a09_rtx_med_full` 트랙 C (`rl.evolve`) | `74.0 MiB` | `1.69 GB` (4w) | **MAP-Elites `2/64 → 8/64` (4배)**, `VIC-Diversity (stoch)` 군단병 **`0.233`/판(7배)** | ✅ 통과 (정복 ⬜) |
| 7차 | `a12_rtx_prince` Gate-1 (왕자 T56 · 204.8k) | `54.0 MiB` | `1.95 GiB` (4w) | `captured_ai_capitals 0/0` → Step 2 생략 확정 | ✅ 통과 (정복 ⬜) |
| **8차** | **Gate-A (`rtx13_hp25 → hp50`) + Gate-B (`contact → T56 → T1`, `A14` `6w×2e`)** | **`54.0 MiB`** | **`2.289 GB`** (`6w×2e`, `worker_torch=false`) | **최초 RTX 3050 실기 수도 정복 103회 돌파 (`hp25` 63회 + `hp50` 40회 · `sil_buf 3,091 / 2,728`)!** · Windows `6w×2e` 수집 **`606.9~657.4 steps/s`** 통과! · 단, `hp50 → contact` 직행 시 절벽(`0`회) 포착 → `king~deity` 보류 후 **Gate-C 징검다리(`hp75 → hp100 → hp150 → contact`)** 전환 | ✅ 통과 (하드웨어·Gate-A 돌파 / Gate-B 절벽 확인) |

---

## 1. Windows 11 성능 최적화 체크리스트 & 고속화 옵션 (`A14` + `A15` 확정)

1. **Windows 설정**: 전원 모드 **`최고 성능`** (AC 연결), 노트북 하부 쿨링 확보, Windows Defender 예외에 `%USERPROFILE%\vic666reg\runs` 등록.
2. **검증된 표준 옵션**:
   - `--workers 6 --envs-per-worker 2` (Windows 실측 **`607~657 steps/s`**, 피크 RAM **`2.29 GB`**, VRAM **`54.0 MiB`**)
   - `--relay-max-turns 10` (`hp75` 이하) / `12~15` (`hp100`~`contact`) — `A15` 실측 완료 에피소드 **3.05배↑**, 보상 편향 0%!
   - `--eval-relay-pool` — 릴레이 구간에서 보류 접촉 풀 승률로 `best_ppo.pt`를 정확히 선발(`latest.pt` 수동 승계 해소)!
   - `--eval-jobs 4` (학습 검증) / `eval_compare --jobs 6` (별도 30시드 평가).

---

## 2. 최신 코드 동기화 (`PR #46 + #47 + #48` 병합 후)

```bat
cd %USERPROFILE%\vic666reg
git pull origin main
.venv\Scripts\activate
```

---

## 3. [Gate-C · 지금 추천!] `hp50 → contact` 절벽 돌파 징검다리 (`A15` 병합 직후 실행)

> **질문 답변 반영**:
> 1. **`rtx_t1` 30시드 `eval_compare`**: `rtx_t1`은 정복 `0`회였으므로 **생략**하고 GPU 시간을 Gate-C에 집중하세요!
> 2. **기존 `runs/rtx13_hp50/latest.pt`에서 바로 시작하는 징검다리 (`hp75 → hp100 → hp150 → contact`)**: `PR #46 (A15)` 병합 직후 `--ladder-hp` + `--relay-max-turns` + `--eval-relay-pool`을 결합해 **한 단계씩 `rollout_conquests > 0`을 확인하며(게이트 통과 시에만 다음 줄 진행!)** 절벽을 넘깁니다!

### Step 1 — `hp75, hp100, hp150, contact` 훈련·선발 풀 단일 패스 생성 (`--ladder-hp`, ~2분)

```bat
set "P=--stage medieval --difficulty prince --policies conquest"
python -m rl.relay %P% --ladder-hp 75,100,150,none --output-prefix runs/c15_tr --size 32 --seed-start 3500000
python -m rl.relay %P% --ladder-hp 75,100,150,none --output-prefix runs/c15_va --size 16 --seed-start 3600000
```

### Step 2 — `runs/rtx13_hp50/latest.pt` → `hp75` → `hp100` → `hp150` → `contact` 단계별 게이트 돌파

*(각 줄이 끝날 때마다 `rl.log_summary` 및 `rollout_conquests`를 확인하고 **`> 0`이 유지될 때만** 다음 줄로 넘어가세요! 만약 `hp100` 또는 `hp150`에서 `0`이 나오면 멈추고 `A16` 다중 풀 혼합(`75%` 어려운 풀 + `25%` 쉬운 풀) 병합 후 재개합니다.)*

```bat
set "OPT=--env sim --stage medieval --difficulty prince --profile local_rtx3050 --workers 6 --envs-per-worker 2 --steps 512 --updates 20 --mode sparse --sil-coef 0.1 --sil-capacity 8192 --sil-updates 2 --amp --lr 1e-4 --lr-schedule adaptive --target-kl 0.02 --eval-jobs 4 --eval-interval 5 --eval-seeds 16 --compact-log"
python -m rl.ppo %OPT% --env-seed-start 30000000 --relay-pool runs/c15_tr_hp75.jsonl --eval-relay-pool runs/c15_va_hp75.jsonl --relay-max-turns 10 --init-weights runs/rtx13_hp50/latest.pt --out runs/c15_hp75
python -m rl.ppo %OPT% --env-seed-start 31000000 --relay-pool runs/c15_tr_hp100.jsonl --eval-relay-pool runs/c15_va_hp100.jsonl --relay-max-turns 12 --init-weights runs/c15_hp75/best_ppo.pt --out runs/c15_hp100
python -m rl.ppo %OPT% --env-seed-start 32000000 --relay-pool runs/c15_tr_hp150.jsonl --eval-relay-pool runs/c15_va_hp150.jsonl --relay-max-turns 15 --init-weights runs/c15_hp100/best_ppo.pt --out runs/c15_hp150
python -m rl.ppo %OPT% --env-seed-start 33000000 --relay-pool runs/c15_tr_contact.jsonl --eval-relay-pool runs/c15_va_contact.jsonl --relay-max-turns 20 --init-weights runs/c15_hp150/best_ppo.pt --out runs/c15_contact
```

### Step 3 — 단계별 1줄 요약 & `rollout_conquests` 점검

```bat
python -m rl.watch runs/c15_hp75 --total 20 --interval 10
python -m rl.log_summary runs/c15_hp75/train.jsonl
python -c "import json; rows=[json.loads(l) for l in open('runs/c15_hp75/train.jsonl')]; print('c15_hp75: conq=', sum(r.get('rollout_conquests',0) for r in rows), 'eps=', sum(r.get('completed_episodes',0) for r in rows), 'best=', max((r.get('best_ppo_fitness') or -9) for r in rows))"
```

*(위 점검 명령의 `c15_hp75`만 `c15_hp100`, `c15_hp150`, `c15_contact`로 바꿔 단계마다 확인하세요! `c15_contact`까지 정복이 유지되면 `runs/c15_contact/best_ppo.pt`에서 `T56 → T1 → king hp25 → king T1 → emperor → deity`로 이어갑니다.)*
