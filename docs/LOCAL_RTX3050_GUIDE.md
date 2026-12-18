# 로컬 노트북(RTX 3050 4GB) 장기 학습 실행 가이드 (docs/LOCAL_RTX3050_GUIDE.md)

이 가이드는 사용자 노트북(**Windows 11 · Ryzen 5 5600H · RAM 16GB · RTX 3050 Laptop 4GB**)에서 고전·중세 장기 학습, 실시간 진행률 모니터링(`rl.watch`), 결과 자동 요약(`rl.log_summary`), 4단계 난이도 커리큘럼(`prince → king → emperor → deity`)을 실행하는 공식 매뉴얼입니다.

---

## 0. RTX 3050 Laptop 4GB 실기 실측 누적 기록 (2026-12-18)

| 회차 | 실험 | VRAM (`reserved`/`alloc`) | Windows 4워커 피크 RAM | 핵심 성과 | 판정 |
|---|---|---|---|---|---|
| 1차 | `a02_sim` (고대 FP32) | `54.0` / `41.4 MiB` | `3.11 GB` | `best_ppo_fitness 0.6767` | ✅ 통과 |
| 2차 | `a03_ancient` (고대 AMP) | `74.0` / `48.2 MiB` | `3.31 GB` | MAP-Elites `6/64` (`qd_score +42%`) | ✅ 통과 |
| 3차 | `a05_rtx` (고전 512k · `A05`) | `54.0` / `42.2 MiB` | **`1.89 GB` (`-43%`)** | `VIC-Diversity (greedy)` `30/30` 동률 · 최초 군단병 | ✅ 통과 |
| 4차 | `a09_rtx` 트랙 A (고전 512k · `S09+A09`) | `54.0` / `42.2 MiB` | **`2.10 GB`** (종료 `1.94 GB`) | `VIC-Zero (greedy)` `30/30` 생존 + `L2=0.624`, `kl_stop_rate 16.0%` | ✅ 통과 |
| 5차 | `a09_rtx_med` 트랙 B (중세 716.8k · `S09+A09`) | `54.0` / `42.2 MiB` | **`2.10 GB`** (종료 `1.29 GB`) | **`VIC-Diversity (greedy)` 중세 신 난이도 `29/30 (96.7%)` · 무도시 `0%` · 점수 `-0.033`으로 `VIC-Classic` (`28/30`) 첫 추월 + `L2=0.402`!** `kl_stop_rate 14.0%` | ✅ 통과 (정복 `0/30` ⬜ 미관측) |
| **6차** | **`a09_rtx_med_full` 트랙 C (`rl.evolve` 24라운드)** | **`74.0` / `48.2 MiB`** | **`1.69 GB`** | **MAP-Elites 커버리지 `2/64 → 8/64 (12.5%)` 4배 확장** (최초 확장축 `col 1` `mean_cities=2.0` 개척 + `0.0` 엘리트 3셀), **`VIC-Diversity (stochastic)` 군단병 `0.233`/판(7기/30판, 7배 도약) · `28/30` Classic 동률 · 무도시 `3.3%`**, `rl.log_summary` & `--require-official` 정상 작동 | ✅ 통과 (정복 `0/30` ⬜ 미관측) |

---

## 1. 최신 코드 업데이트 (`PR #36 + #37 + #38` 병합 후)

```bat
cd %USERPROFILE%\vic666reg
git pull origin main
.venv\Scripts\activate
```

---

## 2. 새 UX: 한 줄 로그(`--compact-log`), 실시간 모니터(`rl.watch`), 1줄 요약(`rl.log_summary`)

- **실시간 감시 (별도 CMD 창)**:
  ```bat
  python -m rl.watch runs/a12_rtx_prince --total 100 --interval 10
  ```
  - 1회 스냅샷 조회: `python -m rl.watch runs/a12_rtx_prince --total 100 --once` (연속 감시 종료는 `Ctrl+C`)
- **완료 후 1줄 요약**:
  ```bat
  python -m rl.log_summary runs/a12_rtx_prince/train.jsonl --archive runs/a12_rtx_prince/archive.json
  ```

---

## 3. 중세 왕자 정복 파일럿 (Gate-1 · 약 1~1.5시간) → 통과 시 4단계 사다리 완주

> **권장 운영 (GPU 시간 절약 게이트)**: `A12`의 32.7k CPU 실험에서는 왕자 수도 정복이 `0/30`이었습니다. 먼저 **1단계 중세 왕자(`a12_rtx_prince`, 100회 = 204.8k 스텝)**만 실행해 `rollout_conquests > 0` 또는 왕자 30판 정복 `> 0/30`이 열리는지 확인한 뒤, 열리면 `king → emperor → deity`로 넘어가고 여전히 `0/30`이면 `S13 + A13`(`siege_contact` 역방향 커리큘럼 + SIL) 병합 후 재도전하는 것을 권장합니다!

### Step 1 — Gate-1 중세 왕자 파일럿 (CMD에서 한 줄씩 실행)

```bat
python -m rl.relay --stage medieval --difficulty prince --target-era 2 --policies classic,conquest,random --size 32 --seed-start 1300000 --output runs/a12_pool.jsonl
python -m rl.ppo --env sim --stage medieval --difficulty prince --mode conquest_draw_penalty --draw-penalty -0.25 --profile local_rtx3050 --workers 4 --steps 512 --updates 100 --env-seed-start 8100000 --relay-pool runs/a12_pool.jsonl --relay-ratio 0.75 --lr 1e-4 --lr-schedule adaptive --target-kl 0.02 --amp --eval-seeds 8 --eval-interval 5 --eval-jobs 4 --compact-log --out runs/a12_rtx_prince
python -m rl.log_summary runs/a12_rtx_prince/train.jsonl --archive runs/a12_rtx_prince/archive.json
python -m rl.eval_compare runs/a12_rtx_prince --env sim --stage medieval --difficulty prince --ppo-checkpoint best_ppo.pt --seed-start 270000 --eval-policy both --jobs 4 --output runs/a12_rtx_prince_eval.json
```

### Step 2 — Gate-1 통과 시 `king → emperor → deity` 전이 & 공식 평가

```bat
python -m rl.ppo --env sim --stage medieval --difficulty king --mode conquest_draw_penalty --draw-penalty -0.25 --profile local_rtx3050 --workers 4 --steps 512 --updates 75 --env-seed-start 8400000 --init-weights runs/a12_rtx_prince/best_ppo.pt --lr 1e-4 --lr-schedule adaptive --target-kl 0.02 --amp --eval-seeds 8 --eval-interval 5 --eval-jobs 4 --compact-log --out runs/a12_rtx_king
python -m rl.ppo --env sim --stage medieval --difficulty emperor --mode conquest_draw_penalty --draw-penalty -0.25 --profile local_rtx3050 --workers 4 --steps 512 --updates 75 --env-seed-start 8700000 --init-weights runs/a12_rtx_king/best_ppo.pt --lr 1e-4 --lr-schedule adaptive --target-kl 0.02 --amp --eval-seeds 8 --eval-interval 5 --eval-jobs 4 --compact-log --out runs/a12_rtx_emperor
python -m rl.ppo --env sim --stage medieval --difficulty deity --mode sparse --profile local_rtx3050 --workers 4 --steps 512 --updates 100 --env-seed-start 9000000 --init-weights runs/a12_rtx_emperor/best_ppo.pt --lr 1e-4 --lr-schedule adaptive --target-kl 0.02 --amp --eval-seeds 8 --eval-interval 5 --eval-jobs 4 --compact-log --out runs/a12_rtx_deity
python -m rl.eval_compare runs/a12_rtx_deity --env sim --stage medieval --difficulty deity --ppo-checkpoint best_ppo.pt --seed-start 260000 --eval-policy both --jobs 4 --strategy-card-out runs/a12_rtx_card.md --output runs/a12_rtx_eval.json
python -m eval.discovery_report runs/a12_rtx_eval.json --require-official --strategy-card runs/a12_rtx_card.md --out runs/a12_rtx_report.md
```

- **중단 시 이어하기**: 같은 난이도·설정의 `rl.ppo` 명령 뒤에 `--resume`만 붙이면 마지막 `latest.pt`부터 재개됩니다.
