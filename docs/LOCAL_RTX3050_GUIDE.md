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
| **5차** | **`a09_rtx_med` 트랙 B (중세 716.8k · `S09+A09`)** | **`54.0` / `42.2 MiB`** | **`2.10 GB`** (종료 `1.29 GB`) | **`VIC-Diversity (greedy)` 중세 신 난이도 `29/30 (96.7%)` · 무도시 `0%` · 점수 `-0.033`으로 `VIC-Classic` (`28/30`, `-0.067`) 첫 추월 + `L2=0.402`!** `stochastic` 공식 평가 최초 적 도시 점령(`1/30`)·군단병(`1/30`)·과학 `326.8` 달성, `kl_stop_rate 14.0%` | ✅ 통과 (정복 `0/30` ⬜ 미관측) |

---

## 1. 최신 코드 업데이트 (PR 병합 후 필수!)

> **`No module named rl.log_summary` / `rl.watch` 오류가 뜰 때**: GitHub에서 PR을 병합한 뒤 로컬 PC에서 `git pull origin main`을 실행해야 새 모듈이 내려받아집니다!

```bat
cd %USERPROFILE%\vic666reg
git pull origin main
.venv\Scripts\activate
```

---

## 2. 트랙 C 마무리 확인 (`a09_rtx_med_full` MAP-Elites 24라운드 완료 후)

현재 진행 중인 트랙 C(`rl.evolve`)가 끝나고 `git pull`을 마치면 아래 2줄로 아카이브 8×8 맵과 최종 평가 보고서를 바로 확인하실 수 있습니다:

```bat
python -m rl.log_summary runs/a09_rtx_med_full/train.jsonl --archive runs/a09_rtx_med_full/archive.json
python -m rl.eval_compare runs/a09_rtx_med_full --env sim --stage medieval --difficulty deity --eval-policy both --seed-start 260000 --jobs 4 --strategy-card-out runs/a09_rtx_med_evolve_card.md --output runs/a09_rtx_med_evolve_eval.json
python -m eval.discovery_report runs/a09_rtx_med_evolve_eval.json --strategy-card runs/a09_rtx_med_evolve_card.md --require-official --out runs/a09_rtx_med_evolve_discovery.md
```

---

## 3. 새 UX: 한 줄 로그(`--compact-log`) & 실시간 모니터(`python -m rl.watch`) (`A11` PR #33 병합 후)

이제 긴 JSON 대신 콘솔에는 한 줄 요약만 띄우고(`train.jsonl`에는 전체 기록 보존), 별도 CMD 창에서 진행률을 깔끔하게 볼 수 있습니다:

```bat
python -m rl.watch runs/a11_prince --total 100 --interval 10
```

- `--once`를 붙이면 1회만 출력하고 즉시 종료합니다 (`python -m rl.watch runs/a11_prince --total 100 --once`).
- 반복 감시는 `Ctrl+C`로 종료합니다.

---

## 4. 0/30 정복 장벽 돌파: 난이도 커리큘럼 장기 학습 (`S11 + A11` 병합 후 바로 실행 가능 · `S12 + A12` 병합 후 `king` 단계 추가)

`S11`에서 **중세 왕자(`stage=medieval`, `difficulty=prince`)**의 수도 정복 신호가 `9/30 (30%, +0.200)`으로 가장 강하게 열리는 것이 입증되었으므로, **중세(또는 고전) 왕자 난이도에서 첫 `+1.0` 정복을 획득한 뒤 상위 난이도로 전이**합니다:

```bat
REM [1단계 · 왕자 정복 경험 확보 (204,800 스텝, 약 1~2시간)]
python -m rl.ppo --env sim --stage medieval --difficulty prince --mode conquest_draw_penalty --profile local_rtx3050 --workers 4 --steps 512 --updates 100 --env-seed-start 7000000 --lr 1e-4 --lr-schedule adaptive --target-kl 0.02 --amp --eval-seeds 8 --eval-interval 5 --eval-jobs 4 --compact-log --out runs/a11_med_prince

REM [중간 진단 확인 (비공식 진단용 — L3 브리핑 자동 차단)]
python -m rl.eval_compare runs/a11_med_prince --env sim --stage medieval --difficulty prince --seed-start 270000 --eval-policy both --jobs 4 --output runs/a11_med_prince_eval.json

REM [2단계 · 황제 전이 (S12/A12 병합 후에는 king → emperor 2단계 권장)]
python -m rl.ppo --env sim --stage medieval --difficulty emperor --mode conquest_draw_penalty --profile local_rtx3050 --workers 4 --steps 512 --updates 75 --env-seed-start 7300000 --lr 1e-4 --lr-schedule adaptive --target-kl 0.02 --amp --eval-seeds 8 --eval-interval 5 --eval-jobs 4 --compact-log --init-weights runs/a11_med_prince/best_ppo.pt --out runs/a11_med_emperor

REM [3단계 · 신 난이도 최종 전이 & 공식 held-out 평가]
python -m rl.ppo --env sim --stage medieval --difficulty deity --mode conquest_draw_penalty --profile local_rtx3050 --workers 4 --steps 512 --updates 75 --env-seed-start 7600000 --lr 1e-4 --lr-schedule adaptive --target-kl 0.02 --amp --eval-seeds 8 --eval-interval 5 --eval-jobs 4 --compact-log --init-weights runs/a11_med_emperor/best_ppo.pt --out runs/a11_med_deity
python -m rl.eval_compare runs/a11_med_deity --env sim --stage medieval --difficulty deity --seed-start 260000 --eval-policy both --jobs 4 --strategy-card-out runs/a11_med_final_card.md --output runs/a11_med_final_eval.json
python -m eval.discovery_report runs/a11_med_final_eval.json --strategy-card runs/a11_med_final_card.md --require-official --out runs/a11_med_final_discovery.md
```

- **중단 시 이어하기**: 같은 난이도·설정의 `rl.ppo` 명령 뒤에 `--resume`만 붙이면 마지막 `latest.pt`부터 재개됩니다.
