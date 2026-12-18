# 로컬 노트북(RTX 3050 4GB) 장기 학습 실행 가이드 (docs/LOCAL_RTX3050_GUIDE.md)

> **최신화 기준**: `PR #43 (A14)` + `PR #44 (S14)` + `PR #45 (H15)` 병합 기준 (`CONTRACT v0.3.4` · 2026-12-18)  
> **대상 환경**: Windows 11 · Ryzen 5 5600H (6C/12T) · RAM 16 GB · RTX 3050 Laptop 4 GB (예산: **VRAM ≤ 2.5 GB**, **CPU RAM ≤ 4.0 GB**)

---

## 0. RTX 3050 Laptop 4GB 실기 실측 누적 기록 (1차~7차 + 현재 Gate-A 진행 중)

| 회차 | 실험 | VRAM (`reserved`/`alloc`) | Windows 피크 RAM | 핵심 성과 | 판정 |
|---|---|---|---|---|---|
| 1차 | `a02_sim` (고대 FP32) | `54.0` / `41.4 MiB` | `3.11 GB` (4w) | `best_ppo_fitness 0.6767` | ✅ 통과 |
| 2차 | `a03_ancient` (고대 AMP) | `74.0` / `48.2 MiB` | `3.31 GB` (4w) | MAP-Elites `6/64` (`qd_score +42%`) | ✅ 통과 |
| 3차 | `a05_rtx` (고전 512k · `A05`) | `54.0` / `42.2 MiB` | **`1.89 GB` (`-43%`, 4w)** | `VIC-Diversity (greedy)` `30/30` 동률 · 최초 군단병 | ✅ 통과 |
| 4차 | `a09_rtx` 트랙 A (고전 512k · `S09+A09`) | `54.0` / `42.2 MiB` | **`2.10 GB`** (종료 `1.94 GB`) | `VIC-Zero (greedy)` `30/30` 생존 + `L2=0.624`, `kl_stop_rate 16.0%` | ✅ 통과 |
| 5차 | `a09_rtx_med` 트랙 B (중세 716.8k · `S09+A09`) | `54.0` / `42.2 MiB` | **`2.10 GB`** (종료 `1.29 GB`) | **`VIC-Diversity (greedy)` 중세 신 난이도 `29/30 (96.7%)` · 무도시 `0%` · 점수 `-0.033`으로 `VIC-Classic` (`28/30`) 첫 추월 + `L2=0.402`!** `kl_stop_rate 14.0%` | ✅ 통과 (정복 `0/30` ⬜ 미관측) |
| 6차 | `a09_rtx_med_full` 트랙 C (`rl.evolve` 24라운드) | `74.0` / `48.2 MiB` | **`1.69 GB`** (4w) | **MAP-Elites 커버리지 `2/64 → 8/64 (12.5%)` 4배 확장** (확장축 `col 1` 첫 개척), **`VIC-Diversity (stochastic)` 군단병 `0.233`/판(7배 도약) · `28/30` Classic 동률** | ✅ 통과 (정복 `0/30` ⬜ 미관측) |
| 7차 | `a12_rtx_prince` Gate-1 (중세 왕자 T56 · 204.8k · `S12+A12`) | `54.00 MiB` | `1.95 GiB (2.10 GB)` (4w, `worker_torch=false`) | `best_fitness 0`, `kl_batch_fraction 0.9656`, MAP-Elites `6/64`, **`captured_ai_capitals 0 / 0`** → Step 2 생략 확정 | ✅ 통과 (정복 ⬜ 미관측) |
| **8차 (진행 중)** | **Gate-A (`rtx13_hp25 → rtx13_hp50`, `S13+A13`, 6w + SIL)** | 측정 중 | 측정 중 | **완주 후 `latest.pt`를 Gate-B(`A14` 고속화)로 그대로 승계 가능!** | 🔄 진행 중 |

---

## 1. Windows 11 성능 최적화 체크리스트 & 고속화 옵션 (`H14` + `A14` 확정)

### Windows 환경 설정 (실행 전 1회 점검)
1. **전원 모드**: `설정 → 시스템 → 전원 및 배터리 → 전원 모드` → **`최고 성능`** (AC 전원 연결 필수).
2. **쿨링 확보**: 노트북 하부 흡기 공간 확보(받침대 권장) — Ryzen 5 5600H 연속 부하 열 쓰로틀링 방지.
3. **Windows Defender 예외 등록**: `Windows 보안 → 바이러스 및 위협 방지 → 제외 사항 추가`에 `%USERPROFILE%\vic666reg\runs` 폴더 추가.

### `A14` 고속화 옵션 규칙 (CPU 수집 **1.64배** 실증 · `6워커 × 2환경 = 12배치`)
| 옵션 | 권장 설정 | 이유 |
|---|---|---|
| `rl.ppo --workers --envs-per-worker` | **`--workers 6 --envs-per-worker 2`** | IPC 왕복 절반(`6,144→3,072`) + 배치 `12`로 수집 **1.64배 가속** (Linux 피크 RSS `0.841 GB`, `worker_torch=false`). 1회 업데이트 = `6 × 2 × 512 = 6,144` 전이! |
| `rl.ppo --rollout-device` | **`auto`** (기본) / 비교 시 `cpu` | CUDA 학습 중 소형 배치 추론 속도 비교 가능(`collect_steps_per_second` 확인) |
| `rl.ppo --eval-jobs` | **`4` 유지** | `SubprocVecEnv`와 동시 상주, `--eval-seeds 8`에서 `4`와 `6` 모두 동일 2회차 |
| `eval_compare --jobs` | **`6`** (즉시 권장) | 30시드 평가 `8 → 5`회차(~37% 단축), 결과 100% 비트 동일 |
| **접촉/T56 → 다음 단계 가중치 연결** | **릴레이 구간 `latest.pt`** / **`T1`부터 `best_ppo.pt`** | `A14` 핵심 발견: 릴레이 학습 중 내장 검증은 `T1` 기준이므로 접촉 구간은 `latest.pt`로 승계하고 `T1`부터 `best_ppo.pt` 사용 |

---

## 2. 최신 코드 동기화 (`PR #43 + #44 + #45` 병합 후)

```bat
cd %USERPROFILE%\vic666reg
git pull origin main
.venv\Scripts\activate
```

---

## 3. Gate-A 완주 후 이어가는 Gate-B 고속 사다리 (`A14` · `--workers 6 --envs-per-worker 2`)

> **현재 진행 중인 Gate-A (`rtx13_hp25 → rtx13_hp50`)는 중단하지 말고 완주하세요!**  
> Gate-A가 끝나면 먼저 `rl.log_summary` + `rollout_conquests` 결과를 확인한 뒤, **`runs/rtx13_hp50/latest.pt`**(또는 새로 돌린 `runs/rtx_hp50/latest.pt`)에서 아래 고속화 사다리(`contact → T56 → T1 → [선택: king hp25] → king T1 → emperor → deity`)로 이어가면 됩니다!

### (A) Gate-A 완료 직후 결과 확인 (`rtx13_hp25` / `rtx13_hp50` + 접촉 보류 평가 `rl.contact_eval`)

```bat
python -m rl.log_summary runs/rtx13_hp25/train.jsonl --archive runs/rtx13_hp25/archive.json
python -m rl.log_summary runs/rtx13_hp50/train.jsonl --archive runs/rtx13_hp50/archive.json
python -c "import json; rows=[json.loads(l) for l in open('runs/rtx13_hp25/train.jsonl')]; print('hp25: rollout_conquests=', sum(r.get('rollout_conquests',0) for r in rows), 'max_sil_ret=', max(r.get('sil_best_return',0) or 0 for r in rows), 'peak_rss_GB=', round(max(r['rss_bytes'] for r in rows)/1e9,3), 'peak_vram_MiB=', round(max(r.get('cuda_peak_reserved',0) for r in rows)/1048576,2))"
python -c "import json; rows=[json.loads(l) for l in open('runs/rtx13_hp50/train.jsonl')]; print('hp50: rollout_conquests=', sum(r.get('rollout_conquests',0) for r in rows), 'max_sil_ret=', max(r.get('sil_best_return',0) or 0 for r in rows), 'peak_rss_GB=', round(max(r['rss_bytes'] for r in rows)/1e9,3), 'peak_vram_MiB=', round(max(r.get('cuda_peak_reserved',0) for r in rows)/1048576,2))"
```

### (B) `PR #43+#44+#45` 병합 후 Gate-B 고속 전이 (1회 = 6,144전이, 단계당 20회 = 122.9k 전이)

```bat
set "POOL=--stage medieval --difficulty prince --size 32"
python -m rl.relay %POOL% --target siege_contact --policies conquest --seed-start 2000000 --output runs/rtx_contact.jsonl
python -m rl.relay %POOL% --target era --target-era 2 --policies classic,conquest,random --seed-start 2100000 --output runs/rtx_t56.jsonl
set "OPT=--env sim --stage medieval --mode sparse --profile local_rtx3050 --workers 6 --envs-per-worker 2 --steps 512 --updates 20 --rollout-device auto --sil-coef 0.1 --sil-capacity 8192 --sil-updates 2 --amp --lr 1e-4 --lr-schedule adaptive --target-kl 0.02 --eval-jobs 4 --eval-seeds 8 --eval-interval 5 --compact-log"
python -m rl.ppo %OPT% --difficulty prince --env-seed-start 22000000 --relay-pool runs/rtx_contact.jsonl --relay-ratio 0.75 --init-weights runs/rtx13_hp50/latest.pt --out runs/rtx_contact
python -m rl.ppo %OPT% --difficulty prince --env-seed-start 23000000 --relay-pool runs/rtx_t56.jsonl --relay-ratio 0.75 --init-weights runs/rtx_contact/latest.pt --out runs/rtx_t56
python -m rl.ppo %OPT% --difficulty prince --env-seed-start 24000000 --init-weights runs/rtx_t56/latest.pt --out runs/rtx_t1
```

- **왕 → 황제 → 신 전이 (`rtx_t1`에서 왕자 `T1` 정복이 확인되거나 생존이 안정되면 실행; 필요 시 `king hp25` 경유 가능)**:

```bat
python -m rl.ppo %OPT% --difficulty king --env-seed-start 25000000 --init-weights runs/rtx_t1/best_ppo.pt --out runs/rtx_king
python -m rl.ppo %OPT% --difficulty emperor --env-seed-start 26000000 --init-weights runs/rtx_king/best_ppo.pt --out runs/rtx_emperor
python -m rl.ppo %OPT% --difficulty deity --env-seed-start 27000000 --init-weights runs/rtx_emperor/best_ppo.pt --out runs/rtx_deity
python -m rl.eval_compare runs/rtx_deity --env sim --stage medieval --difficulty deity --seed-start 260000 --eval-policy both --ppo-checkpoint best_ppo.pt --jobs 6 --strategy-card-out runs/rtx_card.md --output runs/rtx_eval.json
python -m eval.discovery_report runs/rtx_eval.json --strategy-card runs/rtx_card.md --require-official --out runs/rtx_report.md
```

> **Windows RTX 3050 첫 실행 점검(`rtx_contact`)**: `--workers 6 --envs-per-worker 2` 첫 실행 시 `rss_bytes` (`≤ 4.0 GB`), `cuda_peak_reserved` (`≤ 2.5 GB`), `collect_steps_per_second`를 확인해 공유해 주세요! (선택적으로 별도 출력 폴더에서 `--rollout-device cpu`와 `auto`의 `collect_steps_per_second`를 1회 비교해 볼 수도 있습니다.)
