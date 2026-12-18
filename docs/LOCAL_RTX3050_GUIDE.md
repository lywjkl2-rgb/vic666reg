# 로컬 노트북(RTX 3050 4GB) 장기 학습 실행 가이드 (docs/LOCAL_RTX3050_GUIDE.md)

이 가이드는 사용자 노트북(**Windows 11 · Ryzen 5 5600H 6C/12T · RAM 16GB · RTX 3050 Laptop 4GB**)에서 고전·중세 장기 학습, 실시간 진행률 모니터링(`rl.watch`), 결과 자동 요약(`rl.log_summary`), 역방향 커리큘럼(`siege_contact` + `max_known_hp`) + 4단계 난이도 사다리(`prince → king → emperor → deity`)를 실행하는 공식 매뉴얼입니다.

---

## 0. RTX 3050 Laptop 4GB 실기 실측 누적 기록 (2026-12-18)

| 회차 | 실험 | VRAM (`reserved`/`alloc`) | Windows 워커 피크 RAM | 핵심 성과 | 판정 |
|---|---|---|---|---|---|
| 1차 | `a02_sim` (고대 FP32) | `54.0` / `41.4 MiB` | `3.11 GB` (4w) | `best_ppo_fitness 0.6767` | ✅ 통과 |
| 2차 | `a03_ancient` (고대 AMP) | `74.0` / `48.2 MiB` | `3.31 GB` (4w) | MAP-Elites `6/64` (`qd_score +42%`) | ✅ 통과 |
| 3차 | `a05_rtx` (고전 512k · `A05`) | `54.0` / `42.2 MiB` | **`1.89 GB` (`-43%`, 4w)** | `VIC-Diversity (greedy)` `30/30` 동률 · 최초 군단병 | ✅ 통과 |
| 4차 | `a09_rtx` 트랙 A (고전 512k · `S09+A09`) | `54.0` / `42.2 MiB` | **`2.10 GB`** (종료 `1.94 GB`) | `VIC-Zero (greedy)` `30/30` 생존 + `L2=0.624`, `kl_stop_rate 16.0%` | ✅ 통과 |
| 5차 | `a09_rtx_med` 트랙 B (중세 716.8k · `S09+A09`) | `54.0` / `42.2 MiB` | **`2.10 GB`** (종료 `1.29 GB`) | **`VIC-Diversity (greedy)` 중세 신 난이도 `29/30 (96.7%)` · 무도시 `0%` · 점수 `-0.033`으로 `VIC-Classic` (`28/30`) 첫 추월 + `L2=0.402`!** `kl_stop_rate 14.0%` | ✅ 통과 (정복 `0/30` ⬜ 미관측) |
| 6차 | `a09_rtx_med_full` 트랙 C (`rl.evolve` 24라운드) | `74.0` / `48.2 MiB` | **`1.69 GB`** (4w) | **MAP-Elites 커버리지 `2/64 → 8/64 (12.5%)` 4배 확장** (확장축 `col 1` 첫 개척), **`VIC-Diversity (stochastic)` 군단병 `0.233`/판(7배 도약) · `28/30` Classic 동률** | ✅ 통과 (정복 `0/30` ⬜ 미관측) |
| **7차** | **`a12_rtx_prince` Gate-1 (중세 왕자 T56 · 204.8k · `S12+A12`)** | **`54.00 MiB`** | **`1.95 GiB (2.10 GB)`** (4w, `worker_torch=false`) | `best_fitness 0` (iter 10), `survival 0.875/0.75`, `kl_batch_fraction 0.9656`, MAP-Elites `6/64 (9.38%)`, **`captured_ai_capitals 0 / 0`** → **Gate-1 중단 판정 (Step 2 생략, GPU 3~4시간 절약 후 `S14+A14` `max_known_hp + SIL` 직행)** | ✅ 통과 (하드웨어·게이트 검증 / 정복 ⬜ 미관측) |

---

## 1. Windows 11 성능 최적화 체크리스트 & 즉시 적용 옵션 (`H14` 확정)

### Windows 환경 설정 (CPU 쓰로틀링 및 I/O 지연 방지)
1. **전원 모드**: `설정 → 시스템 → 전원 및 배터리 → 전원 모드`를 **`최고 성능`**으로 설정 (AC 어댑터 연결 필수).
2. **쿨링 확보**: 노트북 하부 흡기구 공간 확보(받침대 권장) — Ryzen 5 5600H 연속 부하 시 열 쓰로틀링 방지.
3. **Windows Defender 예외 등록**: `Windows 보안 → 바이러스 및 위협 방지 → 제외 사항 추가`에 `%USERPROFILE%\vic666reg\runs` 폴더를 추가해 체크포인트(`.pt`)·로그(`.jsonl`) 기록 시 실시간 검사 I/O 지연을 제거합니다.

### 코드 수정 없이 즉시 적용 가능한 고속화 옵션 (`H14` 판정)
- **`eval_compare --jobs 6` (즉시 권장)**: 30시드 평가가 8회차 → **5회차**로 약 37% 단축되며 결과는 비트 단위로 100% 동일합니다.
- **`rl.ppo --workers 6` (신규 장기 실행 권장)**: 6물리코어를 활용해 롤아웃을 약 1.3배 단축합니다(예상 피크 RAM `~2.4–2.6 GB`, `4.0 GB` 예산 이내).
  - 단, 기존 4워커 실행의 `--resume`에는 섞지 말고 **신규 실행 또는 `--init-weights` 단계부터** 적용하세요.
  - 1회 업데이트 스텝 수가 `2,048 → 3,072`로 1.5배 커지므로, 총 스텝 수(예: 205k 스텝)를 맞추려면 `--updates`를 `2/3`(예: `67`회)로 조정하고 결과 보고 시 항상 **총 스텝 수**를 병기합니다.
- **`rl.ppo --eval-jobs 4` 유지**: `SubprocVecEnv`와 `EvaluationPool`이 동시에 상주하며, `--eval-seeds 8` 기준 `--eval-jobs 4`와 `6`은 모두 `ceil(8/4)=2`, `ceil(8/6)=2`로 동일한 2회차이므로 `4`를 유지하는 것이 메모리 효율적입니다.
- **`rl.ppo --eval-interval 10` (`≥100`회 장기 탐색 시 권장)**: 평가 대기 시간을 절반으로 단축합니다(`≤50`회 짧은 전이·최종 신 난이도 미세조정은 `5` 유지).

---

## 2. 최신 코드 업데이트

```bat
cd %USERPROFILE%\vic666reg
git pull origin main
.venv\Scripts\activate
```

---

## 3. 14단계 이후 표준 실행 플로우: `max_known_hp` 역방향 커리큘럼 + SIL (`S14 + A14` 병합 후)

> **중요 (Gate-1 결과 반영)**: `a12_rtx_prince` (7차 실측)에서 `T56` 출발 204.8k 스텝으로도 왕자 정복 `0/0`이 확인되었으므로, **`a12_rtx_prince` Step 2(`king → emperor → deity`)는 실행하지 마세요!**  
> 대신 `S13`(무작위 `+1.0` `0% → 35.3%`를 연 `max_known_hp=25/50`) + `A13`(SIL) + `A14`(`rl/relay.py --max-known-hp` 및 `--envs-per-worker` 고속화) 병합 직후 아래 2단계 게이트로 바로 진입합니다.

### Gate-A — 최초 `+1.0` 수도 정복 돌파 확인 (`prince` · `max_known_hp=25 → 50` + SIL)
*(정확한 `--envs-per-worker` 옵션은 `A14` 병합 직후 확정되며, 기본 구조는 아래와 같습니다)*

```bat
python -m rl.relay --stage medieval --difficulty prince --target siege_contact --max-known-hp 25 --policies conquest --size 32 --seed-start 1400000 --output runs/a14_hp25.jsonl
python -m rl.relay --stage medieval --difficulty prince --target siege_contact --max-known-hp 50 --policies conquest --size 32 --seed-start 1450000 --output runs/a14_hp50.jsonl
python -m rl.ppo --env sim --stage medieval --difficulty prince --mode sparse --profile local_rtx3050 --workers 6 --steps 512 --updates 35 --env-seed-start 11000000 --relay-pool runs/a14_hp25.jsonl --relay-ratio 1.0 --lr 1e-4 --lr-schedule adaptive --target-kl 0.02 --sil-coef 0.1 --sil-capacity 8192 --sil-updates 2 --amp --eval-seeds 8 --eval-interval 5 --eval-jobs 4 --compact-log --out runs/rtx14_hp25
python -m rl.ppo --env sim --stage medieval --difficulty prince --mode sparse --profile local_rtx3050 --workers 6 --steps 512 --updates 35 --env-seed-start 11200000 --relay-pool runs/a14_hp50.jsonl --relay-ratio 1.0 --init-weights runs/rtx14_hp25/best_ppo.pt --lr 1e-4 --lr-schedule adaptive --target-kl 0.02 --sil-coef 0.1 --sil-capacity 8192 --sil-updates 2 --amp --eval-seeds 8 --eval-interval 5 --eval-jobs 4 --compact-log --out runs/rtx14_hp50
```

- 별도 CMD 창 실시간 감시: `python -m rl.watch runs/rtx14_hp25 --total 35 --interval 10`
- 완료 후 1줄 요약: `python -m rl.log_summary runs/rtx14_hp50/train.jsonl --archive runs/rtx14_hp50/archive.json`

### Gate-B — 정복 돌파 확인 후 `T56 → T1 → king → emperor → deity` 완주 & 공식 평가
- `rtx14_hp50`에서 `rollout_conquests > 0` 및 `sil_best_return > 0` 돌파를 확인하면, `A14` 보고서에 수록되는 최신 고속화 명령(`--workers 6`, `--envs-per-worker 2`, `--jobs 6`)으로 `T56 → T1 → king → emperor → deity` 사다리를 완주하고 `eval.discovery_report --require-official` 공식 보고서를 생성합니다.
