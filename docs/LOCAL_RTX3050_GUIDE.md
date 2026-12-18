# 로컬 노트북(RTX 3050 4GB) 장기 학습 실행 가이드 (docs/LOCAL_RTX3050_GUIDE.md)

> **최신화 기준**: `main` (`PR #39 A13` + `PR #40 S13` + `PR #41 H14` 병합 완료본 · 2026-12-18)  
> **대상 환경**: Windows 11 · Ryzen 5 5600H (6C/12T) · RAM 16 GB · RTX 3050 Laptop 4 GB (예산: **VRAM ≤ 2.5 GB**, **CPU RAM ≤ 4.0 GB**)

---

## 0. RTX 3050 Laptop 4GB 실기 실측 누적 기록 (1차~7차)

| 회차 | 실험 | VRAM (`reserved`/`alloc`) | Windows 피크 RAM | 핵심 성과 | 판정 |
|---|---|---|---|---|---|
| 1차 | `a02_sim` (고대 FP32) | `54.0` / `41.4 MiB` | `3.11 GB` (4w) | `best_ppo_fitness 0.6767` | ✅ 통과 |
| 2차 | `a03_ancient` (고대 AMP) | `74.0` / `48.2 MiB` | `3.31 GB` (4w) | MAP-Elites `6/64` (`qd_score +42%`) | ✅ 통과 |
| 3차 | `a05_rtx` (고전 512k · `A05`) | `54.0` / `42.2 MiB` | **`1.89 GB` (`-43%`, 4w)** | `VIC-Diversity (greedy)` `30/30` 동률 · 최초 군단병 | ✅ 통과 |
| 4차 | `a09_rtx` 트랙 A (고전 512k · `S09+A09`) | `54.0` / `42.2 MiB` | **`2.10 GB`** (종료 `1.94 GB`) | `VIC-Zero (greedy)` `30/30` 생존 + `L2=0.624`, `kl_stop_rate 16.0%` | ✅ 통과 |
| 5차 | `a09_rtx_med` 트랙 B (중세 716.8k · `S09+A09`) | `54.0` / `42.2 MiB` | **`2.10 GB`** (종료 `1.29 GB`) | **`VIC-Diversity (greedy)` 중세 신 난이도 `29/30 (96.7%)` · 무도시 `0%` · 점수 `-0.033`으로 `VIC-Classic` (`28/30`) 첫 추월 + `L2=0.402`!** `kl_stop_rate 14.0%` | ✅ 통과 (정복 `0/30` ⬜ 미관측) |
| 6차 | `a09_rtx_med_full` 트랙 C (`rl.evolve` 24라운드) | `74.0` / `48.2 MiB` | **`1.69 GB`** (4w) | **MAP-Elites 커버리지 `2/64 → 8/64 (12.5%)` 4배 확장** (확장축 `col 1` 첫 개척), **`VIC-Diversity (stochastic)` 군단병 `0.233`/판(7배 도약) · `28/30` Classic 동률** | ✅ 통과 (정복 `0/30` ⬜ 미관측) |
| **7차** | **`a12_rtx_prince` Gate-1 (중세 왕자 T56 · 204.8k · `S12+A12`)** | **`54.00 MiB`** | **`1.95 GiB (2.10 GB)`** (4w, `worker_torch=false`) | `best_fitness 0` (iter 10), `survival 0.875/0.75`, `kl_batch_fraction 0.9656`, MAP-Elites `6/64 (9.38%)`, **`captured_ai_capitals 0 / 0`** → **Step 2 생략 확정 (GPU 3~4시간 절약)** | ✅ 통과 (게이트 검증 / 정복 ⬜ 미관측) |

---

## 1. Windows 11 성능 최적화 체크리스트 & 즉시 적용 옵션 (`H14` 확정)

### Windows 환경 설정 (실행 전 1회 점검)
1. **전원 모드**: `설정 → 시스템 → 전원 및 배터리 → 전원 모드` → **`최고 성능`** (AC 전원 연결 필수).
2. **쿨링 확보**: 노트북 하부 흡기 공간 확보(받침대 권장) — Ryzen 5 5600H 연속 부하 열 쓰로틀링 방지.
3. **Windows Defender 예외 등록**: `Windows 보안 → 바이러스 및 위협 방지 → 제외 사항 추가`에 `%USERPROFILE%\vic666reg\runs` 폴더 추가(`.pt`/`.jsonl` 실시간 검사 지연 제거).

### 검증된 고속화 옵션 규칙
| 옵션 | 권장 설정 | 이유 |
|---|---|---|
| `eval_compare --jobs` | **`6`** (즉시 권장) | 30시드 평가 `8 → 5`회차(~37% 단축), 결과 100% 비트 동일 |
| `rl.ppo --workers` | **`6`** (신규 실행 권장) | 6코어 활용(~1.3× 단축), 예상 피크 RAM `~2.4–2.6 GB` (`≤ 4.0 GB`). 단, 기존 4워커 실행 `--resume`에는 미혼합, 보고 시 **총 스텝 수(`workers × steps × updates`)** 병기 |
| `rl.ppo --eval-jobs` | **`4` 유지** | `SubprocVecEnv`와 동시 상주, `--eval-seeds 8`에서 `4`와 `6` 모두 동일 2회차 |
| `rl.ppo --eval-interval` | 단기(`≤50회`) **`5`** / 장기(`≥100회`) **`10`** | 장기 탐색 시 평가 대기 절반 절감 |

---

## 2. 최신 코드 동기화 (Windows CMD)

```bat
cd %USERPROFILE%\vic666reg
git pull origin main
.venv\Scripts\activate
```

---

## 3. [지금 바로 실행 가능 · `main` 검증 완료] Gate-A: `max_known_hp=25 → 50` + SIL 실기 정복 돌파

> **배경**: `a12_rtx_prince` (7차)에서 `T56` 출발 왕자 정복이 `0/0`이었으므로 **Step 2는 실행하지 마세요.**  
> 대신 현재 `main`에 이미 병합된 **`S13`의 `play_to_siege_contact(..., max_known_hp=25/50)`**(무작위 `+1.0` `35.3% / 19.7%`!)와 **`A13`의 범용 SIL(`--sil-coef 0.1`)**을 바로 연결해, RTX 3050에서 **최초 백지 RL 실환경 수도 정복(`+1.0`) 돌파 + Windows CUDA SIL 메모리 실측**을 지금 당장 실행할 수 있습니다!
> *(주의: `rl.relay --max-known-hp` 공식 CLI 옵션은 `A14`에서 추가될 예정이므로, 아래 Step 1은 현재 `main`의 `sim.snapshot_pool`을 직접 호출하는 검증 완료 1줄 명령을 사용합니다.)*

### Step 1 — `hp25` & `hp50` 역방향 커리큘럼 풀 생성 (각 ~1분, Windows CMD 1줄씩 실행)

```bat
python -c "from pathlib import Path; from bridge.classic_policy import VICClassicConquestPolicy; from rl.relay import env_config, load_pool; from sim.env import Civ6EraEnv; from sim.snapshot_pool import SnapshotPool, play_to_siege_contact; env = Civ6EraEnv(env_config(Civ6EraEnv, 'medieval', 'prince')); p = SnapshotPool(); [p.add(s) for sd in range(1400000, 1400300) if len(p) < 32 and (s := play_to_siege_contact(env, VICClassicConquestPolicy().select_action, sd, max_known_hp=25, max_turn=79)) is not None]; out = Path('runs/a13_hp25.jsonl'); out.parent.mkdir(parents=True, exist_ok=True); p.save(out); load_pool(out, 'medieval', 'prince'); print('Saved', len(p), 'hp25 snapshots to', out)"
python -c "from pathlib import Path; from bridge.classic_policy import VICClassicConquestPolicy; from rl.relay import env_config, load_pool; from sim.env import Civ6EraEnv; from sim.snapshot_pool import SnapshotPool, play_to_siege_contact; env = Civ6EraEnv(env_config(Civ6EraEnv, 'medieval', 'prince')); p = SnapshotPool(); [p.add(s) for sd in range(1450000, 1450300) if len(p) < 32 and (s := play_to_siege_contact(env, VICClassicConquestPolicy().select_action, sd, max_known_hp=50, max_turn=79)) is not None]; out = Path('runs/a13_hp50.jsonl'); out.parent.mkdir(parents=True, exist_ok=True); p.save(out); load_pool(out, 'medieval', 'prince'); print('Saved', len(p), 'hp50 snapshots to', out)"
```

### Step 2 — Gate-A 실기 학습: `hp25` (35회 = 107.5k 스텝) → `hp50` (35회 = 107.5k 스텝) (`--workers 6 --sil-coef 0.1`)

```bat
python -m rl.ppo --env sim --stage medieval --difficulty prince --mode sparse --profile local_rtx3050 --workers 6 --steps 512 --updates 35 --env-seed-start 11000000 --relay-pool runs/a13_hp25.jsonl --relay-ratio 1.0 --lr 1e-4 --lr-schedule adaptive --target-kl 0.02 --sil-coef 0.1 --sil-capacity 8192 --sil-updates 2 --amp --eval-seeds 8 --eval-interval 5 --eval-jobs 4 --compact-log --out runs/rtx13_hp25
python -m rl.ppo --env sim --stage medieval --difficulty prince --mode sparse --profile local_rtx3050 --workers 6 --steps 512 --updates 35 --env-seed-start 11200000 --relay-pool runs/a13_hp50.jsonl --relay-ratio 1.0 --init-weights runs/rtx13_hp25/best_ppo.pt --lr 1e-4 --lr-schedule adaptive --target-kl 0.02 --sil-coef 0.1 --sil-capacity 8192 --sil-updates 2 --amp --eval-seeds 8 --eval-interval 5 --eval-jobs 4 --compact-log --out runs/rtx13_hp50
```

- **별도 CMD 창 실시간 진행률 감시**:
  ```bat
  python -m rl.watch runs/rtx13_hp25 --total 35 --interval 10
  ```
- **중단 시 이어하기**: 같은 명령 끝에 `--resume` 추가 (단, `--workers 6` 유지 필수).

### Step 3 — 결과 1줄 요약 + `rollout_conquests` / `sil_best_return` 집계 + 30시드 `T1` 왕자 평가 (`--jobs 6`)

```bat
python -m rl.log_summary runs/rtx13_hp25/train.jsonl --archive runs/rtx13_hp25/archive.json
python -m rl.log_summary runs/rtx13_hp50/train.jsonl --archive runs/rtx13_hp50/archive.json
python -c "import json; rows=[json.loads(l) for l in open('runs/rtx13_hp25/train.jsonl')]; print('hp25: rollout_conquests=', sum(r.get('rollout_conquests',0) for r in rows), 'max_sil_ret=', max(r.get('sil_best_return',0) or 0 for r in rows), 'peak_rss_GB=', round(max(r['rss_bytes'] for r in rows)/1e9,3), 'peak_vram_MiB=', round(max(r.get('cuda_peak_reserved',0) for r in rows)/1048576,2))"
python -c "import json; rows=[json.loads(l) for l in open('runs/rtx13_hp50/train.jsonl')]; print('hp50: rollout_conquests=', sum(r.get('rollout_conquests',0) for r in rows), 'max_sil_ret=', max(r.get('sil_best_return',0) or 0 for r in rows), 'peak_rss_GB=', round(max(r['rss_bytes'] for r in rows)/1e9,3), 'peak_vram_MiB=', round(max(r.get('cuda_peak_reserved',0) for r in rows)/1048576,2))"
python -m rl.eval_compare runs/rtx13_hp50 --env sim --stage medieval --difficulty prince --ppo-checkpoint best_ppo.pt --seed-start 270000 --eval-policy both --jobs 6 --output runs/rtx13_hp50_prince_eval.json
```

> **결과 공유 체크포인트 (로컬 GPU 보조 채팅으로 분석 시 포함 요청 항목)**:
> 1. `rtx13_hp25` / `rtx13_hp50` 각각의 **`rollout_conquests` 합계**, **`max_sil_ret` (`+1.0` 돌파 여부!)**, **`sil_buffer_size`**
> 2. Windows 6워커 + SIL 실측 **`rss_bytes` 피크 (4.0 GB 이내 여부)**, **`cuda_peak_reserved` 피크 (2.5 GB 이내 여부)**, `worker_torch=false`
> 3. `rtx13_hp50_prince_eval.json`의 `T1` 30시드 왕자 정복률·생존율·평균 점수

---

## 4. [다음 단계 · `S14 + A14` 병합 후] Gate-B: 고속화 전체 사다리 완주 (`T56 → T1 → king → emperor → deity`)

- `S14` (`play_to_siege_ladder` 4배 빠른 풀 생성 + `sim/` 가속)와 `A14` (`rl.relay --max-known-hp`, `torch.inference_mode()`, `--envs-per-worker 2` Sub-batching)가 `main`에 병합되면, **`runs/rtx13_hp50/best_ppo.pt`를 `--init-weights`로 그대로 이어받아** `contact → T56 → T1 → king → emperor → deity` 사다리를 고속 완주하고 공식 보고서(`eval.discovery_report --require-official`)를 생성합니다!
