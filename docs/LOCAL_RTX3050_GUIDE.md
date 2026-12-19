# 로컬 노트북(RTX 3050 4GB) 장기 학습 실행 가이드 (docs/LOCAL_RTX3050_GUIDE.md)

> **최신화 기준**: `PR #55 (S18)` + `PR #56 (A18 Gemini 대행)` + `PR #57 (H19)` 병합 기준 (`CONTRACT v0.3.5` · 2026-12-19)  
> **대상 환경**: Windows 11 · Ryzen 5 5600H (6C/12T) · RAM 16 GB · RTX 3050 Laptop 4 GB (예산: **VRAM ≤ 2.5 GB**, **CPU RAM ≤ 4.0 GB**)

---

## 0. RTX 3050 Laptop 4GB 실기 실측 누적 기록 (1차~11차)

| 회차 | 실험 | VRAM (`reserved`) | Windows 피크 RAM | 핵심 성과 | 판정 |
|---|---|---|---|---|---|
| 1~4차 | `a02` · `a03` · `a05` · `a09` 트랙 A | `54~74 MiB` | `1.89~3.31 GB` | 고대·고전 `30/30` 생존 · `L2=0.624` · RAM `-43%` | ✅ 통과 |
| 5차 | `a09_rtx_med` 트랙 B (중세 716.8k) | `54.0 MiB` | `2.10 GB` (4w) | **`VIC-Diversity (greedy)` 중세 신 `29/30 (96.7%)` · `VIC-Classic` (`28/30`) 첫 추월 + `L2=0.402`!** | ✅ 통과 (정복 ⬜ 미관측) |
| 6차 | `a09_rtx_med_full` 트랙 C (`rl.evolve`) | `74.0 MiB` | `1.69 GB` (4w) | **MAP-Elites `2/64 → 8/64` (4배)**, `VIC-Diversity (stoch)` 군단병 **`0.233`/판(7배)** | ✅ 통과 (정복 ⬜ 미관측) |
| 7차 | `a12_rtx_prince` Gate-1 (왕자 T56) | `54.0 MiB` | `1.95 GiB` (4w) | `captured_ai_capitals 0/0` → Step 2 생략 확정 | ✅ 통과 (정복 ⬜ 미관측) |
| 8차 | Gate-A (`hp25→hp50`) + Gate-B (`6w×2e`) | `54.0 MiB` | `2.289 GB` (`6w×2e`) | **최초 RTX 3050 정복 103회 돌파(`hp25` 63 + `hp50` 40)** · Windows `6w×2e` `607~657 steps/s` | ✅ 통과 |
| 9차 | Gate-C (`c15_hp75→hp100→hp150→contact`) | `54.0 MiB` | `2.308 GB` (`6w×2e`) | `hp75` 71승(`best 31.25%`) → `hp100` 19승 → `hp150` 2승 → **`contact` 1승(최초 무제한 접촉 돌파!)** | ✅ 통과 |
| 10차 | Gate-D (`A16` 다중 풀 혼합 `d16_hp100→hp150→contact`) | `54.0 MiB` | `2.344 GB` (`6w×2e`) | `d16_hp100` 52승(2.7배↑), `d16_hp150` 23승(11.5배↑ · 최초 보류 `best=6.25%` 돌파!), `d16_contact` 4승(4배↑) | ✅ 통과 (`hp150` 보류 돌파!) |
| **11차** | **Gate-E (`e17_contact` 3-풀 혼합 `50/30/20`, 40회)** | **`54.0 MiB`** | **`~2.34 GB`** (`6w×2e`) | `A17` 풀별 로깅으로 핵심 원인 특정: **`22승` 중 `hp75` `21/97 (21.65%, SIL 95.5% 독점)`**, `hp150` `1/128 (0.78%)`, `contact` `0/237 (0.00%)` → Step 3 보류, **Gate-F 숙련도 게이트(`≥ 25%`)** 전환 | ⚠️ 확인 필요 (SIL 독점 진단 완료) |

---

## 1. 최신 코드 동기화 (`PR #55 + #56 + #57` 병합 후)

```bat
cd %USERPROFILE%\vic666reg
git pull origin main
.venv\Scripts\activate
```

> **`A18` (PR #56) 메모리 절감 적용**: 다중 풀 학습 시 메인 프로세스의 훈련 `SnapshotPool` 객체가 메타데이터 조회 직후 즉시 해제되어 상주 RAM(최대 ~300 MB)을 절감합니다. 기존 `runs/c15_*` 왕자 풀은 100% 하위 호환되므로 그대로 재사용하세요.

---

## 2. [Gate-F · 지금 실행!] 25 HP 미세 계단(`hp100 → hp125 → hp150`) + 숙련도 게이트(`≥ 25%`)

> **Gate-F 핵심 원칙 (보상 편향 0%, 기존 코드로 즉시 실행 가능)**:
> 1. **25 HP 미세 계단(`hp100 → hp125 → hp150`)** + **바로 직전 단계만 `20%` 혼합(`0.80,0.20`)**해 `hp75`가 `hp150`의 SIL 버퍼를 독점하지 못하도록 차단합니다.
> 2. **숙련도 게이트**: 반드시 **`pool_conq["0"]`(현재 목표 풀 자체 정복 수) ≥ 25** AND **보류 `best ≥ 0.25` (4/16)** 달성 시에만 다음 계단으로 승급합니다.
> 3. 만약 `f18_hp100`이 35회 후에도 정체(`best < 0.18`)되면 무리하게 넘기지 말고 멈춘 뒤, **`S19` 물리 진단 + 12/23 05:00 복귀할 6.3 아스트라(`A19`)의 알고리즘 개선(풀별 균형 SIL 버퍼 + 공개 적 수도 HP 진행도 기반 비편향 셰이핑 검토)**으로 돌파합니다.

### Step 1 — `hp125` 풀 생성 + 계단 1 (`f18_hp100`: `hp100 80% + hp75 20%`, 35회)

```bat
python -m rl.relay --stage medieval --difficulty prince --target siege_contact --policies conquest --max-known-hp 125 --size 32 --seed-start 3700000 --output runs/f18_tr_hp125.jsonl
python -m rl.relay --stage medieval --difficulty prince --target siege_contact --policies conquest --max-known-hp 125 --size 16 --seed-start 3800000 --output runs/f18_va_hp125.jsonl

set "OPT=--env sim --stage medieval --difficulty prince --profile local_rtx3050 --workers 6 --envs-per-worker 2 --steps 512 --mode sparse --sil-coef 0.1 --sil-capacity 8192 --sil-updates 2 --amp --lr 1e-4 --lr-schedule adaptive --target-kl 0.02 --eval-jobs 4 --eval-interval 5 --eval-seeds 16 --compact-log"
python -m rl.ppo %OPT% --updates 35 --env-seed-start 50000000 --relay-pool runs/c15_tr_hp100.jsonl,runs/c15_tr_hp75.jsonl --relay-pool-weights 0.80,0.20 --eval-relay-pool runs/c15_va_hp100.jsonl --relay-max-turns 14 --init-weights runs/c15_hp75/best_ppo.pt --out runs/f18_hp100
```

- 별도 CMD 창 실시간 감시: `python -m rl.watch runs/f18_hp100 --total 35 --interval 10`

### Step 2 — 계단 1 (`f18_hp100`) 숙련도 게이트 점검

```bat
python -m rl.log_summary runs/f18_hp100/train.jsonl
python -c "import json; rows=[json.loads(l) for l in open('runs/f18_hp100/train.jsonl')]; b=[r['best_ppo_fitness'] for r in rows if r.get('best_ppo_fitness') is not None]; pe={}; pc={}; [([pe.__setitem__(k, pe.get(k,0)+v) for k,v in (r.get('rollout_pool_episodes') or {}).items()], [pc.__setitem__(k, pc.get(k,0)+v) for k,v in (r.get('rollout_pool_conquests') or {}).items()]) for r in rows]; print('f18_hp100: pool_eps=', pe, 'pool_conq=', pc, 'best=', max(b) if b else None)"
```

### Step 3 — 계단 1 통과(`best >= 0.25` 또는 `pool_conq["0"] >= 25`) 시에만 계단 2·3 진행

```bat
python -m rl.ppo %OPT% --updates 35 --env-seed-start 51000000 --relay-pool runs/f18_tr_hp125.jsonl,runs/c15_tr_hp100.jsonl --relay-pool-weights 0.80,0.20 --eval-relay-pool runs/f18_va_hp125.jsonl --relay-max-turns 18 --init-weights runs/f18_hp100/best_ppo.pt --out runs/f18_hp125
python -m rl.ppo %OPT% --updates 35 --env-seed-start 52000000 --relay-pool runs/c15_tr_hp150.jsonl,runs/f18_tr_hp125.jsonl --relay-pool-weights 0.80,0.20 --eval-relay-pool runs/c15_va_hp150.jsonl --relay-max-turns 22 --init-weights runs/f18_hp125/best_ppo.pt --out runs/f18_hp150
```

---

## 3. [참고 · `S18` / `H19` 도구] 30시드 전략 비교 카드 & `--strategy-diff` 리포트

```bat
python -m sim.replay_inspector --stage medieval --difficulty prince --policy classic --seeds 0:30 --json runs/base_prince_classic_30.json
python -m sim.replay_inspector --stage medieval --difficulty prince --policy conquest --seeds 0:30 --json runs/base_prince_conquest_30.json
python -m eval.discovery_report runs/eval_compare.json --strategy-diff runs/base_prince_classic_30.json runs/base_prince_conquest_30.json --out runs/f19_discovery_report.md
```
