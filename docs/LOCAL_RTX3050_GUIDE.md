# 로컬 노트북(RTX 3050 4GB) 장기 학습 실행 가이드 (docs/LOCAL_RTX3050_GUIDE.md)

> **최신화 기준**: `PR #52 (S17)` + `PR #53 (A17 Gemini 대행)` + `PR #54 (H18)` 병합 기준 (`CONTRACT v0.3.5` · 2026-12-19)  
> **대상 환경**: Windows 11 · Ryzen 5 5600H (6C/12T) · RAM 16 GB · RTX 3050 Laptop 4 GB (예산: **VRAM ≤ 2.5 GB**, **CPU RAM ≤ 4.0 GB**)

---

## 0. RTX 3050 Laptop 4GB 실기 실측 누적 기록 (1차~10차)

| 회차 | 실험 | VRAM (`reserved`) | Windows 피크 RAM | 핵심 성과 | 판정 |
|---|---|---|---|---|---|
| 1~4차 | `a02` · `a03` · `a05` · `a09` 트랙 A | `54~74 MiB` | `1.89~3.31 GB` | 고대·고전 `30/30` 생존 · `L2=0.624` · RAM `-43%` | ✅ 통과 |
| 5차 | `a09_rtx_med` 트랙 B (중세 716.8k) | `54.0 MiB` | `2.10 GB` (4w) | **`VIC-Diversity (greedy)` 중세 신 `29/30 (96.7%)` · `VIC-Classic` (`28/30`) 첫 추월 + `L2=0.402`!** | ✅ 통과 (정복 ⬜) |
| 6차 | `a09_rtx_med_full` 트랙 C (`rl.evolve`) | `74.0 MiB` | `1.69 GB` (4w) | **MAP-Elites `2/64 → 8/64` (4배)**, `VIC-Diversity (stoch)` 군단병 **`0.233`/판(7배)** | ✅ 통과 (정복 ⬜) |
| 7차 | `a12_rtx_prince` Gate-1 (왕자 T56) | `54.0 MiB` | `1.95 GiB` (4w) | `captured_ai_capitals 0/0` → Step 2 생략 확정 | ✅ 통과 (정복 ⬜) |
| 8차 | Gate-A (`hp25→hp50`) + Gate-B (`6w×2e`) | `54.0 MiB` | `2.289 GB` (`6w×2e`) | **최초 RTX 3050 정복 103회 돌파(`hp25` 63 + `hp50` 40)** · Windows `6w×2e` `607~657 steps/s` | ✅ 통과 |
| 9차 | Gate-C (`c15_hp75→hp100→hp150→contact`) | `54.0 MiB` | `2.308 GB` (`6w×2e`) | `hp75` 71승(`best 31.25%`) → `hp100` 19승 → `hp150` 2승 → **`contact` 1승(최초 무제한 접촉 돌파!)** | ✅ 통과 |
| **10차** | **Gate-D (`A16` 다중 풀 혼합 `d16_hp100→hp150→contact`)** | **`54.0 MiB`** | **`2.344 GB`** (`6w×2e`, `worker_torch=false`) | **`d16_hp100` 52승(2.7배↑ · `sil_buf 5,958`)**, **`d16_hp150` 23승(11.5배↑ · 최초 보류 양수 `best=6.25%` 돌파!)**, **`d16_contact` 4승(4배↑)** · 단, `contact` 보류 `0/16` → **Gate-E (`50/30/20` 3-풀 혼합 · `max_turns=30` · `updates=40`)** 진입 | ✅ 통과 (`hp150` 보류 돌파!) |

---

## 1. 최신 코드 동기화 (`PR #52 + #53 + #54` 병합 후)

```bat
cd %USERPROFILE%\vic666reg
git pull origin main
.venv\Scripts\activate
```

> **호환 안내 (`S17` `contract_version = "0.3.5"`)**: 기존 `runs/c15_*` 왕자 풀은 태그가 없는 구형이지만 `S17`에서 100% 하위 호환이 검증되었으므로 그대로 재사용하시면 됩니다! (`A17` 병합 후부터는 `train.jsonl`에 풀별 정복 수 `rollout_pool_conquests`가 자동 기록됩니다.)

---

## 2. [Gate-E · 지금 추천! (옵션 1 채택)] 3-풀 혼합 + 30턴 확장으로 `contact` 보류 정복 돌파!

> **로컬 질문 답변**: **옵션 1(`contact 50% + hp150 30% + hp75 20%` 3-풀 혼합 · `--relay-max-turns 30` · `--updates 40`)을 채택합니다!** (`T56` 소규모 테스트인 옵션 2는 `contact` 보류 `> 0/16` 확인 이후로 미룹니다.)  
> **이유**: `d16_contact`는 `hp150`을 건너뛰고 `max_turns=20`으로 너무 일찍 잘렸습니다(200 HP 접촉 → 함락에는 ~25~30턴 필요). 이제 `A17`의 풀별 정복 로깅으로 **`"0"` (`contact` 자체) 정복 수와 `"1"`(`hp150`) / `"2"`(`hp75`) 정복 수를 정확히 분리 관측**하면서 200 HP 정복을 뚫습니다!

### Step 1 — `e17_contact` 3-풀 혼합 (`runs/d16_hp150/best_ppo.pt` 승계 · 40회 = 245.8k 전이, 약 30~40분)

```bat
set "OPT=--env sim --stage medieval --difficulty prince --profile local_rtx3050 --workers 6 --envs-per-worker 2 --steps 512 --mode sparse --sil-coef 0.1 --sil-capacity 8192 --sil-updates 2 --amp --lr 1e-4 --lr-schedule adaptive --target-kl 0.02 --eval-jobs 4 --eval-interval 5 --eval-seeds 16 --compact-log"
python -m rl.ppo %OPT% --updates 40 --env-seed-start 45000000 --relay-pool runs/c15_tr_contact.jsonl,runs/c15_tr_hp150.jsonl,runs/c15_tr_hp75.jsonl --relay-pool-weights 0.50,0.30,0.20 --eval-relay-pool runs/c15_va_contact.jsonl --relay-max-turns 30 --init-weights runs/d16_hp150/best_ppo.pt --out runs/e17_contact
```

- 별도 CMD 창 실시간 감시: `python -m rl.watch runs/e17_contact --total 40 --interval 10`

### Step 2 — 풀별 정복 분리 집계(`"0"` = `contact` 순수 정복!) + 48판 보류 `contact` 정밀 비교

```bat
python -m rl.log_summary runs/e17_contact/train.jsonl
python -c "import json; rows=[json.loads(l) for l in open('runs/e17_contact/train.jsonl')]; b=[r['best_ppo_fitness'] for r in rows if r.get('best_ppo_fitness') is not None]; pe={}; pc={}; [([pe.__setitem__(k, pe.get(k,0)+v) for k,v in (r.get('rollout_pool_episodes') or {}).items()], [pc.__setitem__(k, pc.get(k,0)+v) for k,v in (r.get('rollout_pool_conquests') or {}).items()]) for r in rows]; print('e17_contact: total_conq=', sum(r.get('rollout_conquests',0) for r in rows), 'pool_eps=', pe, 'pool_conq=', pc, 'sil_buf=', rows[-1].get('sil_buffer_size',0), 'best=', max(b) if b else None)"
python -m rl.contact_eval runs/c15_va_contact.jsonl runs/d16_hp150/best_ppo.pt runs/e17_contact/best_ppo.pt --seed 42 --repeats 3 > runs/e17_contact_eval.json
type runs\e17_contact_eval.json
```

### Step 3 — `e17_contact` 보류 정복 `> 0` (또는 `pool_conq["0"] >= 3`) 통과 시 → `T56` 혼합 → `prince T1`

```bat
python -m rl.relay --stage medieval --difficulty prince --target era --target-era 2 --policies classic,conquest,random --size 32 --seed-start 4600000 --output runs/e17_t56.jsonl
python -m rl.ppo %OPT% --updates 25 --env-seed-start 46000000 --relay-pool runs/e17_t56.jsonl,runs/c15_tr_contact.jsonl,runs/c15_tr_hp150.jsonl --relay-pool-weights 0.60,0.25,0.15 --relay-ratio 0.85 --init-weights runs/e17_contact/best_ppo.pt --out runs/e17_t56
python -m rl.ppo %OPT% --updates 25 --env-seed-start 47000000 --init-weights runs/e17_t56/best_ppo.pt --out runs/e17_t1
python -m rl.eval_compare runs/e17_t1 --env sim --stage medieval --difficulty prince --ppo-checkpoint best_ppo.pt --seed-start 270000 --eval-policy both --jobs 6 --output runs/e17_prince_eval.json
```
