# 로컬 노트북(RTX 3050 4GB) 장기 학습 실행 가이드 (docs/LOCAL_RTX3050_GUIDE.md)

> **최신화 기준**: `PR #49 (S16)` + `PR #50 (A16 Gemini 대행)` + `PR #51 (H17)` 병합 기준 (`CONTRACT v0.3.5` · 2026-12-19)  
> **대상 환경**: Windows 11 · Ryzen 5 5600H (6C/12T) · RAM 16 GB · RTX 3050 Laptop 4 GB (예산: **VRAM ≤ 2.5 GB**, **CPU RAM ≤ 4.0 GB**)

---

## 0. RTX 3050 Laptop 4GB 실기 실측 누적 기록 (1차~9차)

| 회차 | 실험 | VRAM (`reserved`) | Windows 피크 RAM | 핵심 성과 | 판정 |
|---|---|---|---|---|---|
| 1~4차 | `a02` · `a03` · `a05` · `a09` 트랙 A | `54~74 MiB` | `1.89~3.31 GB` | 고대·고전 `30/30` 생존 · `L2=0.624` · RAM `-43%` | ✅ 통과 |
| 5차 | `a09_rtx_med` 트랙 B (중세 716.8k) | `54.0 MiB` | `2.10 GB` (4w) | **`VIC-Diversity (greedy)` 중세 신 `29/30 (96.7%)` · `VIC-Classic` (`28/30`) 첫 추월 + `L2=0.402`!** | ✅ 통과 (정복 ⬜) |
| 6차 | `a09_rtx_med_full` 트랙 C (`rl.evolve`) | `74.0 MiB` | `1.69 GB` (4w) | **MAP-Elites `2/64 → 8/64` (4배)**, `VIC-Diversity (stoch)` 군단병 **`0.233`/판(7배)** | ✅ 통과 (정복 ⬜) |
| 7차 | `a12_rtx_prince` Gate-1 (왕자 T56) | `54.0 MiB` | `1.95 GiB` (4w) | `captured_ai_capitals 0/0` → Step 2 생략 확정 | ✅ 통과 (정복 ⬜) |
| 8차 | Gate-A (`hp25→hp50`) + Gate-B (`6w×2e`) | `54.0 MiB` | `2.289 GB` (`6w×2e`) | **최초 RTX 3050 정복 103회 돌파(`hp25` 63 + `hp50` 40)** · Windows `6w×2e` `607~657 steps/s` | ✅ 통과 (절벽 포착) |
| **9차** | **Gate-C (`c15_hp75 → hp100 → hp150 → contact`, `A15`)** | **`54.0 MiB`** | **`2.308 GB`** (`6w×2e`, `worker_torch=false`) | **`c15_hp75` 71회 (`best=31.25%`, 5/16) → `c15_hp100` 19회 (`best=6.25%`) → `c15_hp150` 2회 → `c15_contact` 1회!** **사상 최초 HP 무제한 `contact` 정복 돌파!** (단, 단일 풀 이동으로 `71→19→2→1` 감쇠 → Gate-D 혼합 풀로 유지) | ✅ 통과 (최초 `contact` 돌파!) |

---

## 1. Windows 11 성능 최적화 체크리스트 & 표준 옵션

1. **Windows 설정**: 전원 모드 **`최고 성능`** (AC 연결), 노트북 하부 쿨링 확보, Windows Defender 예외에 `%USERPROFILE%\vic666reg\runs` 등록.
2. **검증된 표준 옵션**:
   - `--workers 6 --envs-per-worker 2` (Windows 실측 `607~657 steps/s`, 피크 RAM `2.28~2.31 GB`, VRAM `54.0 MiB`, `worker_torch=false`)
   - `--relay-max-turns 10~20` (완료 에피소드 **3배↑**, 보상 편향 0%)
   - **`--relay-pool <다음_풀>,<직전_돌파_풀> --relay-pool-weights 0.75,0.25`** (`A16` 신규! `+1.0` 정복 신호 및 SIL 버퍼가 `0`으로 꺼지는 파국적 망각 방지)
   - `--eval-relay-pool` (보류 접촉 풀 승률 기반 `best_ppo.pt` 선발) · `--eval-jobs 4` · `eval_compare --jobs 6`.

---

## 2. 최신 코드 동기화 (`PR #49 + #50 + #51` 병합 후)

```bat
cd %USERPROFILE%\vic666reg
git pull origin main
.venv\Scripts\activate
```

> **중요 (`S16 v0.3.5` 중세 성벽 200 HP 보정 안내)**:
> - **왕자(`prince`) 풀(`runs/c15_tr_*.jsonl`, `runs/c15_va_*.jsonl`)은 `S16`에서도 100% 동일하므로 그대로 재사용 가능합니다!** (왕자 AI는 중세 성벽을 짓지 않음)
> - 반면 **`king` · `emperor` · `deity` 풀과 중세 `T56` 풀은 `PR #49 (S16)` 병합 이후 새로 생성**하세요!

---

## 3. [Gate-D · 지금 추천!] `A16` 다중 풀 혼합 징검다리 (`runs/c15_hp75/best_ppo.pt` → `hp100 → hp150 → contact → T56 → T1`)

> **왜 Gate-D인가?**: Gate-C에서 `c15_hp75/best_ppo.pt`가 보류 정복률 **`31.25%`**(`71/508`승)를 찍고 `contact`까지 첫 1승을 뚫었지만, 단일 풀로 이동하면서 `71 → 19 → 2 → 1`로 신호가 줄었습니다.  
> 이제 **`A16` 다중 풀 혼합(`75%` 다음 구간 + `25%` 돌파한 `c15_tr_hp75.jsonl`)**으로 매 회차 SIL `+1.0` 버퍼를 유지하면서 `hp100 → hp150 → contact → T56 → T1`의 정복률을 끌어올립니다!

### Step 1 — 혼합 징검다리 `d16_hp100 → d16_hp150 → d16_contact` (기존 `runs/c15_*` 풀 즉시 재사용!)

```bat
set "OPT=--env sim --stage medieval --difficulty prince --profile local_rtx3050 --workers 6 --envs-per-worker 2 --steps 512 --updates 20 --mode sparse --sil-coef 0.1 --sil-capacity 8192 --sil-updates 2 --amp --lr 1e-4 --lr-schedule adaptive --target-kl 0.02 --eval-jobs 4 --eval-interval 5 --eval-seeds 16 --compact-log"
python -m rl.ppo %OPT% --env-seed-start 40000000 --relay-pool runs/c15_tr_hp100.jsonl,runs/c15_tr_hp75.jsonl --relay-pool-weights 0.75,0.25 --eval-relay-pool runs/c15_va_hp100.jsonl --relay-max-turns 12 --init-weights runs/c15_hp75/best_ppo.pt --out runs/d16_hp100
python -m rl.ppo %OPT% --env-seed-start 41000000 --relay-pool runs/c15_tr_hp150.jsonl,runs/c15_tr_hp75.jsonl --relay-pool-weights 0.75,0.25 --eval-relay-pool runs/c15_va_hp150.jsonl --relay-max-turns 15 --init-weights runs/d16_hp100/best_ppo.pt --out runs/d16_hp150
python -m rl.ppo %OPT% --env-seed-start 42000000 --relay-pool runs/c15_tr_contact.jsonl,runs/c15_tr_hp75.jsonl --relay-pool-weights 0.75,0.25 --eval-relay-pool runs/c15_va_contact.jsonl --relay-max-turns 20 --init-weights runs/d16_hp150/best_ppo.pt --out runs/d16_contact
```

### Step 2 — 단계별 결과 확인 (`best` 버그 없는 정확한 집계 명령!)

```bat
python -m rl.log_summary runs/d16_hp100/train.jsonl
python -c "import json; rows=[json.loads(l) for l in open('runs/d16_hp100/train.jsonl')]; b=[r['best_ppo_fitness'] for r in rows if r.get('best_ppo_fitness') is not None]; print('d16_hp100: conq=', sum(r.get('rollout_conquests',0) for r in rows), 'eps=', sum(r.get('completed_episodes',0) for r in rows), 'sil_buf=', rows[-1].get('sil_buffer_size',0), 'best=', max(b) if b else None)"
```

*(위 명령의 `d16_hp100`을 `d16_hp150`, `d16_contact`로 바꿔 단계마다 확인하세요!)*

### Step 3 — `d16_contact` 보류 정복률 상승 확인 시 → `T56` 혼합 → `prince T1` (`v0.3.5` 새 T56 풀 생성 후 진행)

```bat
python -m rl.relay --stage medieval --difficulty prince --target era --target-era 2 --policies classic,conquest,random --size 32 --seed-start 4300000 --output runs/d16_t56.jsonl
python -m rl.ppo %OPT% --env-seed-start 43000000 --relay-pool runs/d16_t56.jsonl,runs/c15_tr_contact.jsonl --relay-pool-weights 0.75,0.25 --relay-ratio 0.85 --init-weights runs/d16_contact/best_ppo.pt --out runs/d16_t56
python -m rl.ppo %OPT% --env-seed-start 44000000 --init-weights runs/d16_t56/best_ppo.pt --out runs/d16_t1
python -m rl.eval_compare runs/d16_t1 --env sim --stage medieval --difficulty prince --ppo-checkpoint best_ppo.pt --seed-start 270000 --eval-policy both --jobs 6 --output runs/d16_prince_eval.json
```
