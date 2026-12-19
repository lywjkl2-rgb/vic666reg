# 로컬 노트북(RTX 3050 4GB) 장기 학습 실행 가이드 (docs/LOCAL_RTX3050_GUIDE.md)

> **최신화 기준**: `PR #60 (A19)` + `PR #61 (S20)` + `PR #62 (H21)` 병합 기준 (`CONTRACT v0.3.5` · 2026-12-19)  
> **대상 환경**: Windows 11 · Ryzen 5 5600H (6C/12T) · RAM 16 GB · RTX 3050 Laptop 4 GB (예산: **VRAM ≤ 2.5 GB**, **CPU RAM ≤ 4.0 GB**)

---

## 0. RTX 3050 Laptop 4GB 실기 실측 누적 기록 (1차~12차)

| 회차 | 실험 | VRAM (`reserved`) | Windows 피크 RAM | 핵심 성과 | 판정 |
|---|---|---|---|---|---|
| 1~4차 | `a02` · `a03` · `a05` · `a09` 트랙 A | `54~74 MiB` | `1.89~3.31 GB` | 고대·고전 `30/30` 생존 · `L2=0.624` · RAM `-43%` | ✅ 통과 |
| 5차 | `a09_rtx_med` 트랙 B (중세 716.8k) | `54.0 MiB` | `2.10 GB` (4w) | **`VIC-Diversity (greedy)` 중세 신 `29/30 (96.7%)` · `VIC-Classic` (`28/30`) 첫 추월 + `L2=0.402`!** | ✅ 통과 (정복 ⬜ 미관측) |
| 6차 | `a09_rtx_med_full` 트랙 C (`rl.evolve`) | `74.0 MiB` | `1.69 GB` (4w) | **MAP-Elites `2/64 → 8/64` (4배)**, `VIC-Diversity (stoch)` 군단병 **`0.233`/판(7배)** | ✅ 통과 (정복 ⬜ 미관측) |
| 7차 | `a12_rtx_prince` Gate-1 (왕자 T56) | `54.0 MiB` | `1.95 GiB` (4w) | `captured_ai_capitals 0/0` → Step 2 생략 확정 | ✅ 통과 (정복 ⬜ 미관측) |
| 8차 | Gate-A (`hp25→hp50`) + Gate-B (`6w×2e`) | `54.0 MiB` | `2.289 GB` (`6w×2e`) | **최초 RTX 3050 정복 103회 돌파(`hp25` 63 + `hp50` 40)** · Windows `6w×2e` `607~657 steps/s` | ✅ 통과 |
| 9차 | Gate-C (`c15_hp75→hp100→hp150→contact`) | `54.0 MiB` | `2.308 GB` (`6w×2e`) | `hp75` 71승(`best 31.25%`) → `hp100` 19승 → `hp150` 2승 → **`contact` 1승(최초 무제한 접촉 돌파!)** | ✅ 통과 |
| 10차 | Gate-D (`A16` 다중 풀 혼합 `d16_hp100→hp150→contact`) | `54.0 MiB` | `2.344 GB` (`6w×2e`) | `d16_hp100` 52승(2.7배↑), `d16_hp150` 23승(11.5배↑ · 최초 보류 `best=6.25%` 돌파!), `d16_contact` 4승(4배↑) | ✅ 통과 (`hp150` 보류 돌파!) |
| 11차 | Gate-E (`e17_contact` 3-풀 혼합 `50/30/20`, 40회) | `54.0 MiB` | `2.276 GiB` (`6w×2e`) | `A17` 풀별 로깅으로 SIL 독점 포착: `hp75` `21/97 (95.5%)`, `hp150` `1/128`, `contact` `0/237` | ⚠️ 확인 필요 (SIL 독점 진단 완료) |
| **12차** | **Gate-F Step 1~2 (`f18_hp100`, `80/20`, 35회)** | **`54.0 MiB`** | **`2.336 GB` (`2228.15 MiB`, `-47.85 MiB`)** | **`A18` RAM 절감 실증** · `hp100` `38/504 (7.54%, 55.9%)` vs `hp75` `30/154 (44.1%)` · 보류 `best=0.125` 15회 정체 → Step 3 안전 보류 | ⚠️ 확인 필요 (`best < 0.18` 안전 중단) |

---

## 1. 최신 코드 동기화 (`PR #60 + #61 + #62` 병합 후)

```bat
cd %USERPROFILE%\vic666reg
git pull origin main
.venv\Scripts\activate
```

---

## 2. [Gate-F2 · 지금 바로 무인 실행!] `rl.run_gate` + 균형 SIL + 잠재 셰이핑 (`A19`)

> **필수 선행 파일 (`runs/`)**: `c15_hp75/best_ppo.pt`, `c15_tr_hp75.jsonl`, `c15_tr_hp100.jsonl`, `c15_va_hp100.jsonl`, `c15_tr_hp150.jsonl`, `c15_va_hp150.jsonl`  
> **주의**: 12차 `f18_hp100`이 이미 35회 완료되어 있으므로, `--force` 없이 실행하면 기존 `0.125` 기록을 읽어 즉시 멈춥니다. **새 옵션(`--sil-balance-pools --shaping-coef 0.05`)으로 처음부터 재실행할 때는 `--force`를 사용하세요** (기존 결과는 `.bak-시각`으로 자동 백업됩니다!).

```bat
rem 1) 사전 점검 (Torch 미로드, 실행 계획 및 백업 대상 확인)
python -m rl.run_gate --preset gate_f --sil-balance-pools --shaping-coef 0.05 --dry-run

rem 2) 무인 자동 실행 (Windows 절전 자동 방지 · 조건부 게이트 자동 분기 · runs/gate_logs/ 통합 로그)
python -m rl.run_gate --preset gate_f --sil-balance-pools --shaping-coef 0.05 --force

rem 3) 완료 후 폭발/지속 공성 및 풀별 SIL 요약 확인
python -m rl.log_summary runs/f18_hp100/train.jsonl
```

- **자동 승급 조건 (`AND`)**: 주력 풀 누적 정복 `pool_conq["0"] >= 25` **AND** 보류 최고 `best_ppo_fitness >= 0.25` (4/16) 충족 시 `f18_hp100 → f18_hp125 → f18_hp150` 자동 진행, 미달 시 사유·요약 표를 출력하고 `exit 0` 안전 중단.
- **중단 후 재개**: PC를 껐다 켠 뒤에는 `--force`를 빼고 실행하면 완료된 풀/스텝은 자동 스킵하고 미완료 스텝은 `--resume`으로 이어서 진행합니다.

---

## 3. [Gate-G 예고 · `A20` 병합 직후] `S20` 역방향 $k$-턴 시간 계단 + 집결 풀 (`--preset gate_g`)

`S20` 실측 결과, HP가 비슷한 `hp150`은 기준선도 `63%`인 반면 시간 계단 $k=1,2,4,8$은 **정복 기준선 `100% / 100% / 100% / 97%`**(중앙값 정확히 `1/2/4/8`턴)로 학습 신호 품질이 압도적이며, `assembly`(4기·2칸, `47%`)가 `contact`(`37%`)와의 위치 절벽을 절반으로 나눕니다. `A20`이 `rl/relay.py` 및 `rl/run_gate.py --preset gate_g`를 연결하면 아래 계단으로 즉시 진입합니다:

| 단계 | 풀 (`S20 §5.1` 확정) | 정복 기준선 / 무작위 | `relay_max_turns` | 상대 승급 게이트 제안 |
|---|---|---:|---:|---|
| 1 | $k=1$ (`turns_before_capture=1`) | `100%` / `17.7%` | `4` | 무작위 3배↑ & 기준선 50%↑ (`≥ 55%`) |
| 2 | $k=2$ (`turns_before_capture=2`) | `100%` / `5.7%` | `6` | `≥ 50%` |
| 3 | $k=4$ (`turns_before_capture=4`) | `100%` / `0.7%` | `10` | `≥ 50%` |
| 4 | $k=8$ (`turns_before_capture=8`) | `97%` / `0.0%` | `16` | `≥ 45%` |
| 5 | `assembly` (`min_units=4, max_dist=2`) | `47%` / `1.7%` | `22` | `≥ 25%` (기준선의 ~53%) |
| 6 | `contact` (`min_units=2, max_dist=3`) | `37%` / `0.0%` | `30` | `≥ 18.75%` (3/16, 기준선의 ~50%) |

---

## 4. [참고 · 수동 레퍼런스] Gate-F 개별 명령 (필요 시 수동 실행용)

```bat
set "OPT=--env sim --stage medieval --difficulty prince --profile local_rtx3050 --workers 6 --envs-per-worker 2 --steps 512 --mode sparse --sil-coef 0.1 --sil-capacity 8192 --sil-updates 2 --sil-balance-pools --shaping-coef 0.05 --amp --lr 1e-4 --lr-schedule adaptive --target-kl 0.02 --eval-jobs 4 --eval-interval 5 --eval-seeds 16 --compact-log"
python -m rl.ppo %OPT% --updates 35 --env-seed-start 50000000 --relay-pool runs/c15_tr_hp100.jsonl,runs/c15_tr_hp75.jsonl --relay-pool-weights 0.80,0.20 --eval-relay-pool runs/c15_va_hp100.jsonl --relay-max-turns 14 --init-weights runs/c15_hp75/best_ppo.pt --out runs/f18_hp100
```
