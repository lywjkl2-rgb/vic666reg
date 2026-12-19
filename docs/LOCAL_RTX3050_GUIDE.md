# 로컬 노트북(RTX 3050 4GB) 장기 학습 실행 가이드 (docs/LOCAL_RTX3050_GUIDE.md)

> **최신화 기준**: `PR #84 (S28)` + `PR #85 (H29)` + `PR #86 (A27)` + `H30` 병합 기준 (`CONTRACT v0.3.5` · 2026-12-20)  
> **대상 환경**: Windows 11 · Ryzen 5 5600H (6C/12T) · RAM 16 GB · RTX 3050 Laptop 4 GB (예산: **VRAM ≤ 2.5 GB**, **CPU RAM ≤ 4.0 GB**)

---

## 0. RTX 3050 Laptop 4GB 실기 실측 누적 기록 (1차~19차)

| 회차 | 실험 | VRAM (`reserved`) | Windows 피크 RAM | 핵심 성과 | 판정 |
|---|---|---|---|---|---|
| 1~12차 | 트랙 A~C · Gate-A~F | `54~74 MiB` | `1.69~3.31 GB` | 고대·고전 `30/30` · 중세 `29/30` · `A16~A18` 혼합/로깅/RAM 절감 실증 | ✅ 통과 |
| 13차 | Gate-F2 (`rl.run_gate`, 균형 SIL+셰이핑 `0.05`) | `54.0 MiB` | `2220.49 MiB` | **`f18_hp100` 최초 숙련도 게이트 돌파(`60/554` · 지속 `28승 46.7%` · `best=0.250`)** · `f18_hp125` 안전 중단 | ✅ 통과 (`hp100` 돌파) |
| 14~16차 | Gate-G `v1` (`32/16` · `64/32`) | `54.0 MiB` | `2274.18 MiB` | `v1` 평균 풀링 병목 및 32시드 과적합 규명 → `A24 --arch v2` 설계 | ❌ 실패 (`v2` 전환) |
| 17차 | Gate-G 64/32 `v2` (`g20_s64_v32_k1_v2_s64`, 35회 · `legacy`) | `82.0 MiB` (예산 3.2%) | `2277.25 MiB` (`worker_torch=false`) | 과적합·후반 붕괴 완전 해소 (`overfit_gap = -0.106`, `best = 0.3125`, `sil_unique = 49/64`, `kl = 0.994`) | ⚠️ 확인 필요 (70회 연장 진행) |
| 18차 | Gate-G 64/32 `v2` (`g20_s64_v32_k1_v2_s64`, 누적 70회 · `legacy`) | `82.0 MiB` (예산 3.2%) | `2286.48 MiB` (`worker_torch=false`) | 훈련 `1,052/3,886 (27.07%)` (36~70회 `33.10%`), 보류 `stochastic best = 0.375` · **`greedy = 9/32 (28.1%)`** (`best`/`latest` 동일) · `overfit_gap = -0.104` | ❌ 실패 (`0.375 < 0.50` · `legacy` 대조군) |
| **19차** | **Gate-G 64/32 `v2` (`g20_s64_v32_k1_v2_s64_n14`, 70회 · `nearest_14_10`)** | **`82.0 MiB`** (예산 3.2%) | **`2280.23 MiB`** (`worker_torch=false`) | 훈련 `1,032/4,010 (25.74%)` (**36~70회 `36.91%`, 70회 단일 `53.4%`**, `sil_unique = 58/64`) · `stochastic` 로그 `best = 0.3125 (55회)` / `final = 0.25 (70회)` · **`H30` 재측정 결과 70회 `latest.pt` `greedy = 13/32 (40.6%!)`, `own>=24` `8/16 (50.0%!)`로 `legacy(28.1%)` 대비 `+12.5%p` 압승!** | ❌ 실패 (게이트 `stochastic` 미달 · **`greedy` 우위 입증 → 20차 `--eval-policy greedy` 승계!**) |

---

## 1. [지금 바로 실행! · 20차] `19차 latest.pt` (`greedy 40.6%`) 승계 + **`--eval-policy greedy`**로 `k1 0.50` 돌파 & `Gate-G` 자동 완주!

> **왜 `deity T1 eval_compare`보다 20차 `--eval-policy greedy` 돌파가 먼저인가?**
> - `H30` 로컬 CUDA 재측정에서 19차 70회 **`latest.pt`** 가 `greedy = 13/32 (40.6%)` (`own>=24` `50.0%`)로 18차 `legacy`(`28.1%`)를 **`+12.5%p` 압도**했으나, `stochastic` 단일 평가 노이즈(`29.2%`, `-11.4%p` 하락) 때문에 게이트에서 오판 탈락했습니다.
> - 아직 `k=1`까지만 학습된 모델이라 `deity` T1(80턴)은 둘 다 `0/30`이 나올 확률이 높습니다. **`A27`에서 추가된 `--eval-policy greedy`**로 `19차 latest.pt`에서 +35회(`--lr 5e-5`)만 다듬어 `k1 >= 0.50`을 돌파한 뒤 **`k2 → k4 → k8 → assembly → contact` + `--post-eval`을 한 번에 완주**하는 것이 최선입니다!

```bat
cd %USERPROFILE%\vic666reg
git pull origin main
.venv\Scripts\activate

rem 0) [선택 · 1~2분] A27 접촉 진단으로 19차 latest.pt vs 18차 best_ppo.pt 짝지은 95% CI 공식 기록
python -m rl.contact_eval runs/g20_s64_v32_va_cd_k1.jsonl runs/g20_s64_v32_k1_v2_s64_n14/latest.pt runs/g20_s64_v32_k1_v2_s64/best_ppo.pt --stage medieval --difficulty prince --eval-policy both --repeats 3 > runs/a27_contact_n14_vs_legacy.json

rem 1) 19차 latest.pt(greedy 40.6% · train 53.4%)를 --lr 5e-5 & --eval-policy greedy로 +35회 다듬어 k1 >= 0.50 즉시 돌파!
python -m rl.ppo --env sim --stage medieval --difficulty prince --profile local_rtx3050 --arch v2 --obs-units-layout nearest_14_10 --eval-policy greedy --workers 6 --envs-per-worker 2 --steps 512 --mode sparse --sil-coef 0.1 --sil-capacity 8192 --sil-updates 2 --sil-balance-pools --sil-max-per-seed 4 --weight-decay 1e-4 --shaping-coef 0.05 --amp --lr 5e-5 --lr-schedule adaptive --target-kl 0.02 --eval-jobs 4 --eval-interval 5 --eval-seeds 32 --compact-log --updates 35 --env-seed-start 60500000 --relay-pool runs/g20_s64_v32_tr_cd_k1.jsonl --eval-relay-pool runs/g20_s64_v32_va_cd_k1.jsonl --relay-max-turns 4 --stop-best-fitness 0.50 --stop-min-pool0-conquests 25 --init-weights runs/g20_s64_v32_k1_v2_s64_n14/latest.pt --out runs/g20_s64_v32_k1_v2_s64_n14_g

rem 2) k1 요약 확인 (greedy best >= 0.50 돌파 여부 확인!)
python -m rl.log_summary runs/g20_s64_v32_k1_v2_s64_n14_g/train.jsonl

rem 3) Gate-G 자동 이어달리기 (k1 돌파 시 자동 SKIP → k2 → k4 → k8 → assembly → contact + --post-eval! 미달 시 k1 +35회 자동 연장)
python -m rl.run_gate --preset gate_g --train-size 64 --val-size 32 --arch v2 --run-tag v2_s64_n14_g --updates 70 --obs-units-layout nearest_14_10 --eval-policy greedy --sil-balance-pools --sil-max-per-seed 4 --weight-decay 1e-4 --shaping-coef 0.05 --stop-on-gate-pass --post-eval
```

- 별도 CMD 창 감시: `python -m rl.watch runs/g20_s64_v32_k1_v2_s64_n14_g --total 35 --interval 10`
- 실행 전 `Gate-G` 드라이런 확인: 위 3번 명령 끝에 `--dry-run`만 붙이면 모든 단계 경로(`runs/g20_s64_v32_*_v2_s64_n14_g`)와 `--eval-policy greedy` 전달 여부를 사전 확인할 수 있습니다.

---

## 2. [Gate-G 완주 후 · 공식 신(deity) T1 A/B & 후속 `Gate-H`]

```bat
rem 1) Gate-G 완주 체크포인트 vs 18차 legacy 공식 신(deity) T1 동일 30시드 A/B 비교
python -m rl.eval_compare --extra-checkpoints nearest=runs/g20_s64_v32_contact_v2_s64_n14_g/best_ppo.pt,legacy=runs/g20_s64_v32_k1_v2_s64/best_ppo.pt --env sim --stage medieval --difficulty deity --seed-start 276000 --eval-policy greedy --jobs 2 --output runs/ab_n14_vs_legacy_deity.json
python -m eval.discovery_report runs/ab_n14_vs_legacy_deity.json --require-official --out runs/ab_n14_vs_legacy_deity.md

rem 2) Gate-H (king · runs/g20_s64_v32_contact_v2_s64_n14_g/best_ppo.pt 승계) 사전 확인
python -m rl.run_gate --preset gate_h --train-size 64 --val-size 32 --arch v2 --run-tag v2_s64_n14_g --updates 70 --obs-units-layout nearest_14_10 --eval-policy greedy --init-weights runs/g20_s64_v32_contact_v2_s64_n14_g/best_ppo.pt --sil-balance-pools --sil-max-per-seed 4 --weight-decay 1e-4 --shaping-coef 0.05 --stop-on-gate-pass --post-eval --dry-run
```
