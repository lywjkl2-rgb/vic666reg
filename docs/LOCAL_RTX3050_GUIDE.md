# 로컬 노트북(RTX 3050 4GB) 장기 학습 실행 가이드 (docs/LOCAL_RTX3050_GUIDE.md)

> **최신화 기준**: `PR #88 (S29)` + `PR #89 (A28)` + `H31` 병합 기준 (`CONTRACT v0.3.5` · 2026-12-20)  
> **대상 환경**: Windows 11 · Ryzen 5 5600H (6C/12T) · RAM 16 GB · RTX 3050 Laptop 4 GB (예산: **VRAM ≤ 2.5 GB**, **CPU RAM ≤ 4.0 GB**)

---

## 0. RTX 3050 Laptop 4GB 실기 실측 누적 기록 (1차~20차)

| 회차 | 실험 | VRAM (`reserved`) | Windows 피크 RAM | 핵심 성과 | 판정 |
|---|---|---|---|---|---|
| 1~12차 | 트랙 A~C · Gate-A~F | `54~74 MiB` | `1.69~3.31 GB` | 고대·고전 `30/30` · 중세 `29/30` · `A16~A18` 혼합/로깅/RAM 절감 실증 | ✅ 통과 |
| 13차 | Gate-F2 (`rl.run_gate`, 균형 SIL+셰이핑 `0.05`) | `54.0 MiB` | `2220.49 MiB` | `f18_hp100` 최초 숙련도 게이트 돌파(`60/554` · 지속 `28승 46.7%` · `best=0.250`) | ✅ 통과 (`hp100` 돌파) |
| 14~16차 | Gate-G `v1` (`32/16` · `64/32`) | `54.0 MiB` | `2274.18 MiB` | `v1` 평균 풀링 병목 및 32시드 과적합 규명 → `A24 --arch v2` 설계 | ❌ 실패 (`v2` 전환) |
| 17~19차 | Gate-G 64/32 `v2` (`legacy` vs `nearest_14_10` 70회 A/B) | `82.0 MiB` | `2280~2286 MiB` | `A27 contact_eval` 공식 확인: `nearest_14_10` `latest.pt` `greedy = 40.6%` (`delta CI [+9.4, +53.1%p]`) vs `legacy 28.1%` (`+12.5%p` 압승!) | ❌ 실패 (`stochastic` 오판 → `greedy` 전환) |
| **20차** | **Gate-G 64/32 `v2` + `nearest_14_10` + `--eval-policy greedy` (`v2_s64_n14_g`)** | **`82.0 MiB`** (예산 3.2%) | **`2191.11 MiB`** (`worker_torch=false`) | **역사적 돌파!! `k1` 25회 통과(`best=0.531`, 훈련 `64.3%`, `sil_unique=61/64`, `front=55.2%`) → `k2` 5회 즉시 통과(`best=0.625`!) → `k4` 지속 공성(≥4턴) `474승`(52.7%!) 달성!** 단 `k4` 1회차 `lr=1e-4` KL 충격(`kbf=0.02`) + 64시드 과적합(`train 49.7%` vs `val 37.5%`)으로 `k4` `0.45` 미달 | ✅ 통과 (`k1·k2` 돌파) / ❌ 실패 (`k4` `0.375 < 0.45` → 21차 `128/32` + `--lr-max` 돌파!) |

---

## 1. [지금 바로 실행! · 21차] `128/32` 풀 2배 확대 + `A28` `--lr 3e-5 --lr-max 5e-5`로 `k4 → contact` `Gate-G` 완주!

> **20차 `k4` 정체 원인 2가지 동시 해결 (`H31` 진단 + `A28` PR #89)**:
> 1. **`k4` 1회차 KL 충격 제거**: 20차 `k4`는 기본 `--lr 1e-4`로 시작해 1회차에 `approx_kl=0.0313, kbf=0.02` 충격이 발생했습니다 → `A28`의 **`--lr 3e-5 --lr-max 5e-5`** 로 모든 단계의 학습률 스파이크를 원천 차단합니다.
> 2. **64시드 과적합 해소**: 20차 `k4`(10턴·판당 ~200결정)는 `train 49.7%`(후반 63%, `474` 지속 승) vs `val 37.5%`(`overfit_gap = +0.122`)로 64시드 암기가 발생했습니다 → **`--train-size 128 --val-size 32`** 로 훈련 다양성을 2배 확대하고, `20차 k2 best_ppo.pt` (`k1`·`k2` 완파 가중치)를 `--init-weights`로 한 줄 승계합니다(`k1`·`k2`는 5회씩 빠르게 통과 후 `k4 → k8 → assembly → contact` + `--post-eval` 자동 완주!).

```bat
cd %USERPROFILE%\vic666reg
git pull origin main
.venv\Scripts\activate

rem 1) 사전 확인 (--dry-run: 128/32 풀 생성 + --lr 3e-5 --lr-max 5e-5 --eval-policy greedy + k2 best_ppo.pt 승계 확인!)
python -m rl.run_gate --preset gate_g --train-size 128 --val-size 32 --arch v2 --run-tag v2_s128_n14_g --updates 70 --obs-units-layout nearest_14_10 --eval-policy greedy --init-weights runs/g20_s64_v32_k2_v2_s64_n14_g/best_ppo.pt --lr 3e-5 --lr-max 5e-5 --sil-balance-pools --sil-max-per-seed 4 --weight-decay 1e-4 --shaping-coef 0.05 --stop-on-gate-pass --post-eval --dry-run

rem 2) 본 실행 (128/32 풀 자동 생성 후 k1 → k2 → k4 → k8 → assembly → contact + --post-eval 자동 완주!)
python -m rl.run_gate --preset gate_g --train-size 128 --val-size 32 --arch v2 --run-tag v2_s128_n14_g --updates 70 --obs-units-layout nearest_14_10 --eval-policy greedy --init-weights runs/g20_s64_v32_k2_v2_s64_n14_g/best_ppo.pt --lr 3e-5 --lr-max 5e-5 --sil-balance-pools --sil-max-per-seed 4 --weight-decay 1e-4 --shaping-coef 0.05 --stop-on-gate-pass --post-eval

rem 3) k4 (및 최종 통과 단계) 요약 확인
python -m rl.log_summary runs/g20_s128_v32_k4_v2_s128_n14_g/train.jsonl
```

- 별도 CMD 창 감시: `python -m rl.watch runs/g20_s128_v32_k4_v2_s128_n14_g --total 70 --interval 10`

---

## 2. [Gate-G 완주 후 · 공식 신(deity) T1 A/B & 후속 `Gate-H (king)`]

```bat
rem 1) Gate-G 완주 체크포인트 vs 18차 legacy 공식 신(deity) T1 동일 30시드 A/B 비교
python -m rl.eval_compare --extra-checkpoints nearest=runs/g20_s128_v32_contact_v2_s128_n14_g/best_ppo.pt,legacy=runs/g20_s64_v32_k1_v2_s64/best_ppo.pt --env sim --stage medieval --difficulty deity --seed-start 276000 --eval-policy greedy --jobs 2 --output runs/ab_s128_n14_vs_legacy_deity.json
python -m eval.discovery_report runs/ab_s128_n14_vs_legacy_deity.json --require-official --out runs/ab_s128_n14_vs_legacy_deity.md

rem 2) Gate-H (king · runs/g20_s128_v32_contact_v2_s128_n14_g/best_ppo.pt 승계) 사전 확인
python -m rl.run_gate --preset gate_h --train-size 128 --val-size 32 --arch v2 --run-tag v2_s128_n14_g --updates 70 --obs-units-layout nearest_14_10 --eval-policy greedy --init-weights runs/g20_s128_v32_contact_v2_s128_n14_g/best_ppo.pt --lr 3e-5 --lr-max 5e-5 --sil-balance-pools --sil-max-per-seed 4 --weight-decay 1e-4 --shaping-coef 0.05 --stop-on-gate-pass --post-eval --dry-run
```
