# 로컬 노트북(RTX 3050 4GB) 장기 학습 실행 가이드 (docs/LOCAL_RTX3050_GUIDE.md)

> **최신화 기준**: `PR #81 (A26)` + `PR #82 (S27)` + `H28` 병합 기준 (`CONTRACT v0.3.5` 옵트인 `obs_units_layout` 반영 · 2026-12-20)  
> **대상 환경**: Windows 11 · Ryzen 5 5600H (6C/12T) · RAM 16 GB · RTX 3050 Laptop 4 GB (예산: **VRAM ≤ 2.5 GB**, **CPU RAM ≤ 4.0 GB**)

---

## 0. RTX 3050 Laptop 4GB 실기 실측 누적 기록 (1차~18차)

| 회차 | 실험 | VRAM (`reserved`) | Windows 피크 RAM | 핵심 성과 | 판정 |
|---|---|---|---|---|---|
| 1~12차 | 트랙 A~C · Gate-A~F | `54~74 MiB` | `1.69~3.31 GB` | 고대·고전 `30/30` · 중세 `29/30` · `A16~A18` 혼합/로깅/RAM 절감 실증 | ✅ 통과 |
| 13차 | Gate-F2 (`rl.run_gate`, 균형 SIL+셰이핑 `0.05`) | `54.0 MiB` | `2220.49 MiB` | **`f18_hp100` 최초 숙련도 게이트 돌파(`60/554` · 지속 `28승 46.7%` · `best=0.250`)** · `f18_hp125` 안전 중단 | ✅ 통과 (`hp100` 돌파) |
| 14~16차 | Gate-G `v1` (`32/16` · `64/32`) | `54.0 MiB` | `2274.18 MiB` | `v1` 평균 풀링 병목 및 32시드 과적합 규명 → `A24 --arch v2` 설계 | ❌ 실패 (`v2` 전환) |
| 17차 | Gate-G 64/32 `v2` (`g20_s64_v32_k1_v2_s64`, 35회 · `legacy`) | `82.0 MiB` (예산 3.2%) | `2277.25 MiB` (`worker_torch=false`) | 과적합·후반 붕괴 완전 해소 (`overfit_gap = -0.106`, `best = 0.3125`, `sil_unique = 49/64`, `kl = 0.994`) | ⚠️ 확인 필요 (70회 연장 진행) |
| **18차** | **Gate-G 64/32 `v2` (`g20_s64_v32_k1_v2_s64`, 누적 70회 · `legacy`)** | **`82.0 MiB`** (예산 3.2%) | **`2286.48 MiB`** (`worker_torch=false`) | 훈련 **`1,052/3,886 (27.07%)`** (36~70회 `33.10%` · 70회 단일 `45.0%`), 보류 **`best = 0.375 (12/32`, 하락 0%)**, `overfit_gap = -0.104`, `sil_unique = 56/64`, `kl = 0.997` · **단 `val_k1` 62.5%가 `legacy` 적 절단 판** → `nearest_14_10` 공정 대조군 완성! | ❌ 실패 (`0.375 < 0.50` · 19차 `nearest_14_10` A/B 전환) |

---

## 1. [지금 바로 실행! · 19차] `v2` + **`nearest_14_10`** 70회 공정 A/B & `Gate-G` 완주 돌파!

> **공정 A/B 구조 안내 (`S27` + `A26` · 기존 64/32 풀 100% 재사용)**:
> - `--run-tag v2_s64_n14`는 출력 폴더만 **`runs/g20_s64_v32_k1_v2_s64_n14`**로 분리하고, 훈련·보류 스냅샷 풀(`runs/g20_s64_v32_tr_*`, `va_*`)과 시드 대역(`60000000+`)·진행률 스케줄(`progress = min(1.0, iter/100)`)은 18차 `legacy` 대조군(`runs/g20_s64_v32_k1_v2_s64`, 70회 `best=0.375`)과 100% 동일하게 공유합니다.
> - `k1`이 `best >= 0.50` (`16/32`)을 달성하면 즉시 조기 승급(`--stop-on-gate-pass`)하여 `k2 → k4 → k8 → assembly → contact` + `--post-eval`까지 자동 이어달리기합니다!

```bat
cd %USERPROFILE%\vic666reg
git pull origin main
.venv\Scripts\activate

rem 1) 실행 전 계획 사전 확인 (기존 64/32 풀 SKIP · 모든 PPO 단계 --updates 70 --obs-units-layout nearest_14_10 확인!)
python -m rl.run_gate --preset gate_g --train-size 64 --val-size 32 --arch v2 --run-tag v2_s64_n14 --updates 70 --obs-units-layout nearest_14_10 --sil-balance-pools --sil-max-per-seed 4 --weight-decay 1e-4 --shaping-coef 0.05 --stop-on-gate-pass --post-eval --dry-run

rem 2) 본 실행 (k1 70회 내 0.50 돌파 시 k2 → k4 → k8 → assembly → contact + --post-eval 자동 완주!)
python -m rl.run_gate --preset gate_g --train-size 64 --val-size 32 --arch v2 --run-tag v2_s64_n14 --updates 70 --obs-units-layout nearest_14_10 --sil-balance-pools --sil-max-per-seed 4 --weight-decay 1e-4 --shaping-coef 0.05 --stop-on-gate-pass --post-eval

rem 3) k1 결과 요약 (18차 legacy best=0.375 / overfit_gap=-0.104 / VRAM=82 MiB와 직접 비교!)
python -m rl.log_summary runs/g20_s64_v32_k1_v2_s64_n14/train.jsonl
```

- 별도 CMD 창 감시: `python -m rl.watch runs/g20_s64_v32_k1_v2_s64_n14 --total 70 --interval 10`

---

## 2. [19차 종료 후 · 공식 A/B 비교 & 후속 `Gate-H`] `nearest_14_10` vs `legacy` 동일 시드 비교

```bat
rem 1) A25+A26 혼합 레이아웃 공식 신(deity) T1 동일 30시드 A/B 비교 (체크포인트별 obs_units_layout 자동 복원!)
python -m rl.eval_compare --extra-checkpoints nearest=runs/g20_s64_v32_k1_v2_s64_n14/best_ppo.pt,legacy=runs/g20_s64_v32_k1_v2_s64/best_ppo.pt --env sim --stage medieval --difficulty deity --seed-start 276000 --eval-policy greedy --jobs 2 --output runs/ab_n14_vs_legacy_deity.json

rem 2) 공식 통계 검증 리포트 생성 (--require-official 통과 확인)
python -m eval.discovery_report runs/ab_n14_vs_legacy_deity.json --require-official --out runs/ab_n14_vs_legacy_deity.md

rem 3) [참고] Gate-G 완주 시 후속 Gate-H (king · runs/g20_s64_v32_contact_v2_s64_n14/best_ppo.pt 승계)
python -m rl.run_gate --preset gate_h --train-size 64 --val-size 32 --arch v2 --run-tag v2_s64_n14 --updates 70 --obs-units-layout nearest_14_10 --init-weights runs/g20_s64_v32_contact_v2_s64_n14/best_ppo.pt --sil-balance-pools --sil-max-per-seed 4 --weight-decay 1e-4 --shaping-coef 0.05 --stop-on-gate-pass --post-eval --dry-run
```
