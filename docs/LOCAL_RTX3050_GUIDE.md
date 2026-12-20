# 로컬 노트북(RTX 3050 4GB) 장기 학습 실행 가이드 (docs/LOCAL_RTX3050_GUIDE.md)

> **최신화 기준**: `PR #91 (S30)` + `PR #92 (A29)` + `H32` 병합 기준 (`CONTRACT v0.3.5` · 2026-12-20)  
> **대상 환경**: Windows 11 · Ryzen 5 5600H (6C/12T) · RAM 16 GB · RTX 3050 Laptop 4 GB (예산: **VRAM ≤ 2.5 GB**, **CPU RAM ≤ 4.0 GB**)

---

## 0. RTX 3050 Laptop 4GB 실기 실측 누적 기록 (1차~21차)

| 회차 | 실험 | VRAM (`reserved`) | Windows 피크 RAM | 핵심 성과 | 판정 |
|---|---|---|---|---|---|
| 1~12차 | 트랙 A~C · Gate-A~F | `54~74 MiB` | `1.69~3.31 GB` | 고대·고전 `30/30` · 중세 `29/30` · `A16~A18` 혼합/로깅/RAM 절감 실증 | ✅ 통과 |
| 13차 | Gate-F2 (`rl.run_gate`, 균형 SIL+셰이핑 `0.05`) | `54.0 MiB` | `2220.49 MiB` | `f18_hp100` 최초 숙련도 게이트 돌파(`60/554` · 지속 `28승 46.7%` · `best=0.250`) | ✅ 통과 (`hp100` 돌파) |
| 14~16차 | Gate-G `v1` (`32/16` · `64/32`) | `54.0 MiB` | `2274.18 MiB` | `v1` 평균 풀링 병목 및 32시드 과적합 규명 → `A24 --arch v2` 설계 | ❌ 실패 (`v2` 전환) |
| 17~19차 | Gate-G 64/32 `v2` (`legacy` vs `nearest_14_10` 70회 A/B) | `82.0 MiB` | `2280~2286 MiB` | `A27 contact_eval` 공식 확인: `nearest_14_10` `latest.pt` `greedy = 40.6%` (`delta CI [+9.4, +53.1%p]`) vs `legacy 28.1%` (`+12.5%p` 압승!) | ❌ 실패 (`stochastic` 오판 → `greedy` 전환) |
| 20차 | Gate-G 64/32 `v2` + `nearest_14_10` + `greedy` (`v2_s64_n14_g`) | `82.0 MiB` | `2191.11 MiB` | `k1` 25회(`0.531`) → `k2` 5회(`0.625`) 돌파! `k4` 지속 `474승` 달성했으나 `lr=1e-4` KL 충격+64시드 과적합(`+0.122`)으로 `0.375` 정체 | ✅ 통과 (`k1·k2`) / ❌ 실패 (`k4`) |
| **21차** | **Gate-G 128/32 `v2` + `nearest_14_10` + `--lr 3e-5 --lr-max 5e-5` (`v2_s128_n14_g`)** | **`82.0 MiB`** (예산 3.2%) | **`2486.01 MiB`** (`worker_torch=false`) | **역사적 3단계 연속 돌파!! `k1` 5회(`0.594`) → `k2` 5회(`0.625`) → `k4` 50회 통과(`best=0.531`, `overfit_gap=-0.140` 과적합 완전 해소!, `sil_unique=110/128`, 지속 `215승`)!** 단 `k8`에서 `best=0.250(30회)→0.156(70회)`로 `0.40` 미달 (`H32` 진단: `sil.py PENDING_BYTES` ~155스텝 절단 + `obs["cities"]` 절단 셰이핑 노이즈 + `sil_loss 0.56~0.62`) | ✅ 통과 (`k1·k2·k4` 돌파!) / ❌ 실패 (`k8` `0.250 < 0.40` → 22차 번들+`sil 0.05` & `A30` `PENDING_BYTES` 수정!) |

---

## 1. [지금 바로 실행! · 22차] `S30+A29` `v0.4` 번들(`nearest_14_10 + cap_reserve_1`) + `--sil-coef 0.05` `Gate-G` 실기 A/B!

> **22차 실행 목적 (`H32` 분석 + `S30` PR #91 + `A29` PR #92)**:
> 1. **`S30+A29` 번들(`nearest_14_10 + cap_reserve_1`) 실기 A/B**: 21차 `val_k8`에서 관측된 원거리 적 수도 절단(`4.4%`)과 `rl/rewards.py` `known_capital_hp()==None → potential=0.0` 가짜 셰이핑 스파이크를 `cap_reserve_1`로 `0%` 차단합니다(`v0.4` 기본값 승격 필수 근거 확보!).
> 2. **21차 `k8` 과잉 `sil_loss(0.56~0.62)` 완화 + 128/32 풀 100% 재사용**: `A29 --sil-coef 0.05`로 `k8` SIL 과편향을 절반으로 낮추고, 이미 생성된 `128/32` 스냅샷 풀 6개를 `SKIP`(재생성 시간 0초!)으로 재사용하며 **`21차 k4 best_ppo.pt` (`0.53125`)** 를 승계해 빠르게 `k4 → k8 → assembly → contact`로 진입합니다.
> 3. **참고**: `H32`에서 동시 규명한 `rl/sil.py PENDING_BYTES` (~155스텝 앞부분 절단) 수정은 31단계 `A30`에서 병렬 진행됩니다. 22차는 `S30+A29` 번들 단독 효과를 깨끗하게 분리 측정하고, `A30` 병합 후 `k8` 본 돌파(23차)로 이어집니다!

```bat
cd %USERPROFILE%\vic666reg
git pull origin main
.venv\Scripts\activate

rem 1) 사전 확인 (--dry-run: 128/32 풀 6개 SKIP + nearest_14_10 + cap_reserve_1 + --sil-coef 0.05 + k4 best_ppo.pt 승계 확인!)
python -m rl.run_gate --preset gate_g --train-size 128 --val-size 32 --arch v2 --run-tag v2_s128_n14_cap --updates 70 --obs-units-layout nearest_14_10 --obs-cities-layout cap_reserve_1 --eval-policy greedy --init-weights runs/g20_s128_v32_k4_v2_s128_n14_g/best_ppo.pt --lr 3e-5 --lr-max 5e-5 --sil-coef 0.05 --sil-balance-pools --sil-max-per-seed 4 --weight-decay 1e-4 --shaping-coef 0.05 --stop-on-gate-pass --post-eval --dry-run

rem 2) 본 실행 (S30+A29 번들 Gate-G 실기 A/B!)
python -m rl.run_gate --preset gate_g --train-size 128 --val-size 32 --arch v2 --run-tag v2_s128_n14_cap --updates 70 --obs-units-layout nearest_14_10 --obs-cities-layout cap_reserve_1 --eval-policy greedy --init-weights runs/g20_s128_v32_k4_v2_s128_n14_g/best_ppo.pt --lr 3e-5 --lr-max 5e-5 --sil-coef 0.05 --sil-balance-pools --sil-max-per-seed 4 --weight-decay 1e-4 --shaping-coef 0.05 --stop-on-gate-pass --post-eval

rem 3) k4 · k8 (및 최종 도달 단계) 요약 확인
python -m rl.log_summary runs/g20_s128_v32_k4_v2_s128_n14_cap/train.jsonl
python -m rl.log_summary runs/g20_s128_v32_k8_v2_s128_n14_cap/train.jsonl
```

- 별도 CMD 창 감시: `python -m rl.watch runs/g20_s128_v32_k8_v2_s128_n14_cap --total 70 --interval 10`

---

## 2. [Gate-G 완주 후 · 공식 신(deity) T1 A/B & 후속 `Gate-H (king)`]

```bat
rem 1) Gate-G 완주 체크포인트 vs 18차 legacy 공식 신(deity) T1 동일 30시드 A/B 비교
python -m rl.eval_compare --extra-checkpoints bundle=runs/g20_s128_v32_contact_v2_s128_n14_cap/best_ppo.pt,legacy=runs/g20_s64_v32_k1_v2_s64/best_ppo.pt --env sim --stage medieval --difficulty deity --seed-start 276000 --eval-policy greedy --jobs 2 --output runs/ab_s128_bundle_vs_legacy_deity.json
python -m eval.discovery_report runs/ab_s128_bundle_vs_legacy_deity.json --require-official --out runs/ab_s128_bundle_vs_legacy_deity.md

rem 2) Gate-H (king · runs/g20_s128_v32_contact_v2_s128_n14_cap/best_ppo.pt 승계) 사전 확인
python -m rl.run_gate --preset gate_h --train-size 128 --val-size 32 --arch v2 --run-tag v2_s128_n14_cap --updates 70 --obs-units-layout nearest_14_10 --obs-cities-layout cap_reserve_1 --eval-policy greedy --init-weights runs/g20_s128_v32_contact_v2_s128_n14_cap/best_ppo.pt --lr 3e-5 --lr-max 5e-5 --sil-coef 0.05 --sil-balance-pools --sil-max-per-seed 4 --weight-decay 1e-4 --shaping-coef 0.05 --stop-on-gate-pass --post-eval --dry-run
```
