# 로컬 노트북(RTX 3050 4GB) 장기 학습 실행 가이드 (docs/LOCAL_RTX3050_GUIDE.md)

> **최신화 기준**: `PR #97 (A30)` + `H34` 병합 기준 (`CONTRACT v0.3.5` · 2026-12-20)  
> **대상 환경**: Windows 11 · Ryzen 5 5600H (6C/12T) · RAM 16 GB · RTX 3050 Laptop 4 GB (예산: **VRAM ≤ 2.5 GB**, **CPU RAM ≤ 4.0 GB**)

---

## 0. RTX 3050 Laptop 4GB 실기 실측 누적 기록 (1차~22차)

| 회차 | 실험 | VRAM (`reserved`) | Windows 피크 RAM | 핵심 성과 | 판정 |
|---|---|---|---|---|---|
| 1~12차 | 트랙 A~C · Gate-A~F | `54~74 MiB` | `1.69~3.31 GB` | 고대·고전 `30/30` · 중세 `29/30` · `A16~A18` 혼합/로깅/RAM 절감 실증 | ✅ 통과 |
| 13차 | Gate-F2 (`rl.run_gate`, 균형 SIL+셰이핑 `0.05`) | `54.0 MiB` | `2220.49 MiB` | `f18_hp100` 최초 숙련도 게이트 돌파(`60/554` · 지속 `28승 46.7%` · `best=0.250`) | ✅ 통과 (`hp100` 돌파) |
| 14~16차 | Gate-G `v1` (`32/16` · `64/32`) | `54.0 MiB` | `2274.18 MiB` | `v1` 평균 풀링 병목 및 32시드 과적합 규명 → `A24 --arch v2` 설계 | ❌ 실패 (`v2` 전환) |
| 17~19차 | Gate-G 64/32 `v2` (`legacy` vs `nearest_14_10` 70회 A/B) | `82.0 MiB` | `2280~2286 MiB` | `A27 contact_eval` 공식 확인: `nearest_14_10` `latest.pt` `greedy = 40.6%` (`delta CI [+9.4, +53.1%p]`) vs `legacy 28.1%` (`+12.5%p` 압승!) | ❌ 실패 (`stochastic` 오판 → `greedy` 전환) |
| 20차 | Gate-G 64/32 `v2` + `nearest_14_10` + `greedy` (`v2_s64_n14_g`) | `82.0 MiB` | `2191.11 MiB` | `k1` 25회(`0.531`) → `k2` 5회(`0.625`) 돌파! `k4` 지속 `474승` 달성했으나 `lr=1e-4` KL 충격+64시드 과적합(`+0.122`)으로 `0.375` 정체 | ✅ 통과 (`k1·k2`) / ❌ 실패 (`k4`) |
| 21차 | Gate-G 128/32 `v2` + `nearest_14_10` + `--lr 3e-5 --lr-max 5e-5` (`v2_s128_n14_g`) | `82.0 MiB` | `2486.01 MiB` | **3단계 연속 돌파!** `k1` 5회(`0.594`) → `k2` 5회(`0.625`) → `k4` 50회(`0.531`, `overfit_gap=-0.140`, 지속 `215승`). 단 `k8` `0.250→0.156` 실패 | ✅ 통과 (`k1·k2·k4`) / ❌ 실패 (`k8`) |
| **22차** | **Gate-G 128/32 `v2` + `v0.4` 번들(`nearest_14_10 + cap_reserve_1`) + `--sil-coef 0.05` (`v2_s128_n14_cap`)** | **`82.0 MiB`** (예산 3.2%) | **`2500.80 MiB`** (`worker_torch=false`) | **전 단계 역대 최고치 경신!** `k1` 5회(`0.781`) → `k2` 5회(`0.719`) → `k4` 10회(`0.469`) → `k8` **`0.3125`** (40회, +6.25%p vs 21차 `0.250`!) 단 `A30` 미적용 상태(`PENDING_BYTES=4 MB`, `steps=512`)로 `k8` 70회 진동 | ✅ 통과 (`k1·k2·k4` + `v0.4` 번들 우위) / ❌ 실패 (`k8` `0.3125 < 0.40` → **23차 `A30` 돌파!**) |

---

## 1. [지금 바로 실행! · 23차] `A30` (`PENDING_BYTES 16 MB` + `shaping None 가드` + `--steps 1024`)로 `k8 → assembly → contact` 본 돌파!

> **23차 실행 안내 (`A30` PR #97 병합 후 실행)**:
> - `A30`이 적용되면서 `SIL` 대기 용량이 **`4 MB → 16 MB`**(추정 ~155스텝 → ~622스텝, 압축률에 따라 변동)로 4배 확장되고, **`sil_pending_dropped_steps`** 가 매 업데이트·누적 요약에 기록됩니다.
> - `--start-from-step g20_k8`은 동일 태그 폴더의 `k4\best_ppo.pt`를 요구하므로, 아래 `copy /B`로 **22차 `k4 best_ppo.pt` 가중치만 한 번 복사**한 뒤(`k8` 로그/옵티마이저 미승계) `k8(16턴, 0.40) → assembly(22턴, 0.25) → contact(30턴, 0.1875)`를 자동 완주합니다.
> - 기존 `128/32` 스냅샷 풀 6개는 전부 `SKIP`으로 0초 재사용됩니다.

```bat
cd %USERPROFILE%\vic666reg
git pull origin main
.venv\Scripts\activate

set PYTHONUTF8=1
set "K4=runs\g20_s128_v32_k4_v2_s128_n14_cap_a30_1024"
if not exist "%K4%" mkdir "%K4%"
if not exist "%K4%\best_ppo.pt" copy /B "runs\g20_s128_v32_k4_v2_s128_n14_cap\best_ppo.pt" "%K4%\best_ppo.pt"

rem 1) 사전 확인 (--dry-run: --steps 1024 + k8~contact + 번들 + sil 0.05 확인)
.venv\Scripts\python.exe -m rl.run_gate --preset gate_g --train-size 128 --val-size 32 --start-from-step g20_k8 --run-tag v2_s128_n14_cap_a30_1024 --updates 70 --steps 1024 --arch v2 --obs-units-layout nearest_14_10 --obs-cities-layout cap_reserve_1 --lr 3e-5 --lr-max 5e-5 --eval-policy greedy --sil-coef 0.05 --sil-balance-pools --sil-max-per-seed 4 --weight-decay 1e-4 --shaping-coef 0.05 --stop-on-gate-pass --dry-run

rem 2) 본 실행 (k8 → assembly → contact 자동 이어달리기!)
.venv\Scripts\python.exe -m rl.run_gate --preset gate_g --train-size 128 --val-size 32 --start-from-step g20_k8 --run-tag v2_s128_n14_cap_a30_1024 --updates 70 --steps 1024 --arch v2 --obs-units-layout nearest_14_10 --obs-cities-layout cap_reserve_1 --lr 3e-5 --lr-max 5e-5 --eval-policy greedy --sil-coef 0.05 --sil-balance-pools --sil-max-per-seed 4 --weight-decay 1e-4 --shaping-coef 0.05 --stop-on-gate-pass

rem 3) 완료 요약 확인 (sil_pending_dropped_steps 포함!)
.venv\Scripts\python.exe -m rl.log_summary runs\g20_s128_v32_k8_v2_s128_n14_cap_a30_1024\train.jsonl
```

- 별도 CMD 창 감시: `.venv\Scripts\python.exe -m rl.watch runs\g20_s128_v32_k8_v2_s128_n14_cap_a30_1024 --total 70 --interval 10`
- 참고(`S32` 초안): `k8`·`assembly`는 `16 MB`로 대체로 충분하나 **`contact`(30턴)는 승리판 20~44%가 `620`스텝 초과**할 수 있습니다. 23차 `contact`까지 도달하면 `sil_pending_dropped_steps`를 반드시 확인하고, `33단계 A31`(`32 MB`) 병합 후 이어서 돌리면 됩니다.

---

## 2. [Gate-G 완주 후 · 공식 신(deity) T1 A/B & 후속 `Gate-H (king)`]

```bat
rem 1) Gate-G 완주 체크포인트 vs 18차 legacy 공식 신(deity) T1 동일 30시드 A/B 비교 (<RUN_TAG>는 완주 태그로 치환)
.venv\Scripts\python.exe -m rl.eval_compare --extra-checkpoints bundle=runs/g20_s128_v32_contact_<RUN_TAG>/best_ppo.pt,legacy=runs/g20_s64_v32_k1_v2_s64/best_ppo.pt --env sim --stage medieval --difficulty deity --seed-start 276000 --eval-policy greedy --jobs 2 --output runs/ab_s128_bundle_vs_legacy_deity.json
.venv\Scripts\python.exe -m eval.discovery_report runs/ab_s128_bundle_vs_legacy_deity.json --require-official --out runs/ab_s128_bundle_vs_legacy_deity.md

rem 2) Gate-H (king · Gate-G 완주 체크포인트 승계) 사전 확인
.venv\Scripts\python.exe -m rl.run_gate --preset gate_h --train-size 128 --val-size 32 --arch v2 --run-tag <RUN_TAG> --updates 70 --steps 1024 --obs-units-layout nearest_14_10 --obs-cities-layout cap_reserve_1 --eval-policy greedy --init-weights runs/g20_s128_v32_contact_<RUN_TAG>/best_ppo.pt --lr 3e-5 --lr-max 5e-5 --sil-coef 0.05 --sil-balance-pools --sil-max-per-seed 4 --weight-decay 1e-4 --shaping-coef 0.05 --stop-on-gate-pass --post-eval --dry-run
```
