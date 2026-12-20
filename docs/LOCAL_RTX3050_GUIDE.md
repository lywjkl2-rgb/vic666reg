# 로컬 노트북(RTX 3050 4GB) 장기 학습 실행 가이드 (docs/LOCAL_RTX3050_GUIDE.md)

> **최신화 기준**: `PR #94 (S31)` + `H33` 병합 기준 (`CONTRACT v0.3.5` · 2026-12-20)  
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
| **22차** | **Gate-G 128/32 `v2` + `v0.4` 번들(`nearest_14_10 + cap_reserve_1`) + `--sil-coef 0.05` (`v2_s128_n14_cap`)** | **`82.0 MiB`** (예산 3.2%) | **`2500.80 MiB`** (`worker_torch=false`) | **전 단계 역대 최고치 경신!! `k1` 5회(`0.781`, +18.8%p) → `k2` 5회(`0.719`, +9.4%p) → `k4` 10회(`0.469`) → `k8` `0.3125` (40회, +6.25%p vs 21차 `0.250`!, 훈련 `12.8%→15.0%`, `sil_unique 82/128`)!** `v0.4` 번들 실기 우위 입증 완료! 단 `A30` 미적용 상태(`PENDING_BYTES=4 MB`, `steps=512`)로 `k8` 70회 진동(`0.3125→0.156`) | ✅ 통과 (`k1·k2·k4` + `v0.4` 번들 우위) / ❌ 실패 (`k8` `0.3125 < 0.40` → `A30` 병합 후 23차 본 돌파!) |

---

## 1. [현재 GPU 운영 권장 — `A30` 병합 대기 중]

> **왜 지금은 본 학습(23차)을 잠시 대기하는가? (`S31` PR #94 + `H33` 결론)**:
> - 31단계에서 `A30` (`rl/sil.py PENDING_BYTES 4→16 MB` · `rl/rewards.py None 가드` · `rl/run_gate.py --steps`)이 프롬프트 교차 전달로 아직 미실행 상태입니다.
> - `S31` 12,700롤아웃 해부에서 **`k8` 승리판의 64~90%가 `155`스텝을 초과(90분위 `470~766`스텝)** 함이 확정되었으므로, `A30` 미적용 상태에서 70회 학습을 다시 돌려도 SIL 앞부분 절단 천장에 막힙니다.
> - 따라서 **32단계 `A30` (새 Codex 채팅) PR이 올라와 병합된 직후** `--steps 1024` + `PENDING_BYTES 16 MB`로 **23차 `k8 → assembly → contact` 본 돌파**를 실행하는 것이 가장 효율적입니다! (23차 정확한 명령어는 `A30` PR의 `--dry-run` 검증 직후 `H34`에서 확정 기재합니다.)

### [선택 · 5분 진단] `A30` 대기 중 22차(`cap_reserve_1`) vs 21차(`legacy`) `va_cd_k8` 동일 32시드 전체 릴레이(`T80`) 비교

- `rl.contact_eval`은 `relay_max_turns` 컷오프 없이 `T80` 완주 기준으로 두 체크포인트의 순수 전선 수행력을 자동 레이아웃 복원(`A29`)으로 비교합니다(약 3~5분 소요, 실행은 선택 사항).

```bat
cd %USERPROFILE%\vic666reg
git pull origin main
.venv\Scripts\activate

python -m rl.contact_eval runs/g20_s128_v32_va_cd_k8.jsonl runs/g20_s128_v32_k8_v2_s128_n14_cap/best_ppo.pt runs/g20_s128_v32_k8_v2_s128_n14_g/best_ppo.pt --stage medieval --difficulty prince --eval-policy greedy --repeats 1 > runs/ab_k8_cap_vs_legacy.json
```

---

## 2. [Gate-G 완주 후 · 공식 신(deity) T1 A/B & 후속 `Gate-H (king)`]

```bat
rem 1) Gate-G 완주 체크포인트 vs 18차 legacy 공식 신(deity) T1 동일 30시드 A/B 비교 (<RUN_TAG>는 완주 태그로 치환)
python -m rl.eval_compare --extra-checkpoints bundle=runs/g20_s128_v32_contact_<RUN_TAG>/best_ppo.pt,legacy=runs/g20_s64_v32_k1_v2_s64/best_ppo.pt --env sim --stage medieval --difficulty deity --seed-start 276000 --eval-policy greedy --jobs 2 --output runs/ab_s128_bundle_vs_legacy_deity.json
python -m eval.discovery_report runs/ab_s128_bundle_vs_legacy_deity.json --require-official --out runs/ab_s128_bundle_vs_legacy_deity.md

rem 2) Gate-H (king · Gate-G 완주 체크포인트 승계) 사전 확인
python -m rl.run_gate --preset gate_h --train-size 128 --val-size 32 --arch v2 --run-tag <RUN_TAG> --updates 70 --obs-units-layout nearest_14_10 --obs-cities-layout cap_reserve_1 --eval-policy greedy --init-weights runs/g20_s128_v32_contact_<RUN_TAG>/best_ppo.pt --lr 3e-5 --lr-max 5e-5 --sil-coef 0.05 --sil-balance-pools --sil-max-per-seed 4 --weight-decay 1e-4 --shaping-coef 0.05 --stop-on-gate-pass --post-eval --dry-run
```
