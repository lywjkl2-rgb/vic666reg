# 로컬 노트북(RTX 3050 4GB) 장기 학습 실행 가이드 (docs/LOCAL_RTX3050_GUIDE.md)

> **최신화 기준**: `PR #98 (S32)` + `PR #100 (A31)` + `H35` 병합 기준 (`CONTRACT v0.3.5` · 2026-12-20)  
> **대상 환경**: Windows 11 · Ryzen 5 5600H (6C/12T) · RAM 16 GB · RTX 3050 Laptop 4 GB (예산: **VRAM ≤ 2.5 GB**, **CPU RAM ≤ 4.0 GB**)

---

## 0. RTX 3050 Laptop 4GB 실기 실측 누적 기록 (1차~23차)

| 회차 | 실험 | VRAM (`reserved`) | Windows 피크 RAM | 핵심 성과 | 판정 |
|---|---|---|---|---|---|
| 1~12차 | 트랙 A~C · Gate-A~F | `54~74 MiB` | `1.69~3.31 GB` | 고대·고전 `30/30` · 중세 `29/30` · `A16~A18` 혼합/로깅/RAM 절감 실증 | ✅ 통과 |
| 13차 | Gate-F2 (`rl.run_gate`, 균형 SIL+셰이핑 `0.05`) | `54.0 MiB` | `2220.49 MiB` | `f18_hp100` 최초 숙련도 게이트 돌파(`60/554` · 지속 `28승 46.7%` · `best=0.250`) | ✅ 통과 (`hp100` 돌파) |
| 14~16차 | Gate-G `v1` (`32/16` · `64/32`) | `54.0 MiB` | `2274.18 MiB` | `v1` 평균 풀링 병목 및 32시드 과적합 규명 → `A24 --arch v2` 설계 | ❌ 실패 (`v2` 전환) |
| 17~19차 | Gate-G 64/32 `v2` (`legacy` vs `nearest_14_10` 70회 A/B) | `82.0 MiB` | `2280~2286 MiB` | `A27 contact_eval`: `nearest_14_10` `latest.pt` `greedy=40.6%` vs `legacy 28.1%` (`+12.5%p`) | ❌ 실패 (`stochastic` 오판 → `greedy`) |
| 20차 | Gate-G 64/32 `v2` + `nearest_14_10` + `greedy` | `82.0 MiB` | `2191.11 MiB` | `k1` 25회(`0.531`) → `k2` 5회(`0.625`), `k4` `0.375` 정체(KL 충격+64시드 과적합) | ✅ 통과 (`k1·k2`) / ❌ 실패 (`k4`) |
| 21차 | Gate-G 128/32 `v2` + `nearest_14_10` + `--lr-max 5e-5` | `82.0 MiB` | `2486.01 MiB` | `k1` 5회(`0.594`) → `k2` 5회(`0.625`) → `k4` 50회(`0.531`, `overfit_gap=-0.140`), `k8` `0.250` | ✅ 통과 (`k1·k2·k4`) / ❌ 실패 (`k8`) |
| 22차 | Gate-G 128/32 `v2` + `v0.4` 번들 + `--sil-coef 0.05` (`steps=512`) | `82.0 MiB` | `2500.80 MiB` | **전 단계 최고치!** `k1` `0.781` · `k2` `0.719` · `k4` 10회(`0.469`) · **`k8` `0.3125`** (로컬 T16 `11/32=34.4%`!) → `u40→u70` `PASS` `15→44%` 수동화로 `0.156` 하락 | ✅ 통과 (`k1·k2·k4` + 번들 우위) / ❌ 실패 (`k8`) |
| **23차** | **Gate-G 128/32 `v2` + 번들 + `--sil-coef 0.05` + `A30` (`steps=1024`, `16 MB`)** | **`82.0 MiB`** (예산 3.2%) | **`2615.14 MiB`** (`worker_torch=false`) | `best=0.250(35회)→0.094(70회)`, `sil_pending_dropped_steps=40,973`, `sil_loss 0.37→0.81(max 0.899)`. **`H35` `sil.bin` 해부로 진짜 원인 확정**: `SILBuffer` min-heap이 완료 직후 앞 300+스텝을 폐기해 **마지막 `19~33`스텝(`PASS 22% + FORTIFY 15%`)만 보존** → `FORTIFY 33% + PASS 14%` 수동화 붕괴! | ❌ 실패 (**SIL 꼬리 절단 버그 확정** → **24차 `A32`!**) |

---

## 1. [현재 GPU 운영 권장 — `A32` (`SIL` 에피소드 균등 보존) 병합 대기 중]

> **왜 24차 본 실행은 `A32` 병합 직후에 돌리는가? (`H35` `sil.bin` 직접 바이트 증거)**:
> - `22차(4 MB)`와 `23차(16 MB)` 모두 `sil.bin` 내부에 **`pool 0(k8)` 최대 `30~33`스텝 · `pool 1(k4)` 최대 `20~32`스텝**만 남아 있었고, 그 **37%가 `A_PASS(0)` / `A_FORTIFY(28)`** 였습니다!
> - `SILBuffer`의 전이 단위 `min-score` 힙이 긴 승리 에피소드의 앞 `300+`스텝(집결·이동·공성)을 저장 즉시 삭제하고 있기 때문에, `PENDING_BYTES`만 `32 MB`로 올려도 같은 현상이 반복됩니다.
> - **34단계 `A32` (새 Codex 채팅)** 에서 **`--sil-eviction episode_uniform`**(승리 에피소드의 **처음~끝 0~100% 구간을 균등 추출** + 가장 오래된 **에피소드 단위 교체**)이 병합되면, **즉시 24차(`--steps 512`, `PENDING_BYTES 32 MB`, `22차 k8 best_ppo.pt [11/32=34.4%!]` 승계)** 명령을 `H36`에 `--dry-run` 검증 완료 형태로 수록해 **`k8 → assembly → contact`** 본 돌파를 진행합니다!
> - **참고**: 23차 `steps=1024`는 `steps=512`(22차) 대비 `pool 1`을 2배 빠르게 `20`스텝 꼬리로 압축하고 업데이트당 시간도 2배 느렸으므로, 24차는 **`--steps 512`를 기본 권장**합니다.

---

## 2. [Gate-G 완주 후 · 공식 신(deity) T1 A/B & 후속 `Gate-H (king)`]

```bat
rem 1) Gate-G 완주 체크포인트 vs 18차 legacy 공식 신(deity) T1 동일 30시드 A/B 비교 (<RUN_TAG>는 완주 태그로 치환)
.venv\Scripts\python.exe -m rl.eval_compare --extra-checkpoints bundle=runs/g20_s128_v32_contact_<RUN_TAG>/best_ppo.pt,legacy=runs/g20_s64_v32_k1_v2_s64/best_ppo.pt --env sim --stage medieval --difficulty deity --seed-start 276000 --eval-policy greedy --jobs 2 --output runs/ab_s128_bundle_vs_legacy_deity.json
.venv\Scripts\python.exe -m eval.discovery_report runs/ab_s128_bundle_vs_legacy_deity.json --require-official --out runs/ab_s128_bundle_vs_legacy_deity.md

rem 2) Gate-H (king · Gate-G 완주 체크포인트 승계) 사전 확인
.venv\Scripts\python.exe -m rl.run_gate --preset gate_h --train-size 128 --val-size 32 --arch v2 --run-tag <RUN_TAG> --updates 70 --steps 512 --obs-units-layout nearest_14_10 --obs-cities-layout cap_reserve_1 --eval-policy greedy --init-weights runs/g20_s128_v32_contact_<RUN_TAG>/best_ppo.pt --lr 3e-5 --lr-max 5e-5 --sil-coef 0.05 --sil-balance-pools --sil-max-per-seed 4 --weight-decay 1e-4 --shaping-coef 0.05 --stop-on-gate-pass --post-eval --dry-run
```
