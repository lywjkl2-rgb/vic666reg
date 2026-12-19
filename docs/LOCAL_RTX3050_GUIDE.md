# 로컬 노트북(RTX 3050 4GB) 장기 학습 실행 가이드 (docs/LOCAL_RTX3050_GUIDE.md)

> **최신화 기준**: `PR #78 (A25)` + `PR #79 (S26)` + `PR #80 (H27)` 병합 기준 (`CONTRACT v0.3.5` · 2026-12-20)  
> **대상 환경**: Windows 11 · Ryzen 5 5600H (6C/12T) · RAM 16 GB · RTX 3050 Laptop 4 GB (예산: **VRAM ≤ 2.5 GB**, **CPU RAM ≤ 4.0 GB**)

---

## 0. RTX 3050 Laptop 4GB 실기 실측 누적 기록 (1차~17차)

| 회차 | 실험 | VRAM (`reserved`) | Windows 피크 RAM | 핵심 성과 | 판정 |
|---|---|---|---|---|---|
| 1~12차 | 트랙 A~C · Gate-A~F | `54~74 MiB` | `1.69~3.31 GB` | 고대·고전 `30/30` · 중세 `29/30` · `A16~A18` 혼합/로깅/RAM 절감 실증 | ✅ 통과 |
| 13차 | Gate-F2 (`rl.run_gate`, 균형 SIL+셰이핑 `0.05`) | `54.0 MiB` | `2220.49 MiB` | **`f18_hp100` 최초 숙련도 게이트 돌파(`60/554` · 지속 `28승 46.7%` · `best=0.250`)** · `f18_hp125` 안전 중단 | ✅ 통과 (`hp100` 돌파) |
| 14~16차 | Gate-G `v1` (`32/16` · `64/32`) | `54.0 MiB` | `2274.18 MiB` | `v1` 평균 풀링 병목 및 32시드 과적합 규명 → `A24 --arch v2` 설계 | ❌ 실패 (`v2` 전환) |
| **17차** | **Gate-G 64/32 `v2` (`g20_s64_v32_k1_v2_s64`, 35회)** | **`82.0 MiB`** (예산 3.2%) | **`2277.25 MiB`** (`worker_torch=false`) | **과적합·후반 붕괴 완전 해소!** 훈련 `20.62%` (1.60배↑), 보류 **`0.3125` (하락 0%)**, `overfit_gap = -0.106`, `sil_unique_seeds = 49/64`, `kl = 0.994` | ⚠️ 확인 필요 (70회 연장 진행) |

---

## 1. [지금 바로 실행! · 18차] `v2` `k=1` +35회 연장(총 70회) → `0.50` 돌파 후 `Gate-G` 자동 이어달리기!

> **`--run-tag v2_s64` 실제 경로 안내**: `rl/run_gate.py`는 폴더명 뒤에 `_{tag}`를 붙여 **`runs/g20_s64_v32_k1_v2_s64`**에 저장합니다.

```bat
cd %USERPROFILE%\vic666reg
git pull origin main
.venv\Scripts\activate

rem 1) g20_s64_v32_k1_v2_s64를 35회 추가 연장 (총 70회 · best >= 0.50 달성 즉시 조기 종료!)
python -m rl.ppo --env sim --stage medieval --difficulty prince --profile local_rtx3050 --arch v2 --workers 6 --envs-per-worker 2 --steps 512 --mode sparse --sil-coef 0.1 --sil-capacity 8192 --sil-updates 2 --sil-balance-pools --sil-max-per-seed 4 --weight-decay 1e-4 --shaping-coef 0.05 --amp --lr 1e-4 --lr-schedule adaptive --target-kl 0.02 --eval-jobs 4 --eval-interval 5 --eval-seeds 32 --compact-log --updates 35 --env-seed-start 65000000 --relay-pool runs/g20_s64_v32_tr_cd_k1.jsonl --eval-relay-pool runs/g20_s64_v32_va_cd_k1.jsonl --relay-max-turns 4 --stop-best-fitness 0.50 --out runs/g20_s64_v32_k1_v2_s64 --resume

rem 2) 결과 확인 (overfit_gap · sil_unique_seeds · best >= 0.50 확인!)
python -m rl.log_summary runs/g20_s64_v32_k1_v2_s64/train.jsonl

rem 3) best >= 0.50 돌파 시 Gate-G 자동 이어달리기 (k1 완료 스킵 → k2 → k4 → k8 → assembly → contact + --post-eval!)
python -m rl.run_gate --preset gate_g --train-size 64 --val-size 32 --arch v2 --run-tag v2_s64 --sil-balance-pools --sil-max-per-seed 4 --weight-decay 1e-4 --shaping-coef 0.05 --stop-on-gate-pass --post-eval
```

- 별도 CMD 창 감시: `python -m rl.watch runs/g20_s64_v32_k1_v2_s64 --total 70 --interval 10`

---

## 2. [참고 · 후속 난이도] `Gate-G v2` 완주 시 → `Gate-H` (`king`) & `v1` vs `v2` 동시 A/B 비교

```bat
rem Gate-H (king · 실제 경로 runs/g20_s64_v32_contact_v2_s64/best_ppo.pt 승계)
python -m rl.run_gate --preset gate_h --train-size 64 --val-size 32 --arch v2 --run-tag v2_s64 --init-weights runs/g20_s64_v32_contact_v2_s64/best_ppo.pt --sil-balance-pools --sil-max-per-seed 4 --weight-decay 1e-4 --shaping-coef 0.05 --stop-on-gate-pass --post-eval --dry-run

rem A25 다중 체크포인트 동일 시드 A/B 비교 (v1 vs v2 vs VIC-Classic)
python -m rl.eval_compare runs/g20_s64_v32_k1_v2_s64 --env sim --stage medieval --difficulty prince --ppo-checkpoint best_ppo.pt --extra-checkpoints v1_s64=runs/g20_s64_v32_k1/best_ppo.pt --eval-policy greedy --jobs 6 --output runs/ab_v1_vs_v2_prince.json
```
