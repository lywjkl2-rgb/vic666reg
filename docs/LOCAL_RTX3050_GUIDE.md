# 로컬 노트북(RTX 3050 4GB) 장기 학습 실행 가이드 (docs/LOCAL_RTX3050_GUIDE.md)

> **최신화 기준**: `PR #72 (A23)` + `PR #73 (S24)` + `PR #74 (H25)` 병합 기준 (`CONTRACT v0.3.5` · 2026-12-19)  
> **대상 환경**: Windows 11 · Ryzen 5 5600H (6C/12T) · RAM 16 GB · RTX 3050 Laptop 4 GB (예산: **VRAM ≤ 2.5 GB**, **CPU RAM ≤ 4.0 GB**)

---

## 0. RTX 3050 Laptop 4GB 실기 실측 누적 기록 (1차~16차)

| 회차 | 실험 | VRAM (`reserved`) | Windows 피크 RAM | 핵심 성과 | 판정 |
|---|---|---|---|---|---|
| 1~12차 | 트랙 A~C · Gate-A~F | `54~74 MiB` | `1.69~3.31 GB` | 고대·고전 `30/30` · 중세 `29/30` · `A16~A18` 혼합/로깅/RAM 절감 실증 | ✅ 통과 |
| 13차 | Gate-F2 (`rl.run_gate`, 균형 SIL+셰이핑 `0.05`) | `54.0 MiB` | `2220.49 MiB` | **`f18_hp100` 최초 숙련도 게이트 돌파(`60/554` · 지속 `28승 46.7%` · `best=0.250`)** · `f18_hp125` 안전 중단 | ✅ 통과 (`hp100` 돌파) |
| 14~15차 | Gate-G `g20_k1` · `g20_k2` (32/16) | `54.0 MiB` | `2239.39 MiB` | `k1` 훈련 `43.0%`·보류 `0.4375→0.125`, `k2` 훈련 `34.7%`·보류 `0.1875` 정체 | ⚠️ 확인 필요 |
| **16차** | **Gate-G 64/32 (`g20_s64_v32_k1`, 35회)** | **`54.0 MiB`** | **`2274.18 MiB`** (`worker_torch=false`) | 64/32 풀 6종 생성 `✅ 통과`, 단 `k=1` 훈련 `12.9%` · 보류 `0.21875` 정체 → **`rl/models.py` `SetEncoder` 단순 평균 풀링 병목 규명!** | ❌ 실패 (`A24 --arch v2` 전환) |

---

## 1. 다음 실기 실행 안내 (`A24 --arch v2` 병합 직후 실행 권장!)

> **중요**: 16차 실측으로 **`rl/models.py` `v1`의 단순 평균 풀링이 인접 적 수도의 `(dr, dc)` 방향 벡터를 희석**한다는 근본 원인이 규명되었습니다. 따라서 `v1`으로 추가 학습을 돌리지 마시고, **`A24` (`EntityAttentionPolicy --arch v2`)가 병합된 직후** 이미 만들어 둔 `runs/g20_s64_v32_*` 64/32 풀 위에서 바로 `v2`를 실행하세요!

### (`A24` 병합 직후 실행 예정) Gate-G 64/32 + `EntityAttention v2` + `A23` 과적합 억제 + `--post-eval`

```bat
cd %USERPROFILE%\vic666reg
git pull origin main
.venv\Scripts\activate

rem 1) 사전 점검 (기존 64/32 풀 재사용, v2 전용 출력 태그로 분리)
python -m rl.run_gate --preset gate_g --train-size 64 --val-size 32 --arch v2 --run-tag v2_s64 --sil-balance-pools --sil-max-per-seed 4 --weight-decay 1e-4 --shaping-coef 0.05 --stop-on-gate-pass --post-eval --dry-run

rem 2) 무인 자동 실행 (EntityAttention v2 + 시드당 SIL 상한 + AdamW + 종료 시 자동 전략 리포트!)
python -m rl.run_gate --preset gate_g --train-size 64 --val-size 32 --arch v2 --run-tag v2_s64 --sil-balance-pools --sil-max-per-seed 4 --weight-decay 1e-4 --shaping-coef 0.05 --stop-on-gate-pass --post-eval
```

---

## 2. [선택 · 지금 20초 진단] `g20_s64_v32_k1` vs `VIC-Classic` 전략 요약 비교 (`v1` 기준선 기록)

```bat
python -m rl.export_summary runs/g20_s64_v32_k1/best_ppo.pt --stage medieval --difficulty prince --seeds 0:30 --policy-name VIC-Zero-v1-s64 --eval-policy greedy --out runs/g20_s64_k1_summary.json
python -m sim.replay_inspector --compare-json runs/base_prince_classic_30.json runs/g20_s64_k1_summary.json
```
