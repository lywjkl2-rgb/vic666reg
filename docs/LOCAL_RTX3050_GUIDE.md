# 로컬 노트북(RTX 3050 4GB) 장기 학습 실행 가이드 (docs/LOCAL_RTX3050_GUIDE.md)

> **최신화 기준**: `PR #75 (A24)` + `PR #76 (S25)` + `PR #77 (H26)` 병합 기준 (`CONTRACT v0.3.5` · 2026-12-20)  
> **대상 환경**: Windows 11 · Ryzen 5 5600H (6C/12T) · RAM 16 GB · RTX 3050 Laptop 4 GB (예산: **VRAM ≤ 2.5 GB**, **CPU RAM ≤ 4.0 GB**)

---

## 0. RTX 3050 Laptop 4GB 실기 실측 누적 기록 (1차~16차)

| 회차 | 실험 | VRAM (`reserved`) | Windows 피크 RAM | 핵심 성과 | 판정 |
|---|---|---|---|---|---|
| 1~12차 | 트랙 A~C · Gate-A~F | `54~74 MiB` | `1.69~3.31 GB` | 고대·고전 `30/30` · 중세 `29/30` · `A16~A18` 혼합/로깅/RAM 절감 실증 | ✅ 통과 |
| 13차 | Gate-F2 (`rl.run_gate`, 균형 SIL+셰이핑 `0.05`) | `54.0 MiB` | `2220.49 MiB` | **`f18_hp100` 최초 숙련도 게이트 돌파(`60/554` · 지속 `28승 46.7%` · `best=0.250`)** · `f18_hp125` 안전 중단 | ✅ 통과 (`hp100` 돌파) |
| 14~15차 | Gate-G `g20_k1` · `g20_k2` (32/16) | `54.0 MiB` | `2239.39 MiB` | `k1` 훈련 `43.0%`·보류 `0.4375→0.125`, `k2` 훈련 `34.7%`·보류 `0.1875` 정체 | ⚠️ 확인 필요 |
| 16차 | Gate-G 64/32 (`g20_s64_v32_k1`, `v1`, 35회) | `54.0 MiB` | `2274.18 MiB` | 64/32 풀 6종 생성 `✅ 통과`, 단 `v1` 보류 `0.21875` 정체 → **`A24 --arch v2` (`2.67배`↑) 돌파!** | ❌ 실패 (`v2` 전환 완료) |

---

## 1. [지금 바로 실행! · 17차] Gate-G 64/32 + `EntityAttention v2` + `A23` 과적합 억제 + `--post-eval`

> **기존 64/32 풀(`runs/g20_s64_v32_*`)을 자동 재사용**하며, 학습 결과는 `--run-tag v2_s64`로 분리 저장되어 기존 `v1` 결과가 100% 보존됩니다!

```bat
cd %USERPROFILE%\vic666reg
git pull origin main
.venv\Scripts\activate

rem 1) 사전 점검 (Torch 미로드, 기존 64/32 풀 재사용 및 v2 출력 분리 확인)
python -m rl.run_gate --preset gate_g --train-size 64 --val-size 32 --arch v2 --run-tag v2_s64 --sil-balance-pools --sil-max-per-seed 4 --weight-decay 1e-4 --shaping-coef 0.05 --stop-on-gate-pass --post-eval --dry-run

rem 2) 무인 자동 실행 (EntityAttention v2 + 시드당 SIL 상한 + AdamW + 조기 승급 + 종료 시 자동 전략 리포트!)
python -m rl.run_gate --preset gate_g --train-size 64 --val-size 32 --arch v2 --run-tag v2_s64 --sil-balance-pools --sil-max-per-seed 4 --weight-decay 1e-4 --shaping-coef 0.05 --stop-on-gate-pass --post-eval
```

- 별도 CMD 창 감시: `python -m rl.watch runs/g20_v2_s64_k1 --total 35 --interval 10`
- 완료 후 요약: `python -m rl.log_summary runs/g20_v2_s64_k1/train.jsonl`

---

## 2. [참고 · 후속 난이도] `Gate-G v2` 완주 시 → `Gate-H` (`king`) & `Gate-I` (`emperor`)

```bat
python -m rl.run_gate --preset gate_h --train-size 64 --val-size 32 --arch v2 --run-tag v2_s64 --init-weights runs/g20_v2_s64_contact/best_ppo.pt --sil-balance-pools --sil-max-per-seed 4 --weight-decay 1e-4 --shaping-coef 0.05 --stop-on-gate-pass --post-eval --dry-run
```
