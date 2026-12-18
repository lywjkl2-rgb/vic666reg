# 로컬 노트북(RTX 3050 4GB) 실행 가이드 (docs/LOCAL_RTX3050_GUIDE.md)

이 가이드는 사용자 노트북(**Windows 11 · Ryzen 5 5600H · RAM 16GB · RTX 3050 Laptop 4GB**)에서 **CMD / PowerShell**로 강화학습과 GPU VRAM·RAM 실측을 실행하는 최신 명령어와 실측 기록입니다.

---

## 0. RTX 3050 Laptop 4GB 실기 실측 누적 기록 (2026-12-18)

| 항목 | 1차 `a02_sim` (고대 FP32) | 2차 `a03_ancient` (고대 AMP) | **3차 `a05_rtx` (고전 512k 스텝 · `A05` AMP)** | 예산 한도 | 판정 |
|---|---|---|---|---|---|
| **GPU VRAM (`reserved` / `allocated`)** | `54.0` / `41.4 MiB` | `74.0` / `48.2 MiB` | **`54.0` / `42.2 MiB`** (250회 누수 0) | `<= 2,500 MiB` | ✅ 통과 |
| **Windows 4워커 피크 RAM (`rss_bytes`)** | `3.11 GB` | `3.31 GB` | **`1.89 GB` (`-43%` 대폭 절감!)** / 후반 `0.74~1.69 GB` (`worker_torch=False`) | `<= 4.0 GB` | ✅ 통과 |
| **핵심 학습 성과** | `0.6767` (고대) | `0.6605`, MAP-Elites `6/64` (`+42%`) | **`VIC-Diversity (greedy)` `30/30 (100%)` 생존 (`VIC-Classic` 동률)** · **최초 RL 군단병 생산 관측** | — | ✅ 통과 |
| **특이사항** | — | `target-kl=0.01` 100% 중단 | `T31` 단독 릴레이 Iter 101+ `T1` 정착 망각 · 매 회차 1코어 `evaluate()` 시간 병목 → **`A09` 해결 예정** | — | ⚠️ `A09` 반영 |

---

## 1. 최신 코드 업데이트 (PR #24 + #25 + #26 병합 후)

```bat
cd %USERPROFILE%\vic666reg
git pull origin main
.venv\Scripts\activate
```

---

## 2. [추천 · `A08` + `S08` 병합 후] 적응형 LR(`95%` 처리율) · `S08` 2배 가속 · `--jobs 4` 평가

- **`--jobs 4` 공식 검증 완료**: `a05_rtx_eval.json`에서 3개 기준선(`VIC-Random`, `VIC-Classic`, `VIC-Classic-Conquest`)이 `--jobs 1`과 소수점까지 100% 일치함이 확인되어 기본값으로 상향했습니다.
- **전이 시 `best_ppo.pt` 권장**: 순수 릴레이 후반 퇴행을 막기 위해 `--init-weights .../best_ppo.pt`를 권장합니다(`A09` 병합 후에는 `--relay-ratio 0.75 --eval-interval 5`가 추가되어 훨씬 빠르고 안정적입니다!).

```bat
python -m rl.relay --stage classical --target-era 1 --size 36 --seed-start 1100000 --policies classic,conquest,random --output runs/a08_rtx_t31.jsonl
python -m rl.ppo --env sim --stage classical --profile local_rtx3050 --workers 4 --steps 512 --updates 100 --mode stage3_conquest_anneal --target-kl 0.02 --lr 1e-4 --lr-schedule adaptive --amp --seed 42 --env-seed-start 2000000 --relay-pool runs/a08_rtx_t31.jsonl --out runs/a08_rtx_classical
python -m rl.relay --stage medieval --target-era 2 --size 40 --seed-start 1200000 --policies classic,conquest,random --checkpoint runs/a08_rtx_classical/best_ppo.pt --output runs/a08_rtx_t56.jsonl
python -m rl.ppo --env sim --stage medieval --profile local_rtx3050 --workers 4 --steps 512 --updates 200 --mode stage3_conquest_anneal --target-kl 0.02 --lr 1e-4 --lr-schedule adaptive --amp --seed 42 --env-seed-start 3000000 --relay-pool runs/a08_rtx_t56.jsonl --out runs/a08_rtx_medieval
python -m rl.ppo --env sim --stage medieval --profile local_rtx3050 --workers 4 --steps 512 --updates 150 --mode stage3_conquest_anneal --target-kl 0.02 --lr 1e-4 --lr-schedule adaptive --amp --seed 42 --env-seed-start 4000000 --init-weights runs/a08_rtx_medieval/best_ppo.pt --out runs/a08_rtx_full
python -m rl.eval_compare runs/a08_rtx_full --env sim --stage medieval --eval-policy both --seed-start 260000 --jobs 4 --output runs/a08_rtx_compare.json
python -m eval.discovery_report runs/a08_rtx_compare.json --out runs/a08_discovery_report.md
```

> **권장 타이밍**: `A09`에 **`--eval-interval 5` + 병렬 평가 + `--relay-ratio 0.75`**가 들어오면 200회 장기 실행 시간이 수 배 빨라집니다! 다음 본격 200회 GPU 실행은 `A09` 병합 후에 돌리시는 것을 추천합니다.
