# 로컬 노트북(RTX 3050 4GB) 실행 가이드 (docs/LOCAL_RTX3050_GUIDE.md)

이 가이드는 사용자 노트북(**Windows 11 · Ryzen 5 5600H · RAM 16GB · RTX 3050 Laptop 4GB**)에서 **CMD / PowerShell**로 강화학습과 GPU VRAM·RAM 실측을 실행하는 최신 명령어와 실측 기록입니다.

---

## 0. RTX 3050 Laptop 4GB 실기 실측 누적 기록 (2026-12-18)

| 항목 | 1차 `a02_sim` (FP32) | 2차 `a03_ancient` (`--amp` BF16 + 가드) | 예산 한도 | 판정 |
|---|---|---|---|---|
| **GPU VRAM (`reserved` / `allocated`)** | `54.0` / `41.4 MiB` | **`74.0` / `48.2 MiB`** (누수 0) | `<= 2,500 MiB` (2.5 GB) | ✅ 통과 (예산의 3.0%) |
| **Windows 4워커 RAM (`rss_bytes`, `A05` 이전)** | `3.10 ~ 3.11 GB` | **`3.30 ~ 3.31 GB`** (여유 ~0.69 GB) | `<= 4.0 GB` | ✅ 통과 |
| **최고 / 최종 `fitness`** | `0.6767` / `0.6713` | `0.6605` / `0.6460` (생존 `100%`, 무도시 `0%`) | `VIC-Classic` ~`0.677` | ✅ 통과 |
| **MAP-Elites (`coverage` / `qd_score`)** | `4/64` / `2.4622` | **`6/64` / `3.5060` (+42% 향상)** | 다양성 확대 | ✅ 통과 |
| **`mean_cities` / `kl_stopped` / `rolled_back`** | `1.25` / — / — | `1.00` / `50/50 (100%)` / `30/50 (60%)` | 안정화 확인 | ⚠️ `target-kl 0.02` 완화 권장 |

> **🎉 `A05` (PR #15) 병합 후 개선 사항**
> 1. **CUDA 인덱스 버그 정식 수정 완료**: 더 이상 로컬에서 `"cuda:0"`을 수동 패치할 필요가 없습니다! (`git pull origin main` 후 그대로 실행)
> 2. **워커 PyTorch 임포트 제거 (`worker_torch=False`)**: Linux 4워커 RSS가 `1.252 GB → 0.522 GB`(**58.3% 절감**)로 줄어들었습니다. Windows 4워커 RAM도 기존 `3.31 GB` 대비 크게 내려갈 것으로 예상되니, 실행 후 `train.jsonl`의 `rss_bytes`와 `worker_torch`를 확인해 공유해 주세요! (확인 전까지는 `--workers 4` 유지 권장)
> 3. **2차 실측 반영 (`--target-kl 0.02`)**: `0.01`에서는 50/50회 조기 중단이 걸렸으므로 장기 학습에서는 **`--target-kl 0.02`**를 권장합니다.

---

## 1. 최신 코드 업데이트 (PR #15 + #16 + #17 병합 후)

CMD 또는 PowerShell에서 로컬 임시 패치를 정리하고 최신 `main`을 받습니다:

```bat
cd %USERPROFILE%\vic666reg
git checkout -- rl/ppo.py
git pull origin main
.venv\Scripts\activate
```

---

## 2. [추천 · 지금 바로 실행 가능] `A05` `T31` 시대 릴레이 → 고전 정복 200회 GPU 학습

`stage="classical"` 규칙은 `S04`에서 이미 확정되었으므로 `S06`(중세 보정)을 기다리지 않고 바로 돌릴 수 있습니다. (총 4단계 명령을 위에서부터 한 줄씩 실행)

```bat
python -m rl.relay --stage classical --size 40 --seed-start 1100000 --output runs/a05_pool.jsonl
python -m rl.ppo --env sim --stage classical --profile local_rtx3050 --workers 4 --steps 512 --updates 200 --mode stage3_conquest_anneal --relay-pool runs/a05_pool.jsonl --eval-seeds 8 --eval-policy stochastic --target-kl 0.02 --amp --out runs/a05_rtx_relay
python -m rl.ppo --env sim --stage classical --profile local_rtx3050 --workers 4 --steps 512 --updates 50 --mode sparse --init-weights runs/a05_rtx_relay/latest.pt --eval-seeds 8 --eval-policy stochastic --target-kl 0.02 --amp --out runs/a05_rtx_full
python -m rl.eval_compare runs/a05_rtx_full --env sim --stage classical --eval-policy both --seed-start 230000 --jobs 1 --output runs/a05_rtx_eval.json
```

- **확보한 고대 체크포인트(`runs\a03_ancient\best_ppo.pt`)에서 시작하고 싶다면**: 두 번째 명령에 `--init-weights runs/a03_ancient/best_ppo.pt`를 추가해 별도 `--out runs/a05_rtx_relay_from_a03`로 비교할 수 있습니다.
- **결과 공유 방법**: 실행 후 `runs\a05_rtx_relay\train.jsonl` 마지막 줄, `runs\a05_rtx_full\train.jsonl` 마지막 줄, `runs\a05_rtx_eval.json`의 `summary` 부분을 붙여넣어 주시면 `worker_torch` RAM 절감 실측치와 최초 정복 승률을 바로 분석해 드립니다!

---

## 3. [최신 추천 · `A07` + `S07` 병합 후] 적응형 LR(`95%` KL 처리율) · 다양화 풀 · 자동 발굴 리포트

`A07`(PR #21)에서 `--lr 1e-4 --lr-schedule adaptive`로 **KL 미니배치 처리율이 `20% → 92~95%`로 도약**했고, `rl/relay.py`에 `classic,conquest,random` + 학습 체크포인트 혼합 풀이 추가되었습니다. 현재 실행 중인 고전 200회 학습이 끝난 뒤 다음 실험부터 이 워크플로를 사용하세요:

```bat
python -m rl.relay --stage classical --target-era 1 --size 36 --seed-start 1100000 --policies classic,conquest,random --output runs/a07_rtx_t31.jsonl
python -m rl.ppo --env sim --stage classical --profile local_rtx3050 --workers 4 --steps 512 --updates 100 --mode stage3_conquest_anneal --target-kl 0.02 --lr 1e-4 --lr-schedule adaptive --amp --seed 42 --env-seed-start 2000000 --relay-pool runs/a07_rtx_t31.jsonl --out runs/a07_rtx_classical
python -m rl.relay --stage medieval --target-era 2 --size 40 --seed-start 1200000 --policies classic,conquest,random --checkpoint runs/a07_rtx_classical/latest.pt --output runs/a07_rtx_t56.jsonl
python -m rl.ppo --env sim --stage medieval --profile local_rtx3050 --workers 4 --steps 512 --updates 200 --mode stage3_conquest_anneal --target-kl 0.02 --lr 1e-4 --lr-schedule adaptive --amp --seed 42 --env-seed-start 3000000 --relay-pool runs/a07_rtx_t56.jsonl --out runs/a07_rtx_medieval
python -m rl.ppo --env sim --stage medieval --profile local_rtx3050 --workers 4 --steps 512 --updates 150 --mode stage3_conquest_anneal --target-kl 0.02 --lr 1e-4 --lr-schedule adaptive --amp --seed 42 --env-seed-start 4000000 --init-weights runs/a07_rtx_medieval/latest.pt --out runs/a07_rtx_full
python -m rl.eval_compare runs/a07_rtx_full --env sim --stage medieval --eval-policy stochastic --seed-start 260000 --jobs 1 --output runs/a07_rtx_compare.json
python -m eval.discovery_report runs/a07_rtx_compare.json --out runs/a07_discovery_report.md
```

> **자동 리포트 활용**: 지금 진행 중인 `a05_rtx_eval.json`도 완료 즉시 `python -m eval.discovery_report runs/a05_rtx_eval.json` 한 줄로 통계 검정·행동 편차·`vic666idle` L3 브리핑 적격 여부를 자동 생성할 수 있습니다!


