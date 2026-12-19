# 로컬 노트북(RTX 3050 4GB) 장기 학습 실행 가이드 (docs/LOCAL_RTX3050_GUIDE.md)

> **최신화 기준**: `PR #66 (A21)` + `PR #67 (S22)` + `PR #68 (H23)` 병합 기준 (`CONTRACT v0.3.5` · 2026-12-19)  
> **대상 환경**: Windows 11 · Ryzen 5 5600H (6C/12T) · RAM 16 GB · RTX 3050 Laptop 4 GB (예산: **VRAM ≤ 2.5 GB**, **CPU RAM ≤ 4.0 GB**)

---

## 0. RTX 3050 Laptop 4GB 실기 실측 누적 기록 (1차~14차)

| 회차 | 실험 | VRAM (`reserved`) | Windows 피크 RAM | 핵심 성과 | 판정 |
|---|---|---|---|---|---|
| 1~10차 | 트랙 A~C · Gate-A~D | `54~74 MiB` | `1.69~3.31 GB` | 고대·고전 `30/30` · 중세 `29/30` · `hp75` 71승 · `d16_hp150` 최초 보류 `6.25%` | ✅ 통과 |
| 11차 | Gate-E (`e17_contact`, 3-풀 40회) | `54.0 MiB` | `2.276 GiB` | `A17` 풀별 로깅으로 `hp75` SIL `95.5%` 독점 포착 | ⚠️ 확인 필요 |
| 12차 | Gate-F Step 1~2 (`f18_hp100`, 35회) | `54.0 MiB` | `2228.15 MiB` | `A18` RAM `-47.85 MiB` 실증 · `hp100` `38/504`, 보류 `0.125` 안전 중단 | ⚠️ 확인 필요 |
| 13차 | Gate-F2 (`rl.run_gate`, 균형 SIL+셰이핑 `0.05`) | `54.0 MiB` | `2220.49 MiB` | **`f18_hp100` 최초 숙련도 게이트 돌파(`60/554` · 지속 `28승 46.7%` · `best=0.250`)** · `f18_hp125` `24승`/`0.125` 안전 중단 | ✅ 통과 (`hp100` 돌파) |
| **14차** | **Gate-G `g20_k1` (누적 50회, 32시드)** | **`54.0 MiB`** | **`2185.59 MiB`** (`worker_torch=false`) | 훈련 `19.95% → 43.04%` (`813/2,919`), 보류 **`0.4375` (`7/16`, iter 30)** 후 `0.125` 하락 → **32시드 과적합 규명** (`best_ppo.pt` 보존) | ⚠️ 확인 필요 (`k2` 조기종료 & `A22` 64시드 확장) |

---

## 1. 최신 코드 동기화 (`PR #66 + #67 + #68` 병합 후) & `--resume` 문법 주의

```bat
cd %USERPROFILE%\vic666reg
git pull origin main
.venv\Scripts\activate
```

> **`rl/ppo.py --resume` 문법 주의**: `--resume`은 값을 받지 않는 불리언 플래그입니다. 반드시 **`--out runs/<폴더명> --resume`** 형태로 지정하세요(예: `--out runs/g20_k1 --resume`).

---

## 2. [지금 바로 실행!] `runs/g20_k1/best_ppo.pt` (`0.4375`) → `g20_k2` 조기 종료 이어달리기 (`A21`)

14차 실측에서 `g20_k1`은 이미 보류 `0.4375` (`7/16`, 무작위 `17.7%`의 2.5배)를 달성했고 추가 학습은 32시드 과적합만 유발함이 확인되었습니다. `A21`의 **`--stop-best-fitness`**를 켜서 목표 달성 즉시 과적합 전에 멈추도록 `g20_k2 → g20_k4`로 바로 이어달립니다!

```bat
set "OPT=--env sim --stage medieval --difficulty prince --profile local_rtx3050 --workers 6 --envs-per-worker 2 --steps 512 --mode sparse --sil-coef 0.1 --sil-capacity 8192 --sil-updates 2 --sil-balance-pools --shaping-coef 0.05 --amp --lr 1e-4 --lr-schedule adaptive --target-kl 0.02 --eval-jobs 4 --eval-interval 5 --eval-seeds 16 --compact-log"

rem 1) g20_k2 (g20_k1 best_ppo.pt 승계 · 보류 0.50 달성 즉시 조기 종료!)
python -m rl.ppo %OPT% --updates 35 --env-seed-start 61000000 --relay-pool runs/g20_tr_cd_k2.jsonl,runs/g20_tr_cd_k1.jsonl --relay-pool-weights 0.80,0.20 --eval-relay-pool runs/g20_va_cd_k2.jsonl --relay-max-turns 6 --init-weights runs/g20_k1/best_ppo.pt --stop-best-fitness 0.50 --out runs/g20_k2
python -m rl.log_summary runs/g20_k2/train.jsonl
```

- `g20_k2`가 `best >= 0.50` 통과 시 바로 `g20_k4` 이어달리기:
  ```bat
  python -m rl.ppo %OPT% --updates 35 --env-seed-start 62000000 --relay-pool runs/g20_tr_cd_k4.jsonl,runs/g20_tr_cd_k2.jsonl --relay-pool-weights 0.80,0.20 --eval-relay-pool runs/g20_va_cd_k4.jsonl --relay-max-turns 10 --init-weights runs/g20_k2/best_ppo.pt --stop-best-fitness 0.45 --out runs/g20_k4
  python -m rl.log_summary runs/g20_k4/train.jsonl
  ```

---

## 3. [참고 · `A21` / `A22` 무인 프리셋] Gate-H (`king`) & Gate-I (`emperor`)

- **Gate-H (`king`, `A21` 병합 후 사용 가능 · `A22`에서 `S22 §5` `assembly 14%` / `contact 8%` 및 `--train-size 64` 반영 예정)**:
  ```bat
  python -m rl.run_gate --preset gate_h --init-weights runs/g20_contact/best_ppo.pt --sil-balance-pools --shaping-coef 0.05 --stop-on-gate-pass --dry-run
  python -m rl.run_gate --preset gate_h --init-weights runs/g20_contact/best_ppo.pt --sil-balance-pools --shaping-coef 0.05 --stop-on-gate-pass
  ```
- **RL 체크포인트 전략 요약 내보내기 (`A21` `rl/export_summary.py` → `S20 --compare-json` & `H19 --strategy-diff`)**:
  ```bat
  python -m rl.export_summary runs/g20_k2/best_ppo.pt --stage medieval --difficulty prince --seeds 0:30 --policy-name VIC-Zero-G20 --eval-policy greedy --out runs/g20_summary.json
  python -m sim.replay_inspector --compare-json runs/base_prince_classic_30.json runs/g20_summary.json
  ```
- **Gate-I (`emperor`, `S22 §5` 확정 · `A22` 구현 예정)**: `k1..k8` (`50/50/50/37%`, `--max-seeds 2100`) + `hp150` (`18t`, `17%`), `assembly`/`contact`는 기준선 `0~3%`이므로 평가 전용.
