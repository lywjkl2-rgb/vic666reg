# 로컬 노트북(RTX 3050 4GB) 장기 학습 실행 가이드 (docs/LOCAL_RTX3050_GUIDE.md)

> **최신화 기준**: `PR #69 (A22)` + `PR #70 (S23)` + `PR #71 (H24)` 병합 기준 (`CONTRACT v0.3.5` · 2026-12-19)  
> **대상 환경**: Windows 11 · Ryzen 5 5600H (6C/12T) · RAM 16 GB · RTX 3050 Laptop 4 GB (예산: **VRAM ≤ 2.5 GB**, **CPU RAM ≤ 4.0 GB**)

---

## 0. RTX 3050 Laptop 4GB 실기 실측 누적 기록 (1차~15차)

| 회차 | 실험 | VRAM (`reserved`) | Windows 피크 RAM | 핵심 성과 | 판정 |
|---|---|---|---|---|---|
| 1~12차 | 트랙 A~C · Gate-A~F | `54~74 MiB` | `1.69~3.31 GB` | 고대·고전 `30/30` · 중세 `29/30` · `A16~A18` 혼합/로깅/RAM 절감 실증 | ✅ 통과 |
| 13차 | Gate-F2 (`rl.run_gate`, 균형 SIL+셰이핑 `0.05`) | `54.0 MiB` | `2220.49 MiB` | **`f18_hp100` 최초 숙련도 게이트 돌파(`60/554` · 지속 `28승 46.7%` · `best=0.250`)** · `f18_hp125` 안전 중단 | ✅ 통과 (`hp100` 돌파) |
| 14차 | Gate-G `g20_k1` (누적 50회, 32시드) | `54.0 MiB` | `2185.59 MiB` | 훈련 `19.95% → 43.04%`, 보류 `0.4375 (iter 30) → 0.125 (iter 50)` → 32시드 과적합 포착 | ⚠️ 확인 필요 |
| **15차** | **Gate-G `g20_k2` (32시드, 35회)** | **`54.0 MiB`** | **`2239.39 MiB`** (`worker_torch=false`) | 균형 SIL **`3,635 : 3,631`**, 훈련 `k2 34.7%`·`k1 47.3%`, 보류 `0.1875` 30회 정체 → **32시드 과적합 재확인 · 64/32 확장 전환!** | ⚠️ 확인 필요 (`A22` 64/32 투입) |

---

## 1. 최신 코드 동기화 (`PR #69 + #70 + #71` 병합 후) & `--resume` 문법 주의

```bat
cd %USERPROFILE%\vic666reg
git pull origin main
.venv\Scripts\activate
```

> **`rl/ppo.py --resume` 문법 주의**: `--resume`은 불리언 플래그입니다. 수동 재개 시 반드시 **`--out runs/<폴더명> --resume`** 형태로 사용하세요.

---

## 2. [지금 바로 실행!] `g20_k2` 전략 요약 진단 + **Gate-G 64/32 확장 풀 무인 학습 (`A22`)**

### Step 1 — (20초) 기존 32시드 `g20_k2` 전략 요약 기준선 저장 (`A21` + `S20`)

```bat
python -m sim.replay_inspector --stage medieval --difficulty prince --policy classic --seeds 0:30 --json runs/base_prince_classic_30.json
python -m rl.export_summary runs/g20_k2/best_ppo.pt --stage medieval --difficulty prince --seeds 0:30 --policy-name VIC-Zero-G20k2-s32 --eval-policy greedy --out runs/g20_k2_summary.json
python -m sim.replay_inspector --compare-json runs/base_prince_classic_30.json runs/g20_k2_summary.json
```

### Step 2 — **Gate-G 64/32 확장 풀 무인 실행** (`runs/g20_s64_v32_*` 자동 분리 · 기존 `g20_*` 보존!)

```bat
rem 1) 사전 점검 (Torch 미로드, 64/32 풀 생성 및 조기 승급 조건 확인)
python -m rl.run_gate --preset gate_g --train-size 64 --val-size 32 --sil-balance-pools --shaping-coef 0.05 --stop-on-gate-pass --dry-run

rem 2) 무인 자동 실행 (64시드 훈련 + 32시드 보류 + 목표 달성 즉시 조기 승급!)
python -m rl.run_gate --preset gate_g --train-size 64 --val-size 32 --sil-balance-pools --shaping-coef 0.05 --stop-on-gate-pass
```

- 별도 CMD 창 감시: `python -m rl.watch runs/g20_s64_v32_k1 --total 35 --interval 10`
- 완료 후 요약: `python -m rl.log_summary runs/g20_s64_v32_k1/train.jsonl`

---

## 3. [참고 · 후속 난이도 프리셋] Gate-H (`king`) & Gate-I (`emperor`)

- **Gate-H (`king`, `S22` $n=100$ 보정 `assembly 0.14` / `contact 0.08` 반영 완료)**:
  ```bat
  python -m rl.run_gate --preset gate_h --train-size 64 --val-size 32 --init-weights runs/g20_s64_v32_contact/best_ppo.pt --sil-balance-pools --shaping-coef 0.05 --stop-on-gate-pass
  ```
- **Gate-I (`emperor`, `A22` 추가 완료 · `--max-seeds 2100`, `k1..k8` + `hp150` 5단계 + 평가 전용 `assembly`/`contact`)**:
  ```bat
  python -m rl.run_gate --preset gate_i --init-weights runs/h21_contact/best_ppo.pt --sil-balance-pools --shaping-coef 0.05 --stop-on-gate-pass --dry-run
  ```
