# 로컬 노트북(RTX 3050 4GB) 장기 학습 실행 가이드 (docs/LOCAL_RTX3050_GUIDE.md)

> **최신화 기준**: `PR #102 (A32)` + `PR #103 (S33)` + `PR #104 (H36)` + `H37` (`CONTRACT v0.4` 확정 · 24차 `GPU-22` 실측 반영 · 2026-12-20)  
> **대상 환경**: Windows 11 · Ryzen 5 5600H (6C/12T) · RAM 16 GB · RTX 3050 Laptop 4 GB (예산: **VRAM ≤ 2.5 GB**, **CPU RAM ≤ 4.0 GB**)

---

## 0. RTX 3050 Laptop 4GB 실기 실측 누적 기록 (1차~24차)

| 회차 | 실험 | VRAM (`reserved`) | Windows 피크 RAM | 핵심 성과 | 판정 |
|---|---|---|---|---|---|
| 1~12차 | 트랙 A~C · Gate-A~F | `54~74 MiB` | `1.69~3.31 GB` | 고대·고전 `30/30` · 중세 `29/30` · `A16~A18` 혼합/로깅/RAM 절감 실증 | ✅ 통과 |
| 13차 | Gate-F2 (`rl.run_gate`, 균형 SIL+셰이핑 `0.05`) | `54.0 MiB` | `2220.49 MiB` | `f18_hp100` 최초 숙련도 게이트 돌파(`60/554` · 지속 `28승 46.7%` · `best=0.250`) | ✅ 통과 (`hp100` 돌파) |
| 14~16차 | Gate-G `v1` (`32/16` · `64/32`) | `54.0 MiB` | `2274.18 MiB` | `v1` 평균 풀링 병목 및 32시드 과적합 규명 → `A24 --arch v2` 설계 | ❌ 실패 (`v2` 전환) |
| 17~19차 | Gate-G 64/32 `v2` (`legacy` vs `nearest_14_10` 70회 A/B) | `82.0 MiB` | `2280~2286 MiB` | `A27 contact_eval`: `nearest_14_10` `latest.pt` `greedy=40.6%` vs `legacy 28.1%` (`+12.5%p`) | ❌ 실패 (`stochastic` 오판 → `greedy`) |
| 20차 | Gate-G 64/32 `v2` + `nearest_14_10` + `greedy` | `82.0 MiB` | `2191.11 MiB` | `k1` 25회(`0.531`) → `k2` 5회(`0.625`), `k4` `0.375` 정체(KL 충격+64시드 과적합) | ✅ 통과 (`k1·k2`) / ❌ 실패 (`k4`) |
| 21차 | Gate-G 128/32 `v2` + `nearest_14_10` + `--lr-max 5e-5` | `82.0 MiB` | `2486.01 MiB` | `k1` 5회(`0.594`) → `k2` 5회(`0.625`) → `k4` 50회(`0.531`, `overfit_gap=-0.140`), `k8` `0.250` | ✅ 통과 (`k1·k2·k4`) / ❌ 실패 (`k8`) |
| 22차 | Gate-G 128/32 `v2` + `v0.4` 번들 + `--sil-coef 0.05` (`steps=512`) | `82.0 MiB` | `2500.80 MiB` | **전 단계 최고치!** `k1` `0.781` · `k2` `0.719` · `k4` 10회(`0.469`) · **`k8` `0.3125`** (로컬 T16 `11/32=34.4%`!) → `u40→u70` `PASS` `15→44%` 수동화로 `0.156` 하락 | ✅ 통과 (`k1·k2·k4` + 번들 우위) / ❌ 실패 (`k8`) |
| 23차 | Gate-G 128/32 `v2` + 번들 + `--sil-coef 0.05` + `A30` (`steps=1024`, `16 MB`) | `82.0 MiB` | `2615.14 MiB` | `best=0.250(35회)→0.094(70회)`, `drops=40,973`, `SILBuffer` min-heap 꼬리 절단(`19~33`스텝) 규명 | ❌ 실패 (`A32` `episode_uniform` 개발) |
| **24차** | **Gate-G 128/32 `v2` + 번들 + `A31(32 MB)` + `A32(episode_uniform, steps=512)`** | **`82.0 MiB`** (예산 3.2%) | **`2501.69 MiB`** (`worker_torch=false`) | `ep_len 64/64`, `min_score 0.464`, `drops 40,973→17` 정상 확인. 그러나 `best=0.250(55회)→0.1875(70회)`, `when_move_only` `FORTIFY 49.4~51.5%`. **`H37` 배치 실측으로 진짜 근본 원인 확정**: `bootstrap_on_truncation=True`로 88% 타임아웃 실패 시 `V_to_end=+0.41~+0.45`, `V_loss=+0.42~+0.50` 영구 팽창(타임아웃 무페널티!) + `rewards.py:80` PBRS 타임아웃 함정 + `--init-weights` 엔트로피 `0.020` 리셋! | ❌ 실패 (**크리틱 타임아웃 팽창 확정** → **25차 `A33`!**) |

---

## 1. [재부팅 후 처음부터 실행 · `A33` 병합 직후 25차 `GPU-23` 본 돌파 예정]

### Step 1. CMD 열기 → 저장소 경로 이동 → 최신 `main` 확인
```bat
cd /d C:\Users\User\vic666reg
git status
git checkout main
git pull origin main
git log -n 3 --oneline
```

### Step 2. 로컬 LLM(Ollama) VRAM 점유 해제 확인 (학습 전 필수!)
`rl.run_gate`와 Ollama 로컬 모델은 **동시에 실행하지 않습니다.**
```bat
ollama ps
rem 만약 vic-coder 또는 vic-docs가 떠 있으면 아래 명령으로 언로드:
ollama stop vic-coder
ollama stop vic-docs
.venv\Scripts\python.exe -m eval.local_llm_draft status
nvidia-smi --query-gpu=memory.used,memory.free,memory.total --format=csv
```

### Step 3. 25차 `GPU-23` (`A33` PR 병합 직후 실행!)
- **왜 `A33` 병합을 기다려야 하는가? (`H37` RTX 3050 실측 증거)**:
  - 현재 `main`에서는 `bootstrap_on_truncation=True` 때문에 16턴 타임아웃(88%)의 종료 가치가 `0.0`이 아니라 **`+0.44`**로 부트스트랩되고, `--no-bootstrap-on-truncation`만 단독으로 켜면 `rl/rewards.py:80`이 `HP=200` 무피해 타임아웃에 `+0.05` 공짜 보너스를 주는 숨은 함정이 있습니다.
  - **35단계 `A33`** 에서 ① `rl/rewards.py:80` 타임아웃 PBRS 수정, ② `rl/run_gate.py` `--no-bootstrap-on-truncation` 전달, ③ 옵트인 `--entropy-coef 0.005`, ④ `rollout_v_timeout_end` 계측이 병합되면 아래 25차 CMD(`A33` 드라이런 검증 후 확정)를 바로 실행합니다:

```bat
rem [A33 PR 병합 직후] 25차 GPU-23 드라이런 확인 후 --dry-run 제거하고 실행
.venv\Scripts\python.exe -m rl.run_gate --preset gate_g --train-size 128 --val-size 32 ^
  --start-from-step g20_k8 --run-tag a33_r25 ^
  --init-weights runs\g20_s128_v32_k8_v2_s128_n14_cap\best_ppo.pt ^
  --arch v2 --steps 512 --updates 70 ^
  --obs-units-layout nearest_14_10 --obs-cities-layout cap_reserve_1 ^
  --no-bootstrap-on-truncation --entropy-coef 0.005 ^
  --sil-eviction episode_uniform --sil-max-per-episode 64 ^
  --sil-balance-pools --sil-max-per-seed 4 --sil-coef 0.05 ^
  --shaping-coef 0.05 --weight-decay 0.0001 ^
  --lr 3e-5 --lr-max 5e-5 --eval-policy greedy --stop-on-gate-pass
```

> **실행 후 확인 포인트 (`H38` 감사 예정)**:
> - `runs\g20_s128_v32_k8_a33_r25\train.jsonl`의 `rollout_v_timeout_end` (`+0.44 → ~0.00` 정상화 여부!), `rollout_v_mean`, `sil_pass_frac`, `best_fitness`
> - 학습 종료 후 Ollama를 다시 켤 경우, 시작 메뉴에서 **Ollama**를 실행하면 5개 최적화 환경변수가 자동 적용됩니다.

---

## 2. [Gate-G 완주 후 · 공식 신(deity) T1 A/B & 후속 `Gate-H (king)`]

```bat
rem 1) Gate-G 완주 체크포인트 vs 18차 legacy 공식 신(deity) T1 동일 30시드 A/B 비교 (<RUN_TAG>는 완주 태그로 치환)
.venv\Scripts\python.exe -m rl.eval_compare --extra-checkpoints bundle=runs/g20_s128_v32_contact_<RUN_TAG>/best_ppo.pt,legacy=runs/g20_s64_v32_k1_v2_s64/best_ppo.pt --env sim --stage medieval --difficulty deity --seed-start 276000 --eval-policy greedy --jobs 2 --output runs/ab_s128_bundle_vs_legacy_deity.json
.venv\Scripts\python.exe -m eval.discovery_report runs/ab_s128_bundle_vs_legacy_deity.json --require-official --out runs/ab_s128_bundle_vs_legacy_deity.md

rem 2) Gate-H (king · Gate-G 완주 체크포인트 승계) 사전 확인
.venv\Scripts\python.exe -m rl.run_gate --preset gate_h --train-size 128 --val-size 32 --arch v2 --run-tag <RUN_TAG> --updates 70 --steps 512 --obs-units-layout nearest_14_10 --obs-cities-layout cap_reserve_1 --eval-policy greedy --init-weights runs/g20_s128_v32_contact_<RUN_TAG>/best_ppo.pt --lr 3e-5 --lr-max 5e-5 --sil-coef 0.05 --sil-balance-pools --sil-max-per-seed 4 --weight-decay 1e-4 --shaping-coef 0.05 --stop-on-gate-pass --post-eval --dry-run
```
