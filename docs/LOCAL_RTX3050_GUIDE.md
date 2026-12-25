# 로컬 노트북(RTX 3050 4GB) 장기 학습 실행 가이드 (docs/LOCAL_RTX3050_GUIDE.md)

> **최신화 기준**: `PR #155 (S48)` · `PR #156 (H54)` · **`H55` (`50a1b` Kaggle `Gate-G` 사상 최초 돌파 `contact 0.21875 @u20`!)** · 2026-12-25  
> **대상 환경**: Windows 11 · Ryzen 5 5600H (6C/12T) · RAM 16 GB · RTX 3050 Laptop 4 GB (예산: **VRAM ≤ 2.5 GB**, **CPU RAM ≤ 4.0 GB**)

---

## 0. RTX 3050 Laptop 4GB 실기 실측 누적 기록 (1차~39차)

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
| 24차 | Gate-G 128/32 `v2` + 번들 + `A31(32 MB)` + `A32(episode_uniform, steps=512)` | `82.0 MiB` | `2501.69 MiB` | `ep_len 64/64`, `drops 40,973→17` 정상 확인. `H37`으로 `bootstrap=True` 크리틱 타임아웃 팽창(`Vto +0.44` → `FORTIFY 51.5%`) 확정 → `A33` 개발 | ❌ 실패 (`A33` 개발) |
| **25차** | **Gate-G 128/32 `v2` + `A33` (`--no-bootstrap-on-truncation --entropy-coef 0.005 --sil-coef 0.05`)** | `82.0 MiB` | `~2500 MiB` | **`Vto +0.44→+0.014` · `FORTIFY 51.5%→3.5%` 완치!** `pool 0` `171/962 (17.8%)`, `best=0.3125(35회)→0.28125(70회)`. 단 낮아진 `V`가 unclipped SIL `PASS`를 `34.4%`로 팽창 | ❌ 실패 (`sil=0` A/B 검증으로 이행) |
| **26차** | **Gate-G 128/32 `v2` + `A33` (`--no-bootstrap-on-truncation --entropy-coef 0.005 --sil-coef 0`)** | **`82.0 MiB`** (예산 3.2%) | **`2453.77 MiB`** (`worker_torch=false`) | **`pool 0` 역대 최고 `201/1029 (19.53%, 지속 137승, u41-50 25.2%)`**, `RANGED ATK 89.6%`, `PASS 15.3%`, `FORT 6.4%`, `Vto +0.0053`. 그러나 `best=0.21875`. **`H39` 공간 해부로 진짜 구조 병목 확정**: `v2`가 `MELEE ADJ ATK_CAP 48~67%`(`MOVE_AWAY 27~44%`), `dist 4..8 CLOSER 31~35%`(무작위 수준), `pingpong 23~32%`, `a1 31% vs a5 4%` 고정 방향 편향에 갇힘! | ❌ 실패 (**`v2` 공간-행동 병목 확정 → 36단계 `A34 --arch v3`!**) |
| **27차** | **Gate-G 128/32 `v3` (`a34_r27_v3`, `--entropy-coef 0.005 --sil-coef 0.02 --sil-max-adv 0.3`)** | **`56.0 MiB`** (예산 2.2%) | **`2410.39 MiB`** (`worker_torch=false`) | **`k1 1.000`(5회)·`k2 0.906`(5회)·`k4 0.5625`(5회) 최속 돌파!** `MOVE_AWAY 0.0%`, `MELEE_ADJ ATK 100.0%`, 원거리 `100.0%`, `a1..a6 15~19%` 편향 완치. 단 **`k8` 최고 `conquest 0.250 / fitness 0.21875`**, `pool 0` `24/790 (3.04%)`, `sil_pending_dropped_steps` 누적 `259` → `H41` 원인 확정: ① 조기 통과 초고엔트로피 진입(`maxP 0.258`), ② 40엔티티 혼합 풀링 희석(`dist 4..8 C 32.2%`, `pingpong 47.8%`) | ✅ 통과 (`k1~k4`) / ❌ 실패 (`k8` → 38단계 `A36 --arch v4`) |
| **28차** | **Gate-G 128/32 `v3` (`a34_r28_v3_lowent`, `--entropy-coef 0.001 --sil-coef 0 --lr 3e-4`)** | **`56.0 MiB`** (예산 2.2%) | **`2449.8 MiB`** (`worker_torch=false`) | **사상 최초 `k8 (0.40625, 50회)`·`assembly (0.3125, 5회)` 돌파!** (`k1 0.969`·`k2 0.906`·`k4 0.719`, `r28_asm`: `k8 40.6%` + 원거리 `90.2%`). `contact` 최고 **`0.15625 (5/32, u40)`** — `u=1..2 KL=0.031 (kls=1.00)` 충격으로 원거리 `90.2→20.0%` 붕괴, 1판 차 미달 | ✅ 통과 (`k1~assembly`) / ❌ 실패 (`contact` → `GPU-27A`) |
| **29차** | **`27A` `v3` `contact` (`cw=3`, `lr=5e-5/8e-5`, `sil=0.02`) & `27B` `v4` `Gate-G` (`min_upd=15`, `cw=3`, `sil=0.02`)** | **`60.0 MiB`** (예산 2.3%) | **`2470~2502 MiB`** (`worker_torch=false`) | **`27A`**: `cw=3` 방어로 `u10` 역대 최고 **`k8 43.8% (14/32)` + 원거리 `88.1%`**, 단 `sil=0.02`로 `contact 0.094→0.000` 붕괴! **`27B`**: `v4` 분리 집약 성공(`행군 ≥9 44.4%`, `pingpong 39.1%`), 단 `v4._summary` 활성 슬롯 0 제거로 원거리 `12.6~20.7%` 붕괴(`k8 0.125`) | ❌ 실패 (`sil=0` 확정 · `A38 --arch v5` 설계) |
| **30차** | **`28A` `v3` `contact` (`r29_cnt best`, `cw=3`, `sil=0`, `lr=8e-5/1e-4`) & `28B` `v5` `Gate-G` (`min_upd=15`, `latest`, `cw=3`, `sil=0`, `lr=2e-4`)** | **`60.0 MiB`** (예산 2.3%) | **`2453~2483 MiB`** (`worker_torch=false`) | **`28A`**: `k8` 역대 최고 `53.1%`/`50.0%`, `contact 0.125` (`v3` `≥9 33.0%`). **`28B` (`v5`)**: **`assembly 0.375`(역대 최고)** · `원거리 97.6~100%` · `≥9 [C] 64.5~66.9%` · `pingpong 31.9%` · 합집합 `7/32` 승! 단 **`γ=0.999` 스텝 할인 악용**으로 `PASS+FORT 75.6~86.1%` 폭증(`contact 0.125`, `pool_conq[0]=66`) | ❌ 실패 (`A40 --gamma-mode turn` → `GPU-29B`) |
| **31차** | **`GPU-29B` `v5` (`a40_r31_v5_turn`, `gamma-mode=turn`, `gamma=0.98`, `sil=0`, `min_upd=0`, `ent=0.002`, `best`, `lr=1e-4/1.5e-4`)** | **`60.0 MiB`** (예산 2.3%) | **`2495.1 MiB`** (`worker_torch=false`) | **`FORTIFY 33.3%→0.2%` 완치** · `k1 0.969`(10회) · `k2 0.969`(5회) · `k4 0.844`(5회). 단 **`gae_lambda=0.995` 결정 단위 잔존 감쇠**(`0.995^450=0.105`) + `k1..k4` 20회 조기 진입(`r31_k4` 원거리 `65%`)·`ent=0.002` 6분할 `argmax` 함정으로 **`k8 0.375`** (`u10`, 1판 차) 정지 (`PASS 53~68%`) | ❌ 실패 (`A41 --gae-lambda-mode turn` → `GPU-30`) |
| **32차** | **`GPU-30` `v5` (`a41_r32_v5_turn_glam`, `γ·λ turn`, `sil=0`, `min_upd=15`, `ent=0.001`, `best`, `lr=1.5e-4`)** | **`60.0 MiB`** (예산 2.3%) | **`2505.8 MiB`** (`worker_torch=false`) | **`PASS 53.3%→2.0%` 완치** · `k8 u1..10 p0 15.9%` 회복 (`k1 0.8125` · `k2 0.750` · `k4 0.6875`). 단 **`v5` 공유·활성유닛 편향 크리틱**(`V` 진폭 `0.064→0.226`, 최대 `0.596`) × `turn/turn` 역전(`RNG adv=-0.220` / `FORT +135.1`) + `ent=0.001` 조기 잠금으로 **`k8 0.15625`** (`FORT 59.3%`, 원거리 `4.4~26.7%`) | ❌ 실패 (`A42 --arch v6` 불변 크리틱 → `GPU-31`) |
| **33차** | **`GPU-31` `v6` (`a42_r33_v6_turn_glam`, 불변 크리틱 + `γ·λ turn`, `sil=0`, `min_upd=10`, `ent=0.002`, `best`, `lr=1e-4`)** | **`62.0 MiB`** (예산 2.4%) | **`2497.7 MiB`** (`worker_torch=false`) | **`PASS`·`FORT` 동시 완치!** (`후방 P+F 2.2~16.2%`, `k8` 진입 `v_std=0.0111`, `pingpong 33.4%` 교사 초과, `≥9 [C] 49.9%` 교사 근접, `k1 0.938 · k2 0.906 · k4 0.656`). 단 **`self.ranged` 헤드 비대칭**(`move`만 개체 컨텍스트 보유)으로 원거리 `86.2%→2.1%` (`k8 0.2500`) | ❌ 실패 (`A43 --arch v7` 대칭 `ranged` → `GPU-32`) |
| **34차** | **`GPU-32` `v7` (`a43_r34_v7_turn_glam`, 대칭 `ranged` + 불변 크리틱 + `γ·λ turn`, `sil=0`, `min_upd=10`, `ent=0.002`, `best`, `lr=1e-4/1.5e-4`)** | **`72.0 MiB`** (예산 2.8%) | **`2474.7 MiB`** (`worker_torch=false`) | **`v7` 원거리 복원 성공!** `k1 0.875 · k2 0.875 · k4 0.8125`(`p0=65/222`), **`r34_k4` 제로샷 `va_cd_k8` `43.8% (14/32)` · `원거리 90.0%` · `pingpong 35.6%`** (`tr32 18.8%`). 단 `k8` 본 학습 중 **`self.move` 공통 로짓 드리프트(`-0.390→+5.169`, 노름 `+25.8%`)**로 `maxR-maxM`이 `+0.602→-4.656` 붕괴(`k8 best 0.3125@u5 → 0.0625@u70`, `RNG 90.0%→5.6%`) | ❌ 실패 (`A44 --logit-l2-coef` + `--eval-at-start` → `GPU-33`) |
| **35차** | **`GPU-33` `v7` (`a44_r35_v7_l2`, `logit-l2=0.001`, `eval-at-start`, `lr=5e-5/1e-4`, `ent=0.002`)** | **`72.0 MiB`** (예산 2.8%) | **`2490.8 MiB`** (`worker_torch=false`) | **`logit-l2` 드리프트 완치 실증!** `k8` `M +0.022→+0.365`, `maxR-maxM -0.174→+0.273`, **`RNG 5.1%→76.1%`**, **`≥9 [C] 30.9%→41.0%`**, `PASS+FORT 0.0~0.3%`. 단 `k1→k4` 저학습+`u0` 단락 인계(`r35_k2_best==r35_k4_best==r35_k8_best`, `iter=0`, `p0 3/733`)로 `k8 best 0.1875 @ u0` | ❌ 실패 (`r34_k4_best` 출발 `GPU-34`) |
| **36차** | **`GPU-34` `v7` (`a44_r36_v7_l2_from_r34k4`, `r34_k4_best` 출발 `k8`, `logit-l2=0.0005`, `eval-at-start`, `lr=5e-5/1e-4`)** | **`72.0 MiB`** (예산 2.8%) | **`2479.9 MiB`** (`worker_torch=false`) | **`k8 (0.40625 @ u15)` · `assembly (0.250 @ u5)` 단 25회 동시 돌파!** `r36_cnt_best`: `P+F 6.2%`, `RNG 98.4%`, `2..3 [C] 51.2%`. 단 `asm` 조기 종료(`4..8/≥9 [C] 31.5/28.1%`) + `l2=0.0005` 중후반 재상승(`RNG 98.4→14.2%`)으로 `contact best 0.125 @ u20` | ✅ 돌파 (`k8`·`asm`) / ❌ 실패 (`contact` → `GPU-35`) |
| **37차** | **`GPU-35` `v7` (`a44_r37_v7_asm40_l2`, `r36_k8_best` 출발 `asm40 → contact`, `logit-l2=0.001`)** | **`72.0 MiB`** (예산 2.8%) | **`2471.2 MiB`** (`worker_torch=false`) | **`asm 0.3125 @ u15`**, **110회 원거리 붕괴 차단(`u70 RNG 84.2%`, `pp 33.0%`, 신규 `[0, 2]`)**. 단 `v7` `self.context` 공유 간섭(`4..8/≥9 [C] 37~38%`) + `mean(z²)` 마진 수축(`PASS 36.1%`)으로 `contact best 0.125 @ u70` | ✅ 돌파 (`asm`) / ❌ 실패 (`A47 v8 + mean-l2 → GPU-36`) |
| **38차** | **`GPU-36` `v8` (`a47_r38_v8_ml2`, 풀체인 `ml2=0.01`, `l2=0.0`, `lr 1e-4/1.5e-4`)** | **`76.0 MiB`** (예산 3.0%) | **`2488 MiB`** (`worker_torch=false`) | **`PASS+FORT 0.0~0.1%` 완전 박멸**, **`r38_k8_last` `≥9 [C] 24.8→38.0%`, `pp 54.4→37.4%`, `RNG 96.1%`**. 단 `ranged_context` 콜드스타트 + `k2 u0` 단락 + `l2=0` 분산 팽창(`R +3.57`)으로 `k8 best 0.219 @ u5` | ❌ 실패 (`A48 v7→v8 무손실 업그레이드 → GPU-37`) |
| **39차** | **`GPU-37` `v8` (`a48_r39_v8_ml2_l2`, `r36_k8(v7)→v8`, `ml2=0.01`, `l2=0.0002`, `lr 5e-5/1e-4`)** | **`76.0 MiB`** (예산 3.0%) | **`2486 MiB`** (`worker_torch=false`) | `assembly 0.250 (@u25)` ✅ / `contact 0.09375 (@u65)` ❌. **절제 실증으로 `r36_k8(v7)` 계보 `pure_ecap_ctx = -0.23 (C>F 0.0%)` 부호 반전 확정!** 반면 `v8` 처음부터(`r38_k8l`)는 `+1.04 (100.0%)` 자력 학습 | ❌ 실패 (**`v7` 워밍업 영구 중단 · Kaggle `v8` 처음부터 2병렬 전환!**) |
| **클라우드** | **`50a1a` / `50a1b` (`v8` 처음부터, `ml2=0.01`, `l2=0.0002`, `min_upd=20`, Kaggle CPU-only)** | `—` (CPU) | **`1.26 GB`** (`worker_torch=false`) | **사상 최초 `Gate-G` 6단계 전 구간 돌파!** `50a1a`(`lr 5e-5/1e-4`): `contact 0.1875 (@u35)`, **`50a1b`(`lr 1e-4/1.5e-4`): `k8 0.625 · asm 0.594 · contact 0.21875 (@u20)` 역대 신기록!** | **✅ `Gate-G` 돌파!** |

---

## 1. [H54 이후 운용 원칙 — 클라우드 주력(85%) · 로컬 경량(15%)]

> [!IMPORTANT]
> - **`r36_k8(v7)` 계보 워밍업은 영구 중단**합니다([H54.md](submissions/H54.md) `pure_ecap_ctx = -0.23` 부호 반전 실증).
> - **다음 본학습(`v8` 풀체인 `from scratch`, `ml2=0.01, l2=0.0002, min_upd=20`)은 노트북 대신 [KAGGLE_GUIDE.md](KAGGLE_GUIDE.md) 셀 A-1a/A-1b (`Save & Run All` 2병렬)** 로 실행합니다. 노트북 부하·발열·절전 위험을 피하면서 실질 1.6~3.2배 빠릅니다.

### 로컬 노트북 전담 작업 (10초~3분, 저부하)
```bat
rem 1) 최신 main 동기화
cd /d C:\Users\User\vic666reg
git checkout main
git pull origin main

rem 2) Kaggle Output .tar.gz 안전 회수 (+ ckpt-latest 승격 업로드)
.venv\Scripts\python.exe -m eval.sync_ckpts import-tar Downloads\vic666_kag_v8_lr5e5.tar.gz --dest runs\imported_ckpts --push --run-tag kag_v8_ml2_l2_lr5e5

rem 3) 3분짜리 CPU 전술 해부 (학습 전 Ollama 언로드 불필요)
.venv\Scripts\python.exe -m rl.tactical_eval --checkpoints cand=runs/imported_ckpts/<RUN_DIR>/best_ppo.pt --pool-file runs/g20_s128_v32_va_contact.jsonl --stage contact --difficulty prince --eval-policy greedy --contact-anatomy --jobs 4 --device cpu --json runs/cand_contact_tactical.json
```

### [백업 전용] 로컬 RTX 3050에서 `v8` 풀체인 `from scratch` 직접 실행해야 할 때만 사용
*(학습 전 `ollama stop vic-coder` · `ollama stop vic-docs` 로 VRAM 확보 및 절전 모드 해제 필수!)*
```bat
.venv\Scripts\python.exe -m eval.sync_ckpts run-and-push --run-tag local_v8_ml2_l2_scratch -- ^
  .venv\Scripts\python.exe -m rl.run_gate --preset gate_g --train-size 128 --val-size 32 ^
  --arch v8 --gamma-mode turn --gamma 0.98 --gae-lambda-mode turn --gae-lambda 0.95 ^
  --run-tag local_v8_ml2_l2_scratch --handover-weights best --min-stage-updates 20 ^
  --steps 512 --updates 70 --obs-units-layout nearest_14_10 --obs-cities-layout cap_reserve_1 ^
  --no-bootstrap-on-truncation --critic-warmup-updates 3 --entropy-coef 0.002 ^
  --logit-mean-l2-coef 0.01 --logit-l2-coef 0.0002 --eval-at-start ^
  --sil-eviction episode_uniform --sil-max-per-episode 64 --sil-balance-pools ^
  --sil-max-per-seed 4 --sil-coef 0 --shaping-coef 0.05 --weight-decay 0.0001 ^
  --lr 5e-5 --lr-max 1e-4 --eval-policy greedy --stop-on-gate-pass
```

> - *(완료 보관)* `GPU-32` ([H49.md](submissions/H49.md)) · `GPU-33` ([H50.md](submissions/H50.md)) · `GPU-34` ([H51.md](submissions/H51.md)) · `GPU-35` ([H52.md](submissions/H52.md)) · `GPU-36` ([H53.md](submissions/H53.md)) · `GPU-37` (`v7` 부호 반전 확정, [H54.md](submissions/H54.md)).

---

## 2. [Gate-G 완주 후 · 공식 신(deity) T1 A/B & 후속 `Gate-H (king)`]

```bat
rem 1) Gate-G 완주 체크포인트 vs 18차 legacy 공식 신(deity) T1 동일 30시드 A/B 비교 (<RUN_TAG>는 완주 태그로 치환)
.venv\Scripts\python.exe -m rl.eval_compare --extra-checkpoints bundle=runs/g20_s128_v32_contact_<RUN_TAG>/best_ppo.pt,legacy=runs/g20_s64_v32_k1_v2_s64/best_ppo.pt --env sim --stage medieval --difficulty deity --seed-start 276000 --eval-policy greedy --jobs 2 --output runs/ab_s128_bundle_vs_legacy_deity.json
.venv\Scripts\python.exe -m eval.discovery_report runs/ab_s128_bundle_vs_legacy_deity.json --require-official --out runs/ab_s128_bundle_vs_legacy_deity.md

rem 2) Gate-H (king · Gate-G 완주 체크포인트 승계 · S34 권고: 기본 마감 4/6/10/16/18/22/30 + v0.4 번들 유지) 사전 확인
.venv\Scripts\python.exe -m rl.run_gate --preset gate_h --train-size 128 --val-size 32 --arch v3 --run-tag <RUN_TAG> --updates 70 --steps 512 --obs-units-layout nearest_14_10 --obs-cities-layout cap_reserve_1 --no-bootstrap-on-truncation --entropy-coef 0.005 --eval-policy greedy --init-weights runs/g20_s128_v32_contact_<RUN_TAG>/best_ppo.pt --lr 3e-5 --lr-max 5e-5 --sil-eviction episode_uniform --sil-max-per-episode 64 --sil-coef 0.02 --sil-max-adv 0.3 --sil-balance-pools --sil-max-per-seed 4 --weight-decay 1e-4 --shaping-coef 0.05 --stop-on-gate-pass --post-eval --dry-run
```
