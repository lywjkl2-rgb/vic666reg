# 진행 상황 및 인수인계 (docs/HANDOFF.md)

[프로젝트 개요 및 전체 로드맵](../README.md) · [협업 헌장](../AGENTS.md) · [아키텍처](ARCHITECTURE.md) · [계약서 v0.2.1](CONTRACT_v0.2.md) · [계약서 v0.3.5](CONTRACT_v0.3.md) · [계약서 v0.4](CONTRACT_v0.4.md) · [계약서 v0.6](CONTRACT_v0.6.md) · **[계약서 v0.7](CONTRACT_v0.7.md)** · [Kaggle 가이드](KAGGLE_GUIDE.md) · **[74단계 프롬프트](PROMPTS_PHASE74.md)** · [로컬 GPU 가이드](LOCAL_RTX3050_GUIDE.md)

---

## 1. 현재 단계: **73단계 `S71`(#226)·`A71`(#227) 병합 완료 + `S71` 3.6배 셰이핑 잡음 버그 규명 & `CONTRACT v0.7 §10` 승인 (`H80`)** → **Kaggle `B-24` ∥ `B-24b` (`shaping 0.05 vs 0.0` 이중 난이도 A/B + `A71` 고속 자체 혼합)** 가동 & **74단계(`S72` ∥ `A72`)** 착수!

| 단계 | 과제 ID | 담당 | 작업 요약 | 실행 순서 | 상태 |
|---|---|---|---|---|---|
| **0~72단계** | `H00~H79` | 3-AI | `Gate-G/H/I` 돌파, `CONTRACT v0.7` (§6~§9) 확정, `B-21b wcd16` `dev 128` 14/128 신기록, `A70`/`S70` `overflow_cap`·`--pool-file` 병합, PR #1~#225 병합 완료 | 완료 | ✅ 통과 |
| **73단계** | `S71` (#226) ∥ `A71` (#227) | **Claude ∥ 아스트라** | **`S71`**: 망치·공성탑 읽기 전용 근본 감사(망치 이동 착시 반증 `5→5` + **`rl/rewards.py` 비공격 거짓 셰이핑 3.6배 잡음(`2.956` vs `0.820`) 규명!** + 도시 원거리 현행 유지 권고) · **`A71`**: `rl/relay.py --checkpoint --jobs 4` **2.44배 고속화**(`worker_torch=[False]`, 32/32 해시 일치) + `king overflow_cap=ON` 자체 `20/512(3.91%)`·교사 `16/512(3.13%)` 실측 → `B-24` `8+8` 50:50 혼합 권고 | 완료 (자동 병합 `6c620f9`) | ✅ 통과 |
| **클라우드 실측** | `B-23` (`rsiege+자체50%`) ∥ `B-23b` (`king ovf_cap ON`) | **Gemini / Kaggle 무료** | **`B-23`**: `--eval-seeds 128`이 `rsiege` 단독 붕괴(`u0` 유지)를 정확히 차단, 50% 자체 혼합은 `dev 128` `12/128`(+2승)이나 후반 `PASS 42%`·`decl 12%` 표류 · **`B-23b`**: `king overflow_cap=ON` 최초 공식 기준선(`dev` `b16b` `8/128` 교사 피트니스 유의 상회 `p_s=0.049 ✅`, `reg` `b15b` `7/128 p_w=0.016 ✅`) 확보, 교사 단독 팔 모두 `u0` 정체 | 완료 (`c4dfb4a5a4f2`) | ⚠️ 확인 필요 (공식 챔피언 유지 · `S71` 잡음과 정합!) |
| **73단계-마감** | `H80` | **Gemini** | `S71`(#226)·`A71`(#227) 감사·병합, **`CONTRACT v0.7 §10`** (`§10.1` `support_melee_class_only` · `§10.2` 무잡음 공개 셰이핑 `known_foreign_capital_missing_hp`) 승인, `B-24`/`B-24b` 이중 난이도 `shaping 0.05 vs 0.0` 설계, [PROMPTS_PHASE74.md](PROMPTS_PHASE74.md) 작성 | 완료 (CI 통과 확인 후 병합) | ✅ 통과 |
| **클라우드 가동 중** | `B-24` (`prince+성벽` `shaping A/B`) ∥ `B-24b` (`king` `self-mix + shaping A/B`) | **Gemini / Kaggle 무료** | **`B-24`**: `prince+성벽`, 50% `rsiege16` + 50% 자체 `b16b16`(`A71 --jobs 4`), `--eval-seeds 128`, **`--shaping-coef 0.05 vs 0.0`** 단일 변수 A/B · **`B-24b`**: `king b1 + overflow_cap=ON`, `A71` 권장 `50% rsiege8 + 50% self8`(`--jobs 4`), `--eval-seeds 128`, **`--shaping-coef 0.05 vs 0.0`** 단일 변수 A/B | **병합 SHA 고정 원격 가동 중** | ⬜ 미관측 |
| **74단계 (대기)** | `S72` ∥ `A72` | **Claude ∥ 아스트라** | **`S72`**: `CONTRACT v0.7 §10.2` `sim/env.py` `_info()` `known_foreign_capital_missing_hp` 추가(거짓 셰이핑 `2.956→0.000` 증명) + `§10.1` 옵트인 `support_melee_class_only` 구현·64판 민감도 실측 · **`A72`**: `CONTRACT v0.7 §10.2` `rl/rewards.py`·`rl/ppo.py`·`rl/run_gate.py` `--shaping-mode {legacy,public_damage}` 구현 + 모의 `info` 단위 시험·13종 드라이런 SHA-256 불변 검증 | **새 Claude / Codex 채팅 (병렬)** | ⬜ 미관측 |

---

## 2. 현행 공식 챔피언 & 평가 시드 구획 (`CONTRACT v0.7 §8`)

| 구분 | 현행 챔피언 (Release) | 회귀 시드 (`200000`) | 미사용 개발 시드 (`210000..210127`, 128판) | 비고 |
|---|---|---|---|---|
| `prince b1` (무성벽) | `b14_conq` (`ckpt-b14`) | `134/400 (33.5%, 패 38 vs 교사 61, +0.240)` | — (`prince+성벽`에서는 `6/128, -0.086`) | 패배 감소·피트니스 우위 확정 (승률 차 CI `[-7.75, +4.25]%p`) |
| `prince + ai_capital_walls` | **`b16b_conq`** (`ckpt-b16`) | `7/64 (10.9%, 패 2, +0.078)` | `10/128 (7.8%, 패 6, +0.031, pWarW=5/10)` | 도전자 `b21b_wcd16` `14/128`, `b23_self50` `12/128` · `B-24` `shaping=0.0` 검증 중 |
| `king b1` (`overflow_cap=ON`) | **`b15b_k20`** (`ckpt-b15`) | `7/128 (5.5%, 패 5, +0.016, p_w=0.016 ✅)` *(OFF 9/128)* | `4/128 (3.1%, 패 8, -0.031)` *(`b16b` 무학습 **`8/128, -0.023, vs 교사 p_s=0.049 ✅`**)* | `B-24b`로 `A71` `8+8` 자체 혼합 + `shaping=0.0` 검증 중 |
| 성벽 전술 전문 후보 | `b17_s1` (`ckpt-b17`) | `k16` 선발풀 `14/16 (87.5%)` | 독립 `k16(5950000)` **`20/32 (62.5%)`** · `king` `10/14 (71.4%)` | `S71` 반증: 망치 이동보다 근접·원거리 전반 압박 우위 |

- **시드 3구획**: `200000..200399` 고정 회귀 · `210000..219999` 개발 평가 · `250000..259999` 봉인 최종 검증(L3 직전 1,000판 전용, 개발 중 열람 금지).

---

## 3. 다음 실행 순서 (병렬 → 순차 원스톱)

1. **`[1단계 · 지금 바로 · 병렬 가능]`** *(수정 경로 `sim/` vs `rl/` 완전 분리 + `CONTRACT v0.7 §10` 인터페이스 확정 + Kaggle 백그라운드 동시 실행)*:
   - **병렬 1 (`S72` · 새 Claude 채팅창)**: [docs/PROMPTS_PHASE74.md](PROMPTS_PHASE74.md) 섹션 1 복붙 전달
   - **병렬 2 (`A72` · 새 Codex 채팅창)**: [docs/PROMPTS_PHASE74.md](PROMPTS_PHASE74.md) 섹션 2 복붙 전달
   - **병렬 3 (Kaggle 자동 가동 중)**: `B-24` ∥ `B-24b` 완료 대기 (약 3.8~4.5시간)
2. **`[2단계 · 1단계 완료 후 · 순차]`**:
   - **`H81` 원스톱 마감**: `S72`·`A72` PR과 Kaggle `B-24`·`B-24b`가 끝나면 **"확인하고 다음 단계 진행해줘"** 한 마디만 주세요.

---

## 4. L1 실행 규칙 (`Phase 42+` · `P1~P5`)

- **P1 (`pytest-xdist`)**: `tests/sim tests/eval` 클라우드 **`-n 4`** / 노트북 **`-n 2`**. `tests/rl` **1코어(직렬) 기본**.
- **P2 (`--pool-cache` / `--render-from`)**: `sim/siege_anatomy.py --pool-cache runs/pools_<난이도>.json.gz`, 표 재출력 시 **`--render-from <json>`** (0.17s).
- **P3 (`@pytest.mark.slow`)**: 작업 중 `-m "not slow"` + 관련 파일만, 제출 직전 전체 1회. (주간 slow CI `.github/workflows/sim-slow.yml` 자동 감시)
- **P4 (`deity 90/90` `session` fixture)**: `tests/sim/deity_fp.py` 통합 완료.
- **P5 (예상 시간·권장 `--jobs`)**: 모든 본 지시에 1줄 명시.
