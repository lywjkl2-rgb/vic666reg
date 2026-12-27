# 진행 상황 및 인수인계 (docs/HANDOFF.md)

[프로젝트 개요 및 전체 로드맵](../README.md) · [협업 헌장](../AGENTS.md) · [아키텍처](ARCHITECTURE.md) · [계약서 v0.2.1](CONTRACT_v0.2.md) · [계약서 v0.3.5](CONTRACT_v0.3.md) · [계약서 v0.4](CONTRACT_v0.4.md) · **[계약서 v0.6](CONTRACT_v0.6.md)** · **[Kaggle 가이드](KAGGLE_GUIDE.md)** · **[59단계 프롬프트](PROMPTS_PHASE59.md)** · [로컬 GPU 가이드](LOCAL_RTX3050_GUIDE.md)

---

## 1. 현재 단계: **58단계 원스톱 감사·병합 완료 (`A56 #180` · `S56 #181` ✅) · `B-7` 128시드 검증으로 2대 병목(훈련 엔트로피 절벽 + 16열 외교 혼동) 규명** → **Kaggle `B-8` ∥ `B-8b` (저엔트로피·20열 도시 외교 A/B + 128시드 자동 대조) 투입 & 59단계(`S57` 옵트인 `obs_units_columns=18` ∥ `A57` 18열 무손실 이식·`--rollout-temperature`·종료 관측 필터)** 진행!

| 단계 | 과제 ID | 담당 | 작업 요약 | 실행 순서 | 상태 |
|---|---|---|---|---|---|
| **0~57단계** | `H00~H63` | 3-AI | `Gate-G/H/I` 3연속 돌파, `B-6 k48` 순수 `T1→T120` 128시드 제로샷 **`19/128 (14.8%)`** 달성, PR #1~#179 병합 완료 | 완료 | ✅ 통과 |
| **클라우드 진단** | `B-7` ∥ `B-7b` (`T1` 1차 본학습, `ent≈1.45`) | **Gemini / Kaggle 무료** | `B-7` 32시드 검증 튐(`+0.1875`)과 달리 **128시드 실측 `12/128 (9.4%)`**(`B-6` `14.8%` 대비 하락; 훈련 중 `ent=1.45` 탓에 50u 동안 194판 중 단 4승만 발생해 학습 신호 고갈). `B-7b`(20열) `0/32` (`ft 51.2%`). `ckpt-b7` 동기화 완료 | **`B-8` ∥ `B-8b` (저엔트로피·20열 외교 A/B)로 교체** | ❌ 실패 |
| **58단계** | `A56` | **6.3 아스트라** | `rl/eval_compare.py` `T1` 승패 분리·공개 퍼널(`met`/`city`/`cap`/`war_decl`) 통합 + `run_gate --t1-relay-ratio` (`457 passed`, Ubuntu CI 100% 통과, PR #180 자동 병합) | 완료 | ✅ 통과 |
| **58단계** | `S56` | **Claude** | `B-6 k48` 128시드 해부(**19/128 = 14.8%**, 자생 파격 전략 **"1도시 전사 몰아 뽑기 + 골드 정찰병"** 규명, 병목 = 적 수도 탐색·전선 병력 집결, 전쟁 중 16열 비상대 도시 혼동 20% → **`obs_units_columns=18` 권장안 A** 제시, PR #181 자동 병합) | 완료 | ✅ 통과 |
| **58단계-마감** | `H64` | **Gemini** | `B-7` 128시드 검증 + `S56 §5` 기준 충족으로 **`obs_units_columns=18` (`S57`/`A57`) + `--rollout-temperature` (`A57`)** 착수 확정 + `eval.kaggle_runner` `b8`/`b8b` (128시드 자동 A/B 포함) 추가 + [PROMPTS_PHASE59.md](PROMPTS_PHASE59.md) | **자동 병합 적용** | ✅ 통과 |
| **클라우드 A/B** | `B-8` (16열) ∥ `B-8b` (**20열 도시 `diplo`**) | **Gemini / Kaggle 무료** | `b6_k48.pt` 출발 · **저엔트로피(`ent_coef 2e-4`, `logit_mean_l2 1e-3`) + `SIL=0.15` + `eval_seeds=64` + 80u + 128시드 `eval_compare` 자동 대조** | **무브라우저 자동 가동 중** | ⬜ 미관측 |
| **59단계** | `S57` | **Claude** | `sim/env.py`·`sim/l2_runner.py` 표시 옵트인 **`obs_units_columns=18`** (`16열 is_city_state`, `17열 diplo` — `S56` 권장안 A, 기본 16열·스냅샷·해시 100% 불변) | **새 Claude 채팅 (병렬 1)** | ⬜ 미관측 |
| **59단계** | `A57` | **6.3 아스트라** | `obs_units_columns=18` 무손실 `16→18` 이식(`v3~v8`) + **`--rollout-temperature`** (장기 `T1` 훈련 온도 제어) + `eval_compare` 종료 프레임 제외 필터(`S56 §6`) | **새 Codex 채팅 (병렬 2)** | ⬜ 미관측 |

---

## 2. 다음 실행 순서 (`H64` 원스톱 자동화 · 권한 창 최소화 적용)

1. **`[59단계 병렬 · S57 ∥ A57]`**: [docs/PROMPTS_PHASE59.md](docs/PROMPTS_PHASE59.md)의 단일 복붙 블록 2개를 새 Claude(`S57`)·새 Codex(`A57`) 채팅창에 각각 전달합니다.
2. **`[59단계 + Kaggle B-8/B-8b 원스톱 마감]`**: `S57`·`A57` PR이 올라오고 Kaggle `B-8`·`B-8b`(128시드 자동 A/B 포함, 약 2~2.5시간 소요)가 끝날 즈음 **"확인하고 다음 단계 진행해"** 한 마디만 주세요.

---

## 3. L1 실행 규칙 (`Phase 42+` · `P1~P5`)

- **P1 (`pytest-xdist`)**: `tests/sim tests/eval` 클라우드 **`-n 4`** / 노트북 **`-n 2`**. `tests/rl` **1코어(직렬) 기본**.
- **P2 (`--pool-cache` / `--render-from`)**: `sim/siege_anatomy.py --pool-cache runs/pools_<난이도>.json.gz`, 표 재출력 시 **`--render-from <json>`** (0.17s).
- **P3 (`@pytest.mark.slow`)**: 작업 중 `-m "not slow"` + 관련 파일만, 제출 직전 전체 1회.
- **P4 (`deity 90/90` `session` fixture)**: `tests/sim/deity_fp.py` 통합 완료.
- **P5 (예상 시간·권장 `--jobs`)**: 모든 본 지시에 1줄 명시.
