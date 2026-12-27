# 진행 상황 및 인수인계 (docs/HANDOFF.md)

[프로젝트 개요 및 전체 로드맵](../README.md) · [협업 헌장](../AGENTS.md) · [아키텍처](ARCHITECTURE.md) · [계약서 v0.2.1](CONTRACT_v0.2.md) · [계약서 v0.3.5](CONTRACT_v0.3.md) · [계약서 v0.4](CONTRACT_v0.4.md) · [계약서 v0.6](CONTRACT_v0.6.md) · **[계약서 v0.7](CONTRACT_v0.7.md)** · **[Kaggle 가이드](KAGGLE_GUIDE.md)** · **[60단계 프롬프트](PROMPTS_PHASE60.md)** · [로컬 GPU 가이드](LOCAL_RTX3050_GUIDE.md)

---

## 1. 현재 단계: **59단계 원스톱 감사·병합 완료 (`A57 #183` · `S57 #184` · `CONTRACT v0.7` ✅) · `B-8` 64시드 순수 `T1` 신기록 `+0.141 (conq 20%, surv 94%)` 달성** → **Kaggle `B-9` (16열+`temp 0.7`) ∥ `B-9b` (`18열 유닛 + 20열 도시`+`temp 0.7`) 투입 & 60단계(`S58` 읽기 전용 `v0.7` 해부기·`b1` vs `b1~b5` 진단 ∥ `A58` 연속 선형 어닐링·전쟁 개시 주체 평가)** 진행!

| 단계 | 과제 ID | 담당 | 작업 요약 | 실행 순서 | 상태 |
|---|---|---|---|---|---|
| **0~58단계** | `H00~H64` | 3-AI | `Gate-G/H/I` 3연속 돌파, `B-6 k48` 순수 `T1` 128시드 **`19/128 (14.8%)`** ("1도시 전사 집중 + 골드 정찰병" 자생 전략), PR #1~#182 병합 완료 | 완료 | ✅ 통과 |
| **클라우드 A/B** | `B-8` (16열) ∥ `B-8b` (20열 도시만) | **Gemini / Kaggle 무료** | **`B-8` 80u 완주 · 64시드 `T1` 신기록 `-0.031 → +0.141 (u60, surv 94%, conq 20%)` · `u80 +0.125 (surv 95%, conq 17%)`**(저엔트로피 가설 실증!). `B-8b` `+0.016` 정체(도시 20열 단독 한계). 단 4단계 `eval_compare --seed-start 10000` 오류로 `.tar.gz` 미패킹 → `H65`에서 `try...finally` 패킹 + `--seed-start 200000` 영구 보강 | **`B-9` ∥ `B-9b`로 업그레이드 승계** | ⚠️ 확인 필요 |
| **59단계** | `A57` | **6.3 아스트라** | `--obs-units-columns {16,18}` 무손실 `16→18` 이식(`v3~v8`) + `--rollout-temperature` (PPO·SIL 일관 온도, `approx_kl == 0.0`) + `eval_compare` 종료 프레임 제외 필터 (`S56 §6`, PR #183 자동 병합) | 완료 | ✅ 통과 |
| **59단계** | `S57` | **Claude** | `sim/env.py`·`sim/l2_runner.py` 표시 옵트인 `obs_units_columns=18` (`16열 is_city_state`, `17열 diplo` — `_NOT_STATE_CONFIG`, FoW 무누출, `1014 passed`, 처리량 차 ~1.7%, PR #184 자동 병합) | 완료 | ✅ 통과 |
| **59단계-마감** | `H65` | **Gemini** | `S57+A57` 실환경(`Civ6EraEnv` + `b6_k48.pt` `18u+20c`) 교차 통합 검증 + **`CONTRACT v0.7` 확정** + `eval/contract_checker.py`·`eval/sync_ckpts.py` 18열 대응 + `eval/kaggle_runner.py` `try...finally` 패킹·`seed-start 200000`·`b9`/`b9b` 추가 + [PROMPTS_PHASE60.md](PROMPTS_PHASE60.md) | **자동 병합 적용** | ✅ 통과 |
| **클라우드 A/B** | `B-9` (16열+`temp 0.7`) ∥ `B-9b` (**18열 유닛 + 20열 도시 + `temp 0.7`**) | **Gemini / Kaggle 무료** | `b6_k48.pt` 출발(무손실 확장) · `B-8` 우승 저엔트로피 + `--rollout-temperature 0.7` + 80u + 64시드 검증 + **`try...finally` 안전 패킹 + 128시드 `eval_compare --seed-start 200000`** | **무브라우저 자동 가동 중** | ⬜ 미관측 |
| **60단계** | `S58` | **Claude** | 읽기 전용 `CONTRACT v0.7` `T1` 궤적 해부기 `sim/t1_anatomy.py` 구축 (`18u+20c` 피아 혼동·전선 집결·전쟁 개시 주체) + `b1` 대 `b1~b5` 실패 원인 기준선 진단(규칙 무변경) | **새 Claude 채팅 (병렬 1)** | ⬜ 미관측 |
| **60단계** | `A58` | **6.3 아스트라** | `B-10` 대비 옵트인 선형 어닐링(`--rollout-temperature-end`, `--relay-ratio-end`) + `eval_compare` 전쟁 개시 주체별 승률(`S56 §6`) & `18u+20c` 전략 카드 호환 | **새 Codex 채팅 (병렬 2)** | ⬜ 미관측 |

---

## 2. 다음 실행 순서 (`H65` 원스톱 자동화 · 권한 창 최소화 적용)

1. **`[60단계 병렬 · S58 ∥ A58]`**: [docs/PROMPTS_PHASE60.md](docs/PROMPTS_PHASE60.md)의 단일 복붙 블록 2개를 새 Claude(`S58`)·새 Codex(`A58`) 채팅창에 각각 전달합니다.
2. **`[60단계 + Kaggle B-9/B-9b 원스톱 마감]`**: `S58`·`A58` PR이 올라오고 Kaggle `B-9`·`B-9b`(약 2.3시간 소요)가 끝날 즈음 **"확인하고 다음 단계 진행해"** 한 마디만 주세요.

---

## 3. L1 실행 규칙 (`Phase 42+` · `P1~P5`)

- **P1 (`pytest-xdist`)**: `tests/sim tests/eval` 클라우드 **`-n 4`** / 노트북 **`-n 2`**. `tests/rl` **1코어(직렬) 기본**.
- **P2 (`--pool-cache` / `--render-from`)**: `sim/siege_anatomy.py --pool-cache runs/pools_<난이도>.json.gz`, 표 재출력 시 **`--render-from <json>`** (0.17s).
- **P3 (`@pytest.mark.slow`)**: 작업 중 `-m "not slow"` + 관련 파일만, 제출 직전 전체 1회.
- **P4 (`deity 90/90` `session` fixture)**: `tests/sim/deity_fp.py` 통합 완료.
- **P5 (예상 시간·권장 `--jobs`)**: 모든 본 지시에 1줄 명시.
