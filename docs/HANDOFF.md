# 진행 상황 및 인수인계 (docs/HANDOFF.md)

[프로젝트 개요 및 전체 로드맵](../README.md) · [협업 헌장](../AGENTS.md) · [아키텍처](ARCHITECTURE.md) · [계약서 v0.2.1](CONTRACT_v0.2.md) · [계약서 v0.3.5](CONTRACT_v0.3.md) · [계약서 v0.4](CONTRACT_v0.4.md) · [계약서 v0.6](CONTRACT_v0.6.md) · **[계약서 v0.7](CONTRACT_v0.7.md)** · **[Kaggle 가이드](KAGGLE_GUIDE.md)** · **[61단계 프롬프트](PROMPTS_PHASE61.md)** · [로컬 GPU 가이드](LOCAL_RTX3050_GUIDE.md)

---

## 1. 현재 단계: **60단계 원스톱 감사·병합 완료 (`A58 #186` · `S58 #187` ✅) · `B-9` 128시드 사상 최초 양수 피트니스 `+0.0547` ($p=0.023$ ✅) & `S58` 해부로 `18u+20c` 타깃 오차 51% 감소(`17.1%→8.3%`) + 거북이 `PASS` 함정 규명** → **Kaggle `B-10` ∥ `B-10b` (거북이 차단 `draw_penalty=-0.25` + `A58` 연속 선형 어닐링) 투입 & 61단계(`S59` 라벨·`loyalty`·`king T120` 진단 ∥ `A59` `--eval-score-mode draw_penalty`·`--save-best-conquest`)** 진행!

| 단계 | 과제 ID | 담당 | 작업 요약 | 실행 순서 | 상태 |
|---|---|---|---|---|---|
| **0~59단계** | `H00~H65` | 3-AI | `Gate-G/H/I` 3연속 돌파, `CONTRACT v0.7` (`obs_units_columns=18`, `--rollout-temperature`) 확정, `B-6 k48` 128시드 `14.8%`, `B-8` 64시드 `+0.141`, PR #1~#185 병합 완료 | 완료 | ✅ 통과 |
| **클라우드 A/B** | `B-9` (16열+`t0.7`) ∥ `B-9b` (`18u+20c`+`t0.7`) | **Gemini / Kaggle 무료** | **`B-9` (`b9_t1`) 128시드 사상 최초 양수 피트니스 `+0.0547` (`15/128 = 11.7%`, 생존 `93.8%`, `b6_k48` 대비 `+0.1328`, $p=0.023$ ✅)** 달성! `B-9b` (`18u+20c`)는 `S58` 해부에서 **비상대 도시 행군 오차 `17.1% → 8.3%` 절반 격감 + 3칸 접근 `58.2%` 최고치**를 증명했으나 `yield_gap` + 조기 저온 + `best_ppo` 동점 덮어쓰기로 거북이(`pass 46.4%`, `1/128`, 생존 `98.4%`)로 쏠림. `ckpt-b9` Release 동기화 완료 | **`B-10` ∥ `B-10b`로 거북이 차단 + 연속 어닐링 적용** | ✅ 통과 (`B-9`) / ⚠️ 확인 필요 (`B-9b`) |
| **60단계** | `A58` | **6.3 아스트라** | 옵트인 선형 어닐링(`--rollout-temperature-end`, `--relay-ratio-end`, 매 업데이트 `approx_kl == 0.0`) + `eval_compare` 전쟁 개시 주체별 승률(`S56 §6`) + `18u+20c` 전략 카드 호환 (`488 passed`, PR #186 자동 병합) | 완료 | ✅ 통과 |
| **60단계** | `S58` | **Claude** | 읽기 전용 `v0.7` `T1` 궤적 해부기 `sim/t1_anatomy.py` 구축 + `b1` 대 `b1~b5` 기준선 진단(`B-7b` 0/32는 `b6b_k48` T1 도시 미건설 탓, `b6_k48` `b1→b5` 낙차 주원인은 `loyalty` 30도시 상실, `prince` `ai_noncapital_walls` 0회 발동 규명, PR #187 자동 병합) | 완료 | ✅ 통과 |
| **60단계-마감** | `H66` | **Gemini** | `B-9`/`B-9b` 128시드 + `S58` 32시드 3종(`b6`/`b9`/`b9b`) 해부 통합 감사 + **`eval/gh_merge.py` 일괄 마감(`ship`)·일괄 회수(`intake`) 추가(권한 창 1회 최소화)** + `eval/kaggle_runner.py` `b10`/`b10b` 추가 + [PROMPTS_PHASE61.md](PROMPTS_PHASE61.md) | **일괄 자동 병합 적용** | ✅ 통과 |
| **클라우드 A/B** | `B-10` (`b9_t1` 16열) ∥ `B-10b` (`b6_k48` `18u+20c`) | **Gemini / Kaggle 무료** | 양쪽 모두 **`--mode conquest_draw_penalty -0.25` (거북이 차단) + `A58` 선형 어닐링(`temp 1.0→0.7`, `relay 0.50→0.20`) + `ent_coef 0.0005`** + 80u + 128시드 `eval_compare`(전쟁 개시 주체 포함) + 32시드 `sim.t1_anatomy` 자동 출력 | **무브라우저 자동 가동 중** | ⬜ 미관측 |
| **61단계** | `S59` | **Claude** | `sim/t1_anatomy.py` 다중 체크포인트 라벨(`--label` + 상위폴더 자동 구분) + `loyalty` 상실 유형 분해 & `king T120` (`b1` vs `b1~b5`, `ai_noncapital_walls`) 읽기 전용 진단 | **새 Claude 채팅 (병렬 1)** | ⬜ 미관측 |
| **61단계** | `A59` | **6.3 아스트라** | `best_ppo` 거북이 덮어쓰기 원천 차단 — 옵트인 `--eval-score-mode {sparse,draw_penalty}` + `--save-best-conquest` (`best_conquest.pt`) 구현 | **새 Codex 채팅 (병렬 2)** | ⬜ 미관측 |

---

## 2. 다음 실행 순서 (`H66` 원스톱 자동화 · 일괄 승인 `intake`/`ship` 적용)

1. **`[61단계 병렬 · S59 ∥ A59]`**: [docs/PROMPTS_PHASE61.md](docs/PROMPTS_PHASE61.md)의 단일 복붙 블록 2개를 새 Claude(`S59`)·새 Codex(`A59`) 채팅창에 각각 전달합니다.
2. **`[61단계 + Kaggle B-10/B-10b 원스톱 마감]`**: `S59`·`A59` PR이 올라오고 Kaggle `B-10`·`B-10b`(약 2.3~2.5시간 소요)가 끝날 즈음 **"확인하고 다음 단계 진행해"** 한 마디만 주세요. (`eval.gh_merge intake` / `ship`으로 일괄 처리해 권한 팝업을 최소화합니다.)

---

## 3. L1 실행 규칙 (`Phase 42+` · `P1~P5`)

- **P1 (`pytest-xdist`)**: `tests/sim tests/eval` 클라우드 **`-n 4`** / 노트북 **`-n 2`**. `tests/rl` **1코어(직렬) 기본**.
- **P2 (`--pool-cache` / `--render-from`)**: `sim/siege_anatomy.py --pool-cache runs/pools_<난이도>.json.gz`, 표 재출력 시 **`--render-from <json>`** (0.17s).
- **P3 (`@pytest.mark.slow`)**: 작업 중 `-m "not slow"` + 관련 파일만, 제출 직전 전체 1회.
- **P4 (`deity 90/90` `session` fixture)**: `tests/sim/deity_fp.py` 통합 완료.
- **P5 (예상 시간·권장 `--jobs`)**: 모든 본 지시에 1줄 명시.
