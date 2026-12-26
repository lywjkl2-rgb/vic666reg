# 진행 상황 및 인수인계 (docs/HANDOFF.md)

[프로젝트 개요 및 전체 로드맵](../README.md) · [협업 헌장](../AGENTS.md) · [아키텍처](ARCHITECTURE.md) · [계약서 v0.2.1](CONTRACT_v0.2.md) · [계약서 v0.3.5](CONTRACT_v0.3.md) · [계약서 v0.4](CONTRACT_v0.4.md) · **[계약서 v0.6](CONTRACT_v0.6.md)** · **[Kaggle 가이드](KAGGLE_GUIDE.md)** · **[58단계 프롬프트](PROMPTS_PHASE58.md)** · [로컬 GPU 가이드](LOCAL_RTX3050_GUIDE.md)

---

## 1. 현재 단계: **57단계 원스톱 감사·병합 완료 (`A55 #177` · `S55 #178` ✅) · `B-6`/`B-6b` (`SIL=0.10`) `k48` 돌파 및 `B-6` 순수 1턴(`T1 → T120`) 최초 제로샷 `4/32 (12.5%)` 정복 달성!** → **대망의 `T1` 본학습 Kaggle `B-7` ∥ `B-7b` 자동 투입 & 58단계(`S56` `B-6 T1` 4승 해부·공개 표현 설계 메모 ∥ `A56` `eval_compare` `T1` 퍼널/승패 분리·`--t1-relay-ratio`)** 진행!

| 단계 | 과제 ID | 담당 | 작업 요약 | 실행 순서 | 상태 |
|---|---|---|---|---|---|
| **0~56단계** | `H00~H62` | 3-AI | `S01~S54`, `A01~A54`, `Gate-G/H/I` 3연속 돌파, PR/Kaggle 자동화(`H59`/`H62`), `README §7` 쉬운 해설 사전, PR #1~#176 병합 완료 | 완료 | ✅ 통과 |
| **클라우드 돌파** | `B-6` ∥ `B-6b` (`SIL=0.10`, `k24→k36→k48`) | **Gemini / Kaggle 무료** | **`B-6` (16열)**: `k48` 30u 조기 통과 **`0.21875` (`pre_contact` 2/14 자력 정복!)** + **순수 `T1→T120` 32판 제로샷 최초 `4/32 (12.5%)` 정복 (`met 29/32`, `city 26/32`)** · **`B-6b` (20열 `b1~b5`)**: `k36` `0.21875`(조기 통과) · `k48` `0.2500`(`at_war 75.0%`, 15u 조기 종료로 `pre_contact` 미훈련 → `B-7b`에서 50u 집중) · `ckpt-b6` 동기화 완료 | **`B-7` ∥ `B-7b` (`T1` 본학습) 투입** | ✅ 통과 |
| **57단계** | `A55` | **6.3 아스트라** | Ubuntu CI 100% 초록불 복구(`test_a53_stdout`) + `tactical_eval` `saved_pool(..., jobs=)` 안정화 + `gate_t120 --include-t1` 브릿지 완성 (`446 passed`, PR #177 자동 병합) | 완료 | ✅ 통과 |
| **57단계** | `S55` | **Claude** | 읽기 전용 `pre_contact` 굳기 해부: 첫 조우 시 도시 가시율 0%(정상 중간 단계), 굳기는 조우 전 탐험 부족·greedy 과장이 주원인이며 관측 부족보다 학습·탐험이 1순위 병목임을 실증 (PR #178 자동 병합) | 완료 | ✅ 통과 |
| **57단계-마감** | `H63` | **Gemini** | `B-6`/`B-6b` 17초 고속 회수·`va_k48`+순수 `T1` X-Ray·`ckpt-b6` 업로드 + `eval.kaggle_runner` `b7`/`b7b` 추가 + [PROMPTS_PHASE58.md](PROMPTS_PHASE58.md) | **자동 병합 적용** | ✅ 통과 |
| **클라우드 본학습** | `B-7` ∥ `B-7b` (**`T1` 최초 본학습**) | **Gemini / Kaggle 무료** | **`B-7`** (16열 `b6_k48.pt` 출발): `T1` 50%→80% 혼합 2단계(`SIL=0.10`, 순수 `T1` 평가) · **`B-7b`** (20열 `b6b_k48.pt` 출발): `k48` 50u 집중 후 `T1` 50% 연결(`SIL=0.10`) | **무브라우저 자동 가동 중** | ⬜ 미관측 |
| **58단계** | `S56` | **Claude** | 읽기 전용 `B-6` 순수 `T1` 4승·24무·4패 궤적 해부(선전포고 주체·수도 건설·정복 턴) + 공개 정보 표현(`주요 문명 vs 도시국가`·`전쟁 상태`) 옵트인 설계 메모 | **새 Claude 채팅 (병렬 1)** | ⬜ 미관측 |
| **58단계** | `A56` | **6.3 아스트라** | `rl/eval_compare.py` `T1` 승률·패배율·`met`/`city`/`war_decl` 퍼널 통합 리포트 + `rl/run_gate.py` `--t1-relay-ratio` 옵트인 | **새 Codex 채팅 (병렬 2)** | ⬜ 미관측 |

---

## 2. 다음 실행 순서 (`H63` 원스톱 자동화 · 쉬운 강화학습 해설 포함)

1. **`[58단계 병렬 · S56 ∥ A56]`**: [docs/PROMPTS_PHASE58.md](docs/PROMPTS_PHASE58.md)의 단일 복붙 블록 2개를 새 Claude(`S56`)·새 Codex(`A56`) 채팅창에 각각 전달합니다.
2. **`[58단계 + Kaggle B-7/B-7b 원스톱 마감]`**: `S56`·`A56` PR이 올라오고 Kaggle `B-7`·`B-7b`(약 2~3시간 소요)가 끝날 즈음 Gemini에게 **"확인하고 다음 단계 진행해"** 한 마디만 주세요. Gemini가 자동 회수·200시드 `VIC-Classic` 대조·PR 자동 병합·쉬운 강화학습 해설 보고서까지 한 번에 처리합니다.

---

## 3. L1 실행 규칙 (`Phase 42+` · `P1~P5`)

- **P1 (`pytest-xdist`)**: `tests/sim tests/eval` 클라우드 **`-n 4`** / 노트북 **`-n 2`**. `tests/rl` **1코어(직렬) 기본**.
- **P2 (`--pool-cache` / `--render-from`)**: `sim/siege_anatomy.py --pool-cache runs/pools_<난이도>.json.gz`, 표 재출력 시 **`--render-from <json>`** (0.17s).
- **P3 (`@pytest.mark.slow`)**: 작업 중 `-m "not slow"` + 관련 파일만, 제출 직전 전체 1회.
- **P4 (`deity 90/90` `session` fixture)**: `tests/sim/deity_fp.py` 통합 완료.
- **P5 (예상 시간·권장 `--jobs`)**: 모든 본 지시에 1줄 명시.
