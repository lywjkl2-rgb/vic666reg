# 진행 상황 및 인수인계 (docs/HANDOFF.md)

[프로젝트 개요 및 전체 로드맵](../README.md) · [협업 헌장](../AGENTS.md) · [아키텍처](ARCHITECTURE.md) · [계약서 v0.2.1](CONTRACT_v0.2.md) · [계약서 v0.3.5](CONTRACT_v0.3.md) · [계약서 v0.4](CONTRACT_v0.4.md) · **[계약서 v0.6](CONTRACT_v0.6.md)** · **[Kaggle 가이드](KAGGLE_GUIDE.md)** · **[57단계 프롬프트](PROMPTS_PHASE57.md)** · [로컬 GPU 가이드](LOCAL_RTX3050_GUIDE.md)

---

## 1. 현재 단계: **56단계 원스톱 감사·병합 완료 (`S54 #174` · `A54 #173` ✅) · `B-5`/`B-5b` 회수 및 파국적 망각 해소 확인** → **Kaggle `B-6` ∥ `B-6b` (`SIL=0.10`, `k24→k36→k48`) 자동 투입 & 57단계(`S55` `pre_contact` 굳기 해부 ∥ `A55` Linux CI 복구·`saved_pool --jobs` 안정화·`gate_t120` SIL/T1 준비)** 진행!

| 단계 | 과제 ID | 담당 | 작업 요약 | 실행 순서 | 상태 |
|---|---|---|---|---|---|
| **0~55단계** | `H00~H61` | 3-AI | `S01~S53`, `A01~A53`, `Gate-G/H/I` 3연속 돌파, PR 자동화(`H59`), `README` 최신화(`H61`), PR #1~#175 병합 완료 | 완료 | ✅ 통과 |
| **클라우드 결과** | `B-5` ∥ `B-5b` (`k16→k24→k36`, `SIL=0`) | **Gemini / Kaggle 무료** | **`B-4` 망각 100% 해소** · `B-5`: `k16 43.8%`, `k24 28.1% (fit +0.2500, pre_war 자력 선포 정복 1/7!)`, `k36` 28회 롤아웃 정복 · `B-5b`(20열): `pass 0.8%`, `k36 at_war 30.0%` · 단 `SIL=0`로 장기 희귀 승리 희석 확인 (`ckpt-b5` 동기화 완료) | **`B-6`/`B-6b` (`SIL=0.10`)로 승격** | ⚠️ 확인 필요 |
| **56단계** | `S54` | **Claude** | 읽기 전용 `prince` `k48` 수율(`b1 25.6%`/`b1~b5 23.4%`, 50~55% 미조우, **A안: `k48` 후 `T1` 혼합 분리 권고**) + `king T120` 예산(`35~45배`, PR #174 자동 병합) | 완료 | ✅ 통과 |
| **56단계** | `A54` | **6.3 아스트라** | `gate_t120 --include-k48` + `tactical_eval` 공개 관측 `pre_contact`/`pre_war` 분리 집계 (`107 passed`; Linux CI 1건은 `Windows \` vs `Linux /` 경로 차이로 `A55 P0` 정규화 예정, PR #173 병합) | 완료 | ✅ 통과 |
| **56단계-마감** | `H62` | **Gemini** | `B-5`/`B-5b` 자동 회수·32시드 X-Ray·`ckpt-b5` Release 업로드 + `kaggle_runner` `/tmp` 경량화 & `b6`/`b6b` 추가 + `README.md`·`AGENTS.md` **비전공자용 강화학습 쉬운 해설 규칙** 반영 + [PROMPTS_PHASE57.md](PROMPTS_PHASE57.md) | **자동 병합 적용** | ✅ 통과 |
| **클라우드 트랙** | `B-6` ∥ `B-6b` (`SIL=0.10`, `k24→k36→k48`) | **Gemini / Kaggle 무료** | `b5_k16.pt` / `b5b_k16.pt` 출발 · **`--sil-coef 0.10 --sil-eviction episode_uniform --sil-balance-pools`** · `eval.kaggle_runner push --track b6` / `b6b` 자동 투입 | **완료 후 수 초 내 자동 회수(`/tmp` 적용)** | ⬜ 미관측 |
| **57단계** | `S55` | **Claude** | 읽기 전용 `pre_contact` 선전포고(`64.3%`) 이후 `fortify 59.4%` 굳기 원인(적 도시 첫 시야 확보 턴 등) 정량 해부 (규칙 변경 0건) | **새 Claude 채팅 (병렬 1)** | ⬜ 미관측 |
| **57단계** | `A55` | **6.3 아스트라** | ① Ubuntu CI `test_a53_stdout` 경로 구분자 정규화, ② `tactical_eval` `saved_pool --jobs` 안정화, ③ `gate_t120` SIL·`k48→T1` 혼합 옵션 지원 | **새 Codex 채팅 (병렬 2)** | ⬜ 미관측 |

---

## 2. 다음 실행 순서 (`H62` 원스톱 자동화 · 비전공자용 강화학습 쉬운 해설 포함)

1. **`[57단계 병렬 · S55 ∥ A55]`**: [docs/PROMPTS_PHASE57.md](PROMPTS_PHASE57.md)의 단일 복붙 블록 2개를 새 Claude(`S55`)·새 Codex(`A55`) 채팅창에 각각 전달합니다.
2. **`[57단계 + Kaggle B-6/B-6b 원스톱 마감]`**: `S55`·`A55` PR이 올라오고 Kaggle `B-6`/`B-6b`(약 1.5~2시간 소요)가 끝날 즈음 Gemini에게 **"확인하고 다음 단계 진행해"** 한 마디만 주세요. Gemini가 자동 회수·X-Ray·PR 자동 병합·쉬운 강화학습 해설 보고서까지 한 번에 처리합니다.

---

## 3. L1 실행 규칙 (`Phase 42+` · `P1~P5`)

- **P1 (`pytest-xdist`)**: `tests/sim tests/eval` 클라우드 **`-n 4`** / 노트북 **`-n 2`**. `tests/rl` **1코어(직렬) 기본**.
- **P2 (`--pool-cache` / `--render-from`)**: `sim/siege_anatomy.py --pool-cache runs/pools_<난이도>.json.gz`, 표 재출력 시 **`--render-from <json>`** (0.17s).
- **P3 (`@pytest.mark.slow`)**: 작업 중 `-m "not slow"` + 관련 파일만, 제출 직전 전체 1회.
- **P4 (`deity 90/90` `session` fixture)**: `tests/sim/deity_fp.py` 통합 완료.
- **P5 (예상 시간·권장 `--jobs`)**: 모든 본 지시에 1줄 명시.
