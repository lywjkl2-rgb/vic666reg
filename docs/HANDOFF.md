# 진행 상황 및 인수인계 (docs/HANDOFF.md)

[프로젝트 개요 및 전체 로드맵](../README.md) · [협업 헌장](../AGENTS.md) · [아키텍처](ARCHITECTURE.md) · [계약서 v0.2.1](CONTRACT_v0.2.md) · [계약서 v0.3.5](CONTRACT_v0.3.md) · [계약서 v0.4](CONTRACT_v0.4.md) · **[계약서 v0.6](CONTRACT_v0.6.md)** · **[Kaggle 가이드](KAGGLE_GUIDE.md)** · **[56단계 프롬프트](PROMPTS_PHASE56.md)** · [로컬 GPU 가이드](LOCAL_RTX3050_GUIDE.md)

---

## 1. 현재 단계: **55단계 원스톱 감사·자동 병합 완료 (`S53 #169` · `A53 #170` · `H59 #171` ✅)** · **Kaggle `B-5` ∥ `B-5b` 무브라우저 병렬 가동 중 (`RUNNING`)** → **56단계(`S54` `k48` 도달성·`king T120` 진단 ∥ `A54` `gate_t120 --include-k48` & `met==0` 분리 검증)** 진행!

| 단계 | 과제 ID | 담당 | 작업 요약 | 실행 순서 | 상태 |
|---|---|---|---|---|---|
| **0~54단계** | `H00~H58` | 3-AI | `S01~S52`, `A01~A52`, `Gate-G/H/I` 3연속 돌파, `B-4` 파국적 망각 규명, PR #1~#168 병합 완료 | 완료 | ✅ 통과 |
| **운영 자동화** | `H59` | **Gemini** | GitHub Actions L1 CI + PR 자동 감사·병합(`eval.gh_merge`) + 무브라우저 Kaggle CLI(`eval.kaggle_runner`) + `AGENTS.md §4.6` **1단계 원스톱 체제** (PR #171 병합) | 완료 | ✅ 통과 |
| **55단계** | `S53` | **Claude** | `sim/l2_runner.py` `v0.6` (`b1~b5`, `T120`, 20열) 옵트인 연결 + `T1→k36` 격차 진단(**핵심 병목 = 탐험→조우 `met`→선전포고 합법화**, `k48` 제안; PR #169 자동 병합) | 완료 | ✅ 통과 |
| **55단계** | `A53` | **6.3 아스트라** | `rl/run_gate.py` `--max-turns {120}` + `--preset gate_t120` (`k8→k16→k24→k36`, `Gate-F/G/H/I` SHA-256 불변, RTX 3050 RSS `1.59 GiB` / CUDA `74 MiB`; PR #170 자동 병합) | 완료 | ✅ 통과 |
| **55단계-마감** | `H60` | **Gemini** | `S53`·`A53` 격리 통합(`121 passed`)·자동 병합 + **Kaggle `B-5`·`B-5b` 자동 제출(`RUNNING`)** + `S53 §3` 좌표 동결 결정 + [PROMPTS_PHASE56.md](PROMPTS_PHASE56.md) | **자동 병합 적용** | ✅ 통과 |
| **클라우드 트랙** | `B-5` ∥ `B-5b` (`k16→k24→k36`) | **Gemini / Kaggle 무료** | `asdfghjkl22122/vic666-b5-v06ab1-seq` (16열 `b1`) ∥ `vic666-b5b-v06b5-seq` (20열 `b1~b5`) **백그라운드 병렬 실행 중 (`RUNNING`)** | **완료 후 `eval.kaggle_runner pull` 자동 회수** | ⬜ 미관측 |
| **56단계** | `S54` | **Claude** | 읽기 전용 **`k48` (`turns_before_capture=48`) 도달성·`met==0` 초기 분포 해부** + `king T120` (`b1~b5`) 교사 풀 수율 사전 점검 (규칙 변경 0건) | **새 Claude 채팅 (병렬 1)** | ⬜ 미관측 |
| **56단계** | `A54` | **6.3 아스트라** | `run_gate --preset gate_t120` 옵트인 **`--include-k48`** (`B-6` 브릿지 준비) + `tactical_eval` 공개 관측 **`pre-contact (met==0)` vs `met>=1` 분리 진단** | **새 Codex 채팅 (병렬 2)** | ⬜ 미관측 |

---

## 2. 다음 실행 순서 (`H59/H60` 원스톱 자동화 적용)

1. **`[56단계 병렬 · S54 ∥ A54]`**: [docs/PROMPTS_PHASE56.md](PROMPTS_PHASE56.md)의 단일 복붙 블록 2개를 각각 새 Claude(`S54`)·새 Codex(`A54`) 채팅창에 전달합니다.
2. **`[56단계 + Kaggle B-5/B-5b 원스톱 마감]`**: `S54`·`A54` PR이 올라오거나 약 1.5~2시간 뒤 Kaggle `B-5`/`B-5b`가 끝날 즈음 Gemini에게 **"확인하고 다음 단계 진행해"** 한 마디만 전달하면, Gemini가 **`eval.kaggle_runner pull` 자동 회수·체크포인트 Release 동기화·`.tar.gz` 자동 삭제 + `S54`·`A54` 감사·PR 자동 병합 + `B-5`/`B-5b` X-Ray 보고서 + `B-6` (`k48→T1`) 자동 투입**까지 한 번에 처리합니다.

---

## 3. L1 실행 규칙 (`Phase 42+` · `P1~P5`)

- **P1 (`pytest-xdist`)**: `tests/sim tests/eval` 클라우드 **`-n 4`** / 노트북 **`-n 2`**. `tests/rl` **1코어(직렬) 기본**.
- **P2 (`--pool-cache` / `--render-from`)**: `sim/siege_anatomy.py --pool-cache runs/pools_<난이도>.json.gz`, 표 재출력 시 **`--render-from <json>`** (0.17s).
- **P3 (`@pytest.mark.slow`)**: 작업 중 `-m "not slow"` + 관련 파일만, 제출 직전 전체 1회.
- **P4 (`deity 90/90` `session` fixture)**: `tests/sim/deity_fp.py` 통합 완료.
- **P5 (예상 시간·권장 `--jobs`)**: 모든 본 지시에 1줄 명시.
