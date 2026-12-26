# 진행 상황 및 인수인계 (docs/HANDOFF.md)

[프로젝트 개요 및 전체 로드맵](../README.md) · [협업 헌장](../AGENTS.md) · [아키텍처](ARCHITECTURE.md) · [계약서 v0.2.1](CONTRACT_v0.2.md) · [계약서 v0.3.5](CONTRACT_v0.3.md) · [계약서 v0.4](CONTRACT_v0.4.md) · **[계약서 v0.6](CONTRACT_v0.6.md)** · **[Kaggle 가이드](KAGGLE_GUIDE.md)** · **[55단계 프롬프트](PROMPTS_PHASE55.md)** · [로컬 GPU 가이드](LOCAL_RTX3050_GUIDE.md)

---

## 1. 현재 단계: **54단계 감사 완료 (`A52 #166` · `S52 #167` ✅ 병합 승인)** · `B-4` X-Ray 파국적 망각 규명 → **55단계(`S53` L2 `v0.6` 정비·`T1→k36` 진단 ∥ `A53` `gate_t120` 프리셋 ∥ Kaggle `B-5`/`B-5b` 순차 `k16→k24→k36`)** 진행!

| 단계 | 과제 ID | 담당 | 작업 요약 | 실행 순서 | 상태 |
|---|---|---|---|---|---|
| **0~53단계** | `H00~H57` | 3-AI | `S01~S51`, `A01~A51`, `Gate-G/H/I` 3연속 돌파, PR #1~#165 병합 완료 (`origin/main @ 315faee`) | 완료 | ✅ 통과 |
| **클라우드 진단** | `B-4` (`50:50 k24/16/8+T1`, `T120`) | **사용자 (Kaggle 무료)** | `u10`에 `k8 93.8%/k16 50%/k24 31.2%` 급등 후 `fresh T1` 패배로 **`FT 99.6%/PASS 78.7%` 파국적 망각** | **`B-5` 순차 커리큘럼으로 대체** | ❌ 실패 |
| **54단계** | `A52` | **6.3 아스트라** | `--war-weariness` CLI + **`rl.relay --jobs 1..64` (2.99배 가속, 동일 SHA-256)** + `eval_compare --max-turns 120` + `tactical_eval` `emperor/deity` (PR #166 OPEN, `MERGEABLE/CLEAN`) | **PR #166 수동 병합 승인** (`H58` ✅) | ✅ 통과 |
| **54단계** | `S52` | **Claude** | `b5` 점령 도시 4배 상한·우선 배분(`weary_at`) + `T120 k8~k36` 실측 + L2 9항목 (PR #167 OPEN, `MERGEABLE/CLEAN`) | **PR #167 수동 병합 승인** (`H58` ✅) | ✅ 통과 |
| **54단계-마감** | `H58` | **Gemini** | `A52`/`S52` 격리 통합(`181 passed`, `jobs1==jobs2`, 로컬 `off -0.75%`) + `B-4` X-Ray 진단 + [CONTRACT_v0.6.md](CONTRACT_v0.6.md)·[KAGGLE_GUIDE.md](KAGGLE_GUIDE.md)·[PROMPTS_PHASE55.md](PROMPTS_PHASE55.md) | PR #168 병합 완료 | ✅ 통과 |
| **운영 자동화** | `H59` | **Gemini** | GitHub Actions L1 CI(`.github/workflows/ci.yml`) + PR 자동 감사·병합(`eval.gh_merge`) + 무브라우저 Kaggle 제출·회수·정리(`eval.kaggle_runner`) + `AGENTS.md §4.6` **1단계 원스톱 감사·병합·보고** 전환 | **자동 병합 적용** | ✅ 통과 |
| **55단계** | `S53` | **Claude** | `sim/l2_runner.py` `v0.6` (`b1~b5`) 옵트인 연결 + 읽기 전용 `T1→k36` 격차 진단 (규칙 변경 0건, PR #169 OPEN) | **55단계 원스톱 감사 대기** | ⬜ 미관측 |
| **55단계** | `A53` | **6.3 아스트라** | `rl/run_gate.py` `--max-turns {120}` + 신규 `--preset gate_t120` (`k8→k16→k24→k36`, PR #170 OPEN) | **55단계 원스톱 감사 대기** | ⬜ 미관측 |
| **클라우드 트랙** | `B-5` / `B-5b` (`k16→k24→k36`) | **Gemini / Kaggle 무료** | **`relay_ratio=1.0`** (`fresh T1` 제거) · `k8.pt` 출발 · `eval.kaggle_runner --track b5` / `b5b` 자동 제출·회수 가능 | **`eval.kaggle_runner` 또는 웹 실행** | ⬜ 미관측 |

---

## 2. 다음 실행 순서 (`H59` 원스톱 자동화 적용)

1. **`[Kaggle 무료 토큰 1회 배치 · 미설정 시]`**: https://www.kaggle.com/settings → `Create New Token` → `$HOME\.kaggle\kaggle.json` 배치 후 `python -m eval.kaggle_runner doctor` 확인(이후 브라우저 복붙·수동 다운로드 불필요).
2. **`[클라우드 B-5 / B-5b 투입·회수]`**: `python -m eval.kaggle_runner push --track b5` (또는 Gemini에게 실행·회수 지시).
3. **`[55단계 원스톱 마감]`**: 현재 열려 있는 `S53`(#169)·`A53`(#170) 및 `B-5` 결과를 Gemini에게 알려주면, Gemini가 **단 1단계**로 통합 감사 → PR 자동 병합(`eval.gh_merge`) → 분석 보고서 및 다음 단계(`56단계`) 프롬프트 세팅까지 완료.

---

## 3. L1 실행 규칙 (`Phase 42+` · `P1~P5`)

- **P1 (`pytest-xdist`)**: `tests/sim tests/eval` 클라우드 **`-n 4`** / 노트북 **`-n 2`**. `tests/rl` **1코어(직렬) 기본**.
- **P2 (`--pool-cache` / `--render-from`)**: `sim/siege_anatomy.py --pool-cache runs/pools_<난이도>.json.gz`, 표 재출력 시 **`--render-from <json>`** (0.17s).
- **P3 (`@pytest.mark.slow`)**: 작업 중 `-m "not slow"` + 관련 파일만, 제출 직전 전체 1회.
- **P4 (`deity 90/90` `session` fixture)**: `tests/sim/deity_fp.py` 통합 완료.
- **P5 (예상 시간·권장 `--jobs`)**: 모든 본 지시에 1줄 명시.
