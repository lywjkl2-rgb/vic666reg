# 진행 상황 및 인수인계 (docs/HANDOFF.md)

[프로젝트 개요 및 전체 로드맵](../README.md) · [협업 헌장](../AGENTS.md) · [아키텍처](ARCHITECTURE.md) · [계약서 v0.2.1](CONTRACT_v0.2.md) · [계약서 v0.3.5](CONTRACT_v0.3.md) · [계약서 v0.4](CONTRACT_v0.4.md) · [계약서 v0.6](CONTRACT_v0.6.md) · **[계약서 v0.7](CONTRACT_v0.7.md)** · **[Kaggle 가이드](KAGGLE_GUIDE.md)** · **[67단계 프롬프트](PROMPTS_PHASE67.md)** · [로컬 GPU 가이드](LOCAL_RTX3050_GUIDE.md)

---

## 1. 현재 단계: **`prince+성벽` 신기록 (`B-16b` `7/64 = 10.9%, +0.0781, 성벽 파괴 4승`) & `S64` "후방 9칸+ 정지 병목" 근본 규명 (`H73`)** + `A64`(#205)·`S64`(#206) 병합 완료 → **Kaggle `B-17` (최초 `--require-walled-target` 순수 성벽 2단계) ∥ `B-17b` (`king` 순수 성벽 + 장거리 `k36/k48` 2단계)** 가동 중 & 67단계(`A65` ∥ `S65`) 착수!

| 단계 | 과제 ID | 담당 | 작업 요약 | 실행 순서 | 상태 |
|---|---|---|---|---|---|
| **0~65단계** | `H00~H72` | 3-AI | `Gate-G/H/I` 돌파, `CONTRACT v0.7` (§6 포함) 확정, `B-14` (`134/400, +0.240`), `B-15b` (`king 9.4%, +0.0625`), `A63`/`S63` 포함 PR #1~#204 병합 완료 | 완료 | ✅ 통과 |
| **66단계** | `A64` (#205) ∥ `S64` (#206) | **아스트라 ∥ Claude** | **`A64`**: 공개 기억 기반 `--require-walled-target` (`prince+성벽 6.25%`, `king 2.34%` 실측) + `tactical_eval` 성벽 승률 분리 보고 (비편향·CI 통과) · **`S64`**: 투석기 미도달 진짜 원인 = **병종 무관 "전군 후방 9칸+ 요새화 정지 습관(투석기 88.5% = 전사 89.0%)"** 입증 + 충성도 이탈 수도 승리 L2 `✅ 통과` 확정 (CI 통과) | 완료 (자동 병합) | ✅ 통과 |
| **클라우드 성벽 실험** | `B-16` (`king` 128시드) ∥ `B-16b` (`prince+성벽` 최초) | **Gemini / Kaggle 무료** | **`B-16b` (`b16b_conq`, `u5`)**: **`prince + --ai-capital-walls` 신기록 `7/64 (10.9%, 생존 96.9%, 피트니스 +0.0781 > 교사 +0.0469, pWarW=4, walls_broken_games=5 / wins=4!)`** · **`B-16` (`king` 128시드)**: `b15b_k20` **`9/128 (7.0%, 생존 96.1%, +0.0312 > 교사 -0.0312)`** 최강 유지 (`b16_conq`는 `T1` 60→95% 과속 전환으로 `2/128` 실패 → `B-17b`에서 `relay 0.65→0.30`으로 교정) · `ckpt-b16` 동기화 완료 | **`B-17` (`prince+성벽` 순수 성벽) ∥ `B-17b` (`king` 성벽+장거리)** | ✅ 통과 (`B-16b` 신기록 / `B-16`은 ❌ 실패) |
| **66단계-마감** | `H73` | **Gemini** | `A64`(#205)·`S64`(#206) 통합 감사 및 자동 병합 + `B-16`/`B-16b` 128/64시드 분석 + `ckpt-b16` 백업 + `eval/kaggle_runner.py` **`b17`/`b17b`** 추가 + [PROMPTS_PHASE67.md](PROMPTS_PHASE67.md) 작성 | 완료 (1회 일괄 마감) | ✅ 통과 |
| **클라우드 가동 중** | `B-17` (순수 성벽 `k16/24→T1`) ∥ `B-17b` (`king` 성벽+장거리 `k36/48`) | **Gemini / Kaggle 무료** | **`B-17`**: `b16b_conq` → `prince+성벽` **`A64 --require-walled-target`** 2단계 + `tactical_eval` 성벽 승률 + 64시드 비교·해부 + `king` 전이 · **`B-17b`**: `b15b_k20` → `king` **`--require-walled-target` `k16/k24` + 장거리 `k36/k48`** 2단계(`relay 1.0 → 0.65→0.30`) + 128시드 비교·해부 | **무브라우저 자동 가동 중** | ⬜ 미관측 |
| **67단계 (대기)** | `A65` ∥ `S65` | **아스트라 ∥ Claude** | `A65`: 공개 "먼 출발(후방 9칸+)" 릴레이 필터 (`--min-rear-unit-dist`, `--min-rear-unit-frac`, `S64 §4` #1) · `S65`: `sim/t1_anatomy.py` 거리별 대기율·병종별 도달 거리 정식 탑재 + `b16b_conq` 기준선 (`S64 §4` #2) | **새 Codex / Claude 채팅 (병렬)** | ⬜ 미관측 |

---

## 2. 다음 실행 순서 (최소 승인 2회 체제: `intake` 1회 + `ship --merge-pr` 1회)

1. **`[67단계 병렬 · A65 ∥ S65]`**: [docs/PROMPTS_PHASE67.md](docs/PROMPTS_PHASE67.md)의 블록 2개를 새 Codex(`A65`)·새 Claude(`S65`) 채팅창에 각각 전달합니다.
2. **`[67단계 + Kaggle B-17/B-17b 원스톱 마감]`**: Kaggle `B-17`·`B-17b`(약 2.5~3.5시간 소요)와 `A65`·`S65` PR이 마무리될 즈음 **"확인하고 다음 단계 진행해줘"** 한 마디만 주세요. (`intake` 1회 + `ship --merge-pr` 1회로 총 2회 승인만으로 전체 마감합니다.)

---

## 3. L1 실행 규칙 (`Phase 42+` · `P1~P5`)

- **P1 (`pytest-xdist`)**: `tests/sim tests/eval` 클라우드 **`-n 4`** / 노트북 **`-n 2`**. `tests/rl` **1코어(직렬) 기본**.
- **P2 (`--pool-cache` / `--render-from`)**: `sim/siege_anatomy.py --pool-cache runs/pools_<난이도>.json.gz`, 표 재출력 시 **`--render-from <json>`** (0.17s).
- **P3 (`@pytest.mark.slow`)**: 작업 중 `-m "not slow"` + 관련 파일만, 제출 직전 전체 1회.
- **P4 (`deity 90/90` `session` fixture)**: `tests/sim/deity_fp.py` 통합 완료.
- **P5 (예상 시간·권장 `--jobs`)**: 모든 본 지시에 1줄 명시.
