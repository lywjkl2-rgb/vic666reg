# 진행 상황 및 인수인계 (docs/HANDOFF.md)

[프로젝트 개요 및 전체 로드맵](../README.md) · [협업 헌장](../AGENTS.md) · [아키텍처](ARCHITECTURE.md) · [계약서 v0.2.1](CONTRACT_v0.2.md) · [계약서 v0.3.5](CONTRACT_v0.3.md) · [계약서 v0.4](CONTRACT_v0.4.md) · [계약서 v0.6](CONTRACT_v0.6.md) · **[계약서 v0.7](CONTRACT_v0.7.md)** · **[Kaggle 가이드](KAGGLE_GUIDE.md)** · **[65단계 프롬프트](PROMPTS_PHASE65.md)** · [로컬 GPU 가이드](LOCAL_RTX3050_GUIDE.md)

---

## 1. 현재 단계: **사상 최초 승률·피트니스 동시 교사 역전 (`H71`)! `B-14` (`b14_conq`) 200시드 `69/200 (34.5% > 교사 33.5%, 피트니스 +0.275 > +0.190, pWarW=28!)`** + `B-14b` **`king k8 (71.9%) / k16 (62.5%)`** 돌파 + `A62`(#199)·`S62`(#200) 병합 완료 → **Kaggle `B-15` (400시드 교사 통계 완승 $p<0.05$ 도전) ∥ `B-15b` (`king b1` `k20→k24→k36` 저학습률 성벽 돌파)** 가동 중 & 65단계(`A63` ∥ `S63`) 착수!

| 단계 | 과제 ID | 담당 | 작업 요약 | 실행 순서 | 상태 |
|---|---|---|---|---|---|
| **0~63단계** | `H00~H70` | 3-AI | `Gate-G/H/I` 돌파, `CONTRACT v0.7` (§6 포함) 확정, `B-11~B-13` (`pWarW=19`, `+0.230`) 돌파, `A61`/`S61` 포함 PR #1~#198 병합 완료 | 완료 | ✅ 통과 |
| **64단계** | `A62` (#199) ∥ `S62` (#200) | **아스트라 ∥ Claude** | **`A62`**: `run_gate` `--include-close-siege` (`k8/k4`, `k16/k12`) + `--t1-relay-ratio-end` + `eval_compare` 전략 카드 `전사·투석기·궁수·투석병` & `pWarW/aWarW` 확장 (`518 passed`, 8종 드라이런 불변) · **`S62`**: `CONTRACT v0.7 §6` 옵트인 `ai_capital_walls` 구현 + `sim/t1_anatomy.py` 성벽 피해/투석기/개전 집결 지표 정식화 + `prince+성벽` 32시드 실측 (`903 passed`, `deity 90/90` 불변) | 완료 (자동 병합) | ✅ 통과 |
| **클라우드 대역전** | `B-14` (`b13_conq` + `A61 pw0`) ∥ `B-14b` (`king k4..k24`) | **Gemini / Kaggle 무료** | **`B-14` (`b14_conq`, `u35`)**: **사상 최초 승률(`69/200 = 34.5% > 교사 33.5%`)·피트니스(`+0.2750 > +0.1900`, `+0.085` 우위, $p=0.186$ ⚠️) 동시 역전!** `pWarW=28`, 생존 `93.0%`, `PASS 11.5%`, 짝비교 `only_b14=40 vs only_teacher=38` (`prince b1` 범위) · **`B-14b`**: **`king k8 71.9% (+0.606, 10u)` · `king k16 62.5% (+0.475, 15u)`** 성벽 공성 조기 돌파! (`k24`는 `lr=5e-5` 정체 `28.1%`, `king T1` `1/64 pWarW=1` 교사 피트니스 동점 `-0.0469`) · `ckpt-b14` 동기화 완료 | **`B-15` (400시드 $p<0.05$ 확정) ∥ `B-15b` (`king k20→k24→k36`)** | ✅ 통과 (`B-14b T1`은 ❌ 실패) |
| **64단계-마감** | `H71` | **Gemini** | `A62`(#199)·`S62`(#200) 통합 감사 및 자동 병합 + `B-14`/`B-14b` 200/64시드 분석 + `ckpt-b14` 백업 + `eval/kaggle_runner.py` **`b15`/`b15b`** 추가 + [PROMPTS_PHASE65.md](PROMPTS_PHASE65.md) 작성 | 완료 (1회 일괄 마감) | ✅ 통과 |
| **클라우드 가동 중** | `B-15` (400시드 완승 도전) ∥ `B-15b` (`king k20→k36`) | **Gemini / Kaggle 무료** | **`B-15`**: `b14_conq` 저학습률(`1e-5`, `SIL 0.25`, `pw0 0.10→0`, 60u) + **400시드 공식 비교** + `A62` 64시드 카드 + `S62` 64시드 해부 · **`B-15b`**: `b14b_s2_k16` → `king k20/k24/k36` 3단계 저학습률 성벽 돌파 + 64시드 `king` 비교 + `S62` 성벽 해부 | **무브라우저 자동 가동 중** | ⬜ 미관측 |
| **65단계 (대기)** | `A63` ∥ `S63` | **아스트라 ∥ Claude** | `A63`: `--ai-capital-walls` `rl/` 전 파이프라인 패스스루 (`B-16b` `prince+성벽` 개통) · `S63`: `b14_conq` (`69/200`) & `b14b_s2_k16` (`king k16 62.5%`) `S62` 성벽·투석기 정밀 해부(읽기 전용) | **새 Codex / Claude 채팅 (병렬)** | ⬜ 미관측 |

---

## 2. 다음 실행 순서 (최소 승인 2회 체제: `intake` 1회 + `ship --merge-pr` 1회)

1. **`[65단계 병렬 · A63 ∥ S63]`**: [docs/PROMPTS_PHASE65.md](docs/PROMPTS_PHASE65.md)의 블록 2개를 새 Codex(`A63`)·새 Claude(`S63`) 채팅창에 각각 전달합니다.
2. **`[65단계 + Kaggle B-15/B-15b 원스톱 마감]`**: Kaggle `B-15`·`B-15b`(약 2.5~3시간 소요)와 `A63`·`S63` PR이 마무리될 즈음 **"확인하고 다음 단계 진행해줘"** 한 마디만 주세요. (`intake` 1회 + `ship --merge-pr` 1회로 총 2회 승인만으로 전체 마감합니다.)

---

## 3. L1 실행 규칙 (`Phase 42+` · `P1~P5`)

- **P1 (`pytest-xdist`)**: `tests/sim tests/eval` 클라우드 **`-n 4`** / 노트북 **`-n 2`**. `tests/rl` **1코어(직렬) 기본**.
- **P2 (`--pool-cache` / `--render-from`)**: `sim/siege_anatomy.py --pool-cache runs/pools_<난이도>.json.gz`, 표 재출력 시 **`--render-from <json>`** (0.17s).
- **P3 (`@pytest.mark.slow`)**: 작업 중 `-m "not slow"` + 관련 파일만, 제출 직전 전체 1회.
- **P4 (`deity 90/90` `session` fixture)**: `tests/sim/deity_fp.py` 통합 완료.
- **P5 (예상 시간·권장 `--jobs`)**: 모든 본 지시에 1줄 명시.
