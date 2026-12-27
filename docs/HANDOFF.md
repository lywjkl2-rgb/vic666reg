# 진행 상황 및 인수인계 (docs/HANDOFF.md)

[프로젝트 개요 및 전체 로드맵](../README.md) · [협업 헌장](../AGENTS.md) · [아키텍처](ARCHITECTURE.md) · [계약서 v0.2.1](CONTRACT_v0.2.md) · [계약서 v0.3.5](CONTRACT_v0.3.md) · [계약서 v0.4](CONTRACT_v0.4.md) · [계약서 v0.6](CONTRACT_v0.6.md) · **[계약서 v0.7](CONTRACT_v0.7.md)** · **[Kaggle 가이드](KAGGLE_GUIDE.md)** · **[62단계 프롬프트](PROMPTS_PHASE62.md)** · [로컬 GPU 가이드](LOCAL_RTX3050_GUIDE.md)

---

## 1. 현재 단계: **61단계 원스톱 감사·병합 완료 (`A59 #189` · `S59 #190` ✅) · `B-10`에서 거북이 `PASS` 치유(`32.5%→10.7%`)·정찰 복구(`55.5%→71.9%`) 및 최종 병목 규명(`pWarW = 0 vs 교사 34`, AI 선포전은 이미 `15 == 15` 동급!)** → **Kaggle `B-11` (`prince b1` `draw_penalty -0.40` + `A59` 선정·`best_conquest.pt`) ∥ `B-11b` (`S59` 1순위 `prince b1~b5` 풀규칙 + `18u+20c` `b9_t1` 출발) 투입 & 62단계(`S60` `pre-war` 기회·`king` 풀 진단 ∥ `A60` 순수 상태 `--target pre_war_countdown`)** 진행!

| 단계 | 과제 ID | 담당 | 작업 요약 | 실행 순서 | 상태 |
|---|---|---|---|---|---|
| **0~60단계** | `H00~H66` | 3-AI | `Gate-G/H/I` 3연속 돌파, `CONTRACT v0.7` 확정, **`B-9` (`b9_t1`) 128시드 최초 양수 `+0.0547` ($p=0.023$ ✅)**, `A58` 어닐링·`S58` 해부기·`gh_merge ship/intake`, PR #1~#188 병합 완료 | 완료 | ✅ 통과 |
| **클라우드 A/B** | `B-10` (`b9_t1` 16열) ∥ `B-10b` (`b6_k48` `18u+20c`) | **Gemini / Kaggle 무료** | **`B-10`**: `draw_penalty -0.25`로 **`PASS 32.5% → 10.7%` 격감 · 적 도시 발견 `55.5% → 71.9%` 복구 · 생존 `93.0%` 유지**(`13/128`, `+0.0312`, `VIC-Random` 대비 $p=0.0002$ ✅) + **`pWarW = 0` vs `aWarW = 13~15` (교사 `aWarW=15`와 이미 동급!)** 핵심 병목 규명! `B-10b`는 `A59` 부재로 `u10 (conq 16%)`이 `u35 (conq 3%)` 거북이에게 덮어쓰기됨 → `A59`로 영구 해결. `ckpt-b10` 동기화 완료 | **`B-11` ∥ `B-11b` (`A59` 적용 + 풀 `b1~b5` 진입)** | ✅ 통과 (`B-10` 진단) / ⚠️ 확인 필요 (`B-10b`) |
| **61단계** | `A59` | **6.3 아스트라** | 옵트인 `--eval-score-mode draw_penalty` (거북이 `-0.25` 감점 선정 + 동점 시 정복률 우선) + `--save-best-conquest` (`best_conquest.pt`) + `eval_compare --ppo-checkpoint best_conquest.pt` (`492 passed`, PR #189 자동 병합) | 완료 | ✅ 통과 |
| **61단계** | `S59` | **Claude** | `sim/t1_anatomy.py` 다중 체크포인트 라벨 구분 + 충성도 상실 분해 + `king T120` 진단(`prince` 충성도 상실 100% 점령 비수도·주둔으로 불가, `b9_t1`은 `b1~b5`에서 `15→13승` 선방 vs `king` `1/64` → **`B-11` 1순위 `prince b1~b5`** 권고, 규칙 무변경, PR #190 자동 병합) | 완료 | ✅ 통과 |
| **61단계-마감** | `H67` | **Gemini** | `B-10`/`B-10b` 128시드+32시드 해부 통합 분석 + `eval/gh_merge.py` `ship --sync-checkpoints` 보강 + `eval/kaggle_runner.py` `best_conquest.pt` 자동 추출 및 **`b11` / `b11b`** 추가 + [PROMPTS_PHASE62.md](PROMPTS_PHASE62.md) | **1회 일괄 자동 병합 적용** | ✅ 통과 |
| **클라우드 A/B** | `B-11` (`prince b1` `dp -0.40`) ∥ `B-11b` (**풀 `prince b1~b5` + `18u+20c`**) | **Gemini / Kaggle 무료** | 양쪽 모두 **`b9_t1` 출발 + `A59` (`--eval-score-mode draw_penalty --save-best-conquest`) + `A58` 선형 어닐링** · `best_ppo.pt`와 `best_conquest.pt` 동시 128시드 평가 + `S59` 라벨 해부 | **무브라우저 자동 가동 중** | ⬜ 미관측 |
| **62단계** | `S60` | **Claude** | 읽기 전용 `sim/t1_anatomy.py` `pre-war` 기회·행동 `93` 확률 진단 추가 + `b9_t1`/`b10_best` 평화 병목 실측 + `king T120 b1` 풀 수확률 진단(규칙 무변경) | **새 Claude 채팅 (병렬 1)** | ⬜ 미관측 |
| **62단계** | `A60` | **6.3 아스트라** | `pWarW = 0 vs 34` 돌파용 순수 상태 커리큘럼 `rl/relay.py --target pre_war_countdown` (개전 직전 평화 스냅샷만 저장, 행동 모방 0%) + `rl/ppo.py` 혼합 검증 | **새 Codex 채팅 (병렬 2)** | ⬜ 미관측 |

---

## 2. 다음 실행 순서 (`H67` 원스톱 자동화 · 일괄 `intake`/`ship` 최소 승인)

1. **`[62단계 병렬 · S60 ∥ A60]`**: [docs/PROMPTS_PHASE62.md](docs/PROMPTS_PHASE62.md)의 단일 복붙 블록 2개를 새 Claude(`S60`)·새 Codex(`A60`) 채팅창에 각각 전달합니다.
2. **`[62단계 + Kaggle B-11/B-11b 원스톱 마감]`**: `S60`·`A60` PR이 올라오고 Kaggle `B-11`·`B-11b`(약 2.5~3시간 소요)가 끝날 즈음 **"확인하고 다음 단계 진행해"** 한 마디만 주세요.

---

## 3. L1 실행 규칙 (`Phase 42+` · `P1~P5`)

- **P1 (`pytest-xdist`)**: `tests/sim tests/eval` 클라우드 **`-n 4`** / 노트북 **`-n 2`**. `tests/rl` **1코어(직렬) 기본**.
- **P2 (`--pool-cache` / `--render-from`)**: `sim/siege_anatomy.py --pool-cache runs/pools_<난이도>.json.gz`, 표 재출력 시 **`--render-from <json>`** (0.17s).
- **P3 (`@pytest.mark.slow`)**: 작업 중 `-m "not slow"` + 관련 파일만, 제출 직전 전체 1회.
- **P4 (`deity 90/90` `session` fixture)**: `tests/sim/deity_fp.py` 통합 완료.
- **P5 (예상 시간·권장 `--jobs`)**: 모든 본 지시에 1줄 명시.
