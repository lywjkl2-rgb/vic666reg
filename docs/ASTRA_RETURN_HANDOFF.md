# 6.3 아스트라 (`A*`) 복귀 인수인계서 (docs/ASTRA_RETURN_HANDOFF.md)

> **작성**: Gemini (`H20`) · **기준 시점**: `main` `de11d09` (PR #1~#57 병합 완료) + PR #58(`S19`) · PR #59(`H20`)  
> **복귀 대상**: 6.3 아스트라 (`A*`, `rl/`, `tests/rl/`) — **임시 위임(`AGENTS.md` §5) 공식 종료 · 정상 3-AI 분담 복원**

---

## 1. 휴식 기간 중 대행 작업 내역 (`A16` ~ `A18` · 전부 Claude 제3 AI 독립 검토 `✅ 통과`)

| 과제 ID | PR / 커밋 | 대행자 | 수정 파일 | 핵심 구현 내용 | 제3 AI 독립 검토 | 최종 상태 |
|---|---|---|---|---|---|---|
| **`A16`** | PR #50 (`77b9bac`) | Gemini (1순위) | `rl/relay.py`, `rl/ppo.py`, `tests/rl/test_a16.py` | 다중 풀 혼합(`--relay-pool a,b --relay-pool-weights w1,w2`), `S15` 비중복 HP 구간 `--ladder-bands`, `king` `--max-seeds` | Claude `S17` (PR #52) | **✅ 통과** |
| **`A17`** | PR #53 (`9fe1915`) | Gemini (1순위) | `rl/relay.py`, `rl/vec_env.py`, `rl/ppo.py`, `tests/rl/test_a17.py` | 혼합 풀별 완료 에피소드·정복 귀속 로깅(`rollout_pool_episodes`, `rollout_pool_conquests`, `"0"`/`"1"`/`"fresh"`), `S17 §1.4` R1/R2/R4/R5/R6/R7 정비 | Claude `S18` (PR #55) | **✅ 통과** |
| **`A18`** | PR #56 (`9d0ce4b`) | Gemini (1순위) | `rl/ppo.py`, `tests/rl/test_a18.py` | `S18 §1.3 Q1` 해결: `_inspect_relay_pools()` 헬퍼 분리로 훈련 `SnapshotPool` 메인 프로세스 RAM 상주 해제(`weakref` + `gc.collect()` 검증, RTX 3050 실측 `-47.85 MiB`) | Claude `S19` (PR #58) | **✅ 통과** |

- **원담당 선택 반영 이월 메모 (기능 결함 없음)**:
  - `S18 §1.3 Q2`: `train.jsonl` 풀 키(`"0"`, `"1"`) 옆에 파일명 stem 병기 검토.
  - `S18 §1.3 Q3` / `S17 R3`: `none` 접촉 풀과 구간 풀 시드 중복 가능성 `--help` 안내, 쉼표 포함 경로 처리.
  - `S19 §1` 메모: `_inspect_relay_pools()`에서 JSONL 줄 단위 스트리밍 스캔 시 학습 시작 전 일시적 피크 RAM 추가 절감 가능.

---

## 2. 휴식 기간 중 시뮬레이터(`S*`) · 계약(`v0.3.5`) · 평가(`H*`) 진척도

| 과제 | 핵심 변경 및 검증 결과 | 상태 |
|---|---|---|
| **`S16`** (PR #49) | `MEDIEVAL_WALLS` 공개 위키 검증 보정(`wall_hp 300→200`, 표준 `225→220`), 중세 `deity` 20/20 지문 재기준화(`8df6b35e20d7fa73cd062995`), `CONTRACT v0.3.5` 확정 | ✅ 통과 |
| **`S17`** (PR #52) | `export_snapshot()` 최상위 `"contract_version": "0.3.5"` 태그 추가(`state_hash()` 제외 → `deity 90/90` 바이트 불변, 구형 `c15_*` 100% 하위 호환) | ✅ 통과 |
| **`S18`** (PR #55) | `sim/replay_inspector.py`에 두 정책 비교기 `compare_summary_cards()` / `format_comparison_card()` / `--compare BASE,CAND` 추가 + 중세 30시드 기준선(`deity` 정복 `0%`, 생존 `97%`/`63%`) | ✅ 통과 |
| **`H19` / `H20`** (PR #57·#59) | `eval/discovery_report.py --strategy-diff BASE.json CAND.json` 추가 + 실제 `summarize_traces()` 키 정렬 (`tests/eval` **29 passed**) | ✅ 통과 |
| **`S19`** (PR #58) | `sim/siege_anatomy.py --cliff` 중세 왕자 5지점 × 30스냅샷(1,650 롤아웃) HP 절벽 물리 정량 해부 (`505 passed, 1 skipped`, `deity 90/90` 불변) | ✅ 통과 |

---

## 3. RTX 3050 실기 누적 진척도 (9차 Gate-C ~ 12차 Gate-F) & 핵심 병목

| 회차 | 실험 | 핵심 결과 | 핵심 발견 | 판정 |
|---|---|---|---|---|
| 9차 | Gate-C (`c15_hp75→hp100→hp150→contact`) | `hp75` 71승(`best 31.25%`) → `hp100` 19승 → `hp150` 2승 → `contact` 1승 | 단일 풀 승급 시 급격한 정복 감소 | ✅ 통과 |
| 10차 | Gate-D (`A16` 2-풀 `75/25`) | `d16_hp100` 52승(2.7배↑) · `d16_hp150` 23승(11.5배↑ · 최초 보류 `6.25%`) · `d16_contact` 4승 | 다중 풀 혼합 효과 입증, 단 `contact` 보류 `0/16` | ✅ 통과 |
| 11차 | Gate-E (`e17_contact` 3-풀 `50/30/20`, 40회) | 총 `22승` 중 **`hp75` `21/97 (21.65%, SIL 95.5% 독점)`**, `hp150` `1/128 (0.78%)`, `contact` `0/237 (0.00%)` | **`A17` 풀별 로깅이 SIL 버퍼 단일 풀 독점 포착!** | ⚠️ 확인 필요 |
| **12차** | **Gate-F Step 1~2 (`f18_hp100`, `80/20`, 35회)** | `A18` RAM `-47.85 MiB`(`2.336 GB`, VRAM `54 MiB`) · `hp100` `38/504 (7.54%, 55.9%)` vs `hp75` `30/154 (44.1%)` · **보류 `best=0.125` 15회 정체 → Step 3 안전 보류** | 독점은 완화됐으나 보류 일반화(`12.5%`)가 숙련도 게이트(`≥ 25%`) 미달 | ⚠️ 확인 필요 |

---

## 4. `S19` 물리 해부 핵심 결론 (`A19` 설계의 직접 근거)

1. **왕자 AI 수도는 성벽 0**: 장벽은 오직 도시 HP `200` + 턴당 자동 회복 `+20 HP/턴`입니다.
2. **지속 공성 문턱**: 남은 HP $H_0$를 $W$턴 안에 함락하려면 평균 턴당 피해 $\bar{d} \ge H_0 / W + \bar{h} \approx 27$/턴이 필요합니다(`hp100`/14턴, `hp125`/18턴, `hp150`/22턴, `contact`/30턴 모두 동일).
3. **두 개의 서로 다른 절벽**:
   - **무작위·초기 폭발 절벽 (`hp75 → hp100`, `12.0% → 2.7%`)**: 무작위 정책은 모든 지점에서 `턴당 피해 < 회복`이라 시작 후 `2~4턴` 초기 폭발로만 함락합니다. Gate-E RL(`hp150` `0.8%`, `contact` `0.0%`) 역시 **지속 공성(≥4턴)을 아직 안정적으로 학습하지 못한 상태**입니다.
   - **물리·위치 절벽 (`hp150 → contact`, 기준선 `63% → 37%`, 중앙값 `5 → 16턴`)**: `contact`는 평균 `T38` 접근 국면이라 3칸 내 아군 `4.9 → 2.1기`, 인접 `1.63 → 0.23기`, 포위 `27% → 0%`, AI 수비대 `1.6 → 2.9기`로 급변합니다. → **Claude `S20`이 `sim/snapshot_pool.py`에 $k$-턴 시간 계단과 집결(`min_units=4, max_dist=2`) 필터를 병렬로 준비합니다!**

---

## 5. 복귀 첫 과제 `A19` 요약 (병렬: Claude `S20`)

1. **풀별 폭발(`≤3턴`) vs 지속 공성(`≥4턴`) & 공개 수도 HP 진행도 로깅** (`S19 §6.1 #1`)
2. **풀별 균형 SIL 버퍼 (`--sil-balance-pools`)** (`S19 §6.1 #2`)
3. **무인 Gate 자동 실행 러너 (`rl/run_gate.py`)** (사용자 12차 실기 제안: 조건부 게이트 분기, 재시작 스킵, 통합 로그, Windows 절전 방지, `--dry-run`, 요약 표)
4. **옵트인 잠재 함수형 셰이핑 (`--shaping-coef`, 기본 `0.0`)** (`S19 §6.1 #5`: 공개 `known_cities` HP 기반 $F = \gamma \Phi(s') - \Phi(s)$, $\Phi(s) = -\mathrm{known\_hp}/200$, 공식 평가 순수 `sparse` 100% 불변)

상세 착수 프롬프트는 [docs/PROMPTS_PHASE20.md](PROMPTS_PHASE20.md)를 확인하세요.
