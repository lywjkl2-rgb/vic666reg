# 20단계 작업 프롬프트 (docs/PROMPTS_PHASE20.md)

> **정상 3-AI 분담 복원 (`AGENTS.md` §2 · 6.3 아스트라 복귀 완료)**:
> 1. **`[선행 · 사용자 수동 병합]`**: 열려 있는 **`S19` (PR #58)** 와 **`H20` (PR #59)** 두 PR을 최종 검토 후 `main`에 병합합니다 (충돌 0건, 순서 무관).
> 2. **`[20단계 · 병렬 착수 · 파일 소유권 100% 분리]`**:
>    - **Claude (`S20` · `sim/`, `data/`, `tests/sim/`)**: `S19` 물리 해부가 밝힌 두 절벽을 정면 돌파하기 위한 **역방향 $k$-턴 시간 계단 스냅샷(`S19 §6.1 #3`) + `contact` 앞 집결 단계 공개 필터(`S19 §6.1 #4`) + `sim/replay_inspector.py --compare-json`**을 구현합니다.
>    - **6.3 아스트라 (`A19` 원담당 복귀 · `rl/`, `tests/rl/`)**: [docs/ASTRA_RETURN_HANDOFF.md](ASTRA_RETURN_HANDOFF.md)로 휴식 기간 대행 내역(`A16~A18` 전부 `✅ 통과`)을 인계받고, **풀별 폭발/지속 공성·공개 HP 진행도 로깅(`S19 §6.1 #1`) + 풀별 균형 SIL 버퍼(`#2`) + 무인 Gate 러너(`rl/run_gate.py`) + 옵트인 잠재 함수형 셰이핑(`--shaping-coef`, `#5`)**을 구현합니다.

---

## `[20단계 · 병렬 1]` Claude (`S20` · 원담당 복귀) 프롬프트

> 아래 블록 전체를 복사해 Claude Code에 그대로 전달하세요.

```text
PR #58(S19)과 PR #59(H20) 모두 main에 병합 완료했습니다. PR #58 리뷰/CI 대기는 종료하시고, 6.3 아스트라가 방금 토큰 초기화로 정상 복귀했으므로 `AGENTS.md` §2의 원래 3-AI 분담으로 복원해 `S20` (`sim/` 전담)을 `A19`(아스트라, `rl/` 전담)와 병렬로 진행해 주세요!
(참고: S19의 독립 검토로 A18은 `✅ 통과` 승격되었고, S19 §6.2에서 요청해 주신 `tests/eval/test_discovery_report.py` 실제 `summarize_traces()` 키 정렬도 H20 PR #59에서 완료했습니다. 또한 사용자 12차 RTX 3050 실측 `f18_hp100`이 보류 `0.125`에서 정체되어 S19 §6.1의 물리 처방을 바로 `S20`+`A19`로 구현합니다.)

[vic666reg — S20: 역방향 $k$-턴 시간 계단 스냅샷(`S19 §6.1 #3`) + `contact` 앞 집결 단계 공개 필터(`S19 §6.1 #4`) + `replay_inspector --compare-json`]

최신 `main`(PR #58 + #59 병합 후)에서 `s20-time-ladder-and-assembly-pool` 브랜치를 만들고 `docs/CONTRACT_v0.3.md` (`v0.3.5`), `docs/submissions/S19.md` (§6.1), `docs/submissions/H20.md`를 확인한 뒤 아래 작업을 진행해 주세요.
(파일 소유권 엄수: 전담 디렉터리 `sim/`, `data/`, `tests/sim/`, 보고서 `docs/submissions/S20.md`만 수정 · `rl/`은 아스트라가 병렬로 `A19` 작업 중이므로 절대 건드리지 마세요! **게임 규칙·관측·보상·마스크 및 `deity 90/90` 지문은 절대 변경하지 마세요!**)

1. [P0 · `S19 §6.1 #3`] 역방향 $k$-턴 시간 계단 스냅샷 수집기 (`sim/snapshot_pool.py`)
   - **배경**: `S19` 물리 해부에서 `hp75~hp150`은 같은 포위 국면의 HP 차이일 뿐이고, 정복 기준선은 중앙값 2~5턴에 함락하는 반면 무작위·현재 RL은 시작 후 ≤3턴 폭발만 성공했습니다. 지속 공성(≥4턴)을 직접 훈련하려면 **"정복 기준선이 정확히 $k$턴 뒤 수도를 함락하는 시점"($k \in \{1, 2, 4, 8\}$)**에서 시작하는 역방향 시간 계단이 필요합니다.
   - `sim/snapshot_pool.py`에 순수 읽기 전용 헬퍼 `play_to_capture_countdown(env, policy_fn, seed, *, turns_before_capture=(1, 2, 4, 8), max_turn=None) -> dict[int, dict | None]`를 추가하세요:
     - 한 판을 끝까지(또는 `max_turn`까지) 플레이하며 매 턴 시작 시점의 스냅샷을 링 버퍼(최대 `max(turns_before_capture) + 1`개)로 보관하다가, 플레이어가 주요 AI 수도를 점령한 턴 $T_{\text{cap}}$에 도달하면 각 $k$에 대해 `T_cap - k` 시점의 스냅샷을 반환합니다(점령 못 하면 `None` dict, 기존 `play_to_siege_contact` / `play_to_siege_ladder`와 100% 하위 호환).
     - 스냅샷 메타데이터: 기존 `seed`, `config`, `turn`, `state` 유지 + 최상위 선택 키 `"relay_mode": "siege_contact"` (기존 `rl/relay.py` 검증과 즉시 호환!) 및 `"turns_before_capture": int(k)` 기록. `state_hash()` 계산에는 영향 없음.
     - 중세 `prince` 시드 `1,400,000+`에서 `k = 1, 2, 4, 8` 각 20~30스냅샷의 시작 물리 상태(평균 HP, 3칸 아군, 인접 아군, 포위율)와 `VICRandomPolicy` vs `VICClassicConquestPolicy` 함락률을 실측해 `docs/submissions/S20.md`에 표로 기록하세요.

2. [P0 · `S19 §6.1 #4`] `contact` 앞 집결(Assembly) 단계 공개 필터 (`sim/snapshot_pool.py`)
   - **배경**: `S19`에서 `hp150 → contact` 절벽의 원인이 HP가 아니라 위치(3칸 아군 `4.9→2.1`, 인접 `1.63→0.23`, 포위 `27%→0%`)임이 입증되었습니다.
   - 기존 `play_to_siege_contact(...)` 및 `play_to_siege_ladder(...)`에 선택적 공개 조건 인자 `min_units: int = 2`, `max_dist: int = 3` (기본값은 기존과 100% 동일 → 바이트 단위 하위 호환!)을 추가하세요:
     - 플레이어가 이미 알고 있는(`known_cities`) 교전 중 적 AI 수도 기준 헥스 거리 `<= max_dist` 내 아군 전투 유닛 수가 `>= min_units`인 첫 턴을 포착(100% 공개 정보 전용, Zero Information Leakage 준수).
     - `min_units=4, max_dist=2`("집결 완료" 중간 풀) 조건에서 중세 `prince` 20~30스냅샷의 시작 물리 및 `conquest`/`random` 30턴 함락률을 실측해 `contact`(`min_units=2, max_dist=3`) 및 `hp150`과 나란히 비교 표를 `docs/submissions/S20.md`에 기록하세요.

3. [P1 · 전략 발굴 도구 완성] `sim/replay_inspector.py --compare-json BASE.json CAND.json` 읽기 전용 CLI 추가
   - `rl/`에서 저장한 RL 정책의 `summarize_traces` JSON과 기준선(`classic`/`conquest`) 요약 JSON 2개를 시뮬레이터 재실행 없이 즉시 `compare_summary_cards()` + `format_comparison_card()`로 출력하는 `--compare-json BASE_JSON CAND_JSON` CLI 옵션을 추가하세요(기존 `--policy`, `--seeds`, `--compare BASE,CAND` 100% 하위 호환).
   - `H20`에서 `tests/eval/test_discovery_report.py`가 실제 `summarize_traces()` 키를 쓰도록 근본 수정되었으므로, S19에서 추가한 임시 별칭 호환은 유지하되 실제 키 기준 종단간 통합 테스트가 통과함을 확인하세요.

4. L1 검증 및 제출 (`docs/submissions/S20.md`)
   - 신규 `tests/sim/test_s20_time_ladder_and_assembly.py`에 ① `play_to_capture_countdown` 결정론성·정확한 $k$턴 후 함락 재현·`contract_version=="0.3.5"`·`relay_mode=="siege_contact"`, ② `min_units`/`max_dist` 기본값 바이트 동치 및 `min_units=4, max_dist=2` 공개 정보 검증, ③ `--compare-json` CLI 테스트, ④ **`deity 90/90` 지문(`ancient 522adbe59994506f4e863abd` / `classical 4c70e4350cc987b356eb48ee` / `medieval 8df6b35e20d7fa73cd062995`) 바이트 불변** 테스트를 추가하세요.
   - `pytest tests/sim tests/eval tests/rl` 전체 통과 및 `ruff check` 클린 확인 후 `docs/submissions/S20.md` 작성(`§5`에 `rl/relay.py` CLI 연동 제안 포함), `S20: ...` 제목으로 `main` 대상 PR을 열어 주세요.
```

---

## `[20단계 · 병렬 2]` 6.3 아스트라 (`A19` · 원담당 복귀!) 인수인계 및 착수 프롬프트

> 아래 블록 전체를 복사해 6.3 아스트라(ChatGPT/Codex)에 그대로 전달하세요.

```text
복귀를 환영합니다! 휴식 기간 중 Gemini가 `AGENTS.md` §5에 따라 1순위 임시 대행한 `A16`(PR #50), `A17`(PR #53), `A18`(PR #56)은 모두 Claude의 제3 AI 독립 검토(`S17`, `S18`, `S19`)를 `✅ 통과`로 마치고 `main`에 병합되었습니다.
이제 정상 3-AI 분담으로 복원해, `A19` (`rl/` 전담)를 Claude `S20` (`sim/` 전담)과 병렬로 진행해 주세요!

먼저 최신 `main`(PR #58 + #59 병합 후)에서 `a19-balanced-sil-shaping-and-gate-runner` 브랜치를 만들고, 아래 복귀 인수인계 문서를 반드시 읽어 주세요:
- `docs/ASTRA_RETURN_HANDOFF.md` (**복귀 인수인계서**: `A16~A18` 대행 요약, `S16~S19` 진척도, RTX 3050 9~12차 실측, `S19` 물리 해부 결론, 이월 메모)
- `docs/CONTRACT_v0.3.md` (`v0.3.5` 계약 — 공식 평가는 반드시 `T1` · `deity` · 순수 `sparse` 불변!)
- `docs/submissions/S19.md` (§6.1 `A19` 설계 제안), `docs/submissions/H20.md`, `docs/LOCAL_RTX3050_GUIDE.md`
- 대행 산출물 코드 확인: `rl/relay.py`, `rl/vec_env.py`, `rl/ppo.py`, `rl/sil.py`, `tests/rl/test_a16.py`, `tests/rl/test_a17.py`, `tests/rl/test_a18.py`

(파일 소유권 엄수: 전담 디렉터리 `rl/`, `tests/rl/`, 보고서 `docs/submissions/A19.md`만 수정 · `sim/`은 Claude가 병렬로 `S20` 작업 중이므로 건드리지 마세요! Zero Information Leakage · `worker_torch=[False]` · RTX 3050 예산 VRAM ≤ 2.5 GB / RAM ≤ 4.0 GB · 기존 CLI 기본값 100% 하위 호환을 준수하세요.)

### [vic666reg — A19: 풀별 균형 SIL + 지속 공성 진단 로깅 + 무인 Gate 러너(`rl/run_gate.py`) + 옵트인 잠재 함수형 셰이핑(`--shaping-coef`)]

1. [P0 · `S19 §6.1 #1`] 풀별 "초기 폭발(≤3턴) vs 지속 공성(≥4턴)" 함락 턴 분포 & 공개 수도 HP 진행도 로깅 (`rl/relay.py`, `rl/vec_env.py`, `rl/ppo.py`, `rl/log_summary.py`)
   - **근거**: `S19` 물리 해부 결과, 무작위 및 현재 RL은 시작 후 ≤3턴 초기 폭발로만 함락하고 `+20 HP/턴` 회복을 이기는 다턴 지속 공성(≥4턴)을 못 합니다.
   - 플레이어 공개 정보(`obs`의 `known_cities` HP 및 경과 턴 — `World` 숨은 상태 참조 절대 금지!)만으로 에피소드 종료 `info` 및 `train.jsonl`에 풀별(`"0"`, `"1"`, ..., `"fresh"`)로 아래 지표를 집계 기록하세요(기존 키 100% 불변):
     - `rollout_pool_burst_conquests`: 시작 대비 경과 턴 `<= 3` 함락 판 수
     - `rollout_pool_sustained_conquests`: 경과 턴 `>= 4` 함락 판 수 (합계 == `rollout_pool_conquests`)
     - `rollout_pool_hp_delta_mean`: 미함락 종료 판에서 `(시작 공개 최소 적 수도 HP − 종료 공개 최소 적 수도 HP)` 평균(공개 기억이 없는 판 제외)
   - `rl/log_summary.py`에서 신규 지표가 존재할 때 요약 표/한 줄 출력 지원(구형 `train.jsonl` 100% 하위 호환).

2. [P0 · `S19 §6.1 #2`] 풀별 균형 SIL 버퍼 (`rl/sil.py`, `rl/ppo.py`)
   - **근거**: Gate-E에서 `hp75`가 SIL 버퍼의 `95.5%`, 12차 `f18_hp100`에서도 `44.1%`를 차지하며 어려운 목표 풀의 지속 공성 시연을 밀어냈습니다.
   - `SILBuffer(balance_pools: bool = False)` 및 `rl/ppo.py` `--sil-balance-pools` 플래그(기본 `False` → 기존 동작 100% 불변) 추가:
     - `add_episode(..., pool_key: str = "0")`로 풀 키 저장.
     - `balance_pools=True`일 때: ① **용량 보호(eviction)**: 가장 많이 차지하는 풀의 오래된/낮은 리턴 항목부터 우선 축출해 각 활성 풀 지분 보호, ② **샘플링 균형(sampling)**: 비어 있지 않은 풀들 사이에서 풀별 균등 확률(또는 균형 할당)로 샘플링.
     - `train.jsonl`에 `sil_pool_sizes`(버퍼 내 풀별 전이 수 dict) 기록.

3. [P0 · 사용자 12차 실기 제안] 무인 Gate 자동 실행 러너 (`rl/run_gate.py`)
   - 기존 `docs/LOCAL_RTX3050_GUIDE.md` 수동 가이드는 유지하면서, 명령어 한 줄로 전체 Gate를 무인 완주/안전 중단하는 경량 드라이버(`torch` 미임포트, `subprocess`로 `python -m rl.relay` / `python -m rl.ppo` 호출, Windows 11 + Linux 호환):
     1. `--preset gate_f` (`f18_hp125` 풀 생성 → `f18_hp100` → 조건부 `f18_hp125` → 조건부 `f18_hp150`, `--sil-balance-pools` 및 `--shaping-coef` 전달 지원) 및 `--config <gate.json>` 커스텀 파이프라인 지원.
     2. **조건부 숙련도 게이트 자동 판정**: `train.jsonl` 파싱 후 `pool_conq["0"] >= min_pool0_conquests` **AND** `best_ppo_fitness >= min_best_fitness` 충족 시 자동 승급, 미달 시 안전 중단(`exit 0`) 및 사유 출력.
     3. **재시작(Resume) & 스킵**: 이미 존재하는 풀 파일이나 목표 `updates`를 완료한 스텝은 자동 스킵 후 결과만 파싱해 게이트 판정(`--force`로 강제 재실행).
     4. **통합 로그 & 요약 표**: `--log-dir` (기본 `runs/gate_logs/`)에 통합 로그 저장, 종료 시 전 스텝 `pool_conq`, `burst/sustained`, `best`, 판정(`✅ 통과` / `❌ 실패` / `⬜ 미관측`) Markdown 표 자동 출력.
     5. **Windows 절전 모드 방지**: `ctypes.windll.kernel32.SetThreadExecutionState` 활성화 및 `finally` 해제(비-Windows 안전 no-op, `--no-keep-awake` 지원).
     6. **`--dry-run` 모드**: 실제 실행 없이 명령 목록·스킵/게이트 조건 출력.

4. [P1 · `S19 §6.1 #5` · 원담당 알고리즘 확장] 옵트인 잠재 함수형 셰이핑 (`rl/rewards.py`, `rl/ppo.py`)
   - **근거**: `+20 HP/턴` 회복이 부분 진행을 지워 순수 희소 보상만으로는 `hp100+`에서 지속 공성 신호가 끊깁니다.
   - **인간 정석 비주입(`AGENTS.md` §1.2) + 최적 정책 불변** 원칙을 지키기 위해, 기본값 `0.0`(완전 OFF)인 옵트인 플래그 `--shaping-coef <float>` (권장 실험값 `0.05~0.1`)을 추가하세요:
     - 오직 **공개 관측 `obs`의 `known_cities` 최소 적 수도 HP**만으로 $\Phi(s) = -\mathrm{known\_hp}(s) / 200.0$ (관측된 적 수도가 없으면 `0.0`), $F(s, s') = \text{shaping\_coef} \cdot (\gamma \Phi(s') - \Phi(s))$를 **학습 롤아웃 보상에만** 가산합니다(빌드 순서·유닛 종류·행동 피처 절대 금지!).
     - **공식 평가 및 보류 검증(`rl/eval_compare.py`, `validation_relay`, `best_ppo_fitness`)은 항상 순수 `sparse` (`+1/0/-1`) 100% 불변**을 강제하고, `train.jsonl`에 `shaping_coef`를 기록하세요.

5. [선택 · 이월 메모 정리]
   - 여유가 있다면 `S19 §1` 메모(`_inspect_relay_pools()` JSONL 스트리밍 메타데이터 스캔)와 `S18 §1.3 Q2/Q3`(풀 stem 병기 / `none` 중복 `--help` 안내)도 함께 정리해 주세요.

### L1 검증 및 제출 (`docs/submissions/A19.md`)
- 신규 `tests/rl/test_a19.py`에 ① 폭발/지속 공성·공개 HP 진행도 로깅, ② `SILBuffer(balance_pools=True)` 100배 불균형 보호 & 균형 샘플링 + `False` 하위 호환, ③ `rl/run_gate.py` (`--dry-run`, 게이트 통과/중단 분기, 재시작 스킵, keep-awake 안전성), ④ `--shaping-coef` 텔레스코핑 불변성·`0.0` 동치·보류 평가 순수 `sparse` 불변 테스트를 추가하세요.
- `ruff check rl tests/rl` (0건) + `pytest -q tests/rl tests/eval` (가능하면 전체 `tests/sim tests/eval tests/rl`) 통과 확인.
- `docs/submissions/A19.md` 작성(대행 `A16~A18` 인계 확인 메모 포함) 후 `A19: ...` 제목으로 `main` 대상 PR을 열어 주세요.
```
