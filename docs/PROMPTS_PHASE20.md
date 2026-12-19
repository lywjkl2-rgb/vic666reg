# 20단계 작업 프롬프트 (docs/PROMPTS_PHASE20.md)

> **실행 순서 및 `AGENTS.md` §5 임시 위임 전환 안내 (6.3 아스트라 2026-12-23 05:00 KST까지 휴식)**:
> - **위임 전환**: 토큰 잔여량 및 직전 `S19` 물리 진단 맥락을 고려해 `AGENTS.md` §5 표에 따라 **`A19` (`rl/`, `tests/rl/`)의 임시 대행을 1순위(Gemini)에서 공식 2순위(Claude)로 인계**합니다. 대행 산출물(`A19`)은 **Gemini (`H21`)가 제3 AI로 독립 검토**하기 전까지 `⚠️ 확인 필요`로 표기하며, 12/23 05:00 KST 원담당(6.3 아스트라) 복귀 시 `A20`으로 최종 인계합니다.
> 1. **`[선행 · 사용자 수동 병합]`**: 열려 있는 **`S19` (PR #58)** 와 **`H20` (PR #59)** 두 PR을 최종 검토 후 `main`에 병합합니다 (충돌 0건, 순서 무관).
> 2. **`[20단계 · Claude `A19` 임시 대행 착수]`**: 아래 **철저 인수인계 프롬프트**를 Claude Code에 그대로 전달하세요.
> 3. **`[후속 · `A19` PR 완료 후]`**: Gemini(`H21`)가 `A19`를 제3 AI로 독립 검토하고, `rl/run_gate.py` + `--sil-balance-pools` 조합으로 RTX 3050 **Gate-G** 무인 실측을 개시합니다.

---

## `[20단계 · PR #58 + #59 병합 직후 전달]` Claude (`A19` — `AGENTS.md` §5 2순위 임시 대행) 인수인계 프롬프트

> 아래 블록 전체를 복사해 Claude Code에 그대로 전달하세요.

```text
PR #58(S19)과 PR #59(H20) 모두 main에 병합 완료했습니다. PR #58 리뷰/CI 대기는 종료하시고, 이번 20단계에서는 `AGENTS.md` §5 공식 2순위 대행자로서 6.3 아스트라(12/23 05:00 KST까지 한도 소진)의 `A19` 작업을 임시 대행해 주세요!
(참고: S19의 독립 검토로 A18은 `✅ 통과`로 승격되었고, S19 §6.2에서 요청해 주신 `tests/eval/test_discovery_report.py` 실제 `summarize_traces()` 키 정렬도 H20 PR #59에서 완료했습니다. 또한 사용자 RTX 3050 12차 실측 `f18_hp100`에서 `hp100 38/504 (7.54%)`, `hp75 30/154 (19.48%)`, 보류 `best=0.125` 정체로 Step 3을 안전 보류했으며, 사용자가 무인 자동 실행 러너 `rl/run_gate.py`를 제안했습니다.)

[vic666reg — A19 (Claude 2순위 임시 대행 · `AGENTS.md` §5): 풀별 균형 SIL 버퍼 + 지속 공성 진단 로깅(`S19 §6.1 #1·#2`) + 무인 Gate 자동 실행 러너(`rl/run_gate.py`)]

최신 `main`(PR #58 + #59 병합 후)에서 `a19-balanced-sil-and-gate-runner` 브랜치를 만들고, 반드시 아래 인수인계 문서를 먼저 읽은 뒤 진행해 주세요:
- `AGENTS.md` (§1 절대 원칙, §3 검증·5종 판정 용어, §5 임시 위임 규칙 및 대행 가능 범위)
- `docs/CONTRACT_v0.3.md` (`v0.3.5` 계약, 공식 평가 불변 규칙)
- `docs/HANDOFF.md`, `docs/submissions/H20.md`, `docs/submissions/S19.md` (§6.1), `docs/LOCAL_RTX3050_GUIDE.md`
- 기존 `rl/` 핵심 파일: `rl/sil.py`, `rl/ppo.py`, `rl/vec_env.py`, `rl/relay.py`, `rl/log_summary.py`, `tests/rl/test_a16.py`, `tests/rl/test_a17.py`, `tests/rl/test_a18.py`

### 🔒 임시 대행 엄수 규칙 (`AGENTS.md` §5 — 반드시 준수)
1. **파일 소유권**: 이번 과제 ID는 `A19`(6.3 아스트라 대행)이므로 **`rl/`, `tests/rl/`, 보고서 `docs/submissions/A19.md`만 수정**하세요. `sim/`, `data/`, `bridge/`, `eval/`, `docs/CONTRACT_v*.md`, `docs/HANDOFF.md`는 직접 수정하지 말고 필요 시 `A19.md` 변경 제안 섹션에 남겨 주세요.
2. **대행 가능 범위 엄수**: `AGENTS.md` §5에 따라 **"확정된 알고리즘의 버그 수정, 메모리/로깅 보강, 학습 스크립트 CLI 정비"** 범위만 구현합니다.
   - **포함**: ① `S19 §6.1 #1` 진단 로깅, ② `S19 §6.1 #2` 풀별 균형 SIL 버퍼, ③ 사용자 제안 `rl/run_gate.py` 무인 CLI 러너, ④ (선택) `_inspect_relay_pools()` JSONL 스트리밍 메타데이터 스캔.
   - **유보 (`A20` 원담당 복귀 후)**: 보상 함수 변경(`S19 §6.1 #5` 잠재 함수형 셰이핑), 커리큘럼 축 재설계(`#3` $k$-턴 시간 계단, `#4` 집결 단계 분리)는 이번 PR에서 건드리지 마세요!
3. **Zero Information Leakage & 하위 호환**:
   - 모든 신규 진단 지표는 **플레이어 공개 정보(`obs`의 `known_cities` HP 및 경과 턴)만** 사용하세요(`World` 숨은 상태 참조 절대 금지).
   - `worker_torch=[False]`, RTX 3050 메모리 예산(VRAM ≤ 2.5 GB, RAM ≤ 4.0 GB), 그리고 **기존 CLI 기본값 실행 시 100% 하위 호환**을 유지하세요.
4. **대행 표시**: `docs/submissions/A19.md` 상단에 `AGENTS.md` §5 임시 위임 메타데이터(원담당: 6.3 아스트라, 2순위 대행자: Claude, 기준 커밋, 검토 상태: **`⚠️ 확인 필요`** — Gemini `H21` 제3 AI 독립 검토 대기)를 명시하세요.

---

### 구현 과제 (3건 + 선택 1건)

1. **[P0 · `S19 §6.1 #1` · 로깅 보강] 풀별 "초기 폭발 vs 지속 공성" 함락 턴 분포 & 공개 수도 HP 진행도 로깅 (`rl/relay.py`, `rl/vec_env.py`, `rl/ppo.py`)**
   - **목적**: `S19` 물리 해부 결과, 무작위·초기 폭발형 정책은 시작 후 ≤3턴에서만 함락하고 지속 공성(≥4턴)을 못 합니다.
   - 에피소드 종료 시 `info`에 아래 공개 정보 기반 메타데이터를 부착하고 `train.jsonl`에 풀별(`"0"`, `"1"`, ..., `"fresh"`)로 집계 기록하세요(기존 키는 모두 불변):
     - `rollout_pool_burst_conquests`: 시작 스냅샷 대비 경과 턴 `<= 3`에 함락된 판 수 (초기 폭발)
     - `rollout_pool_sustained_conquests`: 경과 턴 `>= 4`에 함락된 판 수 (지속 공성) — 합계는 `rollout_pool_conquests`와 정확히 일치해야 함!
     - `rollout_pool_hp_delta_mean`: 미함락 종료 판에서 `(시작 시점 공개 기억 최소 적 수도 HP − 종료 시점 공개 기억 최소 적 수도 HP)` 평균(공개 기억이 없는 판은 제외, 양수면 진행·음수면 회복에 밀림). `obs`에서 공개 `known_cities` 정보만으로 계산하거나 `RelayEnv`가 공개 `obs` 텐서만 읽어 계산하여 Zero Information Leakage를 100% 지키세요.
   - `rl/log_summary.py`에서도 `rollout_pool_burst_conquests` / `rollout_pool_sustained_conquests` / `rollout_pool_hp_delta_mean`이 존재할 때 한 줄로 보기 좋게 출력하도록 보강하세요(구형 `train.jsonl` 100% 하위 호환).

2. **[P0 · `S19 §6.1 #2` · 버그 수정] 풀별 균형 SIL 버퍼 (`rl/sil.py`, `rl/ppo.py`)**
   - **목적**: Gate-E에서 `hp75`가 SIL 버퍼의 `95.5%`, `f18_hp100`에서도 `44.1%`를 차지하며 어려운 목표 풀의 지속 공성 시연을 밀어내는 현상을 해결합니다.
   - `rl/sil.py`의 `SILBuffer`에 `balance_pools: bool = False` 옵션을 추가하고 `rl/ppo.py`에 `--sil-balance-pools` 플래그(기본 `False` → 기존 동작 100% 불변)를 연결하세요:
     - `add_episode(..., pool_key: str = "0")`로 각 성공 에피소드의 출처 풀 키를 보관.
     - `balance_pools=True`일 때:
       1. **용량 보호(eviction)**: 전체 `capacity` 안에서 특정 풀(예: `hp75`)이 혼자 버퍼를 독점해 다른 풀의 성공 시연을 밀어내지 않도록, 현재 버퍼 내 활성 풀 수 `K`에 대해 **가장 많이 차지하는 풀의 오래된/낮은 리턴 항목부터 우선 축출**하여 각 풀의 최소 지분을 보장합니다.
       2. **샘플링 균형(sampling)**: 미니배치 샘플링 시 비어 있지 않은 풀들 사이에서 **풀별 균등 확률(또는 풀별 균형 할당)**로 뽑아, `hp75`가 30승·`hp100`이 3승이어도 `hp100` 성공 시연이 매 SIL 업데이트마다 균형 있게 학습되도록 합니다.
     - `train.jsonl`에 `sil_pool_sizes` (현재 버퍼 내 풀별 전이 수 dict)를 기록해 실측에서 균형 유지 여부를 바로 확인할 수 있게 하세요.

3. **[P0 · 사용자 12차 실기 제안 · CLI 정비] 무인 Gate 자동 실행 러너 (`rl/run_gate.py`)**
   - **목적**: 기존 `docs/LOCAL_RTX3050_GUIDE.md` 수동 가이드는 그대로 유지하면서, 장시간 자리를 비울 때도 명령어 한 줄로 전체 Gate 파이프라인을 안전하게 무인 완주/중단하는 Python CLI를 제공합니다.
   - 필수 기능 (Windows 11 + Linux 호환, `torch` 미임포트 경량 드라이버로 `subprocess`로 `python -m rl.relay` / `python -m rl.ppo` 호출):
     1. **선언적 Gate 프리셋 + JSON 스펙 지원**: `--preset gate_f` (기본 내장: `f18_hp125` 풀 생성 → `f18_hp100` → 조건부 `f18_hp125` → 조건부 `f18_hp150`, `--sil-balance-pools` 옵션 전달 지원) 및 `--config <gate.json>` 커스텀 파이프라인 지원.
     2. **조건부 숙련도 게이트 자동 판정**: 각 스텝 종료 후 `train.jsonl`을 파싱해 `pool_conq["0"] >= min_pool0_conquests` **AND** `best_ppo_fitness >= min_best_fitness` 충족 시에만 다음 스텝으로 자동 진행. `best_ppo_fitness < stop_best_fitness` 등 미달 시 오류 코드 없이 **안전 중단(exit 0)** 하고 원인을 명확히 출력.
     3. **재시작(Resume) & 스킵**: 이미 생성된 풀 파일(`.jsonl`)이나 이미 목표 업데이트 수(`updates`)를 완료한 스텝(`train.jsonl` 행 수 확인)은 자동으로 스킵하고 결과만 파싱해 게이트 판정으로 이어감(`--force`로 강제 재실행 가능).
     4. **통합 로그 & 요약 표**: `--log-dir` (기본 `runs/gate_logs/`)에 실행 타임스탬프 통합 로그 저장, 종료 시 모든 스텝의 `pool_conq`, `burst/sustained`, `best`, 게이트 판정(`✅ 통과` / `❌ 실패` / `⬜ 미관측`) Markdown 표 자동 출력.
     5. **Windows 절전 모드 방지**: 실행 중 `ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)` 활성화 및 `finally`에서 반드시 해제(비-Windows에서는 안전 no-op, `--no-keep-awake`로 비활성화 가능).
     6. **`--dry-run` 모드**: 실제 학습 없이 실행될 명령 목록과 스킵/게이트 조건을 출력해 단위 테스트와 사전 점검이 즉시 가능하도록 구현.

4. **[선택 · `S19 §1` 메모] `_inspect_relay_pools()` 경량 스트리밍 스캔 (`rl/ppo.py`)**
   - 여유가 있다면, 훈련 풀 메타데이터 조회 시 전체 `SnapshotPool` JSON 상태를 메모리에 올리지 않고 JSONL 줄 단위로 `relay_mode`·`contract_version`·`seed`만 추출해 시작 시점 일시적 피크 RAM까지 절감하세요(단, 기존 `test_a18.py` 및 `relay_mode`/`contract_version`/`overlap` 검증과 100% 동치 유지).

---

### L1 검증 및 제출 (`docs/submissions/A19.md`)
- 신규 `tests/rl/test_a19.py`에 아래 단위·통합 테스트를 추가하세요:
  1. `rollout_pool_burst_conquests` + `rollout_pool_sustained_conquests` == `rollout_pool_conquests` 및 `rollout_pool_hp_delta_mean` 공개 정보 전용 검증(단일/다중 풀, Mock 환경).
  2. `SILBuffer(balance_pools=True)`에서 풀 `"1"`이 대량(예: 100배) 유입되어도 풀 `"0"` 시연이 축출되지 않고 샘플링 비율이 균형(예: 35~65%)을 유지함, `balance_pools=False`일 때 기존 동작 100% 불변.
  3. `rl/run_gate.py`: `--dry-run`, 게이트 통과 시 다음 스텝 자동 진행, 게이트 미달 시 안전 중단(`exit 0`), 이미 완료된 풀/스텝 재시작 스킵, Windows keep-awake context manager 안전성(모의 `subprocess`로 고속 실행).
- 검증 명령 실행 및 결과 기록:
  - `ruff check rl tests/rl` (0건 확인)
  - `pytest -q tests/rl tests/eval` (및 가능하면 `pytest -q tests/sim tests/eval tests/rl` 전체 통과)
- `docs/submissions/A19.md` 작성(§5 임시 위임 메타데이터 + `⚠️ 확인 필요` 명시 + Gemini `H21` 검토 체크리스트 포함) 후 `A19: ... (Claude delegate)` 제목으로 `main` 대상 PR을 열어 주세요.
```
