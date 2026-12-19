# 17단계 작업 프롬프트 (docs/PROMPTS_PHASE17.md)

> **실행 순서 안내 (`AGENTS.md` §5 임시 위임 운영 — 6.3 아스트라 2026-12-23 05:00 KST까지 한도 소진 휴식)**:
> 1. **`[선행 · 지금 사용자 진행]`**: 열려 있는 **`S16` (PR #49)**, **`A16` (PR #50 · Gemini 임시 대행)**, **`H17` (PR #51)** 세 PR을 모두 `main`에 병합합니다 (충돌 0건 확인 완료, 병합 순서 무관).
> 2. **`[17단계 · Claude 단독 + 사용자 RTX 3050 Gate-D 병행]`**:
>    - **Claude (`S17`)**: 아래 프롬프트를 전달하세요. `AGENTS.md` §5에 따라 **Gemini가 임시 대행한 `A16` (`rl/`) 코드의 제3 AI 독립 검토**를 수행하고, `S16 §6.1`의 **스냅샷 `contract_version` 메타데이터 가드** + **`v0.3.5` L2 러너 & 다중 시드 기준 전략 카드 정비**를 수행합니다.
>    - **6.3 아스트라 (`A*`)**: 2026-12-23 05:00 KST 한도 회복 전까지 대기(프롬프트 전달 불필요).
>    - **사용자 RTX 3050 (Gate-D · 병행 가능!)**: PR #49·#50·#51 병합 후 노트북에서 `git pull origin main`을 실행하고, [docs/LOCAL_RTX3050_GUIDE.md](LOCAL_RTX3050_GUIDE.md) §3 **Gate-D 혼합 징검다리(`runs/c15_hp75/best_ppo.pt` → `d16_hp100 → d16_hp150 → d16_contact`, `75%` 다음 구간 + `25%` `c15_tr_hp75.jsonl`)**를 바로 시작하실 수 있습니다!

---

## `[17단계 · PR #49 + #50 + #51 병합 직후 전달]` Claude (`S17`) 프롬프트

> 아래 블록 전체를 복사해 Claude에게 그대로 전달하세요.

```text
PR #49는 main에 병합 완료했습니다. PR #49 리뷰/CI 대기는 종료하시고, Gemini의 H17 통합 감사 및 임시 위임 운영에 따라 아래 S17 작업으로 바로 이어가 주세요.
(참고: 6.3 아스트라가 주간 한도 소진으로 12/23 05:00까지 작업 중단 상태여서, AGENTS.md §5 1순위 대행 규칙에 따라 Gemini가 A16 PR #50을 임시 대행 구현해 함께 병합했습니다. AGENTS.md §5에 따라 제3 AI인 Claude의 독립 검토를 S17에 포함합니다!)

[vic666reg — S17: A16 임시 대행 코드 독립 검토(AGENTS.md §5) + 스냅샷 `contract_version` 메타데이터 가드(`S16 §6.1`) + `v0.3.5` L2/전략 카드 정비]

최신 `main`(PR #49 + #50 + #51 병합 후)에서 `s17-a16-review-and-snapshot-version` 브랜치를 만들고, `docs/CONTRACT_v0.3.md` (`v0.3.5`)와 `docs/submissions/H17.md`·`docs/submissions/A16.md`를 확인한 뒤 아래 작업을 진행해 주세요.
(파일 수정은 전담 디렉터리 `sim/`, `data/`, `tests/sim/`, 보고서 `docs/submissions/S17.md`만 수정 · `rl/` 코드는 직접 수정하지 말고 1번 항목의 독립 검토 의견으로만 보고해 주세요!)

1. [P0 · `AGENTS.md` §5 독립 검토] Gemini 임시 대행 `A16` (PR #50) 코드 정밀 리뷰 (읽기 전용)
   - 대상 파일: `rl/relay.py`, `rl/vec_env.py`, `rl/ppo.py`, `tests/rl/test_a16.py` (`git show` 또는 파일 열람으로 직접 검토 + `pytest tests/rl tests/eval` 실측 실행).
   - 점검 항목:
     1. 다중 풀 혼합(`--relay-pool a,b --relay-pool-weights 0.75,0.25`)의 결정론성, 단일 풀 하위 호환(난수 스트림·해시·`train.jsonl` 호환), `--resume` 불일치 차단, `eval_relay_pool` 시드 중복 계산, `worker_torch=false` 유지 여부.
     2. `--min-known-hp`, `--ladder-bands`, `--max-seeds`가 `S15`의 `sim/snapshot_pool.py` API와 100% 일치하는지, 누락된 엣지 케이스나 잠재 버그가 있는지.
     3. `S16` (`v0.3.5` 중세 성벽 200 HP) 병합 후에도 `pytest tests/sim tests/eval tests/rl` 전체가 무오류로 통과하는지!
   - `docs/submissions/S17.md` §1에 검토 판정(`✅ 통과` / `⚠️ 확인 필요` / `❌ 실패`) 및 개선 제안(있을 경우)을 명확히 기록해 주세요.

2. [P0 · `S16 §6.1` 구현] 스냅샷 `contract_version` 메타데이터 기록 및 경고/호환 가드 (`sim/env.py`, `sim/snapshot_pool.py`)
   - **배경**: `S16 §6.1` 제안대로, `v0.3.4` 중세 스냅샷과 `v0.3.5` 중세 스냅샷은 `config`가 같아 구분이 어렵습니다.
   - `sim/env.py`에 `CONTRACT_VERSION = "0.3.5"` 상수를 두고, `export_snapshot()`이 반환하는 최상위 dict에 `"contract_version": CONTRACT_VERSION` 키를 추가하세요(내부 `state`·`state_hash()`·`obs`·`deity 90/90` 지문은 **단 1바이트도 바뀌지 않아야 합니다**!).
   - `load_snapshot()` 및 `SnapshotPool`의 호환 규칙:
     - 구형(`contract_version` 키 없음) 스냅샷 로드 시 기본 동작은 **100% 하위 호환 유지**(오류로 깨뜨리지 않음 — 기존 테스트 및 `prince` `c15_*` 풀 그대로 사용 가능!).
     - `SnapshotPool`은 풀 내 `contract_version` 혼재를 감지할 수 있는 속성(`pool.contract_versions` 또는 `pool.contract_version`)과 선택 인자 `SnapshotPool.load(..., contract_version=None)`(지정 시 불일치하면 `ValueError`)을 제공하세요.
     - `Civ6EraEnv.load_snapshot(snap, *, require_version=False)`(기본 `False` 하위 호환, `True`일 때 버전 불일치 시 `ValueError`)를 제공하세요.

3. `v0.3.5` L2 러너 & 다중 시드 기준 전략 카드 검증 (`sim/replay_inspector.py`, `sim/l2_runner.py`)
   - `S16` (`MEDIEVAL_WALLS` 200 HP) 반영 이후 `sim.replay_inspector` (`summarize_traces`, `format_summary_card`)와 `sim.l2_runner`가 `ancient`/`classical`/`medieval` × `prince`/`deity`에서 금지 키 0건·결정론적으로 동작하는지 확인하세요.
   - `stage="medieval"`, `difficulty="deity"` 및 `"prince"`에서 `VICClassicPolicy` / `VICClassicConquestPolicy` 각 10시드(`0..9`) 기준 전략 요약 카드 수치를 `docs/submissions/S17.md`에 기록해 두어, 향후 RTX 3050 Gate-D/E에서 발굴될 RL 전략 카드의 공식 대조 기준선으로 삼겠습니다.

4. L1 검증 (`docs/submissions/S17.md`)
   - 신규 `tests/sim/test_s17_snapshot_version.py`에 `export_snapshot()["contract_version"] == "0.3.5"`, 구형 버전 없는 스냅샷 100% 로드 호환, `load(contract_version="0.3.5")` / `require_version=True` 불일치 거부, `ancient 40/40` · `classical 30/30` · `medieval 20/20` (`8df6b35e20d7fa73cd062995`) 지문 90/90 바이트 불변 테스트를 추가하세요.
   - `pytest tests/sim tests/eval tests/rl` 전체 통과 확인 후 `S17: ...` 제목으로 `main` 대상 PR을 열어 주세요.
```
