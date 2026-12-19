# 27단계 작업 프롬프트 (docs/PROMPTS_PHASE27.md)

> **실행 순서 안내 (정상 3-AI 병렬 + RTX 3050 18차 `v2` 70회 연장 동시 진행)**:
> 1. **`[선행 · 사용자 수동 병합]`**: 열려 있는 **`A25` (PR #78)**, **`S26` (PR #79)**, **`H27` (PR #80)** 세 PR을 최종 검토 후 `main`에 병합합니다 (충돌 0건, 순서 무관).
> 2. **`[즉시 병행 · 사용자 RTX 3050 18차 v2 70회 연장]`**: `git pull origin main` 후 [docs/LOCAL_RTX3050_GUIDE.md](LOCAL_RTX3050_GUIDE.md) §1의 **`--out runs/g20_s64_v32_k1_v2_s64 --resume --updates 35 --stop-best-fitness 0.50`** → `rl.run_gate` 자동 이어달리기를 실행합니다!
> 3. **`[27단계 · 병렬 착수 · 파일 소유권 100% 분리]`**:
>    - **Claude (`S27` · `sim/`, `data/`, `tests/sim/`)**: `S26 §4` 채택 — `sim/env.py`에 옵트인 **`config["obs_units_layout"] = "legacy" | "nearest_14_10"`** (기본 `"legacy"` → `deity 90/90` 100% 불변, 스냅샷 풀 100% 재사용 호환) 구현.
>    - **6.3 아스트라 (`A26` · `rl/`, `tests/rl/`)**: `rl/run_gate.py --updates <int>` 오버라이드 추가 + `--obs-units-layout {legacy,nearest_14_10}` CLI·체크포인트 자동 로드 연동(기본 `"legacy"` 100% 하위 호환).

---

## `[27단계 · 병렬 1]` Claude (`S27`) 프롬프트

> 아래 블록 전체를 복사해 Claude Code에 그대로 전달하세요.

```text
PR #78(A25), PR #79(S26), PR #80(H27) 모두 main에 병합 완료했습니다. PR #79 리뷰/CI 대기는 종료하시고, S26의 정밀한 반사실 분석(C안 `14+10`: `prince k=1` 인접 적 `48.3%→100%`, `deity` `28.6%→96.4%`)과 §4 무중단 마이그레이션 제안을 채택해 **`sim/env.py` 옵트인 `obs_units_layout`**을 구현하는 `S27`을 아스트라 `A26`과 병렬로 진행해 주세요!

[vic666reg — S27: `sim/env.py` 옵트인 `config["obs_units_layout"] = "legacy" | "nearest_14_10"` 구현 (기본 `"legacy"`, `deity 90/90` 100% 불변)]

최신 `main`(PR #78 + #79 + #80 병합 후)에서 `s27-optin-units-layout-14-10` 브랜치를 만들고 `docs/CONTRACT_v0.3.md` (`v0.3.5`), `docs/submissions/S26.md` (§4), `docs/submissions/H27.md`, `sim/env.py`, `sim/obs_audit.py`를 확인한 뒤 아래 작업을 진행해 주세요.
(파일 소유권 엄수: 전담 디렉터리 `sim/`, `data/`, `tests/sim/`, 보고서 `docs/submissions/S27.md`만 수정 · `rl/`은 아스트라가 병렬로 `A26` 작업 중이므로 건드리지 마세요! **기본값 `"legacy"`에서는 게임 규칙·관측 바이트·보상·마스크·`state_hash()` 및 `deity 90/90` 지문이 단 1비트도 바뀌지 않아야 합니다!**)

1. [P0 · `S26 §4` 채택] `sim/env.py`에 `config["obs_units_layout"]` 옵트인 지원 추가
   - 허용 값: `"legacy"` (기본값, 소문자 정규화) 또는 `"nearest_14_10"` (그 외 문자열은 `ValueError`).
   - **`"legacy"`**: 기존 `_obs_units()` 코드와 100% 바이트 동일. `env.config`나 `export_snapshot()`의 `config`에 기본값일 때는 기존 키 구성을 건드리지 않아 `state_hash()` 및 구형 스냅샷 로드가 100% 바이트 불변이어야 합니다.
   - **`"nearest_14_10"`** (`S26` C안, `shape=(24, 16)` 불변, 공개 정보 전용):
     - `units[0]`: 활성 유닛 자신(유닛 페이즈일 때).
     - 나머지 아군 유닛: 활성 위치 `(cr, cc)` 기준 헥스 거리순(동률 시 `uid` 오름차순)으로 최대 `13`기 (총 아군 최대 `14`기 예약).
     - 가시 외부 유닛: `(cr, cc)` 기준 헥스 거리순(동률 시 `uid` 오름차순)으로 최대 `10`기 예약.
     - 한쪽이 예약 수보다 적으면 남은 슬롯은 다른 쪽의 다음 거리순 유닛으로 채워 항상 최대 24행 활용.
   - **스냅샷 풀 100% 재사용 호환**: `"legacy"`로 생성된 기존 스냅샷 풀(`runs/g20_s64_v32_*` 등)을 `Civ6EraEnv({"stage": "medieval", "difficulty": "prince", "obs_units_layout": "nearest_14_10"})`에 `load_snapshot()`할 때 스냅샷 `config`의 `obs_units_layout` 유무로 `ValueError`가 나지 않도록 허용하세요(관측 레이아웃은 게임 세계 상태가 아니라 관측 투영 옵션이므로 스냅샷 호환성 유지!).

2. L1 검증 및 제출 (`docs/submissions/S27.md`)
   - 신규 `tests/sim/test_s27_obs_units_layout.py`에 ① `"legacy"`가 기본값이며 `S26` `obs_audit` A안과 바이트 동일, ② `"nearest_14_10"`이 `S26` `obs_audit` C안과 실제 `env.get_observation()["units"]` 바이트 일치(아군 ≥24기 시드에서 인접 적 유닛 포함 검증!), ③ `"legacy"` 스냅샷을 `"nearest_14_10"` 환경에 `load_snapshot()` 정상 복원 & `state_hash()` 동일, ④ 잘못된 `obs_units_layout` 값 `ValueError`, ⑤ **`deity 90/90` 지문(`ancient 522adbe59994506f4e863abd` / `classical 4c70e4350cc987b356eb48ee` / `medieval 8df6b35e20d7fa73cd062995`) 바이트 불변** 테스트를 추가하세요.
   - `ruff check` (수정 파일 0건) + `pytest tests/sim tests/eval tests/rl` 전체 통과 확인 후 `docs/submissions/S27.md` 작성, `S27: ...` 제목으로 `main` 대상 PR을 열어 주세요.
```

---

## `[27단계 · 병렬 2]` 6.3 아스트라 (`A26`) 프롬프트

> 아래 블록 전체를 복사해 6.3 아스트라(ChatGPT/Codex)에 그대로 전달하세요.

```text
PR #78(A25), PR #79(S26), PR #80(H27) 모두 main에 병합 완료했습니다!
그리고 RTX 3050 17차 실측(`g20_s64_v32_k1_v2_s64`, 35회)에서 **`EntityAttention v2` + `A23` 조합이 과적합(`overfit_gap = -0.106`)과 후반 붕괴(`0.3125 → 0.3125` 하락 0%)를 완전히 해소**했습니다! (`sil_unique_seeds = 49/64`, `kl = 0.994`, VRAM `82 MiB`)
다만 35회 예산에서는 아직 수렴 중(`0.3125`)이라 사용자가 지금 +35회(총 70회) 연장을 돌리는 중입니다.

`v2` 장기 수렴을 한 줄로 지원하는 `rl/run_gate.py --updates` 오버라이드와, Claude가 `S27`에서 병렬 추가하는 옵트인 `obs_units_layout` (`legacy` | `nearest_14_10`)의 `rl/` 측 CLI·체크포인트 자동 로드 연동을 `A26`으로 진행해 주세요!

[vic666reg — A26: `rl/run_gate.py --updates <int>` 오버라이드 + `--obs-units-layout {legacy,nearest_14_10}` CLI·체크포인트 자동 로드 연동]

최신 `main`(PR #78 + #79 + #80 병합 후)에서 `a26-gate-updates-and-obs-layout` 브랜치를 만들고 `docs/CONTRACT_v0.3.md` (`v0.3.5`), `docs/submissions/S26.md` (§4), `docs/submissions/H27.md`, `rl/run_gate.py`, `rl/ppo.py`, `rl/vec_env.py`, `rl/eval_compare.py`, `rl/export_summary.py`, `rl/contact_eval.py`를 확인한 뒤 아래 작업을 진행해 주세요.
(파일 소유권 엄수: 전담 디렉터리 `rl/`, `tests/rl/`, 보고서 `docs/submissions/A26.md`만 수정 · `sim/`은 Claude가 병렬로 `S27` 작업 중이므로 건드리지 마세요! Zero Information Leakage · `worker_torch=[False]` · RTX 3050 예산 VRAM ≤ 2.5 GB / RAM ≤ 4.0 GB · 기존 CLI 기본값 100% 하위 호환을 준수하세요.)

1. [P0 · 17차 실측 반영] `rl/run_gate.py --updates <int>` 오버라이드
   - 기본값 `None` (프리셋 기본값 `35` 유지 → 100% 하위 호환).
   - `--updates 70`처럼 양의 정수를 지정하면 해당 실행의 모든 PPO 학습 스텝 `--updates` 목표치를 지정값으로 덮어쓰고, 완료 스킵/재개 판정도 이 목표치를 기준으로 정확히 동작하도록 구현하세요.

2. [P0 · `S26`/`S27` 병렬 인터페이스 연동] `--obs-units-layout {legacy,nearest_14_10}`
   - 기본값 `"legacy"` → 기존 동작 100% 불변(`sim/env.py`에 `obs_units_layout`이 아직 없는 구형/Mock 환경에서도 `"legacy"`일 때는 기존 `config` dict에 불필요한 키를 넣지 않아 100% 호환!).
   - `"nearest_14_10"` 지정 시 `Civ6EraEnv` 생성 `config`에 `"obs_units_layout": "nearest_14_10"`을 전달하고, `rl/ppo.py` 체크포인트 및 `train.jsonl`에 `"obs_units_layout"` 메타데이터를 기록하세요.
   - `rl/eval_compare.py`, `rl/export_summary.py`, `rl/contact_eval.py`, `rl/ppo.py` (`--resume`)가 체크포인트의 `"obs_units_layout"`(미존재 시 `"legacy"`)을 자동 감지해 올바른 환경 설정으로 평가·재개하도록 연결하세요(`rl/run_gate.py`에도 `--obs-units-layout` 전달 지원).

3. L1 검증 및 제출 (`docs/submissions/A26.md`)
   - 신규 `tests/rl/test_a26.py`에 ① `rl/run_gate.py --updates 70 --dry-run` 및 완료 스킵/재개 목표치 검증(기본 `None` 불변), ② `--obs-units-layout` CLI 파싱·체크포인트 메타데이터 저장/자동 감지·`"legacy"` 구형 체크포인트 호환(Mock 환경 및 모의 env config 검증으로 `S27` 미병합 상태에서도 단독 통과!) 테스트를 추가하세요.
   - `ruff check rl tests/rl` (0건), `ruff format --check rl tests/rl`, `pytest -q tests/rl tests/eval` (가능하면 전체 `tests/sim tests/eval tests/rl`) 통과 확인 후 `docs/submissions/A26.md` 작성, `A26: ...` 제목으로 `main` 대상 PR을 열어 주세요.
```
