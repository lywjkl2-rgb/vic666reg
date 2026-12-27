# 59단계 작업 프롬프트 (docs/PROMPTS_PHASE59.md)

> **실행 순서 안내 (`AGENTS.md §4.5` · `§4.6` 원스톱 자동화 적용)**:
> 1. **`[선행 자동 완료]`**: `A56`(#180)·`S56`(#181)·`H64`가 모두 `main`에 자동 병합되었고, `B-7` 128시드 검증 결과(`9.4% < 25%` 정체 + 전쟁 중 16열 비상대 도시 혼동 20% + 훈련 엔트로피 과잉 `1.45 nats`)에 따라 `S56 §5` 기준이 충족되어 **공개 관측 `obs_units_columns=18` (`S57`·`A57`) + `--rollout-temperature` (`A57`)** 착수를 확정했습니다. 동시에 Kaggle에서 **`B-8` (16열 저엔트로피) ∥ `B-8b` (20열 도시 `diplo` + 저엔트로피)** 128시드 자동 A/B 실험이 가동 중입니다.
> 2. **`[59단계 · 2-AI 새 채팅창 병렬 전달]`**: 각 AI별 코드 블록 **1개만 통째로 복사·붙여넣기**하면 인수인계와 본 지시가 한 번에 전달됩니다.
>    - **섹션 1 (`S57` · 새 Claude Code 채팅창 · 병렬 1)**: `sim/env.py`·`sim/l2_runner.py`에 표시 전용 옵트인 **`obs_units_columns=18`** (`16열 is_city_state`, `17열 diplo` — `S56` 권장안 A, 기본 16열·스냅샷·해시 100% 불변) 구현.
>    - **섹션 2 (`A57` · 새 Codex 채팅창 · 병렬 2)**: `rl/` 전반 **`--obs-units-columns {16,18}`** 무손실 `16→18` 확장(`v3~v8`) + **`--rollout-temperature`** (장기 `T1` 훈련 탐험 온도 제어) + `eval_compare` 종료 프레임 제외 필터(`S56 §6`).
> 3. **`[완료 후]`**: PR 생성만 해두면 **Gemini(`H*`)** 가 원스톱으로 감사·자동 병합·`CONTRACT v0.7` 확정·`B-8`/`B-8b` 회수 및 `B-9` (`18열 유닛 + 20열 도시 + rollout-temperature`) 자동 투입까지 처리합니다.

---

## 0. Phase 42+ 공통 L1 실행 규칙 (`P1~P5`)

| # | 규칙 | 적용 대상 | 내용 |
|---|---|---|---|
| **P1** | `pytest-xdist` 병렬 기본값 | `tests/sim` / `tests/rl` | **`tests/sim tests/eval`**: 클라우드 `-n 4`, 노트북 로컬 `-n 2` *(미설치 시 1코어 폴백)*. **`tests/rl`**: **1코어(직렬) 기본**. |
| **P2** | `--pool-cache` / `--render-from` | `S*` (`sim/`) | `--pool-cache runs/pools_<난이도>.json.gz`, 표 재출력 시 `--render-from <json>`. |
| **P3** | 2단계 L1 (`@pytest.mark.slow`) | `S*` · `A*` 공통 | 작업 중 `-m "not slow"` + 관련 파일만, **제출 직전에만 전체 1회**. |
| **P4** | `deity 90/90` 공용 `session` fixture | `S*` (`tests/sim`) | `tests/sim/deity_fp.py` `deity_fp` 사용. |
| **P5** | 예상 시간·권장 `--jobs` 명시 | `PROMPTS` 공통 | 모든 본 지시에 1줄 명시. |

---

## `[59단계 · 병렬 1 · 표시 옵트인 obs_units_columns=18 (is_city_state + diplo)]` Claude (`S57`) — **새 Claude Code 채팅창 (1회 복붙)**

```text
[인수인계 프롬프트 — 새 채팅용]
1. 역할·범위: 너는 `vic666reg`의 **Claude(`S*`, 시뮬레이터·규칙·L1/L2 검증)** 담당이다. 이번 새 채팅에서는 과제 **`S57`** (`sim/env.py`·`sim/l2_runner.py`에 `S56` 권장안 A인 표시 옵트인 `obs_units_columns=18` [`16열 is_city_state`, `17열 diplo`] 추가) 1건만 수행한다.
   - 기준 `main`: `A56`(#180)·`S56`(#181)·`H64` 병합 후 최신 `main` (`git checkout main && git pull origin main`)
   - 작업 브랜치: `s57-optin-units-18col-public-diplo`
   - 전담 경로(수정 허용): `sim/`, `data/`, `tests/sim/`, `docs/submissions/S57.md`
   - 수정 금지: `rl/`, `tests/rl/`, `bridge/`, `eval/`, `tests/eval/`, `.github/`, `docs/CONTRACT_v*.md`, `AGENTS.md`
2. 절대 원칙·제약 요약:
   - 공개 정보(FoW) 엄수: **현재 시야에 보이는 유닛만** 행에 포함하며, 안개 속 유닛·비공개 외교/멸망(`_publicly_alive` 규칙 준수) 절대 누출 금지.
   - 인간 정석 비주입 · **시뮬레이터 규칙·보상·`action_mask`·`data/` 변경 0건**.
   - **표시 전용(`_NOT_STATE_CONFIG`) 100% 하위 호환**: 기본값 `obs_units_columns=16`에서는 `obs["units"]` 형상 `(24, 16)`, 스냅샷, `state_hash()`, `deity 90/90` 지문, `v0.6a~b5` 해시 모두 1바이트도 바뀌지 않아야 함 (`18`을 켜도 스냅샷과 `state_hash()`는 불변!).
3. 직전 맥락 요약:
   - `S56`(#181)에서 `B-6 k48` 128시드 `19/128 (14.8%)`을 해부하며 외국 유닛의 59%가 도시국가이고 전쟁 중 29%는 적 유닛이 아닌데도 모두 `-0.5`로 합쳐져 있음을 규명했고, `B-7` 128시드 검증(`12/128 = 9.4%`)으로 `S56 §5` 도입 기준이 충족되어 `H64`에서 `obs_units_columns=18` 채택을 확정함.
   - 현재 `A57`과 병렬로 진행하므로 `sim/env.py` 상수명(`DEFAULT_OBS_UNITS_COLUMNS = 16`, `OBS_UNITS_COLUMNS = (16, 18)`)과 키(`"obs_units_columns"`)를 기존 `obs_cities_columns`와 완전히 대칭되게 맞출 것.
4. 필독 최소 파일 목록 (저장소 전체 탐색 금지):
   - `AGENTS.md`, `docs/CONTRACT_v0.6.md`, `docs/submissions/S56.md` (§4), `docs/submissions/H64.md`
   - `sim/env.py` (`DEFAULT_OBS_CITIES_COLUMNS`, `OBS_CITIES_COLUMNS`, `_NOT_STATE_CONFIG`, `_build_units_obs` / `_city_diplo_value`), `sim/l2_runner.py`, `tests/sim/test_s50_v06b_b4_amenities.py` (또는 20열 도시 테스트)
5. 완료·제출 규칙:
   - `ruff check sim tests/sim` (0건), 신규/수정 파일 `ruff format --check`
   - 작업 중(반복): `python -m pytest -q -m "not slow" tests/sim/test_s57_units_18col.py`
   - 제출 직전(1회): `python -m pytest -n 4 tests/sim` (로컬 `-n 2`, 0 failed)
   - `docs/submissions/S57.md` 작성 후 `S57: ...` 제목으로 `main` 대상 Ready PR 생성 (**Claude 자체 Merge 금지 — Gemini(`H*`)가 감사 후 자동 병합**)

[본 지시 — S57 구현 요구사항]
- 예상 실행 시간 · 권장 `--jobs`: `tests/sim` 클라우드 `-n 4` / 노트북 `-n 2`, 약 6~9분.
1. [P0 · `sim/env.py` 표시 옵트인 `obs_units_columns` (`16` 기본, `18` 옵트인)]
   - `DEFAULT_OBS_UNITS_COLUMNS = 16`, `OBS_UNITS_COLUMNS = (16, 18)` 상수를 공개하고 `_NOT_STATE_CONFIG`에 `"obs_units_columns"`를 등록하세요(`16`/`18` 외 값 거부 `ValueError`, 스냅샷 및 `state_hash()` 미기록).
   - `obs_units_columns=18`일 때 `observation_space["units"]` 형상을 `(24, 18)`로 확장하고(앞 `0..15`열은 `16`열과 바이트 동일!):
     - **16열 (`is_city_state`)**: 도시국가 소속 유닛이면 `1.0`, 그 외(자국·야만인·주요 문명·패딩 행) `0.0`.
     - **17열 (`diplo`)**: 기존 `obs_cities_columns=20` 19열과 완전히 동일한 공개 외교 값(전쟁 중 주요 문명 `1.0`, 휴전 중 음수 `-min(1.0, truce_turns / 10.0)` 또는 도시 19열과 정확히 일치하는 식, 그 외 평화/자국/야만인/도시국가/패딩 `0.0`).
   - `load_snapshot()` 시 현재 `env.obs_units_columns` 설정이 유지되고(`obs_cities_columns`와 동일 패턴), `obs_units_columns=18`과 `obs_cities_columns=20`을 함께 켤 수 있어야 합니다.
2. [P0 · `sim/l2_runner.py` `--obs-units-columns {16,18}` 옵트인 연결]
   - 기본값 `16`에서는 기존 출력 바이트 100% 불변; `18` 지정 시 `env`에 전달(FoW 엄수).
3. [P1 · 단위·불변성·성능 테스트 (`tests/sim/test_s57_units_18col.py`)]
   - ① 기본 `16`열 바이트 불변 + `16` vs `18` 동일 시드 전 턴 `state_hash()` 및 `0..15`열 완전 일치, ② 도시국가(`col16=1, col17=0`)·전쟁 주요 문명(`col16=0, col17=1`)·휴전 주요 문명(`col16=0, col17<0`)·평화 주요 문명(`0,0`)·자국/야만인(`0,0`) 정확성, ③ FoW(안개 속 유닛 미노출, 패딩 행 `0.0`), ④ 잘못된 값 거부(`17`, `20`), ⑤ `deity_fp 90/90` 및 `v0.6a~b5` 해시 불변, ⑥ 로컬 처리량 오버헤드 1줄 보고(`off` vs `18열`).
```

---

## `[59단계 · 병렬 2 · obs_units_columns=18 무손실 이식 + --rollout-temperature + 종료 프레임 필터]` 6.3 아스트라 (`A57`) — **새 Codex 채팅창 (1회 복붙)**

```text
[인수인계 프롬프트 — 새 채팅용]
1. 역할·범위: 너는 `vic666reg`의 **6.3 아스트라(`A*`, 강화학습·PPO·평가 파이프라인)** 담당이다. 이번 새 채팅에서는 과제 **`A57`** (① `--obs-units-columns {16,18}` 무손실 `16→18` 확장 [`v3~v8`], ② PPO 옵트인 `--rollout-temperature`, ③ `eval_compare` 종료 프레임 제외 필터 [`S56 §6`]) 1건만 수행한다.
   - 기준 `main`: `A56`(#180)·`S56`(#181)·`H64` 병합 후 최신 `main` (`git checkout main && git pull origin main`)
   - 작업 브랜치: `a57-units-18col-rollout-temp-and-funnel-fix`
   - 전담 경로(수정 허용): `rl/`, `tests/rl/`, `docs/submissions/A57.md`
   - 수정 금지: `sim/`, `data/`, `tests/sim/`, `bridge/`, `eval/`, `tests/eval/`, `.github/`, `docs/CONTRACT_v*.md`, `AGENTS.md`
2. 절대 원칙·제약 요약:
   - 공개 정보(FoW) 엄수 · 인간 정석 비주입 · `worker_torch=[False]` · RTX 3050 예산(VRAM ≤ 2.5 GB, RAM ≤ 4.0 GB)
   - **`S57`과 병렬 개발 주의**: 현재 `main`의 `sim/env.py`에는 아직 `obs_units_columns`가 없으므로, `S57` 계약(`obs_units_columns in (16, 18)`, 기본 `16`, `obs["units"]` 형상 `(24, 18)`) 기준으로 `MockEnv` 및 `rl/` 전체 구현·단위 테스트를 완료하세요(실제 `sim` 호출 시 기본 `16`일 때는 `obs_units_columns` 키를 `env_config`에 넣지 않아 현재 `main` `Civ6EraEnv`와 100% 호환 유지! `18` 지정 시에만 전달).
   - **기존 7종 드라이런 SHA-256 (`F/G/H/I`, `T120 b1`, `T120 b1~b5`, `A55 T1`) 100% 불변** · **Ubuntu/Windows CI 100% 통과**.
3. 직전 맥락 요약:
   - `B-7` 128시드 검증(`H64`)에서 두 가지 핵심 원인이 규명됨: ① 훈련 롤아웃 엔트로피(`1.45 nats`, `temp=1.0`)가 120턴 장기전에서 `15%` greedy 정책을 `1~2%` 확률 탐색으로 떨어뜨려 50업데이트 동안 194판 중 단 4승만 발생시킴, ② `S56`에서 전쟁 중 59% 외국 유닛이 도시국가이고 20% 결정이 비상대 도시와 혼동되어 `obs_units_columns=18` 도입 기준 충족.
   - `S56 §6` 지적: `eval_compare`의 `T1DiagnosticsEnv`가 패배 종료 프레임에서 `self.observe(obs)`를 호출하면 방금 빼앗긴 자기 수도가 적 도시로 집계될 수 있으므로 종료 프레임 제외 필요.
4. 필독 최소 파일 목록 (저장소 전체 탐색 금지):
   - `AGENTS.md`, `docs/CONTRACT_v0.6.md`, `docs/submissions/S56.md` (§4, §6), `docs/submissions/A56.md`, `docs/submissions/H64.md`
   - `rl/obs_layout.py`, `rl/models.py` (`build_policy`, `obs_cities_columns` 16→20 확장 패턴), `rl/ppo.py` (`collect`, `update`, `restore`, `save`), `rl/sil.py`, `rl/relay.py`, `rl/run_gate.py`, `rl/eval_compare.py`, `rl/tactical_eval.py`, `rl/mock_env.py`
5. 완료·제출 규칙:
   - `ruff check rl tests/rl` · `ruff format --check rl tests/rl` (위반 0건)
   - 작업 중(반복): `python -m pytest -q -m "not slow" tests/rl/test_a57_units18_and_rollout_temp.py tests/rl/test_a56_t1_eval_funnel_and_ratio.py`
   - 제출 직전(1회): `python -m pytest -q -m "not slow" tests/rl` (직렬, 0 failed)
   - `docs/submissions/A57.md` 작성 후 `A57: ...` 제목으로 `main` 대상 Ready PR 생성 (**아스트라 자체 Merge 금지 — Gemini(`H*`)가 감사 후 자동 병합**)

[본 지시 — A57 구현 요구사항]
- 예상 실행 시간 · 권장 `--jobs`: 신규 테스트 약 20~40초, `pytest -q -m "not slow" tests/rl` 직렬 약 4~6분.
1. [P0 · `--obs-units-columns {16,18}` 무손실 `16→18` 확장 (`A50` `obs_cities_columns` 16→20 패턴과 완전 대칭)]
   - `rl/obs_layout.py`: `OBS_UNITS_COLUMNS = (16, 18)`, `validate_units_columns()` 추가.
   - `rl/models.py`: `v3~v8`에 `obs_units_columns=16` 지원(`18`은 `v3` 이상 필수, `v1/v2` 거부). `restore(..., weights_only=True)` 시 `16열` 체크포인트를 `18열` 모델로 **0-패딩 무손실 확장**(`units.0.weight` 및 `critic.units.0.weight` 끝 2열 0 초기화 → `0`으로 채운 16~17열 입력 시 logits·value 차이 정확히 `0.0` 검증!). `obs_units_columns=18`과 `obs_cities_columns=20` 동시 활성화 지원.
   - `rl/mock_env.py`: `obs_units_columns` 지원(`(24, 18)` 생성)으로 `S57` 병합 전에도 E2E 학습·SIL·평가 테스트 가능하게 구현.
   - `rl/ppo.py`, `rl/sil.py`, `rl/relay.py`, `rl/run_gate.py`, `rl/eval_compare.py`, `rl/tactical_eval.py`: `--obs-units-columns {16,18}` (기본 `16`, `16`일 때는 `env_config` 및 드라이런 CLI에서 생략해 기존 `sim`·드라이런 100% 하위 호환!) 및 체크포인트 메타데이터 `obs_units_columns` 저장/복원/불일치 거부 구현.
2. [P0 · PPO 옵트인 `--rollout-temperature` (기본 `1.0`, 허용 `(0.1, 2.0]`)]
   - `rl/ppo.py` (및 `rl/run_gate.py` 패스스루): `--rollout-temperature` (기본 `1.0`, 미지정 시 드라이런·수치 100% 불변)를 추가하세요.
   - 수학적 정합성 엄수: `collect()`와 `update()` 양쪽 모두 `Categorical(logits=logits / rollout_temperature)`을 일관 적용해 on-policy importance ratio `exp(log_prob_new - log_prob_old)`가 `1.0`으로 정확히 일치하고(편향 0!), `--resume` 시 `rollout_temperature` 불일치는 거부하며 `train.jsonl`에 기록하세요.
   - `SIL` 손실 계산에서도 저장된 `rollout_temperature` 기준 분포와 정합되게 유지하세요.
3. [P0 · `rl/eval_compare.py` 종료 프레임 제외 (`S56 §6` 반영)]
   - `T1DiagnosticsEnv.step()`에서 `if not (term or trunc): self.observe(obs)`로 변경해 패배 종료 화면의 빼앗긴 자기 수도가 `enemy_city_sighted`로 오집계되지 않도록 수정하고 단위 테스트로 검증하세요.
4. [P1 · 단위·통합 테스트 (`tests/rl/test_a57_units18_and_rollout_temp.py`)]
   - ① `16→18` 무손실 0-패딩(실제 `v8` 모델 + `20열` 도시 동시 확장 포함 `max_abs_diff == 0.0`), ② `MockEnv` 18열 + 20열 PPO+SIL 학습·저장·복원·메모리 확인, ③ `--rollout-temperature 0.5`에서 `update()` 첫 스텝 `approx_kl == 0.0` 정합성·엔트로피 감소·범위/재개 불일치 거부, ④ 종료 프레임 적 도시 미집계 검증, ⑤ 기존 7종 드라이런 SHA-256 불변 + Ubuntu/Windows CI 통과 확인.
```
