# 35단계 작업 프롬프트 (docs/PROMPTS_PHASE35.md)

> **실행 순서 안내**:
> 1. **`[선행 · 사용자 수동 병합]`**: GitHub에서 **`H37` PR (Gemini)** 을 검토 후 `main`에 병합합니다(`A32` #102 · `S33` #103 · `H36` #104는 이미 `main` `3c96f76`에 병합 완료).
> 2. **`[35단계 · 2-AI 새 채팅창 병렬 전달 · AGENTS.md §4.5]`**:
>    - **섹션 1 · 6.3 아스트라 (`A33` · 새 Codex 채팅창 · P0 최우선)**: **`--no-bootstrap-on-truncation` 릴레이 타임아웃 크리틱 팽창 차단 + `rl/rewards.py` PBRS 타임아웃 보너스 버그 수정 + 옵트인 `--entropy-coef` + `rollout_v_timeout_end` 계측** (`k8` `FORTIFY 51.5%` 수동화 최종 해소!)
>    - **섹션 2 · Claude (`S34` · 새 Claude Code 채팅창 · P1 병렬)**: **`sim/l2_runner.py`·`sim/replay_inspector.py` `v0.4` 옵트인 CLI 개방 + 읽기 전용 `Gate-H (king · 고대 성벽)` 사전 해부**
> 3. **`[RTX 3050 GPU]`**: `A33` PR 병합 직후 **25차 `GPU-23` (`--no-bootstrap-on-truncation --entropy-coef 0.005 --sil-eviction episode_uniform --steps 512`)** 를 실행합니다(실행 전 `ollama ps` / `eval.local_llm_draft status`로 VRAM 점유 0 확인!).

---

## `[35단계 · 최우선 1]` 6.3 아스트라 (`A33`) 프롬프트 — **새 Codex 채팅창 전용!**

```text
[인수인계 프롬프트 — 새 Codex 채팅용 · A33]
- 역할·범위: 너는 `vic666reg` 프로젝트의 **6.3 아스트라(`A*`, 강화학습·PPO·평가 파이프라인)** 담당이다. 이번 새 채팅에서는 과제 **`A33`** 1건만 수행한다.
  - 기준 `main`: `PR #102 (A32)`, `PR #103 (S33)`, `PR #104 (H36)`, `H37` PR 병합 후 최신 `main`
  - 작업 브랜치: `a33-timeout-bootstrap-shaping-and-entropy` (최신 `main`에서 분기)
  - 전담 경로(수정 허용): `rl/`, `tests/rl/`, `docs/submissions/A33.md`
  - 수정 금지: `sim/`, `data/`, `tests/sim/` (Claude `S34` 병렬 작업 중!), `bridge/`, `eval/`, `tests/eval/`, `docs/CONTRACT_v*.md`
- 절대 원칙·제약:
  - 공개 정보 원칙(Zero Information Leakage) 및 인간 정석 비주입(Anti-Bias) 엄수 (`FORTIFY`/`PASS`를 규칙·보상으로 금지하지 않음 — 순수하게 16턴 타임아웃 실패를 `0.0`으로 올바르게 평가!)
  - `worker_torch=[False]`, RTX 3050 Laptop 4GB 예산 준수(VRAM ≤ 2.5 GB, CPU RAM ≤ 4.0 GB)
  - 모든 신규/확장 CLI는 옵트인(기본값 미지정 시 기존 동작 · `bootstrap=True` 셰이핑 · Gate-F~I 기본 드라이런 SHA-256 4종 100% 불변!)
- 직전 맥락 요약 (과거 채팅 이력 불필요):
  - `PR #102 (A32)`의 `episode_uniform`과 `PR #100 (A31)`의 `32 MB`는 24차 `GPU-22`에서 완벽히 동작함(`sil_ep_len 64/64`, `sil_min_score 0.464`, `sil_pending_dropped_steps 40,973→17`, `sil_pass_frac 21.8%→15.3%`).
  - 그럼에도 `24차`가 `best=0.250`에 그치고 `when_move_only`에서 `FORTIFY 49.4~51.5% + PASS 9.8~23.6%`로 수동화된 진짜 원인을 `H37` RTX 3050 배치 실측으로 100% 확정:
    1. **`bootstrap_on_truncation = True` (`rl/ppo.py:857`)**: `k8`의 88%를 차지하는 16턴 타임아웃(`trunc=True, term=False, r=0`)에서 `next_v = V(s_final) ≈ +0.44`로 부트스트랩되어 타임아웃 페널티가 0이 되고, 크리틱이 `V_loss = +0.42~+0.50`, `V_to_end = +0.41~+0.45`로 영구 팽창(`u=5`에서 `V_loss +0.500 > V_win +0.491` 역전!).
    2. **`rl/rewards.py:80` 숨은 PBRS 함정**: `done[i] and not bootstrap[i]`일 때 무조건 `future = 0.0`으로 놓아, `--no-bootstrap-on-truncation` 사용 시 `HP=200` 무피해 타임아웃 마지막 스텝에 `+0.05` 공짜 보너스가 지급되는 버그 발견!
    3. **`--init-weights` 웜스타트 엔트로피 리셋 (`rl/ppo.py:88-89`)**: `agent.iteration=0`으로 `entropy_coef=0.020`이 재급등해 `u=1` KL-stop(`0.02117`) 및 `H=1.402` (`greedy 34.4%` vs `stoch 12.5%`)로 정책 붕괴.
- 필독 최소 파일 (저장소 전체 탐색 금지):
  - `AGENTS.md`
  - `docs/submissions/H37.md`, `docs/submissions/A32.md`
  - `rl/rewards.py`, `rl/ppo.py`, `rl/run_gate.py`, `rl/log_summary.py`
- 완료·제출 규칙:
  - `ruff check rl tests/rl` (0건), `ruff format --check rl tests/rl`, `pytest -q tests/rl tests/eval` (0 failed)
  - `docs/submissions/A33.md` 작성 후 `A33: ...` 제목으로 `main` 대상 Ready PR 생성 (**Merge 금지** — 사용자 최종 검토·병합)

---

[본 지시 — A33: 릴레이 타임아웃 크리틱 팽창 해소(`--no-bootstrap-on-truncation` + PBRS 타임아웃 버그 수정) + 옵트인 `--entropy-coef` + `V_timeout_end` 계측]

1. [P0 · `rl/rewards.py:64-87` PBRS 타임아웃 보너스 버그 수정 (기존 `bootstrap=True` 100% 불변!)]
   - `shaping_rewards(obs, next_obs, infos, done, bootstrap, gamma, coef, terminated=None)`에 선택적 `terminated=None` 인자를 추가하세요(`terminated=None`일 때는 기존 호출자 하위 호환으로 `done`과 동일 처리, `rl/ppo.py:391`에서는 `terminated=term`을 명시 전달!).
   - **`done[i]`일 때 `future` 계산 규칙**:
     - 실제 게임 종료(`terminated[i] == True`, 즉 정복/패배): `future = 0.0` (기존과 동일).
     - 타임아웃 절단(`done[i] and not terminated[i]`, 즉 `trunc & ~term` — `bootstrap`이 `True`든 `False`든 무관!): **`future = known_capital_hp(info["final_obs"])`** (`None`이면 해당 스텝 shaping `0.0` skip!).
   - **단위 테스트 증명**: `bootstrap=False, gamma=1.0, coef=0.05`에서 ① `HP 200→200` 타임아웃(`trunc=True, term=False`) 누적 shaping = **`0.0`** (`+0.05` 공짜 보너스 0!), ② `HP 200→20` 타임아웃 누적 shaping = **`+0.045`**, ③ `HP 200→0` 정복(`term=True`) 누적 shaping = **`+0.050`**, ④ `bootstrap=True` 기존 결과와 100% 동일함을 증명하세요!

2. [P0 · `rl/run_gate.py` `--bootstrap-on-truncation / --no-bootstrap-on-truncation` 전달 및 `--resume` 검증]
   - `rl/ppo.py`에는 이미 `--bootstrap-on-truncation / --no-bootstrap-on-truncation` (`BooleanOptionalAction`)이 구현되어 있습니다.
   - `rl/run_gate.py`에도 동일한 옵트인 플래그(`default=None` — 미지정 시 기존 프리셋·Gate-F~I 기본 드라이런 SHA-256 4종 100% 불변!)를 추가해 PPO 단계에만 전달하세요.
   - `rl/ppo.py` 및 `rl/run_gate.py`의 `--resume` 시 `train.jsonl` 마지막 행의 `bootstrap_on_truncation`과 CLI 요청값이 불일치하면 `ValueError`로 차단하세요(구형 로그는 기존 기본 규칙으로 해석).

3. [P0 · `rl/ppo.py` · `rl/run_gate.py` 옵트인 `--entropy-coef <float>`]
   - `rl/ppo.py:train()`과 CLI, `rl/run_gate.py`에 `entropy_coef: float | None = None` (`>= 0`, 유한 실수 검증)을 추가하세요.
   - `entropy_coef is None`(기본값)이면 기존 `entropy_schedule(progress)`와 Gate-F~I 기본 드라이런 SHA-256이 100% 불변입니다.
   - `entropy_coef`가 지정되면 해당 고정값(예: `0.005`)을 `agent.update(...)`에 사용하고 `train.jsonl`·`latest.pt`에 `entropy_coef_override`(또는 동등한 메타)를 남겨 `--resume` 시 불일치를 차단하세요.

4. [P1 · 크리틱 팽창 실시간 감시 계측 (`rl/ppo.py` · `rl/log_summary.py`)]
   - `agent.collect()`에서 롤아웃 전체 `value` 평균(`rollout_v_mean`)과 타임아웃 절단(`trunc & ~term`) 직전 스텝의 `value` 평균(`rollout_v_timeout_end`, 해당 업데이트에 타임아웃이 없으면 `None`)을 집계해 `train.jsonl`과 `rl.log_summary`에 기록·표시하세요(구형 로그에 키가 없으면 요약 행 생략).
   - **Mock 단위 테스트 증명**: 짧은 타임아웃 환경에서 `bootstrap_on_truncation=True` 대비 `bootstrap_on_truncation=False`가 `rollout_v_timeout_end`를 `0` 근처로 훨씬 빠르게 수렴시킴을 확인하세요.

5. L1 검증 및 제출 (`docs/submissions/A33.md`)
   - 신규 `tests/rl/test_a33_timeout_bootstrap_shaping_and_entropy.py`로 1~4항 전체 + Gate-F~I 기본 드라이런 SHA-256 4종 불변 + Mock 6워커×2환경(`--steps 512 --no-bootstrap-on-truncation --entropy-coef 0.005 --sil-eviction episode_uniform`) 메모리 실측(`worker_torch=[False]`, RAM ≤ 4.0 GB, VRAM ≤ 2.5 GB) 검증.
   - **25차 `GPU-23` Windows CMD (`--no-bootstrap-on-truncation --entropy-coef 0.005 --sil-eviction episode_uniform --sil-max-per-episode 64 --steps 512`, `runs\g20_s128_v32_k8_v2_s128_n14_cap\best_ppo.pt` 승계, `--dry-run` 검증 완료!)** 를 `docs/submissions/A33.md`에 수록하고 `A33: ...` 제목으로 Ready PR을 열어 주세요.
```

---

## `[35단계 · 병렬 2]` Claude (`S34`) 프롬프트 — **새 Claude Code 채팅창 전용!**

```text
[인수인계 프롬프트 — 새 Claude 채팅용 · S34]
- 역할·범위: 너는 `vic666reg` 프로젝트의 **Claude(`S*`, 시뮬레이터·규칙·L1 검증)** 담당이다. 이번 새 채팅에서는 과제 **`S34`** 1건만 수행한다.
  - 기준 `main`: `PR #102 (A32)`, `PR #103 (S33)`, `PR #104 (H36)`, `H37` PR 병합 후 최신 `main`
  - 작업 브랜치: `s34-v04-cli-layouts-and-king-gate-h-anatomy` (최신 `main`에서 분기)
  - 전담 경로(수정 허용): `sim/`, `tests/sim/`, `docs/submissions/S34.md`
  - 수정 금지: `rl/`, `tests/rl/` (6.3 아스트라 `A33` 병렬 작업 중!), `data/`, `bridge/`, `eval/`, `tests/eval/`, `docs/CONTRACT_v*.md`
- 절대 원칙·제약:
  - 공개 정보 원칙(Zero Information Leakage) 및 인간 정석 비주입(Anti-Bias) 엄수
  - **`sim/env.py` 규칙·보상·마스크·`state_hash()`·`deity 90/90` legacy 60건 및 `v0.4` 기본 번들 3종 지문 100% 불변!**
  - `sim/l2_runner.py`·`sim/replay_inspector.py` CLI의 기본 레이아웃은 `"legacy"` 유지(기존 L2/전략 카드 연속성 100% 보호) + 옵트인 플래그만 개방!
- 직전 맥락 요약 (과거 채팅 이력 불필요):
  - `PR #103 (S33)`으로 `CONTRACT v0.4` 관측 번들(`nearest_14_10 + cap_reserve_1`) 기본값 승격 완료(`docs/CONTRACT_v0.4.md` 확정).
  - `S33 §6.3`에서 `sim/l2_runner.py`·`sim/replay_inspector.py` CLI는 L2 연속성을 위해 `"legacy"`를 고정했으나 `v0.4` 번들 검사를 위한 옵트인 CLI 개방이 후속 과제로 남음.
  - `Gate-G (prince)` 돌파(`A33` + 25차 `GPU-23`) 직후 바로 진입할 다음 관문은 **`Gate-H (king · T35 고대 성벽 ON · 공성추/투석기)`** 이므로, `S32`처럼 사전에 `king` 릴레이 구간을 읽기 전용으로 해부해 두면 시행착오를 줄일 수 있음.
- 필독 최소 파일 (저장소 전체 탐색 금지):
  - `AGENTS.md`
  - `docs/CONTRACT_v0.4.md`, `docs/submissions/S32.md`, `docs/submissions/S33.md`
  - `sim/l2_runner.py`, `sim/replay_inspector.py`, `sim/siege_anatomy.py`, `sim/snapshot_pool.py`
- 완료·제출 규칙:
  - `ruff check` (수정·신규 파일 0건) + `pytest -q tests/sim tests/eval` 100% 통과(0 failed)
  - `docs/submissions/S34.md` 작성 후 `S34: ...` 제목으로 `main` 대상 Ready PR 생성 (**Merge 금지** — 사용자 최종 검토·병합)

---

[본 지시 — S34: `l2_runner`/`replay_inspector` `v0.4` 옵트인 CLI 개방 + 읽기 전용 `Gate-H (king)` 사전 해부]

1. [P1 · `sim/l2_runner.py` · `sim/replay_inspector.py` 옵트인 레이아웃 CLI 개방]
   - 두 CLI(`main`)에 `--obs-units-layout` (`choices=OBS_UNITS_LAYOUTS`, `default="legacy"`) 및 `--obs-cities-layout` (`choices=OBS_CITIES_LAYOUTS`, `default="legacy"`) 옵트인 인자를 추가하세요.
   - 인자 미지정 시 종전과 100% 바이트 동일한 `"legacy"` 출력을 유지하고, `--obs-units-layout nearest_14_10 --obs-cities-layout cap_reserve_1` 지정 시 `v0.4` 번들 환경으로 실행되며 출력 JSON(금지 키 0건 유지!)에 선택된 레이아웃이 정상 반영됨을 단위 테스트로 고정하세요.

2. [P1 · 읽기 전용 `Gate-H (king · 고대 성벽)` 사전 해부 (`sim/siege_anatomy.py` 확장)]
   - `sim/env.py` 규칙은 **단 1줄도 수정하지 말고**, `v0.4` 기본 번들(`nearest_14_10 + cap_reserve_1`)과 `"legacy"` 기준에서 **`difficulty="king"`** (`T35` 고대 성벽 ON, AI 전투력 `+1`, 생산/골드 `×1.2`) 중세 릴레이 시작점(`k1`, `k2`, `k4`, `k8`, `assembly`, `contact`)의 물리를 읽기 전용으로 계측하세요:
     - 각 구간별 AI 수도 `wall_hp > 0` (고대 성벽) 유병률, 플레이어 공성추(`BATTERING_RAM`)·공성 원거리(`CATAPULT`/`TREBUCHET`) 보유율 및 거리,
     - `random` / `eps50` / `conquest` 정책의 턴 한도 내 정복률(`burst` vs `sustained`)과 `prince (Gate-G)` 대비 난이도 절벽 위치(`k4→k8→assembly→contact` 중 어디가 병목인지),
     - `king` 성공 에피소드의 스텝 길이 분포(중앙값·90%·최대) 및 `SIL PENDING_BYTES 32 MB` / `max_per_episode = 64` 충분성 평가,
     - `v0.4` 번들(`nearest_14_10 + cap_reserve_1`)의 적 수비 유닛·적 수도 가시성 개선 폭(`legacy` 대비 절단 감소율).
   - 결과를 재현 가능한 읽기 전용 함수·CLI와 `tests/sim/test_s34_v04_cli_and_king_anatomy.py` 스모크/불변 테스트로 고정하고, `docs/submissions/S34.md`에 `Gate-H (king)` 실행 권고(권장 `relay_max_turns`·풀 혼합·병목 주의점)를 정리해 제출해 주세요.
```
