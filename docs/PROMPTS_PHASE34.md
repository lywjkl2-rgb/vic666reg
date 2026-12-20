# 34단계 작업 프롬프트 (docs/PROMPTS_PHASE34.md)

> **실행 순서 안내**:
> 1. **`[선행 · 사용자 수동 병합]`**: GitHub에서 **PR #98 (`S32` · Claude)**, **PR #100 (`A31` · 6.3 아스트라)**, **`H35` (신규 PR · Gemini)** 세 건을 병합합니다.
>    - *(예고)* PR #98과 PR #100이 함께 병합되면 `tests/sim/test_s32_assembly_contact_and_v04_audit.py::test_v04_config_probe_reports_todays_behaviour` **1건이 의도대로 반전(`False → True`)** 하며, 아래 **섹션 2 `S33`** 이 즉시 갱신합니다.
> 2. **`[34단계 · 2-AI 새 채팅창 병렬 전달 · AGENTS.md §4.5]`**:
>    - **섹션 1 · 6.3 아스트라 (`A32` · 새 Codex 채팅창)**: **`SILBuffer` min-heap 꼬리 절단 버그 수정(`episode_uniform`) + `sil_ep_len/pass_frac` 계측 + `rl/relay.py` `"legacy"` 명시 고정** (24차 `k8` 본 돌파의 핵심 열쇠!)
>    - **섹션 2 · Claude (`S33` · 새 Claude Code 채팅창)**: **`CONTRACT v0.4` 번들(`nearest_14_10 + cap_reserve_1`) 기본값 승격 2단계 완료!**
> 3. **`[RTX 3050 GPU]`**: **`A32` PR 병합 직후 24차(`--sil-eviction episode_uniform --steps 512`, `PENDING_BYTES 32 MB`)** 를 바로 실행합니다!

---

## `[34단계 · 최우선 1]` 6.3 아스트라 (`A32`) 프롬프트 — **새 Codex 채팅창 전용!**

```text
[인수인계 프롬프트 — 새 Codex 채팅용 · A32]
- 역할·범위: 너는 `vic666reg` 프로젝트의 **6.3 아스트라(`A*`, 강화학습·PPO·평가 파이프라인)** 담당이다. 이번 새 채팅에서는 과제 **`A32`** 1건만 수행한다.
  - 기준 `main`: PR #98(`S32`), PR #100(`A31`), `H35` PR 병합 완료 후 최신 `main`
  - 작업 브랜치: `a32-sil-episode-uniform-and-relay-pin` (최신 `main`에서 분기)
  - 전담 경로(수정 허용): `rl/`, `tests/rl/`, `docs/submissions/A32.md`
  - 수정 금지: `sim/`, `data/`, `tests/sim/` (Claude `S33` `v0.4` 기본값 전환 병렬 작업 중!), `bridge/`, `eval/`, `tests/eval/`, `docs/CONTRACT_v*.md`
- 절대 원칙·제약:
  - 공개 정보 원칙(Zero Information Leakage) 및 인간 정석 비주입(Anti-Bias) 엄수
  - `worker_torch=[False]`, RTX 3050 Laptop 4GB 예산 준수(VRAM ≤ 2.5 GB, CPU RAM ≤ 4.0 GB)
  - 기본값(`--sil-eviction score`)·Gate-F~I 기본 드라이런 SHA-256·구형 체크포인트·`VICSIL3!` `sil.bin` 로드 100% 하위 호환
- 직전 맥락 요약 (과거 채팅 이력 불필요):
  - `PR #100 (A31)`: `with_layout`/`with_layouts` `"legacy"` 명시 전달(`legacy_agent_pinned=True`) + `SIL PENDING_BYTES 16→32 MB` 완료(`802 passed`).
  - **`H35` `sil.bin` 바이트 해부로 결정적 버그 확정**:
    - 23차(`steps=1024, 16 MB`)가 `best=0.250→0.094`, `sil_loss 0.37→0.899`, `drops=40,973`으로 무너진 진짜 이유는 `rl/sil.py:117-129` `SILBuffer._insert()`의 **전이 단위 `min-score` 힙**이었음!
    - `22차(4 MB)`와 `23차(16 MB)` 모두 `sil.bin`의 `pool 0(k8)`에 **최대 `30~33`스텝(`score>=0.968`)**, `23차 pool 1(k4)`에 **최대 `20`스텝**만 남고 앞 `300+`스텝은 완료 직후 100% 퇴출됨! 그 꼬리의 **`36.6%`가 `A_PASS(21.8%)`+`A_FORTIFY(14.8%)`** 여서 정책이 `22차 best(PASS 15.3%, k8=11/32)` → `22차 latest(PASS 43.9%+FORTIFY 9.5%)` / `23차 best(FORTIFY 33.0%+PASS 13.9%)`로 수동화 붕괴!
- 필독 최소 파일 (저장소 전체 탐색 금지):
  - `AGENTS.md` (협업·PR·검증 규칙)
  - `docs/submissions/A31.md`, `docs/submissions/H35.md`
  - `rl/sil.py`, `rl/ppo.py`, `rl/run_gate.py`, `rl/log_summary.py`, `rl/relay.py` (`env_config`)
- 완료·제출 규칙:
  - `ruff check rl tests/rl` (0건), `ruff format --check rl tests/rl`, `pytest -q tests/rl tests/eval` (참고: `tests/sim`의 `test_s32::test_v04_config_probe` 1건은 `S33`이 병렬 갱신)
  - `docs/submissions/A32.md` 작성 후 `A32: ...` 제목으로 `main` 대상 Ready PR 생성 (**Merge 금지** — 사용자 최종 검토·병합)

---

[본 지시 — A32: `SILBuffer` min-heap 꼬리 절단 버그 수정(`--sil-eviction episode_uniform`) + `sil` 타임라인 계측 + `rl/relay.py` `"legacy"` 명시 고정]

1. [P0 · `rl/sil.py` 옵트인 `eviction="episode_uniform"` (기본값 `"score"` 하위 호환!)]
   - `SILBuffer.__init__`에 `eviction: str = "score"` (`"score" | "episode_uniform"`) 및 `max_per_episode: int = 64` 인자를 추가하세요(`eviction="score"`는 기존 동작·`sil.bin`·테스트 100% 불변!).
   - **`eviction="episode_uniform"` 동작 설계**:
     - 승리 에피소드(길이 $L$)가 끝나면 **전체 타임라인 `[0 .. L-1]`에서 균등 간격으로 최대 `max_per_episode`개 스텝**(시작 스텝 `0`과 마지막 종료 스텝 `L-1` 반드시 포함!)을 선별해 저장합니다(`REPLAY_BYTES = 13 MB`, `capacity = 8192` 예산 유지! 풀당 ~`3,650 / 64 ≈ 57`개 고유 에피소드가 0~100% 전 구간을 균등 커버!).
     - 용량(`REPLAY_BYTES` / `capacity`) 초과 시 `score` 최저 전이를 버리는 대신, **가장 큰 풀에서 가장 오래된 완료 에피소드(최소 `episode_id`) 전체**를 FIFO로 퇴출합니다(`max_per_seed` 최신 에피소드 제한은 기존과 동일 적용).
     - `VICSIL3!` 직렬화 형식(`seed`, `episode_id`, `score`)을 **그대로 유지**해 기존 `sil.bin`과 상호 로드 호환을 지키세요(`--resume` 시 `train.jsonl`·체크포인트의 `sil_eviction` 일치 검사).
   - **테스트 증명**: `k8` 350스텝 성공 에피소드 150판을 연속 삽입했을 때, `"score"`는 `ep_len_max <= 35`·`min_score >= 0.96`으로 앞 90%가 사라지는 반면 **`"episode_uniform"`은 초기(0~33%)·중기(33~67%)·후기(67~100%) 스텝이 모두 ~33%씩 균등 보존되고 `sil_min_score < 0.75`·고유 에피소드 수 `>= 45`임을 단위 테스트로 증명**하세요!

2. [P0 · `SIL` 타임라인·수동 행동 착시 방지 계측 (`rl/sil.py` · `rl/ppo.py` · `rl/log_summary.py`)]
   - `SILBuffer`에 읽기 전용 통계 프로퍼티/메서드(`stats()` 등)를 추가해 `train.jsonl`과 `rl.log_summary`에 아래 4개 지표를 기록하세요(구형 로그에 키가 없으면 요약 행 생략):
     - `sil_ep_len_median`, `sil_ep_len_max` (버퍼 내 `(pool, seed, episode)`별 보존 스텝 수 분포)
     - `sil_min_score` (최저 보존 할인 수익률 — 초기 스텝 생존 여부 즉시 확인!)
     - `sil_pass_frac` (버퍼 내 `action == 0` 비율 — 수동화 독성 즉시 경보!)

3. [P1 · `rl/relay.py` `env_config` `"legacy"` 명시 고정 (`S32 §3.5` 재현성 보호)]
   - Claude `S33`이 `sim/env.py` 기본값을 `v0.4` 번들로 승격하더라도 `rl.relay` 풀 재생성 결과가 조용히 바뀌지 않도록, `rl/relay.py:env_config()`가 `Civ6EraEnv`용 기본 설정에 `"obs_units_layout": "legacy", "obs_cities_layout": "legacy"`를 명시 포함하게 하세요(선택적 레이아웃 인자 허용). 기존 `tests/rl`의 `env_config` 키 단정이 있다면 `🔄 의도된 변경`으로 갱신하세요.

4. [P1 · `rl/ppo.py` · `rl/run_gate.py` `--sil-eviction {score,episode_uniform}` 및 `--sil-max-per-episode <int>`]
   - 기본값 미지정 시 기존 프리셋·Gate-F~I 기본 드라이런 SHA-256 100% 불변!
   - `rl/run_gate.py`에서 PPO 단계에만 전달하고 `--resume` 시 `sil_eviction` 불일치를 차단하세요.

5. L1 검증 및 제출 (`docs/submissions/A32.md`)
   - 신규 `tests/rl/test_a32_sil_episode_uniform_and_relay_pin.py`로 1~4항 전체 + Mock 6워커×2환경(`--steps 512 --sil-eviction episode_uniform`) 메모리 실측(`worker_torch=[False]`, RAM ≤ 4.0 GB, VRAM ≤ 2.5 GB) 검증.
   - **`A32` 적용 후 24차 `k8 → assembly → contact` Windows CMD 명령(`--sil-eviction episode_uniform --steps 512 --obs-units-layout nearest_14_10 --obs-cities-layout cap_reserve_1 --sil-coef 0.05 --lr 3e-5 --lr-max 5e-5 --eval-policy greedy`, `22차 k8 best_ppo.pt` 또는 `k4` 승계, `--dry-run` 검증 완료!)** 을 `docs/submissions/A32.md`에 수록하고 `A32: ...` 제목으로 Ready PR을 열어 주세요.
```

---

## `[34단계 · 병렬 2]` Claude (`S33`) 프롬프트 — **새 Claude Code 채팅창 전용!**

```text
[인수인계 프롬프트 — 새 Claude 채팅용 · S33]
- 역할·범위: 너는 `vic666reg` 프로젝트의 **Claude(`S*`, 시뮬레이터·규칙·L1 검증)** 담당이다. 이번 새 채팅에서는 과제 **`S33`** 1건만 수행한다.
  - 기준 `main`: PR #98(`S32`), PR #100(`A31`), `H35` PR 병합 완료 후 최신 `main`
  - 작업 브랜치: `s33-promote-v04-default-bundle` (최신 `main`에서 분기)
  - 전담 경로(수정 허용): `sim/`, `tests/sim/`, `docs/submissions/S33.md`
  - 수정 금지: `rl/`, `tests/rl/` (6.3 아스트라 `A32` 병렬 작업 중!), `data/`, `bridge/`, `eval/`, `tests/eval/`, `docs/CONTRACT_v*.md`
- 절대 원칙·제약:
  - 공개 정보 원칙(Zero Information Leakage) 및 인간 정석 비주입(Anti-Bias) 엄수
  - **`state_hash()`·스냅샷 풀·기존 `"legacy"` 명시 지문 3종(`522adbe5…`·`4c70e435…`·`8df6b35e…`) 100% 보존!**
  - 기본값 전환은 **규칙/보상/마스크 변경 0건** — 오직 `obs_units_layout`/`obs_cities_layout` 기본값 2곳만 `("nearest_14_10", "cap_reserve_1")`로 승격!
- 직전 맥락 요약 (과거 채팅 이력 불필요):
  - `PR #98 (S32)`: `v0.4` 기본값 승격 영향 감사 완료 — 모의 전환 시 실패 93건 중 60건은 지문 헬퍼 4곳, 7건은 "기본=legacy/키 없음" 단정, 9건은 비교 기준 env, 14건은 과거 진단 수치, 1건은 `test_s32::test_v04_config_probe`, 2건은 `tests/rl`이었음.
  - `PR #100 (A31)`: `rl/obs_layout.py` `with_layout`/`with_layouts` `"legacy"` 명시 전달 완료(`legacy_agent_pinned=True` 달성! 따라서 PR #98+#100 병합 직후 `test_s32::test_v04_config_probe_reports_todays_behaviour` 1건이 예상대로 반전 상태임).
  - `22차 RTX 3050`: `v0.4` 번들(`nearest_14_10 + cap_reserve_1`)이 `k1 0.781 · k2 0.719 · k4 10회 · k8 0.3125`로 전 단계 우위 입증 완료! (`S31` 30시드 `Fisher p=1.000`, 다도시 5~7 탈락 0건).
- 필독 최소 파일 (저장소 전체 탐색 금지):
  - `AGENTS.md` (협업·PR·검증 규칙)
  - `docs/submissions/S32.md` (§3.2~§3.5), `docs/submissions/A31.md`, `docs/submissions/H35.md`
  - `sim/env.py` (`OBS_UNITS_LAYOUTS`, `OBS_CITIES_LAYOUTS`, `__init__`), `sim/obs_audit.py` (`stage_fingerprint`, `baseline_scores`, `v04_config_probe`), `sim/l2_runner.py`, `sim/replay_inspector.py`, `sim/benchmark.py`
- 완료·제출 규칙:
  - `ruff check` (수정 파일 0건) + `pytest tests/sim tests/eval tests/rl` 전체 100% 통과(`0 failed`!) 확인
  - `docs/submissions/S33.md` 작성 후 `S33: ...` 제목으로 `main` 대상 PR 생성 (**Merge 금지** — 사용자 최종 검토·병합)

---

[본 지시 — S33: `CONTRACT v0.4` 번들(`nearest_14_10 + cap_reserve_1`) 기본값 승격 2단계 완료 (`S32 §3.3~§3.5` · 안 B 명시 보관)]

1. [P0 · `sim/env.py` 기본값 승격 + 안 B(항상 명시 보관)]
   - `sim/env.py`의 기본값을 `obs_units_layout = "nearest_14_10"`, `obs_cities_layout = "cap_reserve_1"`로 승격하세요(주석·독스트링도 갱신).
   - **`S32 §3.3` 권장 B 채택**: 두 키를 **항상 `env.config`에 명시 보관**하세요(`_NOT_STATE_CONFIG`로 스냅샷과 `state_hash()`에서는 계속 제외 → 기존 스냅샷 풀·`state_hash()` 100% 바이트 불변!).
   - 명시적으로 `"legacy"`를 전달하는 모든 호출자(`A31` 이후 모든 구형 체크포인트·평가 경로 포함)는 종전과 100% 바이트 동일한 `"legacy"` 관측을 받아야 합니다.

2. [P0 · `S32 §3.4` 체크리스트 전수 갱신 (기존 20개 legacy 지문 100% 보존 + 신규 번들 기본 지문 고정)]
   - `sim/obs_audit.py`의 `stage_fingerprint`·`baseline_scores`가 `obs_cities_layout`까지 항상 명시 전달하도록 수정(기본값 `"legacy"` 유지로 과거 감사 재현성 보호!).
   - `sim/l2_runner.py`, `sim/replay_inspector.py`, `sim/benchmark.py`에 L2 연속성 보호용 `"legacy"` 명시를 적용하세요(보고서에 변경 위치 기록 — 향후 `H*`가 원하면 옵션 개방).
   - `tests/sim/test_s16_medieval_walls_v035._stage_digest` 및 `test_s13`/`s14`/`s15` 자체 헬퍼 **4곳**에 `"legacy"`를 명시해 기존 `DEITY_FINGERPRINTS` 3종(`522adbe5…`·`4c70e435…`·`8df6b35e…`, 20개 파일 × 3단계 = 60건)을 보존하세요.
   - `S32 §3.4`의 비교 기준 env(9건), 과거 진단 수치 고정 env(14건), 기본=legacy 단정(7건 + `test_s32::test_v04_config_probe_reports_todays_behaviour` `legacy_agent_pinned == True` 반전!)을 정확히 갱신(`🔄 의도된 변경` 표기)하세요.
   - `tests/sim/test_s33_v04_default_bundle.py`(신규)에서 **키 없는 기본 `Civ6EraEnv()`의 `deity 90/90` 지문 3종이 `c4f8b37074ed2bb6cd5752e8` · `a504c9e069b33e570fb9f669` · `2c4bbae21c3eb18ce322b16c`와 정확 일치**함, 명시 `"legacy"` 왕복 및 스냅샷/`state_hash()` 불변을 고정하세요.

3. L1 검증 및 제출 (`docs/submissions/S33.md`)
   - `ruff check` (수정 파일 0건) + **`pytest tests/sim tests/eval tests/rl` 전체 0 failed** (spawn 워커를 쓰는 `tests/eval` 통합 테스트까지 실제 기본값 승격 상태로 통과 확인!)
   - `docs/submissions/S33.md`에 변경 파일·지문 전환 표(`🔄 의도된 변경`)·`H*`용 `docs/CONTRACT_v0.4.md` 확정 메모를 담아 `S33: ...` 제목으로 PR을 열어 주세요.
```
