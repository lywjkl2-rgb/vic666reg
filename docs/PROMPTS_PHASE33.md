# 33단계 작업 프롬프트 (docs/PROMPTS_PHASE33.md)

> **실행 순서 안내**:
> 1. **`[선행 · 사용자 수동 병합]`**: GitHub에서 **PR #97 (`A30` · 6.3 아스트라)** 과 **`H34` (신규 PR)** 을 병합합니다.
> 2. **`[즉시 병행 · RTX 3050 23차]`**: [docs/LOCAL_RTX3050_GUIDE.md](LOCAL_RTX3050_GUIDE.md) §1의 **`--steps 1024` `k8 → assembly → contact` 본 돌파**를 바로 실행합니다.
> 3. **`[33단계 · 6.3 아스트라 A31 (새 Codex 채팅)]`**: 아래 **`A31`** 프롬프트를 **새 Codex 채팅창**에 전달합니다.
> 4. **Claude**: 현재 `S32` 기존 채팅의 전체 테스트·모의 기본값 전환 시험이 완료되면 `docs/submissions/S32.md` §5.2 갱신 후 `S32:` PR을 생성할 예정이므로, **새 Claude 과제는 열지 않고 `S32` PR 생성을 대기**합니다.

---

## `[33단계 · 병렬 1]` 6.3 아스트라 (`A31`) 프롬프트 — **새 Codex 채팅창 전용!**

```text
[인수인계 프롬프트 — 새 Codex 채팅용 · A31]
- 역할·범위: 너는 `vic666reg` 프로젝트의 **6.3 아스트라(`A*`, 강화학습·PPO·평가 파이프라인)** 담당이다. 이번 새 채팅에서는 과제 **`A31`** 1건만 수행한다.
  - 기준 `main`: PR #97(`A30`), `H34` PR 병합 완료 후 최신 `main`
  - 작업 브랜치: `a31-sil-32mb-and-explicit-legacy-layout` (최신 `main`에서 분기)
  - 전담 경로(수정 허용): `rl/`, `tests/rl/`, `docs/submissions/A31.md`
  - 수정 금지: `sim/`, `data/`, `tests/sim/` (Claude `S32` 마감 병행 중), `bridge/`, `eval/`, `tests/eval/`, `docs/CONTRACT_v*.md`
- 절대 원칙·제약:
  - 공개 정보 원칙(Zero Information Leakage) 및 인간 정석 비주입(Anti-Bias) 엄수
  - `worker_torch=[False]`, RTX 3050 Laptop 4GB 예산 준수(VRAM ≤ 2.5 GB, CPU RAM ≤ 4.0 GB)
  - 기존 CLI 기본값·Gate-F~I 기본 드라이런 출력·구형 체크포인트·구형 로그·`sil.bin` 로드 100% 하위 호환
- 직전 맥락 요약 (과거 채팅 이력 불필요):
  - `PR #97 (A30)`: `rl/sil.py PENDING_BYTES 4→16 MB`, `sil_pending_dropped_steps` 로깅, `rl/rewards.py` `None` 셰이핑 가드, `S30+A29` 실제 `Civ6EraEnv` T50/T1 재생 검증, `rl/run_gate --steps` 완료(`795 passed`). 현재 사용자는 `23차 (--steps 1024)` `k8→assembly→contact` 학습을 실행 중.
  - **`S32` 중간 실측 권고 2건 (원격 브랜치 `s32-assembly-contact-anatomy-and-v04-migration-audit`)**:
    1. `assembly`(22턴)는 `16 MB`(추정 ~620스텝)로 충분하나, **`contact`(30턴)는 ε 승리판 20~44%가 `620`스텝 초과** → **`32 MB`(추정 ~1,240스텝)면 초과 0~7.1%로 감소**.
    2. `rl/obs_layout.py`의 `with_layout`/`with_layouts`가 `"legacy"`일 때 키를 `pop`하므로, 향후 `S33`이 `sim/env.py` 기본값을 `v0.4` 번들로 승격하면 구형(`legacy`) 체크포인트가 조용히 번들 관측을 받는 회귀가 발생함(`legacy_agent_pinned = False`).
- 필독 최소 파일 (저장소 전체 탐색 금지):
  - `AGENTS.md` (협업·PR·검증 규칙)
  - `docs/submissions/A30.md`, `docs/submissions/H34.md`
  - `rl/sil.py`, `rl/obs_layout.py`, `rl/eval_compare.py`, `rl/contact_eval.py`, `rl/ppo.py`, `rl/evolve.py`
- 완료·제출 규칙:
  - `ruff check rl tests/rl` (0건), `ruff format --check rl tests/rl`, `pytest -q tests/rl tests/eval` (가능하면 `tests/sim` 포함) 통과 확인
  - `docs/submissions/A31.md` 작성 후 `A31: ...` 제목으로 `main` 대상 Ready PR 생성 (**Merge 금지** — 사용자 최종 검토·병합)

---

[본 지시 — A31: `v0.4` 안전 승격 1단계(`with_layout`/`with_layouts` `"legacy"` 명시 전달) + `contact` 장기 보존용 `SIL PENDING_BYTES 16→32 MB`]

1. [P0 · `v0.4` 안전 승격 1단계 — `rl/obs_layout.py` `"legacy"` 명시 전달 (`legacy_agent_pinned = True`)]
   - `rl/obs_layout.py`의 `with_layout(config, layout)`과 `with_layouts(config, units_layout="legacy", cities_layout="legacy")`가 `"legacy"`일 때 키를 `pop`하지 않고 **`config["obs_units_layout"] = "legacy"` / `config["obs_cities_layout"] = "legacy"`를 명시적으로 기록**하도록 변경하세요.
   - 단, `MockEnv` 등 이 키를 모르는 환경에서 오류가 나지 않는지 확인하고, `sim/env.py`는 현재 `"legacy"`를 받으면 `env.config`에서 스스로 제거해 스냅샷·`state_hash()`·`deity 90/90` 지문이 100% 바이트 불변입니다.
   - 기존 `tests/rl/`에서 키 부재(`"obs_units_layout" not in cfg`)를 단정하는 테스트가 있다면 `🔄 의도된 변경`으로 갱신하고 보고서에 명시하세요.

2. [P0 · `rl/sil.py` `PENDING_BYTES 16_000_000 → 32_000_000` (`contact` 30턴 장기 에피소드 보존)]
   - `PENDING_BYTES`를 **`32_000_000`** (`32 MB`, RAM 4.0 GB의 `0.8%`, 12환경 기준 환경당 `2.67 MB` ≈ 추정 ~1,240스텝)으로 상향하세요. 기존 `sil.bin` 포맷 및 `MAGIC` 100% 하위 호환 유지.
   - `tests/rl/test_a13.py` 등 종전 예산 합산 단정이 있다면 실제 상한에 맞춰 갱신하고, `12환경 × 900스텝` 장기 성공 에피소드 드롭 `0건` 테스트를 추가하세요.

3. L1 검증 및 제출 (`docs/submissions/A31.md`)
   - 신규 `tests/rl/test_a31_explicit_legacy_and_sil_32mb.py`로 ① `with_layout`/`with_layouts` `"legacy"` 명시 + 모의 `sim/env.py` 기본값 전환 시에도 구형 체크포인트가 `"legacy"` 관측을 유지함, ② `12환경 × 900스텝` SIL 드롭 `0건`, ③ Mock 12환경(`--steps 1024`) 메모리 예산(`worker_torch=[False]`, RAM ≤ 4.0 GB, VRAM ≤ 2.5 GB), ④ Gate-F~I 기본 드라이런 SHA-256 불변을 검증하세요.
   - `ruff check rl tests/rl` (0건), `ruff format --check rl tests/rl`, `pytest -q tests/rl tests/eval` (가능하면 `tests/sim` 포함) 통과 확인 후 `docs/submissions/A31.md` 작성, `A31: ...` 제목으로 `main` 대상 Ready PR을 열어 주세요.
```
