# 39단계 작업 프롬프트 (docs/PROMPTS_PHASE39.md)

> **실행 순서 안내**:
> 1. **`[선행 · 사용자 수동 병합]`**: GitHub에서 **PR #116 (`A36` · ✅ 통과)**, **PR #117 (`S37` · ✅ 통과)**, **`H42` PR (Gemini · ✅ 통과)** 을 `main`에 병합합니다. (`CONTRACT v0.4` 동결 유지 — `v0.5` 개정은 `Gate-G` 완주 후 `Gate-H` 경계에서 진행)
> 2. **`[최단 Gate-G 완주 · 29차 GPU-27A 즉시 실행 가능]`**: [LOCAL_RTX3050_GUIDE.md](LOCAL_RTX3050_GUIDE.md) §1의 **`GPU-27A`** (`r28_asm`에서 `contact`만 `--critic-warmup-updates 3 --lr 5e-5 --lr-max 8e-5 --sil-coef 0.02`로 재개)로 `6/32 (0.1875)` 돌파를 시도합니다!
> 3. **`[39단계 · 2-AI 새 채팅창 병렬 전달 · AGENTS.md §4.5]`**: `PR #116`·`#117`·`H42` 병합 직후 아래 **섹션 1 (`S38` · 새 Claude Code 채팅창)** 과 **섹션 2 (`A37` · 새 Codex 채팅창)** 을 병렬 착수합니다.
> 4. **`[v4 실기 대조 · 29차 GPU-27B]`**: `GPU-27A` 완료 후 `--arch v4 --min-stage-updates 15 --critic-warmup-updates 3`으로 `v4` vs `v3` 대조 검증을 실행합니다.

---

## `[39단계 · 병렬 1]` Claude (`S38`) 프롬프트 — **새 Claude Code 채팅창 전용!**

```text
[인수인계 프롬프트 — 새 Claude 채팅용 · S38]
- 역할·범위: 너는 `vic666reg` 프로젝트의 **Claude(`S*`, 시뮬레이터·규칙·L1/L2 검증)** 담당이다. 이번 새 채팅에서는 과제 **`S38`** 1건만 수행한다.
  - 기준 `main`: `PR #116 (A36)`, `PR #117 (S37)`, `H42` PR 병합 후 최신 `main`
  - 작업 브랜치: `s38-sync-emperor-budget-with-a36` (최신 `main`에서 분기)
  - 전담 경로(수정 허용): `sim/`, `tests/sim/`, `docs/submissions/S38.md`
  - 수정 금지: `rl/`, `tests/rl/` (6.3 아스트라 `A37` 병렬 작업 중!), `data/`, `bridge/`, `eval/`, `tests/eval/`, `docs/CONTRACT_v*.md`
- 절대 원칙·제약:
  - 공개 정보 원칙(Zero Information Leakage) 및 인간 정석 비주입(Anti-Bias) 엄수
  - **`sim/env.py`·`sim/world.py`·`sim/rules.py`·`data/`·규칙·보상·마스크·`state_hash()`·`deity 90/90` 지문(legacy 60 + `v0.4` 번들 3) 100% 불변!**
  - Windows CRLF 안전성 필수: 바이트 해시 테스트 시 `lf = b.replace(b"\r\n", b"\n"); assert _sha(lf) == _sha(lf.replace(b"\n", b"\r\n"))` 패턴 준수!
- 직전 맥락 요약 (과거 채팅 이력 불필요):
  - `A36`(#116)이 `rl/run_gate.py:gate_i`의 `emperor` 예산을 `cd: max(130*n, 4200)`, 비카운트다운 `max(30*n, 1000)` 및 동적 풀 간격 `max(10000, cd_budget, contact_budget)`으로 상향함.
  - `H42` 합산 교차 감사에서 `tests/sim/test_s36_l2_whatif_and_emperor_gate_i.py::test_emperor_ladder_matches_rl_run_gate_gate_i[32-16/64-32]` 2건만 `4200 == 2240`, `8320 == 4480`으로 예상된 동기화 불일치가 발생함.
  - `S37`(#117) §5에 동기화 명세가 이미 준비되어 있으며, `GPU-26A` (`v3` 저엔트로피)가 `k8(0.40625)`·`assembly(0.3125)`를 돌파해 `contact` 재개 단계로 진입함.
- 필독 최소 파일 (저장소 전체 탐색 금지):
  - `AGENTS.md`
  - `docs/submissions/S37.md` (§5), `docs/submissions/A36.md`, `docs/submissions/H42.md`
  - `sim/siege_anatomy.py` (`gate_pool_budget`, `gate_pool_seed`), `tests/sim/test_s36_l2_whatif_and_emperor_gate_i.py`, `tests/sim/test_s37_k8_failure_split_and_v05_table.py`
- 완료·제출 규칙:
  - `ruff check` (수정·신규 파일 0건) + `pytest -q tests/sim tests/eval` 100% 통과(0 failed, `test_s36`·`test_s37` 포함!)
  - `docs/submissions/S38.md` 작성 후 `S38: ...` 제목으로 `main` 대상 Ready PR 생성 (**Merge 금지** — 사용자 최종 검토·병합)
```

```text
[본 지시 — S38: `GATE_LADDERS["emperor"]` `A36` 예산·동적 간격 동기화 (최소 범위)]

1. [P0 · `S37 §5` 3줄 동기화 패치 적용 (`sim/siege_anatomy.py`)]
   - `gate_pool_budget`: `emperor` 분기를 `max(130 * n, 4200) if pool == "cd" else max(30 * n, 1000)`으로 갱신하세요(독스트링 숫자 동기화 포함).
   - `gate_pool_seed`: `A36`의 `rl/run_gate.py:272` 동적 간격(`max(10_000, cd_budget, contact_budget)`)을 그대로 반영하세요(`n=128`에서 `cd` `[6,100,000, 6,116,640)`, `hp150` `[6,116,640, 6,120,480)` 무충돌!).
   - `tests/sim/test_s36_l2_whatif_and_emperor_gate_i.py`와 `tests/sim/test_s37_k8_failure_split_and_v05_table.py`의 구 예산 리터럴을 새 값으로 갱신하고, **`(128, 32)` 파라미터라이즈(또는 별도 `n=128` 오프셋 무충돌 검사)**를 추가해 `rl/run_gate.gate_i`와 완전 일치를 고정하세요.

2. [L1 검증 및 제출 (`docs/submissions/S38.md`)]
   - `ruff check sim/siege_anatomy.py tests/sim/test_s36_*.py tests/sim/test_s37_*.py` (0건)
   - `pytest -q tests/sim/test_s36_l2_whatif_and_emperor_gate_i.py tests/sim/test_s37_k8_failure_split_and_v05_table.py tests/sim/test_s33_v04_default_bundle.py tests/eval` (0 failed, `deity 90/90` legacy+번들 3종 불변 포함)
   - 간결한 `docs/submissions/S38.md` 작성 후 `S38: ...` Ready PR을 열어 주세요.
```

---

## `[39단계 · 병렬 2]` 6.3 아스트라 (`A37`) 프롬프트 — **새 Codex 채팅창 전용!**

```text
[인수인계 프롬프트 — 새 Codex 채팅용 · A37]
- 역할·범위: 너는 `vic666reg` 프로젝트의 **6.3 아스트라(`A*`, 강화학습·PPO·평가 파이프라인)** 담당이다. 이번 새 채팅에서는 과제 **`A37`** 1건만 수행한다.
  - 기준 `main`: `PR #116 (A36)`, `PR #117 (S37)`, `H42` PR 병합 후 최신 `main`
  - 작업 브랜치: `a37-tactical-split-and-warmup-verification` (최신 `main`에서 분기)
  - 전담 경로(수정 허용): `rl/`, `tests/rl/`, `docs/submissions/A37.md`
  - 수정 금지: `sim/`, `data/`, `tests/sim/` (Claude `S38` 병렬 작업 중!), `bridge/`, `eval/`, `tests/eval/`, `docs/CONTRACT_v*.md`
- 절대 원칙·제약:
  - 공개 정보 원칙(Zero Information Leakage) 및 인간 정석 비주입(Anti-Bias) 엄수 (`split_rollout` 지표는 평가·진단 출력 전용, 학습 관측·보상·마스크 절대 비주입!)
  - `worker_torch=[False]`, RTX 3050 Laptop 4GB 예산 준수(VRAM ≤ 2.5 GB, CPU RAM ≤ 4.0 GB)
  - 기존 `rl/tactical_eval.py` JSON 키 하위 호환 유지, **`Gate-F/G/H/I` 기본 드라이런 SHA-256 4종 100% 불변!** (`Gate-I`는 `A36` 확정 값 `414458fb...`)
- 직전 맥락 요약 (과거 채팅 이력 불필요):
  - `GPU-26A` (`v3` 저엔트로피)가 `k8(0.40625)`·`assembly(0.3125)`를 돌파했으나, `contact` 진입 시 `lr=3e-4` + `critic_warmup=0` + `sil=0`으로 `u=1..2 KL=0.031 (kls=1.00)` 충격 → 원거리 `90.2% → 20.0%` 붕괴, `contact` `5/32 (0.15625)` (1판 차 미달).
  - `S37`(#117)이 `sim/siege_anatomy.py`에 `split_rollout`·`summarize_split`을 추가하고 `rl/tactical_eval.py` 연결 3줄 패치(§6)를 제안함.
  - 29차 `GPU-27A/B`가 `--start-from-step` 및 전이 단계에서 `--critic-warmup-updates 3`을 쓰므로 회귀 검증이 필요함.
- 필독 최소 파일 (저장소 전체 탐색 금지):
  - `AGENTS.md`
  - `docs/submissions/H42.md`, `docs/submissions/S37.md` (§1.4, §6), `docs/submissions/A36.md`
  - `rl/tactical_eval.py`, `rl/run_gate.py` (`--critic-warmup-updates` 전달부), `sim/siege_anatomy.py` (`split_rollout`, `summarize_split`, `format_split_table` 읽기 전용)
- 완료·제출 규칙:
  - `ruff check rl tests/rl` (0건), `ruff format --check rl tests/rl`, `pytest -q tests/rl tests/eval` (0 failed)
  - `docs/submissions/A37.md` 작성 후 `A37: ...` 제목으로 `main` 대상 Ready PR 생성 (**Merge 금지** — 사용자 최종 검토·병합)
```

```text
[본 지시 — A37: `rl/tactical_eval.py` `S37` 실패 분해 연결 + `--critic-warmup-updates` 전이 검증]

1. [P0 · `rl/tactical_eval.py`에 `S37` `split_rollout`·`summarize_split` 연결]
   - `S37 §6` 제안대로 `greedy_shard` 및 직렬 `tactical_eval` 경로에 `siege.split_rollout`을 연결하고, 정책별 결과에 `"split": siege.summarize_split(...)` 키를 추가하세요(기존 JSON 키·`official=false`·`forbidden_keys_in` 0건 하위 호환 유지!).
   - Markdown 출력에 ① 선봉 소모 / ② 후속 미합류 / ③ 접촉 유지·함락 실패 요약 표를 함께 출력해, `v3` vs `v4` (`GPU-27B`) 비교 시 실패 감소 원인을 즉시 판별할 수 있게 하세요.
   - `worker_torch=False` 불변 유지 및 `--jobs 1` ↔ `--jobs > 1` 집계 동일성을 테스트로 고정하세요.

2. [P0 · `rl/run_gate.py` `--critic-warmup-updates` 전이 단계 검증 및 보강]
   - `--start-from-step g20_s128_v32_contact --critic-warmup-updates 3` 및 일반 `k1 → k2 → ... → contact` 실행 시 모든 PPO 단계(특히 `init-weights` 승계 단계)에 `--critic-warmup-updates`가 정상 전달되고 `critic_warmup` 기간 동안 actor 가중치·AdamW 모멘텀이 동결되는지 회귀 테스트로 검증하세요.
   - 누락·버그가 발견되면 최소 수정으로 보강하되, 기본값(`0` / `None`)일 때 `Gate-F/G/H/I` 기본 드라이런 SHA-256 4종은 100% 불변이어야 합니다.

3. [L1 검증 및 제출 (`docs/submissions/A37.md`)]
   - 신규 `tests/rl/test_a37_tactical_split_and_warmup.py`로 ① `split` 연결·하위 호환·직렬/병렬 일치·금지 키 0건, ② `--critic-warmup-updates` 전이 전달·동결·기본 SHA-256 4종 불변을 검증하세요.
   - `ruff check rl tests/rl` (0건), `ruff format --check rl tests/rl`, `pytest -q tests/rl tests/eval` (0 failed).
   - `GPU-27A` 완료 후 바로 쓸 **`r28_asm` vs `r29_v3_cnt` `k8` 실패 분해 1줄 명령**을 `docs/submissions/A37.md`에 수록해 `A37: ...` Ready PR을 열어 주세요.
```
