# 41단계 작업 프롬프트 (docs/PROMPTS_PHASE41.md)

> **실행 순서 안내**:
> 1. **`[선행 · 사용자 수동 병합]`**: GitHub에서 **PR #122 (`A38` · ✅ 통과)**, **PR #123 (`S39` · ✅ 통과)**, **`H44` PR (Gemini · ✅ 통과)** 을 `main`에 병합합니다. (`CONTRACT v0.4` 동결 유지)
> 2. **`[즉시 실행 · 30차 GPU-28B (v5 본 검증)]`**: `A38` 병합 직후 [LOCAL_RTX3050_GUIDE.md](LOCAL_RTX3050_GUIDE.md) §1의 **`GPU-28B`** (`--arch v5 --sil-coef 0 --critic-warmup-updates 3 --min-stage-updates 15 --handover-weights latest`)를 실행합니다. (`H44` `--dry-run` `exit 0` 확인)
> 3. **`[41단계 · 2-AI 새 채팅창 병렬 전달 · AGENTS.md §4.5]`**: `PR #122`·`#123`·`H44` 병합 직후 아래 **섹션 1 (`A39` · 새 Codex 채팅창)** 과 **섹션 2 (`S40` · 새 Claude Code 채팅창)** 을 병렬 착수합니다.
> 4. **`[Gate-G 완주 시]`**: `contact ≥ 0.1875 (6/32)` 즉시 공식 `deity` T1 30시드 A/B 실행 후 `Gate-H (king)` + `CONTRACT v0.5` 일괄 심의로 이행합니다.

---

## `[41단계 · 병렬 1]` 6.3 아스트라 (`A39`) 프롬프트 — **새 Codex 채팅창 전용!**

```text
[인수인계 프롬프트 — 새 Codex 채팅용 · A39]
- 역할·범위: 너는 `vic666reg` 프로젝트의 **6.3 아스트라(`A*`, 강화학습·PPO·평가 파이프라인)** 담당이다. 이번 새 채팅에서는 과제 **`A39`** 1건만 수행한다.
  - 기준 `main`: `PR #122 (A38)`, `PR #123 (S39)`, `H44` PR 병합 후 최신 `main`
  - 작업 브랜치: `a39-tactical-contact-anatomy-batch` (최신 `main`에서 분기)
  - 전담 경로(수정 허용): `rl/`, `tests/rl/`, `docs/submissions/A39.md`
  - 수정 금지: `sim/`, `data/`, `tests/sim/` (Claude `S40` 병렬 작업 중!), `bridge/`, `eval/`, `tests/eval/`, `docs/CONTRACT_v*.md`
- 절대 원칙·제약:
  - 공개 정보 원칙(Zero Information Leakage) 및 인간 정석 비주입(Anti-Bias) 엄수
  - `worker_torch=[False]`, RTX 3050 Laptop 4GB 예산 준수(VRAM ≤ 2.5 GB, CPU RAM ≤ 4.0 GB)
  - 모든 신규 옵션은 옵트인! 기존 `rl/tactical_eval.py` 기본 출력 계약 및 **`Gate-F/G/H/I` 기본 드라이런 SHA-256 4종 100% 불변!** (`Gate-I`는 `414458fb...`)
- 직전 맥락 요약 (과거 채팅 이력 불필요):
  - `A38`(#122)으로 `--arch v5`(`v3` 활성 슬롯 0 + `v4` 분리 풀링) 및 `--handover-weights latest` 병합, `S39`(#123)으로 `sim/siege_anatomy.py`에 읽기 전용 `contact_rollout`·`summarize_contact`·`start_table` 병합 완료.
  - `H44` `GPU-28A`(`v3`, `cw=3`, `sil=0`) 해부 결과 **`k8 53.1% (latest)` / `50.0% (best)`**로 역대 최고를 찍었으나 `va_contact`는 `4/32 (12.5%, full 2/19, short 2/13, front_peak 2.50, 행군 ≥9 33.0%, ①계 96.4%)`에 정체.
  - `S39` `contact_stage_runs`를 직렬로 돌리면 6정책 × 32시드에 11분+ 걸리므로, `GPU-28B`(`v5`) 감사 전 `rl/tactical_eval.py`에 옵트인 `--contact-anatomy` 고속 배치 연동이 필요함.
- 필독 최소 파일 (저장소 전체 탐색 금지):
  - `AGENTS.md`
  - `docs/submissions/H44.md`, `docs/submissions/A37.md`, `docs/submissions/S39.md`
  - `rl/tactical_eval.py`, `sim/siege_anatomy.py` (`contact_rollout`, `contact_start_physics`, `summarize_contact`, `start_table`, `CONTACT_STRATA`)
- 완료·제출 규칙:
  - `ruff check rl tests/rl` (0건), `ruff format --check rl tests/rl`, `pytest -q tests/rl tests/eval` (0 failed)
  - `docs/submissions/A39.md` 작성 후 `A39: ...` 제목으로 `main` 대상 Ready PR 생성 (**Merge 금지** — 사용자 최종 검토·병합)
```

```text
[본 지시 — A39: `rl/tactical_eval.py` 옵트인 `--contact-anatomy` 고속 배치 연동]

1. [P0 · `--contact-anatomy` 옵트인 모드 (`rl/tactical_eval.py`)]
   - 기존 기본 동작(옵션 생략 시 출력 스키마·`S35`·`S37` 키)은 100% 보존하세요.
   - `--contact-anatomy` 지정 시:
     - 각 시작점의 `contact_start_physics(world, cid, limit)`를 수집하되 정책 추론 워커(`greedy_shard` 등)에는 **기존 공개 관측 `obs`만 전달**하세요(`worker_torch=False` 유지, 진단/물리 정보는 정책 입력·보상·마스크에 절대 미유입!).
     - `greedy` + `--jobs > 1` 배치 추론으로 `siege.contact_rollout`을 실행하고, 정책별로 `siege.summarize_contact(starts, runs, theta)`(정복률, $h_s$, `won_starts`, `strata["horizon"]` `full/short`, `split`, `s35`, `tactics`, `outcome`) 및 `siege.start_table(starts, runs, seeds)`를 JSON/Markdown에 수록하세요.
     - `official=false`, `forbidden_keys_in(result)` 0건을 강제하세요.
   - `--jobs > 1`과 `--contact-anatomy` 조합(단 `--eval-policy greedy` 기준)이 기존 직렬 `siege.contact_stage_runs` 결과와 수치 일치하는지 단위 테스트로 고정하세요.

2. [L1 검증 및 제출 (`docs/submissions/A39.md`)]
   - 신규 `tests/rl/test_a39_tactical_contact_anatomy.py`로 ① 직렬 `contact_stage_runs` vs 배치 `--contact-anatomy` 일치, ② `worker_torch=False` · `official=false` · `forbidden_keys_in` 0건 · 공개 `obs` 무누수, ③ 기본 모드 출력 계약 및 `Gate-F/G/H/I` SHA-256 4종 불변을 검증하세요.
   - `ruff check rl tests/rl` (0건), `ruff format --check rl tests/rl`, `pytest -q tests/rl tests/eval` (0 failed).
   - 가능하면 `r30_best` (`runs/g20_s128_v32_contact_a34_r30_v3_nosil_cw/best_ppo.pt`) 대상 `--contact-anatomy --jobs 4` 소요 시간 실측(및 `H44` `4/32, full 2/19, short 2/13, peak 2.50` 재현)을 `docs/submissions/A39.md`에 기록하고 `A39: ...` Ready PR을 열어 주세요.
```

---

## `[41단계 · 병렬 2]` Claude (`S40`) 프롬프트 — **새 Claude Code 채팅창 전용!**

```text
[인수인계 프롬프트 — 새 Claude 채팅용 · S40]
- 역할·범위: 너는 `vic666reg` 프로젝트의 **Claude(`S*`, 시뮬레이터·규칙·L1/L2 검증)** 담당이다. 이번 새 채팅에서는 과제 **`S40`** 1건만 수행한다.
  - 기준 `main`: `PR #122 (A38)`, `PR #123 (S39)`, `H44` PR 병합 후 최신 `main`
  - 작업 브랜치: `s40-king-contact-and-horizon-whatif` (최신 `main`에서 분기)
  - 전담 경로(수정 허용): `sim/`, `tests/sim/`, `docs/submissions/S40.md`
  - 수정 금지: `rl/`, `tests/rl/` (6.3 아스트라 `A39` 병렬 작업 중!), `data/`, `bridge/`, `eval/`, `tests/eval/`, `docs/CONTRACT_v*.md`
- 절대 원칙·제약:
  - 공개 정보 원칙(Zero Information Leakage) 및 인간 정석 비주입(Anti-Bias) 엄수
  - **`sim/env.py`·`sim/world.py`·`sim/rules.py`·`data/`·규칙·보상·마스크·`state_hash()`·`deity 90/90` 지문(legacy 60 + `v0.4` 번들 3) 100% 불변!**
  - Windows CRLF 안전성 필수: 바이트 해시 테스트 시 `lf = b.replace(b"\r\n", b"\n"); assert _sha(lf) == _sha(lf.replace(b"\n", b"\r\n"))` 패턴 준수!
- 직전 맥락 요약 (과거 채팅 이력 불필요):
  - `S39`(#123)으로 `prince contact` 분석 완료: 성벽 0%, `va contact` 32곳 중 **13곳(40.6%)이 80턴 지평 부족**(`turns_left < 30`), 교사 `full 12/19 (63.2%)` vs `short 2/13 (15.4%)`.
  - `H44` 심의 결과 `Gate-G`는 기존 풀 동결·`full/short` 병기로 유지하고, **`horizon` 필터(`turn ≤ 80 - limit + 1`) 도입 여부는 `Gate-H (king)` / `CONTRACT v0.5` 경계에서 일괄 심의**하기로 결정함.
- 필독 최소 파일 (저장소 전체 탐색 금지):
  - `AGENTS.md`
  - `docs/submissions/H44.md`, `docs/submissions/S39.md`, `docs/submissions/S35.md`, `docs/submissions/S37.md`
  - `sim/siege_anatomy.py` (`run_contact_anatomy`, `GATE_LADDERS`, `contact_start_physics`)
- 완료·제출 규칙:
  - `ruff check` (수정·신규 파일 0건) + `pytest -q tests/sim tests/eval` 100% 통과(0 failed, Windows CRLF 안전)
  - `docs/submissions/S40.md` 작성 후 `S40: ...` 제목으로 `main` 대상 Ready PR 생성 (**Merge 금지** — 사용자 최종 검토·병합)
```

```text
[본 지시 — S40: 읽기 전용 `Gate-H (king)` `contact` 기준표 및 `horizon` 필터 what-if 영향표]

1. [P1 · `king contact` 물리·성벽·실패 분해 기준표 (`sim/siege_anatomy.py`)]
   - 기존 `S39` `run_contact_anatomy`를 그대로 재사용해 **`difficulty="king"`** (`k8`, `assembly`, `contact`, tr 128 · va 32 = `Gate-H` 기준)의 아래 항목을 읽기 전용으로 계측·보고하세요:
     - 시작 물리(`wall_class` 없음/고대/중세, 만피율, 공성추·공성탑·투석기 보유/3칸 동반율, 근접·원거리·AI 수비, 3칸 병력비, 지평 부족 비율 `turns_left < limit`).
     - 기준선(`conquest`, `eps25`, `eps50`, `random`) 정복률, $h_s = \text{win}_s / \theta_s$, `S37` 실패 분해(`①/②/①∧②/③/⓪`), `S35` 원인(`1a..4`), 전술 기하, `full/short` 층별 정복률, `va` 32 시작점별 최소 조건.
   - `prince`(성벽 0%) 대비 `king` `contact`에서 추가되는 물리 장벽(고대/중세 성벽, 공성추 동반 필수 여부 등)을 정리하세요.

2. [P1 · `CONTRACT v0.5` 심의용 `horizon` 필터 what-if 영향표 (읽기 전용)]
   - `prince`와 `king`의 `assembly`·`contact` 풀에서 **`turn ≤ 80 - limit + 1`**(즉 `turns_left ≥ limit`, 지평 충분 시작점만 통과)을 적용했을 때의 변화를 **기존 풀 재필터링 + 시드 수율 추정**으로 정량화하세요:
     - 통과 시드 수 / 수율(`max_seeds` 예산 대비 128/32 확보 가능 여부), `full` vs `all` 기준선 정복률·$h_s$ 변화, 통과선 재조정 필요 여부(`v0.5` 권고안).
     - 실제 `rl.relay` 필터나 `CONTRACT` 파일은 수정하지 마세요!

3. [L1 검증 및 제출 (`docs/submissions/S40.md`)]
   - 신규 `tests/sim/test_s40_king_contact_and_horizon_whatif.py`로 ① `king` `contact` 무누수·`state_hash()` 불변·하위 호환, ② `horizon` what-if 집계 산술 정합성, ③ `deity 90/90` 지문(legacy 60 + `v0.4` 번들 3) 불변, ④ Windows CRLF 안전한 CLI JSON 해시를 검증하세요.
   - `ruff check` (0건) + `pytest -q tests/sim tests/eval` (0 failed) 통과 후 `S40: ...` Ready PR을 열어 주세요.
```
