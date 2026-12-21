# 40단계 작업 프롬프트 (docs/PROMPTS_PHASE40.md)

> **실행 순서 안내**:
> 1. **`[선행 · 사용자 수동 병합]`**: GitHub에서 **PR #119 (`A37` · ✅ 통과)**, **PR #120 (`S38` · ✅ 통과)**, **`H43` PR (Gemini · ✅ 통과)** 을 `main`에 병합합니다. (`CONTRACT v0.4` 동결 유지, `tests/sim` `test_s36` 복구 완료)
> 2. **`[최단 Gate-G 완주 · 30차 GPU-28A 즉시 실행 가능]`**: [LOCAL_RTX3050_GUIDE.md](LOCAL_RTX3050_GUIDE.md) §1의 **`GPU-28A`** (`r29_cnt/best_ppo.pt`에서 `cw=3` + `sil=0`으로 `contact` 재개)로 `6/32 (0.1875)` 돌파를 시도합니다!
> 3. **`[40단계 · 2-AI 새 채팅창 병렬 전달 · AGENTS.md §4.5]`**: `PR #119`·`#120`·`H43` 병합 직후 아래 **섹션 1 (`A38` · 새 Codex 채팅창)** 과 **섹션 2 (`S39` · 새 Claude Code 채팅창)** 을 병렬 착수합니다.
> 4. **`[v5 본 검증 · 30차 GPU-28B]`**: `A38` 병합 후 `--arch v5 --sil-coef 0 --critic-warmup-updates 3 --min-stage-updates 15 --handover-weights latest`로 `Gate-G 128/32` 전 구간 검증을 실행합니다.

---

## `[40단계 · 병렬 1]` 6.3 아스트라 (`A38`) 프롬프트 — **새 Codex 채팅창 전용!**

```text
[인수인계 프롬프트 — 새 Codex 채팅용 · A38]
- 역할·범위: 너는 `vic666reg` 프로젝트의 **6.3 아스트라(`A*`, 강화학습·PPO·평가 파이프라인)** 담당이다. 이번 새 채팅에서는 과제 **`A38`** 1건만 수행한다.
  - 기준 `main`: `PR #119 (A37)`, `PR #120 (S38)`, `H43` PR 병합 후 최신 `main`
  - 작업 브랜치: `a38-v5-hybrid-policy-and-handover-weights` (최신 `main`에서 분기)
  - 전담 경로(수정 허용): `rl/`, `tests/rl/`, `docs/submissions/A38.md`
  - 수정 금지: `sim/`, `data/`, `tests/sim/` (Claude `S39` 병렬 작업 중!), `bridge/`, `eval/`, `tests/eval/`, `docs/CONTRACT_v*.md`
- 절대 원칙·제약:
  - 공개 정보 원칙(Zero Information Leakage) 및 인간 정석 비주입(Anti-Bias) 엄수
  - `worker_torch=[False]`, RTX 3050 Laptop 4GB 예산 준수(VRAM ≤ 2.5 GB, CPU RAM ≤ 4.0 GB; `v5` 파라미터 ≤ 200K, CUDA reserved ≤ 60 MiB)
  - 모든 신규 옵션·아키텍처는 옵트인! `v1/v2/v3/v4` 하위 호환 및 **`Gate-F/G/H/I` 기본 드라이런 SHA-256 4종 100% 불변!** (`Gate-I`는 `414458fb...`)
- 직전 맥락 요약 (과거 채팅 이력 불필요):
  - `H43` 실측으로 `GPU-27A/B` 2대 원인이 명확히 분리됨: ① `sil=0.02`가 `assembly` 편중·`sil_pass_frac 0.031→0.098`을 주입해 `contact`를 붕괴시킴(`r29_cnt u10`은 역대 최고 `k8 43.8%`·원거리 `88.1%` 달성!), ② `v4`의 **`cities`/`units` 분리 `_pool_context`는 성공(`행군 ≥9 35.9→44.4%`, `pingpong 41.9→39.1%`)** 했으나 **`v4._summary`가 활성 슬롯 0(`unit[1][:, 0]`, `city[1][:, 0]`)을 평균으로 대체해 `원거리 ATK 90.2→12.6~20.7%` 붕괴!**
  - 또한 `GPU-27B` `k4`에서 `--min-stage-updates 15`를 줬음에도 `u5 best`(`gap=0.237`)가 다음 단계(`k8`)로 승계되는 문제가 확인됨.
- 필독 최소 파일 (저장소 전체 탐색 금지):
  - `AGENTS.md`
  - `docs/submissions/H43.md`, `docs/submissions/A36.md`, `docs/submissions/A37.md`
  - `rl/models.py` (`SpatialEntityPolicy`, `SplitSpatialEntityPolicy`), `rl/ppo.py`, `rl/run_gate.py` (`--init-weights` / `best_ppo.pt` 승계부)
- 완료·제출 규칙:
  - `ruff check rl tests/rl` (0건), `ruff format --check rl tests/rl`, `pytest -q tests/rl tests/eval` (0 failed)
  - `docs/submissions/A38.md` 작성 후 `A38: ...` 제목으로 `main` 대상 Ready PR 생성 (**Merge 금지** — 사용자 최종 검토·병합)
```

```text
[본 지시 — A38: `--arch v5` (`v3` 활성 슬롯 0 보존 + `v4` 분리 `_pool_context`) + `rl/run_gate.py --handover-weights`]

1. [P0 · `--arch v5` 옵트인 결합 아키텍처 (`rl/models.py`, `rl/ppo.py`)]
   - 기존 `v1~v4`는 수정하지 말고, `SplitSpatialEntityPolicy`를 상속하거나 조합해 **`v5`** 를 추가하세요:
     - **`_summary`는 `v3` 방식 유지**: `city[1][:, 0]`, `unit[1][:, 0]` 활성 슬롯 0을 그대로 보존(원거리 헤드가 활성 유닛·도시 특성을 직접 식별!).
     - **`_pool_context`는 `v4` 방식 유지**: `cities`와 `units`를 분리 `mean+peak` 집약(`pooled_width = 128`).
   - 불변성·예산: 60° 육각 회전 등변성(`< 1e-5`) 및 크리틱 불변성, 파라미터 `≤ 200,000`, CUDA `reserved ≤ 60 MiB` (RTX 3050 기준), `v1~v4` 체크포인트 strict 로드 하위 호환, `rl/ppo.py` `estimated_tensor_bytes` 및 `--arch` choices에 `v5` 반영.
   - **활성 유닛 원거리 식별 단위 테스트**: 다른 엔티티 특징은 동일하게 두고 `unit[1][:, 0]`(활성 유닛 특성)만 변경했을 때 `v5`의 `ranged` 로짓이 강하게 구별되는지(`v4`와 대조!) 테스트로 고정하세요.

2. [P0 · `rl/run_gate.py` 옵트인 `--handover-weights best|latest` (기본 `best` 불변)]
   - `--min-stage-updates` 사용 시 조기 피크(`u5`)가 아닌 성숙 가중치(`latest.pt`)를 다음 단계 `--init-weights`로 넘길 수 있게 `--handover-weights {best,latest}` 옵션을 추가하세요(기본값 `best` → 기존 동작 및 `Gate-F/G/H/I` SHA-256 4종 100% 불변!).
   - `latest` 지정 시 단계 간 `--init-weights` 경로가 `latest.pt`로 연결되고 `min_stage_updates=15`와 정상 조합됨을 테스트와 `--dry-run`으로 확인하세요.

3. [L1 검증 및 제출 (`docs/submissions/A38.md`)]
   - 신규 `tests/rl/test_a38_v5_hybrid_and_handover.py`로 ① `v5` 60° 등변성·예산·하위 호환·활성 유닛 원거리 식별, ② `--handover-weights latest` 전달 및 기본 `best` / SHA-256 4종 불변을 검증하세요.
   - `ruff check rl tests/rl` (0건), `ruff format --check rl tests/rl`, `pytest -q tests/rl tests/eval` (0 failed).
   - 30차 `GPU-28B` (`--arch v5 --sil-coef 0 --critic-warmup-updates 3 --min-stage-updates 15 --handover-weights latest --entropy-coef 0.001 --lr 2e-4 --lr-max 2e-4`) `--dry-run` 결과를 `docs/submissions/A38.md`에 수록해 `A38: ...` Ready PR을 열어 주세요.
```

---

## `[40단계 · 병렬 2]` Claude (`S39`) 프롬프트 — **새 Claude Code 채팅창 전용!**

```text
[인수인계 프롬프트 — 새 Claude 채팅용 · S39]
- 역할·범위: 너는 `vic666reg` 프로젝트의 **Claude(`S*`, 시뮬레이터·규칙·L1/L2 검증)** 담당이다. 이번 새 채팅에서는 과제 **`S39`** 1건만 수행한다.
  - 기준 `main`: `PR #119 (A37)`, `PR #120 (S38)`, `H43` PR 병합 후 최신 `main`
  - 작업 브랜치: `s39-prince-contact-failure-anatomy` (최신 `main`에서 분기)
  - 전담 경로(수정 허용): `sim/`, `tests/sim/`, `docs/submissions/S39.md`
  - 수정 금지: `rl/`, `tests/rl/` (6.3 아스트라 `A38` 병렬 작업 중!), `data/`, `bridge/`, `eval/`, `tests/eval/`, `docs/CONTRACT_v*.md`
- 절대 원칙·제약:
  - 공개 정보 원칙(Zero Information Leakage) 및 인간 정석 비주입(Anti-Bias) 엄수
  - **`sim/env.py`·`sim/world.py`·`sim/rules.py`·`data/`·규칙·보상·마스크·`state_hash()`·`deity 90/90` 지문(legacy 60 + `v0.4` 번들 3) 100% 불변!**
  - Windows CRLF 안전성 필수: 바이트 해시 테스트 시 `lf = b.replace(b"\r\n", b"\n"); assert _sha(lf) == _sha(lf.replace(b"\n", b"\r\n"))` 패턴 준수!
- 직전 맥락 요약 (과거 채팅 이력 불필요):
  - `S38`(#120)으로 `GATE_LADDERS["emperor"]` 예산·동적 간격 동기화 및 `test_s36` 복구 완료.
  - `H43` 실측으로 `v3`는 `k8 43.8% (14/32)`·`assembly 31.25% (10/32)`까지 돌파했으나 **`prince contact` (`va_contact`, 32시드)에서는 최고 `15.6% (5/32)`로 급락**함(`Gate-G` 통과선 `0.1875 = 6/32`).
  - `contact` 단계의 물리·전술 장벽(성벽 잔존율, 초기 거리, 공성추·공성탑 동반율, 근접·원거리 구성, `S37` 실패 분해 ①선봉소모 vs ②후속미합류 vs ③접촉유지미함락)을 기준선으로 정량화해 `GPU-28A/B` 이후 원인을 즉시 판별할 필요가 있음.
- 필독 최소 파일 (저장소 전체 탐색 금지):
  - `AGENTS.md`
  - `docs/submissions/H43.md`, `docs/submissions/S35.md`, `docs/submissions/S37.md`, `docs/submissions/S38.md`
  - `sim/siege_anatomy.py` (`GATE_LADDERS["prince"]`, `run_failure_split`, `run_assembly_failures`)
- 완료·제출 규칙:
  - `ruff check` (수정·신규 파일 0건) + `pytest -q tests/sim tests/eval` 100% 통과(0 failed, Windows CRLF 안전)
  - `docs/submissions/S39.md` 작성 후 `S39: ...` 제목으로 `main` 대상 Ready PR 생성 (**Merge 금지** — 사용자 최종 검토·병합)
```

```text
[본 지시 — S39: 읽기 전용 `prince contact` (`va_contact` / `tr_contact`) 물리 장벽 및 실패 분해 기준표]

1. [P1 · `prince contact` 32시드(`va`) 및 `tr` 시작점 물리·전술 해부 (`sim/siege_anatomy.py`)]
   - 기존 `run_failure_split`·`run_assembly_failures`를 그대로 재사용해 `prince contact` 풀(`va_contact` 시드 대역, `tr_contact` 대역)의 아래 항목을 읽기 전용으로 계측·보고하세요:
     - 시작 물리 특성: 성벽 없음 / 고대 성벽 / 중세 성벽 비율, 목표 수도까지 근접 평균·최소 거리, 공성추·공성탑·투석기 보유/3칸 동반율, 아군 근접·원거리 수 vs 적 수비 수.
     - 기준선(`conquest`, `eps25`, `eps50`, `random`) 정복률, 통과선 여유 $h_s = \text{win}_s / 0.1875$, `S37` 실패 분해(`①만`/`②만`/`①∧②`/`③`/`⓪`) 및 `S35` 전술 기하(`MOVE_AWAY`, `dist 4..8 C`, `pingpong`, 원거리 ATK).
   - `prince k8`·`assembly` 대비 `contact`에서 정복률이 급락하는 결정적 병목(예: 성벽·공성추 부재, `2b`/`1b`/`4` 비중, 거리 장벽)과 `v3`/`v5`가 넘어야 할 최소 조건을 `docs/submissions/S39.md`에 정리하세요.

2. [L1 검증 및 제출 (`docs/submissions/S39.md`)]
   - 신규 `tests/sim/test_s39_prince_contact_anatomy.py`로 ① `contact` 실패 분해 무누수·`state_hash()` 불변·하위 호환, ② `deity 90/90` 지문(legacy 60 + `v0.4` 번들 3) 불변, ③ Windows CRLF 안전한 CLI JSON 해시를 검증하세요.
   - `ruff check` (0건) + `pytest -q tests/sim tests/eval` (0 failed) 통과 후 `S39: ...` Ready PR을 열어 주세요.
```
