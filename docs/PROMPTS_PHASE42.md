# 42단계 작업 프롬프트 (docs/PROMPTS_PHASE42.md)

> **상태**: **L1 실행 규칙(`P1~P5` · Fast-Track) 선반영 골격** (`main` `1058e3a` 기준, 2026-12-21)  
> **참고**: `41단계`(`A39` · `S40` · `GPU-28B`) 감사 완료 후 **`H45`**가 본 문서의 `<H45 확정 예정>` 기술 지시 칸을 채워 최종 발행합니다.

---

## 0. Phase 42+ 공통 L1 실행 규칙 (`P1~P5` · Fast-Track 확정)

| # | 규칙 | 적용 대상 | 내용 |
|---|---|---|---|
| **P1** | `pytest-xdist` 병렬 기본값 | `tests/sim` / `tests/rl` | **`tests/sim tests/eval`**: 클라우드 **`-n 4`**, 노트북 로컬 **`-n 2`** *(실측 단일 워커 `69.2 MiB` → `-n 2` ≈ `140~200 MiB`, RAM 4 GB 예산 대비 ~5%; 미설치 시 1코어 폴백)*. **`tests/rl`**: **1코어(직렬) 기본** *(PyTorch/CUDA 경합 및 RTX 3050 VRAM/RAM 4 GB 보호)*. 의존성 기록은 문서 안내만 유지(파일 추가 없음) |
| **P2** | `siege_anatomy --pool-cache <path>` | `S*` (`sim/`) | 수집한 시작점 풀을 캐시로 저장·재사용. **표/요약만 추가·수정할 때는 캐시 재사용 필수**. 캐시 유무와 무관하게 JSON 바이트 동일을 L1에서 검증 |
| **P3** | 2단계 L1 (`@pytest.mark.slow`) | `S*` · `A*` 공통 | 작업 중에는 **`-m "not slow"` + 신규·관련 파일만** 빠르게 실행, **제출 직전에만 전체 1회** 실행. 루트 `pytest.ini`가 없으므로 `PytestUnknownMarkWarning` 방지를 위해 각 `conftest.py`의 `pytest_configure`에 `slow` 마커 등록 |
| **P4** | `deity 90/90` 공용 `session` fixture | `S*` (`tests/sim`) | `tests/sim/conftest.py`에 `session`-scope 공용 fixture로 통합해 26+개 파일 중복 계산 제거(기대값 불변). *(`xdist -n 4`에서는 워커당 1회·최대 4회 실행되나 여전히 대폭 단축; `A*`는 선택 보류)* |
| **P5** | 예상 시간·권장 `--jobs` 명시 | `PROMPTS` 공통 | 모든 본 지시에 **예상 실행 시간·권장 `--jobs`** 1줄을 포함하고, 70분 이상 수집(`emperor` 등)은 과제 분할 또는 표본 크기 상한을 명시 |

---

## `[42단계 · 병렬 1]` Claude (`S41`) 프롬프트 — **새 Claude Code 채팅창 전용!**

```text
[인수인계 프롬프트 — 새 Claude 채팅용 · S41]
- 역할·범위: 너는 `vic666reg` 프로젝트의 **Claude(`S*`, 시뮬레이터·규칙·L1/L2 검증)** 담당이다. 이번 새 채팅에서는 과제 **`S41`** 1건만 수행한다.
  - 기준 `main`: `<H45 확정 예정: PR #... (A39), PR #... (S40), H45 PR 병합 후 최신 main>`
  - 작업 브랜치: `<H45 확정 예정: s41-...>` (최신 `main`에서 분기)
  - 전담 경로(수정 허용): `sim/`, `tests/sim/`, `docs/submissions/S41.md`
  - 수정 금지: `rl/`, `tests/rl/` (`A40` 병렬 작업 중!), `data/`, `bridge/`, `eval/`, `tests/eval/`, `docs/CONTRACT_v*.md`
- 절대 원칙·제약:
  - 공개 정보 원칙(Zero Information Leakage) 및 인간 정석 비주입(Anti-Bias) 엄수
  - `sim/env.py`·`sim/world.py`·`sim/rules.py`·`data/`·규칙·보상·마스크·`state_hash()`·`deity 90/90` 지문(legacy 60 + `v0.4` 번들 3) 100% 불변
  - Windows CRLF 안전성 필수: 바이트 해시 테스트 시 `lf = b.replace(b"\r\n", b"\n"); assert _sha(lf) == _sha(lf.replace(b"\n", b"\r\n"))` 패턴 준수
- 직전 맥락 요약 (과거 채팅 이력 불필요):
  - Fast-Track `P1~P5` L1 실행 규칙 도입 완료(`HANDOFF.md` 참조).
  - `<H45 확정 예정: 41단계 A39·S40·GPU-28B 실측 3~5줄 요약>`
- 필독 최소 파일 (저장소 전체 탐색 금지):
  - `AGENTS.md`, `docs/HANDOFF.md`
  - `<H45 확정 예정: 관련 제출 보고서·소스 파일만 명시>`
- 완료·제출 규칙 (Phase 42+ 2단계 L1):
  - `ruff check` (수정·신규 파일 0건)
  - 작업 중(반복): `python -m pytest -q -m "not slow" <신규·관련 테스트 파일>`
  - 제출 직전(1회): 클라우드 `python -m pytest -q -n 4 tests/sim tests/eval` (노트북 로컬은 `-n 2`, `pytest-xdist` 미설치 시 `-n` 생략해 1코어 실행; 0 failed)
  - `docs/submissions/S41.md` 작성 후 `S41: ...` 제목으로 `main` 대상 Ready PR 생성 (**Merge 금지** — 사용자 최종 검토·병합)
```

```text
[본 지시 — S41: <H45 확정 예정: 기술 과제 제목> + L1 고속화(`P2`·`P3`·`P4`)]
- 예상 실행 시간 · 권장 `--jobs`: <H45 확정 예정: 예) 테스트 약 6~8분(`-n 4`), 분석 수집 --jobs 4 / 캐시 재사용 시 1분 이내. 70분 이상 수집 시 과제 분할 또는 표본 크기 명시>

1. [P0 · <H45 확정 예정: 본 기술 과제 항목>]
   - (`H45` 감사 후 확정)
   - *참고(`P2`)*: 출력 표·요약만 추가/수정할 때는 풀 수집을 반복하지 말고 `--pool-cache`를 재사용하세요.

2. [P1 · `P2`: `sim/siege_anatomy.py --pool-cache <path>` 추가]
   - `siege_anatomy`가 수집한 시작점 풀을 지정 파일로 저장·재사용하는 읽기 전용 `--pool-cache <path>` 옵션을 추가하세요.
   - L1에서 **캐시 미사용 vs 캐시 생성 vs 캐시 재사용**의 JSON 출력이 **바이트 단위 동일**함을 검증하세요(CRLF 안전 해시 포함). `state_hash()`·규칙·`deity 90/90` 불변.

3. [P1 · `P3` + `P4`: `@pytest.mark.slow` 등록 및 `deity 90/90` `session` fixture 통합]
   - `tests/sim/conftest.py`의 `pytest_configure`에 `slow` 마커를 등록해 `PytestUnknownMarkWarning`을 차단하고, 무거운 지문·풀 수집 테스트에 `@pytest.mark.slow`를 표시하세요.
   - *(P4 · 선택 권장)* 26+개 파일에서 중복 계산하는 `deity 90/90` 지문을 `tests/sim/conftest.py`의 `session`-scope 공용 fixture로 통합하세요(기대값 불변; `xdist -n 4`에서는 워커당 1회·최대 4회 실행).

4. [L1 검증 및 제출 (`docs/submissions/S41.md`)]
   - 2단계 L1 준수: 작업 중 `-m "not slow"` + 관련 파일, 제출 직전 1회 `pytest -q -n 4 tests/sim tests/eval`(미설치 시 1코어) + `ruff check` 0건.
   - 제출 보고서에 실제 `-n 4` 소요 시간(이전 27분 대비 단축폭)과 캐시 재사용 효과를 1~2줄로 기록하세요.
```

---

## `[42단계 · 병렬 2]` 6.3 아스트라 (`A40`) 프롬프트 — **새 Codex 채팅창 전용!**

```text
[인수인계 프롬프트 — 새 Codex 채팅용 · A40]
- 역할·범위: 너는 `vic666reg` 프로젝트의 **6.3 아스트라(`A*`, 강화학습·PPO·평가 파이프라인)** 담당이다. 이번 새 채팅에서는 과제 **`A40`** 1건만 수행한다.
  - 기준 `main`: `<H45 확정 예정: PR #... (A39), PR #... (S40), H45 PR 병합 후 최신 main>`
  - 작업 브랜치: `<H45 확정 예정: a40-...>` (최신 `main`에서 분기)
  - 전담 경로(수정 허용): `rl/`, `tests/rl/`, `docs/submissions/A40.md`
  - 수정 금지: `sim/`, `data/`, `tests/sim/` (`S41` 병렬 작업 중!), `bridge/`, `eval/`, `tests/eval/`, `docs/CONTRACT_v*.md`
- 절대 원칙·제약:
  - 공개 정보 원칙(Zero Information Leakage) 및 인간 정석 비주입(Anti-Bias) 엄수
  - `worker_torch=[False]`, RTX 3050 Laptop 4GB 예산 준수(VRAM ≤ 2.5 GB, CPU RAM ≤ 4.0 GB)
  - 모든 신규 옵션은 옵트인, **`Gate-F/G/H/I` 기본 드라이런 SHA-256 4종 100% 불변** (`Gate-I`: `414458fb...`)
- 직전 맥락 요약 (과거 채팅 이력 불필요):
  - Fast-Track `P1~P5` L1 실행 규칙 도입 완료(`HANDOFF.md` 참조).
  - `<H45 확정 예정: 41단계 A39·S40·GPU-28B 실측 3~5줄 요약>`
- 필독 최소 파일 (저장소 전체 탐색 금지):
  - `AGENTS.md`, `docs/HANDOFF.md`
  - `<H45 확정 예정: 관련 제출 보고서·소스 파일만 명시>`
- 완료·제출 규칙 (Phase 42+ 2단계 L1):
  - `ruff check rl tests/rl` (0건), `ruff format --check rl tests/rl`
  - 작업 중(반복): `python -m pytest -q -m "not slow" <신규·관련 테스트 파일>`
  - 제출 직전(1회): **`python -m pytest -q tests/rl tests/eval` (1코어 직렬 기본 — PyTorch/CUDA 및 RAM 4 GB 예산 보호, `-n 4` 비권장; 0 failed)**
  - `docs/submissions/A40.md` 작성 후 `A40: ...` 제목으로 `main` 대상 Ready PR 생성 (**Merge 금지** — 사용자 최종 검토·병합)
```

```text
[본 지시 — A40: <H45 확정 예정: 기술 과제 제목> + L1 2단계 마커(`P3`)]
- 예상 실행 시간 · 권장 `--jobs`: <H45 확정 예정: 예) `tests/rl tests/eval` 직렬 약 17분, `rl.tactical_eval --jobs 4` (GPU 미사용·`worker_torch=False`), 프로파일 단독 실행>

1. [P0 · <H45 확정 예정: 본 기술 과제 항목>]
   - (`H45` 감사 후 확정)

2. [P2 · `P3`: `tests/rl/conftest.py` `slow` 마커 등록 (선택)]
   - `tests/rl/conftest.py`의 `pytest_configure`에 `slow` 마커를 등록하고, 무거운 장기/통합 테스트에 `@pytest.mark.slow`를 표시해 작업 중 반복 실행 시간을 줄이세요(`pytest -q tests/rl tests/eval` 제출 직전 1회 전체 실행 유지, `Gate` SHA-256 4종 불변).
   - *참고(`P1`)*: 노트북 RTX 3050 환경에서 `tests/rl`은 PyTorch/CUDA·`SubprocVecEnv` 경합 방지를 위해 **1코어(직렬) 기본**을 유지합니다.

3. [L1 검증 및 제출 (`docs/submissions/A40.md`)]
   - `ruff check rl tests/rl` (0건), `ruff format --check rl tests/rl`, 제출 직전 1회 `python -m pytest -q tests/rl tests/eval` (0 failed).
```
