# 54단계 작업 프롬프트 (docs/PROMPTS_PHASE54.md)

> **실행 순서 안내 (`AGENTS.md §4.5` · 단일 복붙 블록 적용)**:
> 1. **`[수동 Merge · 선행]`**: `A51` PR #163 → `S51` PR #164 → `H57` PR 순으로 `main` 병합 (`git checkout main && git pull origin main`).
> 2. **`[I-1 승격 · 1줄]`**: `eval.sync_ckpts import-tar C:\Users\User\Downloads\vic666_kag_i_v8_lr1e4.tar.gz --dest runs\imported_ckpts --push --run-tag kag_i_v8_ml2_l2_lr1e4` (`Gate-I` 돌파 `hp150.pt` Emperor `37.5%` + `k8.pt` `pass 0.5%` → `ckpt-latest` 업로드).
> 3. **`[54단계 · 2-AI 새 채팅창 병렬 전달]`**: 각 AI별 코드 블록 **1개만 통째로 복사·붙여넣기**하면 인수인계와 본 지시가 한 번에 전달됩니다.
>    - **섹션 1 (`S52` · 새 Claude Code 채팅창 · 병렬 1)**: `S51 §1.2` 전쟁 피로도 고영향 교정(점령 도시 4배 상한 + 우선순위 상한 채움 배분) + `prince`/`emperor` `T120` 장기 카운트다운(`k16/k24/k36`) 생성률 실측 + L2 체크리스트 보강.
>    - **섹션 2 (`A52` · 새 Codex 채팅창 · 병렬 2)**: `--war-weariness` CLI 패스스루 + **`rl/relay.py --jobs N` 멀티프로세싱 풀 생성**(`Gate-I` 9h 병목 해소) + `eval_compare --max-turns 120` + `tactical_eval` `emperor/deity` 지원 + `B-4` (`k24` 혼합 `T120`) RTX 3050 프로파일.
> 4. **`[클라우드 B-4 · S52·A52 병합 후 투입]`**: [docs/KAGGLE_GUIDE.md](KAGGLE_GUIDE.md) **셀 B-4** (`--max-turns 120`, `k8.pt` `pass 0.5%` 출발, `k24/k16/k8` 장기 카운트다운 혼합 브릿지).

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

## `[54단계 · 병렬 1 · b5 점령 도시 4배 상한/우선 배분 + T120 k16/k24/k36 실측]` Claude (`S52`) — **새 Claude Code 채팅창 (1회 복붙)**

```text
[인수인계 및 본 지시 — 새 Claude 채팅용 · S52]
- 역할·범위: 너는 `vic666reg` 프로젝트의 **Claude(`S*`, 시뮬레이터·규칙·L1/L2 검증)** 담당이다. 이번 새 채팅에서는 과제 **`S52`** (`S51 §1.2` 전쟁 피로도 고영향 교정 1건 + `prince`/`emperor` `T120` 장기 카운트다운 `k16/k24/k36` 생성률 실측 + L2 체크리스트 보강) 1건만 수행한다.
  - 기준 `main`: `A51` PR #163, `S51` PR #164, `H57` PR 병합 후 최신 `main`
  - 작업 브랜치: `s52-weariness-cap-and-t120-countdown` (최신 `main`에서 분기)
  - 전담 경로(수정 허용): `sim/`, `data/`, `tests/sim/`, `docs/submissions/S52.md`
  - 수정 금지: `rl/`, `tests/rl/`, `bridge/`, `eval/`, `tests/eval/`, `docs/CONTRACT_v*.md`, `AGENTS.md`
- 절대 원칙·제약:
  - 공개 정보(FoW) 엄수 · 인간 정석 비주입 · Windows CRLF 호환(`\r\n → \n`)
  - **기본값 100% 하위 호환**: `war_weariness=False` 기본 꺼짐 → **`deity 90/90` 지문 및 `v0.6a`·`b1`·`b2`·`b3`·`b4` 해시 100% 불변** (`war_weariness=True` 해시만 `🔄 의도된 변경` 명시!)
  - `S51 §1.1` 쾌적도 양수 단계/필요량 식은 위키만으로 재번복하지 않고 **현 상태 동결**(L2 실기 대조 대기).
- 직전 맥락 요약:
  - `S51`(#164)·`A51`(#163)이 `H57`에서 `✅ 통과`(격리 통합 `222 passed`, 로컬 처리량 `off +0.00%` / `b1~b5 vs b1~b4 +0.00%` / `b1~b5 vs main -3.94%`).
  - **`H57` 판정**: `S51 §2` 판단 3건 승인; `§1.1` 쾌적도 2건 동결(L2 대기); `§1.2` 중 정복 전략 영향이 큰 **점령 도시 4배 상한 + 우선순위 배분(외국 기원→인구→전투 거리 상한 채움)** 만 `S52` 보정으로 채택.
  - **`B-3` 실패 원인**: `k8 ↔ T1` 60턴 행동 단절로 `pass 97%` 고착 → `B-4`에서 **`T120` 장기 카운트다운(`k16/k24/k36`) 브릿지**를 도입하기 위해 시뮬레이터 생성률·평균 시작 턴 실측이 필요함.
- 필독 최소 파일 (저장소 전체 탐색 금지):
  - `AGENTS.md`, `docs/CONTRACT_v0.6.md`, `docs/submissions/S51.md` (§1.2, §3, §6), `docs/submissions/H57.md`
  - `sim/world.py` (`city_weariness`, `_fight_begin/end`), `sim/snapshot_pool.py` (`play_to_capture_countdown`), `data/game_constants.json` (`war_weariness`)
  - `tests/sim/deity_fp.py`, `tests/sim/test_s51_v06b_b5_war_weariness.py`
- 예상 실행 시간 · 권장 `--jobs`: `tests/sim` 클라우드 `-n 4` / 노트북 `-n 2`, 약 8~12분 (200시드 비교 포함).

[구현 요구사항]
1. [P0 · `war_weariness=True` 점령 도시 4배 상한 + 우선순위 상한 채움 (`sim/world.py`, `data/game_constants.json`)]
   - `city_weariness()` 배분 규칙을 라운드로빈 대신 공개 위키 우선순위(**① 다른 문명이 세운 점령 도시 우선 → ② 인구 내림차순 → ③ 최근 전투와의 거리(또는 미기록 시 도시 id 오름차순)**)로 도시별 상한까지 채우는 방식으로 변경하세요.
   - 상한: 자국 창건 도시는 `N(pop)`, **점령(원래 타 문명 소유) 도시는 `4 * N(pop)`** (`data/game_constants.json` `war_weariness.occupied_cap_mult: 4` 추가 및 `_note`/`_unverified` 갱신).
   - 기존 `S51` 테스트 기대값 갱신 + 신규 케이스(점령 도시 4배 흡수, 자국 창건 도시 보호, FoW 무누출 — 도시가 기억하는 원소유자만 사용) 추가 후 `🔄 의도된 변경`으로 보고하세요.
2. [P0 · `prince T120 K=1` 200시드 비교 (`VIC-Classic`, `b1~b4` vs `b1~b5_old` vs `b1~b5_new`)]
   - 승률, 평균 `W_city`(수도/비수도/점령 도시), 불만 도시 비율, `yield_gap` 분포, 미배분 비율(`89%` 대비 변화)을 표로 보고하세요(`K=2`는 참고 선택).
3. [P1 · `T120` 장기 카운트다운(`k16, k24, k36`) 생성률 및 시작 턴 실측]
   - `play_to_capture_countdown(..., turns_before_capture=(8, 16, 24, 36))`를 **`prince` (`v0.6a+b1 K=1` 및 `v0.6a+b1~b5 K=1`)** 와 **`emperor` (기본 규칙)** `T120` 각 200시드(또는 예산 내)로 측정해 `k`별 hit율, 시작 턴 분포(min/median/max), 시드당 비용을 보고하세요. (필요 시 `turns_before_capture`에 큰 `k`를 허용하는 최소 수정 포함)
4. [P1 · L1 검증 & 처리량 A/B]
   - `war_weariness=False` `deity_fp 90/90` · `v0.6a` · `b1` · `b2` · `b3` · `b4` 해시 불변 확인.
   - 처리량 A/B(끔 ±1%, 켬 -6%, 누적 -20%, 바이트코드 병기) 및 `S51 §6 #6`을 포함한 L2 체크리스트 요약을 `docs/submissions/S52.md`에 수록하세요.
- 완료·제출 규칙:
  - `ruff check sim tests/sim` (0건), 신규/수정 파일 `ruff format --check`
  - 작업 중(반복): `python -m pytest -q -m "not slow" tests/sim/test_s51_v06b_b5_war_weariness.py tests/sim/test_s50_v06b_b4_amenities.py`
  - 제출 직전(1회): `python -m pytest -n 4 tests/sim` (로컬 `-n 2`, 0 failed)
  - `docs/submissions/S52.md` 작성 후 `S52: ...` 제목으로 `main` 대상 Ready PR 생성 (**Merge 금지** — 사용자 최종 검토·병합)
```

---

## `[54단계 · 병렬 2 · --war-weariness CLI + rl.relay --jobs 병렬화 + B-4 장기 카운트다운 프로파일]` 6.3 아스트라 (`A52`) — **새 Codex 채팅창 (1회 복붙)**

```text
[인수인계 및 본 지시 — 새 Codex 채팅용 · A52]
- 역할·범위: 너는 `vic666reg` 프로젝트의 **6.3 아스트라(`A*`, 강화학습·PPO·평가 파이프라인)** 담당이다. 이번 새 채팅에서는 과제 **`A52`** (`--war-weariness` CLI 패스스루 + `rl/relay.py --jobs N` 멀티프로세싱 풀 생성 + `eval_compare --max-turns 120` + `tactical_eval` `emperor/deity` 지원 + `B-4` `k24` 브릿지 RTX 3050 프로파일) 1건만 수행한다.
  - 기준 `main`: `A51` PR #163, `S51` PR #164, `H57` PR 병합 후 최신 `main`
  - 작업 브랜치: `a52-weariness-cli-and-parallel-relay` (최신 `main`에서 분기)
  - 전담 경로(수정 허용): `rl/`, `tests/rl/`, `docs/submissions/A52.md`
  - 수정 금지: `sim/`, `data/`, `tests/sim/`, `bridge/`, `eval/`, `tests/eval/`, `docs/CONTRACT_v*.md`, `AGENTS.md`
- 절대 원칙·제약:
  - 공개 정보(FoW) 엄수 · 인간 정석 비주입 · `worker_torch=[False]`, RTX 3050 4GB 예산(VRAM ≤ 2.5 GB, CPU RAM ≤ 4.0 GB)
  - **기본 16열 · `war_weariness=False` · `--jobs 1` 100% 하위 호환**: **`Gate-F/G/H/I` 기본 드라이런 SHA-256 4종 100% 불변**, `--jobs 1`과 `--jobs N`의 풀 출력(시드 순서·스냅샷 SHA-256) **결정론적 동일**.
- 직전 맥락 요약:
  - `A51`(#163)·`S51`(#164)이 `H57`에서 `✅ 통과`(격리 통합 `222 passed`).
  - **`I-1` (`Gate-I emperor`) 5단계 전원 통과**: `i1_hp150` `37.5% > conquest 31.2%`; **`i1_k8`은 `pass 0.4~0.9%`로 비수동 능동 기동**. 단, `rl/relay.py:499`가 **1코어 직렬**이라 `emperor` 풀 생성에만 **~9시간** 소요됨!
  - **`B-3` 실패 원인**: `k8 ↔ T1` 60턴 단절(`pass 97%`) + `h1_hp150` 초기 수동(`pass 67.1%`) + `T80` 기본 실행 → **`B-4` (`--max-turns 120`, `i1_k8` 출발, `k24/k16/k8` 혼합 브릿지)** 로 해결.
- 필독 최소 파일 (저장소 전체 탐색 금지):
  - `AGENTS.md`, `docs/CONTRACT_v0.6.md`, `docs/submissions/A51.md`, `docs/submissions/S51.md`, `docs/submissions/H57.md`
  - `rl/relay.py` (`parse_sim_args`, `generate`), `rl/ppo.py`, `rl/run_gate.py`, `rl/eval_compare.py`, `rl/tactical_eval.py`
  - `tests/rl/test_a51_amenities_cli_and_bridge_eval.py`, `tests/rl/test_a46_v06a_cli_passthrough.py`
- 예상 실행 시간 · 권장 `--jobs`: `tests/rl tests/eval` 직렬 약 10~15분, 신규 테스트 20~40초.

[구현 요구사항]
1. [P0 · `--war-weariness` CLI 패스스루 (`rl/relay.py`, `rl/ppo.py`, `rl/run_gate.py`, `rl/eval_compare.py`)]
   - `parse_sim_args`에 `--war-weariness` (`action="store_true"`, 기본 `False`, `v06_overrides` 생략)를 추가하고 4개 진입점에 전달하세요. `ancient` 및 `--amenities` 미지정 단독 사용은 즉시 거부(`ValueError`).
   - `rl/eval_compare.py`에도 `--max-turns {120}` (`medieval` 전용) 옵션을 추가하세요.
   - `Gate-F/G/H/I` 기본 드라이런 SHA-256 4종 불변을 검증하고 `v0.6a+b1~b5 K=1` 20열 드라이런을 보고하세요.
2. [P0 · `rl/relay.py --jobs N` 멀티프로세싱 풀 생성 (`worker_torch=[False]`)]
   - `generate()`의 시드 탐색 루프에 `--jobs` (기본 `1`, `1..64`) 병렬 워커(`spawn` 또는 안전한 청크 분할, 워커 내 `torch` 미임포트 보장)를 추가하세요.
   - **시드 순서 결정론 유지**: 병렬 실행 시에도 오름차순 시드 순서대로 채우고 `size` 달성 시 조기 중단해 `--jobs 1` 결과와 스냅샷 SHA-256이 동일해야 합니다.
   - `rl/run_gate.py`에 `--relay-jobs` (기본 `None`, 미지정 시 드라이런 불변)를 연동하세요.
   - `emperor` 소규모(예: 16~32 스냅샷) `--jobs 1` vs `--jobs 4` 벽시계 단축 배수 및 SHA-256 일치를 실측 보고하세요.
3. [P1 · `rl/tactical_eval.py` 난이도 확장 (`prince`, `king`, `emperor`, `deity`)]
   - 기존 `--difficulty {prince,king}` 제한을 `{prince,king,emperor,deity}`로 확장해 `I-1` 등 `emperor` 체크포인트도 공식 `tactical_eval.py`로 해부할 수 있게 하세요.
4. [P1 · `B-4` (`k24` 혼합 `T120` 20열) RTX 3050 1-update 메모리 프로파일]
   - `runs/imported_ckpts`의 `i1_k8` 또는 `h1_hp150`에서 출발(`16→20` 무손실 확장)해 `--max-turns 120 --relay-ratio 0.5 --steps 1024` (가능 시 `k24` 풀, 아니면 `k8` 풀) 1-update 실측 RSS/CUDA peak reserved/`worker_torch`/`eval_reward`를 기록하세요.
- 완료·제출 규칙:
  - `ruff check rl tests/rl` · `ruff format --check rl tests/rl` (위반 0건)
  - 작업 중(반복): `python -m pytest -q -m "not slow" tests/rl/test_a52_*.py tests/rl/test_a51_amenities_cli_and_bridge_eval.py`
  - 제출 직전(1회): `python -m pytest -q tests/rl tests/eval` (직렬, 0 failed)
  - `docs/submissions/A52.md` 작성 후 `A52: ...` 제목으로 `main` 대상 Ready PR 생성 (**Merge 금지** — 사용자 최종 검토·병합)
```
