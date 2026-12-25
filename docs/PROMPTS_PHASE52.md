# 52단계 작업 프롬프트 (docs/PROMPTS_PHASE52.md)

> **실행 순서 안내 (`AGENTS.md §4.5` · 단일 복붙 블록 적용)**:
> 1. **`[수동 Merge · 선행]`**: `A49` PR #157 · `S49` PR #158 · `H55` PR 순으로 `main` 병합 (`S48` #155 · `H54` #156 기병합 `f977d84`).
> 2. **`[50a1b 승격 · 1줄]`**: `eval.sync_ckpts import-tar C:\Users\User\Downloads\vic666_kag_v8_lr1e4.tar.gz --dest runs\imported_ckpts --push --run-tag kag_v8_ml2_l2_lr1e4` (`Gate-G` 사상 최초 돌파 `contact 0.21875` → `ckpt-latest` 업로드).
> 3. **`[클라우드 2트랙 병렬 · Kaggle Save & Run All]`**: [docs/KAGGLE_GUIDE.md](KAGGLE_GUIDE.md) **트랙 1 (`Gate-H` `king` 돌파)** · **트랙 2 (`v0.6a + b1` 1단계 `T1→T120` `K=1` `yield_gap` 본게임 통합 학습)** 를 병렬 투입합니다.
> 4. **`[52단계 · 2-AI 새 채팅창 병렬 전달]`**: 각 AI별 코드 블록 **1개만 통째로 복사·붙여넣기**하면 인수인계와 본 지시가 한 번에 전달됩니다.
>    - **섹션 1 (`S50` · 새 Claude Code 채팅창 · 병렬 1)**: `S45 §5.1 b4` 옵트인 `amenities`(쾌적도, 18열 채움) + `prince T120 K=1` 200시드 비교.
>    - **섹션 2 (`A50` · 새 Codex 채팅창 · 병렬 2)**: `S49 b3` RL 연동 — `--loyalty` + `--obs-cities-columns {16,20}` CLI 패스스루 + `A49 §4` 12항목(20열 인코더/크리틱 + 무손실 `16→20` 0-패딩 확장).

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

## `[52단계 · 병렬 1 · v0.6b b4 쾌적도]` Claude (`S50`) — **새 Claude Code 채팅창 (1회 복붙)**

```text
[인수인계 및 본 지시 — 새 Claude 채팅용 · S50]
- 역할·범위: 너는 `vic666reg` 프로젝트의 **Claude(`S*`, 시뮬레이터·규칙·L1/L2 검증)** 담당이다. 이번 새 채팅에서는 과제 **`S50`** (`S45 §5.1 b4` 옵트인 `amenities` 구현 + `prince T120 K=1` 200시드 비교) 1건만 수행한다.
  - 기준 `main`: `A49` PR #157, `S49` PR #158, `H55` PR 병합 후 최신 `main` (`S48` #155 · `H54` #156 기병합 `f977d84`)
  - 작업 브랜치: `s50-v06b-b4-amenities` (최신 `main`에서 분기)
  - 전담 경로(수정 허용): `sim/`, `data/`, `tests/sim/`, `docs/submissions/S50.md`
  - 수정 금지: `rl/`, `tests/rl/`, `bridge/`, `eval/`, `tests/eval/`, `docs/CONTRACT_v*.md`, `AGENTS.md`
- 절대 원칙·제약:
  - 공개 정보(FoW) 엄수 · 인간 정석 비주입 · Windows CRLF 호환(`\r\n → \n`)
  - **기본값 100% 하위 호환**: `amenities=False` 기본 꺼짐 → **`deity 90/90` 지문 및 기존 `v0.6a`/`b1`/`b2`/`b3` 해시 100% 불변**
  - **`env.v06` 부분집합 규약 유지** (`amenities`는 켰을 때만 노출; `obs_cities_columns=20`일 때 자국 도시 18열 채움, 외국 도시 16~18열 0 고정)
- 직전 맥락 요약:
  - `S49`(#158)가 `H55`에서 `✅ 통과`(격리 통합 `162 passed`, 로컬 처리량 끔 `+3.54%` / 20열 `-0.88%` / `b1~b3` 누적 `-7.60%`).
  - `H55` 승인 완료: `S49 §3.2` 판단 4건(식량 제외, 목욕탕 칸 복원, 교역로 기억 한정, 단독 활성 허용) 및 `loyalty`는 `K=1` 우선 검증.
  - **`S45 §1.2 · §5.3 #6` 채택**: 인구 3부터 2명당 1 필요 `N(pop)=max(0,(pop-1)//2)`, 사치 자원 1종 가장 부족한 도시 4곳에 +1씩(동률 id순), 궁전 +2 / 목욕탕 +1, 산출 보너스 GS 발췌값 `+20% / +10%` 기본값(⚠️ 확인 필요, 대안 `+10%/+5%` 주석 표기), 반란군 생략, **플레이어 전용 적용**(AI는 보통 `A=0` 고정 — 비대칭 명시).
- 필독 최소 파일 (저장소 전체 탐색 금지):
  - `AGENTS.md`, `docs/submissions/S45.md` (§1.2, §2, §5.1~5.3), `docs/submissions/S49.md`, `docs/submissions/H55.md`
  - `sim/env.py` (`V06_DEFAULTS`, `_V06B_KEYS`, `city_extra_features`), `sim/world.py` (`city_yields`, `_grow`, 사치 자원/목욕탕/궁전), `data/game_constants.json`
  - `tests/sim/deity_fp.py`, `tests/sim/test_s49_defeat_mil_and_b3_loyalty.py`
- 예상 실행 시간 · 권장 `--jobs`: `tests/sim` 클라우드 `-n 4` / 노트북 `-n 2`, 약 8~12분 (200시드 비교 포함).

[구현 요구사항]
1. [P0 · 옵트인 `amenities: bool = False` (`S45 §1.2 · §5.1 b4 · §5.3 #6`)]
   - 기본값 `False`, `_V06B_KEYS` 등록, `ancient`/비불리언 거부. 켰을 때만 상태·`state_hash()`·`env.v06`·`contract_version="0.6"` 반영.
   - `data/game_constants.json`에 `amenities` 수치표 + `calibration_targets` 등록(GS 발췌 `+20%/+10%` 기본값, [백과] `+10%/+5%` 대안 주석 및 `⚠️ 확인 필요` 표기).
   - 계산(플레이어 전용, AI `A=0`): `A = S_lux + S_pal(2) + S_bath(1) - max(0, (pop-1)//2)` (`b5` 전쟁 피로도 `W_city`는 `0` 자리만 예약). 사치 자원 1종당 가장 부족한 도시 4곳(동률 id순) 배분.
   - 단계별 효과(`S45 §1.2`): 산출 보너스(음수 단계는 식량 제외)·성장 보너스(`A <= -5` 시 성장 정지). 반란군은 생략.
   - 관측 18열(`obs_cities_columns=20`): 자국 도시에 `clip(A / 5.0, -2.0, 2.0)`, 외국 도시 `0.0` 고정(`amenities=False` 시 자국도 `0.0`).
   - **한계 명시**: 사치 자원 3종 묶음·유흥 단지 미구현으로 비수도 공급 상한 `+3`(+목욕탕 `+4`)인 점, 플레이어 전용 비대칭을 `S50.md`에 기록.
2. [P0 · `prince T120 K=1` 200시드 비교 (`VIC-Classic`)]
   - `v0.6a + b1 + b2 + b3` vs `+ amenities` (및 `amenities` 단독) `K=1` 200시드 승률·평균 쾌적도·불만 도시 비율·`yield_gap` 분포를 표로 보고하세요(`K=2`는 참고로만 선택 측정).
3. [P1 · L1 검증 및 처리량 A/B]
   - 신규 `tests/sim/test_s50_v06b_b4_amenities.py`:
     ① 기본값(`amenities=False`) `deity_fp 90/90` · `v0.6a` · `b1` · `b2` · `b3` 해시 불변.
     ② `N(pop)` 경계값, 사치 자원 4곳 배분(동률 id순), 궁전/목욕탕 보너스, 모든 `A` 구간(산출·식량 제외·성장 정지) 검증.
     ③ 관측 18열 범위 `[-2, 2]` 및 외국 도시 16~18열 `0` 고정(FoW 무누출).
     ④ 스냅샷 왕복·결정론·옵션 불일치 풀 거부.
   - 짧은 처리량 A/B(끔 ±1% 이내, 켬 -6% 이내, 바이트코드 병기)를 `docs/submissions/S50.md`에 수록하세요.
- 완료·제출 규칙:
  - `ruff check sim tests/sim` (0건), 신규 파일 `ruff format --check`
  - 작업 중(반복): `python -m pytest -q -m "not slow" tests/sim/test_s50_v06b_b4_amenities.py tests/sim/test_s49_defeat_mil_and_b3_loyalty.py`
  - 제출 직전(1회): `python -m pytest -n 4 tests/sim` (로컬 `-n 2`, 0 failed)
  - `docs/submissions/S50.md` 작성 후 `S50: ...` 제목으로 `main` 대상 Ready PR 생성 (**Merge 금지** — 사용자 최종 검토·병합)
```

---

## `[52단계 · 병렬 2 · S49 b3 20열 인코더/크리틱 + --loyalty CLI]` 6.3 아스트라 (`A50`) — **새 Codex 채팅창 (1회 복붙)**

```text
[인수인계 및 본 지시 — 새 Codex 채팅용 · A50]
- 역할·범위: 너는 `vic666reg` 프로젝트의 **6.3 아스트라(`A*`, 강화학습·PPO·평가 파이프라인)** 담당이다. 이번 새 채팅에서는 과제 **`A50`** (`S49 b3` RL 연동: `--loyalty` + `--obs-cities-columns {16,20}` CLI + `A49 §4` 12항목 20열 신경망/무손실 0-패딩 확장) 1건만 수행한다.
  - 기준 `main`: `A49` PR #157, `S49` PR #158, `H55` PR 병합 후 최신 `main` (`S48` #155 · `H54` #156 기병합 `f977d84`)
  - 작업 브랜치: `a50-cities-20col-and-loyalty-cli` (최신 `main`에서 분기)
  - 전담 경로(수정 허용): `rl/`, `tests/rl/`, `docs/submissions/A50.md`
  - 수정 금지: `sim/`, `data/`, `tests/sim/`, `bridge/`, `eval/`, `tests/eval/`, `docs/CONTRACT_v*.md`, `AGENTS.md`
- 절대 원칙·제약:
  - 공개 정보(FoW) 엄수 · 인간 정석 비주입 · `worker_torch=[False]`, RTX 3050 4GB 예산(VRAM ≤ 2.5 GB, CPU RAM ≤ 4.0 GB)
  - **기본 16열 · `loyalty=False` 100% 하위 호환**: **`Gate-F/G/H/I` 기본 드라이런 SHA-256 4종 100% 불변**
  - **`--resume`은 `obs_cities_columns` 불일치 엄격 거부** (`--init-weights` 명시 `16 → 20` 0-패딩 확장만 허용)
- 직전 맥락 요약:
  - `A49`(#157)·`S49`(#158)가 `H55`에서 `✅ 통과`(격리 통합 `162 passed`). `A49 §4` 12항목 설계 메모가 `S49` 구현과 100% 정합함 확인.
  - **사상 최초 `Gate-G` 돌파!**: Kaggle `50a1b`(`v8` 처음부터, `ml2=0.01, l2=0.0002, min_upd=20, lr 1e-4/1.5e-4`)가 `k1 0.906 → k4 0.875 → k8 0.625 → assembly 0.594 → contact 0.219 (@u20)` 최단 완주!
  - `S49` `obs_cities_columns`는 `_NOT_STATE_CONFIG` 표시 옵션(기본 16, 허용 `(16,20)`)으로 스냅샷·`state_hash()`에 들어가지 않으며 `env.observation_space`로 모양을 반환함.
- 필독 최소 파일 (저장소 전체 탐색 금지):
  - `AGENTS.md`, `docs/HANDOFF.md`, `docs/submissions/A49.md` (§4 12항목), `docs/submissions/S49.md` (§2, §6), `docs/submissions/H55.md`
  - `rl/models.py` (`SpatialEntityPolicy`, `InvariantCritic`, `SplitRangedContextHybridPolicy`), `rl/obs_layout.py`, `rl/relay.py` (`parse_sim_args`, `env_config`), `rl/ppo.py`, `rl/mock_env.py`, `rl/run_gate.py`, `rl/eval_compare.py`
  - `tests/rl/test_a48_v7_to_v8_and_b1_cli.py`, `tests/rl/test_a49_peace_cli_and_cloud_opts.py`
- 예상 실행 시간 · 권장 `--jobs`: `tests/rl tests/eval` 직렬 약 10~15분, 신규 테스트 10~20초.

[구현 요구사항]
1. [P0 · `--loyalty` 및 `--obs-cities-columns {16,20}` CLI 패스스루 (`rl/relay.py`, `rl/obs_layout.py`, `rl/run_gate.py`, `rl/eval_compare.py`, `rl/ppo.py`)]
   - `parse_sim_args`에 `--loyalty` (`action="store_true"`, 기본 `False`, `v06_overrides` 생략)를 추가하고, 4진입점 전달·`ancient` 거부 검증.
   - `obs_cities_columns`는 `V06_DEFAULTS` 밖 표시 옵션(`obs_cities_layout`과 동일 계층)으로 `--obs-cities-columns` (`type=int, choices=(16,20), default=16`)를 추가하세요. 기본 `16`일 때는 `env_config`/Gate 명령열에서 생략해 **`Gate-F/G/H/I` SHA-256 4종 불변**을 유지하세요.
   - 체크포인트·`train.jsonl`에 `obs_cities_columns`를 기록하고, 메타데이터 없는 기존 체크포인트는 `16`으로 읽으세요.
2. [P0 · 20열 인코더/크리틱 및 `16 → 20` 무손실 0-패딩 확장 (`rl/models.py`, `rl/ppo.py`, `rl/mock_env.py`)]
   - `A49 §4` 12항목 그대로 구현:
     - `v3~v8` (`SpatialEntityPolicy`): `cities` 인코더 `Linear(16→20, 24)` 선택 확장 (`units` 16열 유지!).
     - `InvariantCritic` (`v6~v8`): 활성 플래그 0과 상대 좌표 4·5를 계속 제외하고 `cities` 첫 층 `Linear(13→17, 32)`.
     - `v1·v2` 별도 인코더는 `obs_cities_columns=20` 요청 시 명시적 `ValueError`로 제한하세요.
     - `--init-weights` 명시 `16 → 20` 확장 시에만 `cities.0.weight`와 `critic.cities.0.weight` 오른쪽에 0열 4개씩 패딩(`strict=True`, 새 옵티마이저, `iteration=0`), `v7(16) → v8(20)` 동시 업그레이드 지원 여부도 명확히 결정·테스트하세요. **`--resume` 불일치 및 `20 → 16` 축소는 엄격 거부.**
     - `rl/mock_env.py`: 기본 `(8,16)` / 선택 `(8,20)`(신규 열 0 초기화).
3. [P1 · 단위 테스트 및 `v0.6a+b1+b2+b3` 드라이런]
   - 신규 `tests/rl/test_a50_cities_20col_and_loyalty_cli.py`:
     ① `--loyalty` 기본 무흔적 · 4진입점 전달 · `ancient` 거부 · `worker_torch=[False]`.
     ② `obs_cities_columns=20`: `Civ6EraEnv` 20+ 스텝에서 `16 → 20` 0-패딩 확장 직후 **신규 4열이 0 또는 임의 유한값일 때** CPU FP32 logits/value `max_diff == 0.0` 등가성 + 역전파 시 신규 4열 독립 갱신 확인 + `InvariantCritic` 순서 불변성.
     ③ `--resume` 열 수 불일치 거부, `20 → 16` 거부, `v1/v2` + `20` 거부.
     ④ **`Gate-F/G/H/I` 기본 드라이런 SHA-256 4종 불변**(`gate_i: 414458fb...`).
   - `v0.6a+b1+b2+b3` (`--loyalty --obs-cities-columns 20 --arch v8`) `K=1` 드라이런 및 Mock 1회 메모리 프로파일(버퍼 +128B/관측 반영, VRAM ≤ 2.5 GB, RAM ≤ 4.0 GB)을 `docs/submissions/A50.md`에 수록하세요.
- 완료·제출 규칙:
  - `ruff check rl tests/rl` (0건), `ruff format --check rl tests/rl`
  - 작업 중(반복): `python -m pytest -q -m "not slow" tests/rl/test_a50_cities_20col_and_loyalty_cli.py tests/rl/test_a49_peace_cli_and_cloud_opts.py tests/rl/test_a48_v7_to_v8_and_b1_cli.py`
  - 제출 직전(1회): `python -m pytest -q tests/rl tests/eval` (1코어 직렬 기본; 0 failed)
  - `docs/submissions/A50.md` 작성 후 `A50: ...` 제목으로 `main` 대상 Ready PR 생성 (**Merge 금지** — 사용자 최종 검토·병합)
```
