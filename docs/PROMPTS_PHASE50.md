# 50단계 작업 프롬프트 (docs/PROMPTS_PHASE50.md)

> **실행 순서 안내 (`AGENTS.md §4.5` · 단일 복붙 블록 적용)**:
> 1. **`[수동 Merge · 선행]`**: `S47` PR #151 및 `H53` PR 순으로 `main` 병합 (`A47` PR #150 기병합 `5af3d39`).
> 2. **`[50단계 · 2-AI 새 채팅창 병렬 전달]`**: 각 AI별 코드 블록 **1개만 통째로 복사·붙여넣기**하면 인수인계와 본 지시가 한 번에 전달됩니다.
>    - **섹션 1 (`A48` · 새 Codex 채팅창 · 최우선 `P0`)**: **`v7 → v8` 무손실 워밍업 업그레이드** (`context.0.* → ranged_context.0.*`, `max_diff=0.0`) + **`rl/relay.py` `b1` 2플래그 추가** + **`rl/run_gate.py` `v0.6a/b1` 패스스루**.
>    - **섹션 2 (`S48` · 새 Claude Code 채팅창 · 병렬 2)**: `S45 §5.1` **`b2` 옵트인 `peace_treaty`** (`PH_CITY` 92번 재사용, 기본 꺼짐) + **`v0.6a + b1` (`prince T120 K=1/K=2`) 200시드 기준선 재측정**.
> 3. **`[39차 GPU-37 · A48 병합 직후]`**: `r36_k8_best(v7)→v8` 무손실 업그레이드 + `ml2=0.01` + `l2=0.0002` + `lr 5e-5/1e-4`로 `assembly → contact` 돌파 → Kaggle 트랙 B 진입!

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

## `[50단계 · 병렬 1 · 최우선 P0]` 6.3 아스트라 (`A48`) — **새 Codex 채팅창 (1회 복붙)**

```text
[인수인계 및 본 지시 — 새 Codex 채팅용 · A48]
- 역할·범위: 너는 `vic666reg` 프로젝트의 **6.3 아스트라(`A*`, 강화학습·PPO·평가 파이프라인)** 담당이다. 이번 새 채팅에서는 과제 **`A48`** 1건만 수행한다.
  - 기준 `main`: `S47` PR #151, `H53` PR 병합 후 최신 `main` (`A47` PR #150 기병합 `5af3d39`)
  - 작업 브랜치: `a48-v7-to-v8-upgrade-and-b1-cli` (최신 `main`에서 분기)
  - 전담 경로(수정 허용): `rl/`, `tests/rl/`, `docs/submissions/A48.md`
  - 수정 금지: `sim/`, `data/`, `tests/sim/`, `bridge/`, `eval/`, `tests/eval/`, `docs/CONTRACT_v*.md`, `AGENTS.md`
- 절대 원칙·제약:
  - 공개 정보(FoW) 엄수 · 인간 정석 비주입(대칭 수학적 정규화/등가 가중치 초기화만 허용)
  - `worker_torch=[False]`, RTX 3050 4GB 예산(VRAM ≤ 2.5 GB, CPU RAM ≤ 4.0 GB)
  - **`--resume`은 기존대로 아키텍처 불일치를 엄격 거부** (`--init-weights` 명시 `v7 → v8` 업그레이드만 허용)
  - **`Gate-F/G/H/I` 기본 드라이런 SHA-256 4종 100% 불변** (`gate_i: 414458fb...`)
- 직전 맥락 요약:
  - `GPU-36`(`v8`, `ml2=0.01`, `l2=0.0`, `lr 1e-4/1.5e-4`)에서 `PASS+FORT 0.0~0.1%` 완전 박멸 및 `r38_k8_last` `≥9 [C] 24.8→38.0%`, `pp 54.4→37.4%`, `RNG 96.1%` 적중.
  - 그러나 ① `ranged_context` 콜드스타트 + `k2 u0` 단락으로 `k8` 진입 시 `RNG 0.0%` → 전반 연패로 거리 `2..3` 회피(`45.0→30.6%`) 선행 학습, ② `l2=0.0` 분산 팽창(`R +3.57`, `ranged +84.0%`)으로 `k8 best 0.219 @ u5`에 그침.
  - `H53` 실증: `r36_k8_best`(`v7`, `k8 40.6%`, `RNG 89.3%`)의 `context.0.{weight,bias}`를 `v8` `ranged_context.0.{weight,bias}`로 복제하면 실제 `Civ6EraEnv` 40스텝에서 **`max_logit_diff = 0.000e+00`, `max_val_diff = 0.000e+00`**.
  - `S47`(#151)이 `conquest_edge_fixes`, `rome_capture_effects` (`b1`) 옵트인 2종을 추가했고, `env.v06`에는 켰을 때만 노출되도록 유지함(`A46` 테스트 호환).
- 필독 최소 파일 (저장소 전체 탐색 금지):
  - `AGENTS.md`, `docs/HANDOFF.md`, `docs/submissions/H53.md`
  - `rl/models.py` (`SplitRangedContextHybridPolicy`), `rl/ppo.py` (`PPO.restore`, `train` `init_weights`/`arch` 분기), `rl/relay.py` (`parse_sim_args`, `v06_overrides`), `rl/run_gate.py`
  - `tests/rl/test_a46_v06a_cli_passthrough.py`, `tests/rl/test_a47_v8_and_mean_logit_l2.py`
- 예상 실행 시간 · 권장 `--jobs`: `tests/rl tests/eval` 직렬 약 10~15분, 신규 테스트 5~15초.

[구현 요구사항]
1. [P0 · `v7 → v8` 무손실 워밍업 업그레이드 (`rl/ppo.py`, `rl/run_gate.py`)]
   - `--init-weights` 경로가 `arch == "v7"`이고 사용자가 `--arch v8`을 명시한 경우(단, **`--resume`에서는 절대 허용하지 않고 기존 `ValueError` 유지**):
     - 체크포인트 `state_dict`에 `ranged_context.0.weight = context.0.weight.clone()`, `ranged_context.0.bias = context.0.bias.clone()`를 복제해 `v8`에 `strict` 로드하고, 옵티마이저 상태는 워밍업 규약에 맞게 새로 초기화하세요(`train.jsonl`에 `upgraded_from_arch="v7"` 같은 단순 메타가 필요하면 선택 추가, 기본 경로 무변경).
     - 그 외 아키텍처 불일치(`v6→v8`, `v8→v7`, `v5→v7` 등)는 기존대로 `ValueError`로 엄격 거부하세요.
   - `rl/run_gate.py`에서도 `--init-weights`로 `v7`을 받고 `--arch v8`을 지정한 `from_stage` 실행이 자연스럽게 통과하는지 확인하세요.
2. [P0 · `S47` `b1` 2플래그 CLI 추가 (`rl/relay.py`) + `rl/run_gate.py` `v0.6a/b1` 패스스루]
   - `rl/relay.py` `parse_sim_args`에 `--conquest-edge-fixes`, `--rome-capture-effects` (`action="store_true"`)를 추가하세요(기본 `False`, `v06_overrides`에서 기본값이면 생략 → `v0.4` 무흔적 유지).
   - `rl/eval_compare.py`, `rl/ppo.py`, `rl/relay.py` 세 진입점이 모두 공용 `parse_sim_args`를 통해 `b1` 옵션을 자동 수용하는지 테스트하세요.
   - `rl/run_gate.py`에도 `v0.6a` 4플래그 + `b1` 2플래그를 옵트인 패스스루로 연결하세요(기본값일 때 명령열 무변경 → **`Gate-F/G/H/I` SHA-256 4종 불변**).
3. [P1 · 단위 테스트 및 39차 `GPU-37` `--dry-run`]
   - 신규 `tests/rl/test_a48_v7_to_v8_and_b1_cli.py`:
     ① `v7 → v8` `--init-weights` 업그레이드 직후 `Civ6EraEnv` 20+ 스텝 로짓·가치 최대 오차 `0.0` (`torch.equal` 또는 `atol=0`), `--resume` 불일치 거부, 허용 외 전환(`v6→v8`, `v8→v7`) 거부.
     ② `v7 → v8` 업그레이드 후 역전파 시 `context`와 `ranged_context`가 즉시 독립적으로 갱신됨 확인.
     ③ `rl.relay` / `rl.ppo` / `rl.eval_compare` / `rl.run_gate`에서 `--conquest-edge-fixes`, `--rome-capture-effects` 기본 무흔적 및 옵트인 전달·거부(`ancient` 등) 검증.
     ④ **`Gate-F/G/H/I` 기본 드라이런 SHA-256 4종 불변**(`gate_i: 414458fb...`).
     ⑤ `worker_torch=[False]`.
   - 39차 `GPU-37` (`r36_k8_best` `v7 → v8` 출발, `assembly(min_upd=25) → contact(70)`, `--logit-mean-l2-coef 0.01 --logit-l2-coef 0.0002 --lr 5e-5 --lr-max 1e-4 --eval-at-start`) 드라이런 명령·결과를 `docs/submissions/A48.md`에 수록하세요.
   - 평가 재현성: 체크포인트 내부 `iteration` 및 평가 장치/정밀도/배치 방식 병기.
- 완료·제출 규칙:
  - `ruff check rl tests/rl` (0건), `ruff format --check rl tests/rl`
  - 작업 중(반복): `python -m pytest -q -m "not slow" tests/rl/test_a48_v7_to_v8_and_b1_cli.py tests/rl/test_a46_v06a_cli_passthrough.py tests/rl/test_a47_v8_and_mean_logit_l2.py`
  - 제출 직전(1회): `python -m pytest -q tests/rl tests/eval` (1코어 직렬 기본; 0 failed)
  - `docs/submissions/A48.md` 작성 후 `A48: ...` 제목으로 `main` 대상 Ready PR 생성 (**Merge 금지** — 사용자 최종 검토·병합)
```

---

## `[50단계 · 병렬 2 · v0.6b b2 강화 + 기준선 재측정]` Claude (`S48`) — **새 Claude Code 채팅창 (1회 복붙)**

```text
[인수인계 및 본 지시 — 새 Claude 채팅용 · S48]
- 역할·범위: 너는 `vic666reg` 프로젝트의 **Claude(`S*`, 시뮬레이터·규칙·L1/L2 검증)** 담당이다. 이번 새 채팅에서는 과제 **`S48`** (`S45 §5.1` **`b2` 옵트인 `peace_treaty`** 구현 + `v0.6a + b1` 200시드 기준선 재측정) 1건만 수행한다.
  - 기준 `main`: `S47` PR #151, `H53` PR 병합 후 최신 `main` (`S44` #140, `S45` #143, `S46` #148 기병합)
  - 작업 브랜치: `s48-v06b-b2-peace-treaty` (최신 `main`에서 분기)
  - 전담 경로(수정 허용): `sim/`, `data/`, `tests/sim/`, `docs/submissions/S48.md`
  - 수정 금지: `rl/`, `tests/rl/`, `bridge/`, `eval/`, `tests/eval/`, `docs/CONTRACT_v*.md`, `AGENTS.md`
- 절대 원칙·제약:
  - 공개 정보(FoW) 엄수 · 인간 정석 비주입 · Windows CRLF 호환(`\r\n → \n`)
  - **`peace_treaty=False` 기본 꺼짐** → **`v0.4` `deity 90/90` 지문 및 기존 `v0.6a`/`b1` 해시 100% 불변!**
  - **`env.v06` 부분집합 규약 유지** (`S47`과 동일하게 새 키는 켰을 때만 `env.v06`에 노출 → `A46` 정확 일치 단언 호환).
- 직전 맥락 요약:
  - `S47`(#151)이 `H53` 감사에서 `✅ 통과` 확정(로컬 Windows 처리량 `-0.02%`, `deity_fp 90/90` 및 `A46` 호환 완료).
  - `S47` `prince T120 K=2` 60판 실측에서 승리가 `1판→5판`으로 변동하여 `S46` `K=2` 기준선(2.5%) 재측정이 필요함.
  - `H53` 사전 확인 완료: `rl/`에서 행동 `92`번은 `rl/mock_env.py`만 사용하며(`rl/models.py` 충돌 없음), **`PH_CITY` 92번 재사용(A안)** 진행 확정.
  - `S45 §5.3` 채택 수치: 최소 전쟁 `10턴`, 휴전 `10턴`, 거절 후 재제안 대기 `5턴`, 온라인 속도 보정 없음 (`calibration_targets` + `⚠️ 확인 필요` 표기).
- 필독 최소 파일 (저장소 전체 탐색 금지):
  - `AGENTS.md`, `docs/submissions/S45.md` (§1, §3, §5.1~5.3), `docs/submissions/S47.md`, `docs/submissions/H53.md`
  - `sim/env.py` (`V06_DEFAULTS`, `_V06B_KEYS`, `_v06_options`, `PH_CITY` 행동 마스크/실행), `sim/world.py` (`at_war`, `defeat_known`, `declare_war_candidates`, `_ai_war_check`, `_check_elimination`), `data/` 규칙 테이블
  - `tests/sim/deity_fp.py`, `tests/sim/test_s47_v06b_b1.py`
- 예상 실행 시간 · 권장 `--jobs`: `tests/sim` 클라우드 `-n 4` / 노트북 `-n 2`, 약 5~10분 (기준선 200시드 포함).

[구현 요구사항]
1. [P0 · 옵트인 `peace_treaty: bool = False` (`S45 §1`, `§5.1 b2`, `§5.3 #2/#3`)]
   - 기본값(`False`)일 때 `config`/`state_hash`/`contract_version`/`env.v06` 무흔적. 켜지면 `contract_version = "0.6"`(및 `SnapshotPool.check_env` 불일치 거부), `ancient` 단계·비불리언 거부.
   - 행동 공간: `PH_CITY` **92번 재사용** (대상은 `declare_war_nearest`와 대칭인 공개 기억 기반 최근접 강화 가능 주요 문명).
   - 규칙: `data/` 수치 테이블 + `calibration_targets`에 기본값 분리(최소 전쟁 `10턴`, 휴전 `10턴`, 거절 후 `5턴` 대기, 온라인 속도 보정 없음 — `⚠️ 확인 필요`). 강화 자체에 보상/벌점 없음(`peace_count`·`war_turns` 지표만 추가).
   - **FoW 엄수 (`S45 §3`, `defeat_known` 연계)**:
     - 안개 속에서 멸망한 문명(`conquest_edge_fixes=True` & `alive=False` & `defeat_known=False`)은 강화 마스크에서 살아 있는 문명과 동일하게 노출하되, 강화 제안 시 **거절 처리**(5턴 대기)하여 멸망 사실을 누출하지 마세요.
     - 휴전 중인 문명은 선전포고(93)·AI 선전포고 모두 차단, 휴전 만료 시 재개 가능.
     - (참고: `S45 §2` 19열 외교 상태 관측은 `b3` 범위이므로 이번 PR은 관측 shape `(8, 16)` 유지!)
2. [P0 · `v0.6a + b1` (`prince T120 K=1 / K=2`) 200시드 기준선 재측정]
   - `VIC-Classic` `conquest` 정책으로 `v0.6a + conquest_edge_fixes + rome_capture_effects` (`prince`, `T120`, `K=1`·`K=2`, 각 200시드) 및 `peace_treaty` 단독/병합 200시드 승률·`peace_count`·`war_turns`·`yield_gap` 분포를 `docs/submissions/S48.md`에 표로 보고하세요. (`S47` 60판 `1→5판` 변동의 원인도 200시드 기준으로 확인.)
3. [P1 · L1 검증 및 처리량 A/B]
   - 신규 `tests/sim/test_s48_v06b_b2.py`:
     ① 옵션 끔 시 `deity_fp` 90/90 지문 및 `v0.6a`/`b1` 해시 불변, `env.v06` 무흔적.
     ② 최소 전쟁 10턴·휴전 10턴·거절 5턴 대기 경계값, 휴전 중 선전포고(93)/AI 전쟁 차단 및 만료 후 해제.
     ③ FoW: 안개 속 멸망 문명에 대한 강화(92) 마스크 불변 + 제안 시 거절 처리로 관측·마스크 무누출 검증.
     ④ 스냅샷 저장·복원·결정론·옵션 불일치 풀 거부 및 `state_hash()` 일치.
     ⑤ `peace_count`/`war_turns` 지표, 보상/벌점 0건 확인.
   - 짧은 처리량 A/B(끔 vs 켬, 목표: 끔 ±1% 이내, 켬 -6% 이내)를 `docs/submissions/S48.md`에 수록하세요.
- 완료·제출 규칙:
  - `ruff check sim tests/sim` (0건; 신규 파일 `ruff format --check` 통과)
  - 작업 중(반복): `python -m pytest -q -m "not slow" tests/sim/test_s48_v06b_b2.py`
  - 제출 직전(1회): `python -m pytest -q -n 2 tests/sim` (클라우드 `-n 4`, 0 failed)
  - `docs/submissions/S48.md` 작성 후 `S48: ...` 제목으로 `main` 대상 Ready PR 생성 (**Merge 금지** — 사용자 최종 검토·병합)
```
