# 65단계 작업 프롬프트 (docs/PROMPTS_PHASE65.md)

> **실행 순서 안내 (`AGENTS.md §4.5` · `§4.6` 원스톱 자동화 적용 · `H71`)**:
> 1. **`[선행 자동 완료 — 사상 최초 승률·피트니스 동시 교사 역전 & king k8/k16 돌파!!]`**:
>    - **`B-14` (`b14_conq`, `u35`)**가 200 미학습 시드(`prince b1`)에서 **`69/200 (34.5%, 생존 93.0%, 피트니스 +0.2750, pWarW=28, PASS=11.5%)`**를 기록하며 **인간 코딩 정복 교사(`67/200 = 33.5%, +0.1900`)를 사상 최초로 승률과 피트니스 모두에서 역전**했습니다! (`VIC-Classic` $p=0.0002$ ✅, 교사 대비 `+0.085` 우위 $p=0.186$ ⚠️ → `B-15` **400시드 공식 검증**에서 $p<0.05$ 확정 도전!)
>    - **`B-14b`**는 `b13_conq`에서 출발해 **`king k8 71.9% (+0.606, 10u)` · `king k16 62.5% (+0.475, 15u)`** 성벽 공성을 조기 돌파했습니다! (`k24`는 `lr=5e-5` 과다 변동으로 `u0` `28.1%` 정체 → `B-15b`에서 `b14b_s2_k16` 출발 저학습률 `k20 → k24 → k36` 가동 중!)
>    - **PR #199 (`A62`) · PR #200 (`S62` — `ai_capital_walls` 옵트인 + `t1_anatomy` 성벽/투석기 지표 정식화)** 자동 병합 완료!
> 2. **`[65단계 · 2-AI 새 채팅창 병렬 전달 (100% 상호 무충돌 설계)]`**:
>    - **섹션 1 (`A63` · 새 Codex 채팅창 · 병렬 1)**: 방금 병합된 `S62`(#200)의 **`ai_capital_walls` (`CONTRACT v0.7 §6`)** 옵션을 **`rl/` 전 파이프라인(`rl/relay.py` · `rl/ppo.py` · `rl/eval_compare.py` · `rl/run_gate.py`)에 `--ai-capital-walls`로 패스스루 연결** (`prince + 성벽` 중간 커리큘럼 개통!).
>    - **섹션 2 (`S63` · 새 Claude Code 채팅창 · 병렬 2)**: 완전 읽기 전용(`sim/`·`data/` 수정 0건)으로 방금 병합된 **`S62` 성벽·투석기 해부 도구**를 사용해 ① **`b14_conq` (`69/200`)의 `prince b1` / `prince b1~b5` 진화 및 L2 건전성 감사**, ② **`b14b_s2_k16` (`king k16 62.5%`)이 실제로 투석기 사격·성벽 파괴(`walls_broken_games`)를 배웠는지 검증**해 `B-16b` (`prince + 성벽` vs `king k36→T1`) 최종 경로를 확정합니다.
> 3. **`[완료 후]`**: PR 생성만 해두면 **Gemini(`H*`)** 가 `intake` 1회 → 감사 → `ship --merge-pr` 1회로 총 2회 승인만으로 전체 마감합니다.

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

## `[65단계 · 병렬 1 · --ai-capital-walls (CONTRACT v0.7 §6) rl/ 전 파이프라인 패스스루]` 6.3 아스트라 (`A63`) — **새 Codex 채팅창 (1회 복붙)**

```text
[인수인계 프롬프트 — 새 채팅용]
1. 역할·범위: 너는 `vic666reg`의 **6.3 아스트라(`A*`, 강화학습·PPO·릴레이 커리큘럼)** 담당이다. 이번 새 채팅에서는 과제 **`A63`** (`S62` #200에서 `sim/env.py`에 구현된 `CONTRACT v0.7 §6` 옵트인 규칙 `ai_capital_walls`를 `rl/` 전 파이프라인에 `--ai-capital-walls` CLI 플래그로 안전하게 패스스루 연결) 1건만 수행한다.
   - 기준 `main`: `A62`(#199)·`S62`(#200)·`H71` 병합 후 최신 `main` (`git checkout main && git pull origin main`)
   - 작업 브랜치: `a63-ai-capital-walls-cli-passthrough`
   - 전담 경로(수정 허용): `rl/`, `tests/rl/`, `docs/submissions/A63.md`
   - 수정 금지: `sim/`, `data/`, `tests/sim/`, `bridge/`, `eval/`, `tests/eval/`, `.github/`, `docs/CONTRACT_v*.md`, `AGENTS.md`
2. 절대 원칙·제약 요약:
   - 공개 정보(FoW) 엄수 · 인간 정석 비주입 · `worker_torch=[False]` · RTX 3050 예산(VRAM ≤ 2.5 GB, RAM ≤ 4.0 GB).
   - **100% 하위 호환**: `--ai-capital-walls` 기본값은 `False`이며, 미지정 시 `v06` dict·체크포인트 메타데이터·릴레이 풀·**기존 A56 고정 SHA-256 7종 및 A61/A62 드라이런 출력이 1바이트도 바뀌지 않아야 함**.
   - Ubuntu/Windows CI (`tests/rl`) 100% 통과.
3. 직전 맥락 요약:
   - `S62`(#200)가 `sim/env.py` `V06_DEFAULTS["ai_capital_walls"] = False` 및 `_V06B_KEYS`에 `ai_capital_walls`를 추가 완료했고, `prince + ai_capital_walls=True` 32시드에서 `b13_conq`가 `12승 → 2승`으로 하락함을 실측(`king` 보너스 없이 성벽만 분리 훈련 가능한 중간 단계!).
   - `B-14` (`b14_conq`)가 `prince b1` 200시드에서 **`69/200 (34.5%, +0.275, pWarW=28)`**로 승률·피트니스 모두 교사(`67/200, +0.190`)를 역전했고, `B-14b`가 `king k8 (71.9%) / k16 (62.5%)`을 조기 돌파함. 이제 `B-16b`에서 `prince + --ai-capital-walls` 중간 훈련을 돌릴 수 있도록 `rl/` 패스스루가 필요함.
4. 필독 최소 파일 목록 (저장소 전체 탐색 금지):
   - `AGENTS.md`, `docs/CONTRACT_v0.7.md` (§6 필독), `docs/submissions/S62.md`, `docs/submissions/A62.md`, `docs/submissions/H71.md`
   - `rl/relay.py` (`add_sim_args`·`v06_overrides` 구간), `rl/ppo.py`, `rl/eval_compare.py`, `rl/run_gate.py`, `rl/tactical_eval.py` (해당 시), `tests/rl/test_a46_v06a_cli_passthrough.py`
5. 완료·제출 규칙:
   - `ruff check rl tests/rl` · `ruff format --check rl tests/rl` (위반 0건)
   - 작업 중(반복): `python -m pytest -q -m "not slow" tests/rl/test_a63_ai_capital_walls.py tests/rl/test_a46_v06a_cli_passthrough.py tests/rl/test_a62_rungate_siege_and_card.py`
   - 제출 직전(1회): `python -m pytest -q -m "not slow" tests/rl` (직렬, 0 failed)
   - `docs/submissions/A63.md` 작성 후 `A63: ...` 제목으로 `main` 대상 Ready PR 생성 (**아스트라 자체 Merge 금지 — Gemini(`H*`)가 감사 후 자동 병합**)

[본 지시 — A63 구현 요구사항]
- 예상 실행 시간 · 권장 `--jobs`: 신규 테스트 약 25~45초, `pytest -q -m "not slow" tests/rl` 직렬 약 5~7분.
1. [P0 · `rl/relay.py` · `rl/ppo.py` · `rl/eval_compare.py` · `rl/run_gate.py` (+ `rl/tactical_eval.py` 등 공용 `add_sim_args` 사용처): `--ai-capital-walls` 패스스루]
   - `rl/relay.py`의 공용 `add_sim_args()` / `v06_overrides()` 및 `rl/run_gate.py`의 `sim_flags` 전파 경로에 **`--ai-capital-walls`** (기본 `False`)를 연결해 `rl.relay`, `rl.ppo`, `rl.eval_compare`, `rl.run_gate`, `rl.tactical_eval` 모두에서 동일하게 동작하도록 하세요.
   - **풀·체크포인트 정합성**:
     - `rl.relay --difficulty prince --ai-capital-walls`로 생성한 스냅샷을 `rl.ppo --difficulty prince --ai-capital-walls`가 정상 로드·검증하고, 반대로 `--ai-capital-walls` 여부가 불일치하는 풀/재개 체크포인트는 안전하게 거부(`ValueError`)되는지 확인하세요(기존 `ai_noncapital_walls`·`loyalty` 등 `_V06B_KEYS` 검증 경로와 100% 일관되게!).
     - `rl.run_gate --preset gate_t120 --difficulty prince --ai-capital-walls --include-close-siege --dry-run` 시 `--ai-capital-walls`가 모든 릴레이·PPO·평가 단계에 누락 없이 전달되고, 기본 경로(`prince` 성벽 없음)와 풀/체크포인트가 섞이지 않도록 안전하게 처리(또는 경로 분리/문서 명시)하세요.
2. [P1 · 단위·통합 테스트 (`tests/rl/test_a63_ai_capital_walls.py`)]
   - ① 실제 `Civ6EraEnv` (`prince b1 --ai-capital-walls`)에서 `rl.relay` (`capture_countdown` + `pre_war_countdown` `pw0`) 생성 → `rl.ppo` 1업데이트 학습·재개(`worker_torch=[False]`) → `rl.eval_compare` (`--episodes 1`)까지 엔드투엔드 스모크 통과 확인.
   - ② `--ai-capital-walls` 불일치 릴레이 풀 / `--resume` 거부 확인 + `run_gate --dry-run` 전파 확인.
   - ③ **기존 A56 고정 SHA-256 7종 + A61/A62 드라이런 출력 100% 바이트 불변** 회귀 검증.
```

---

## `[65단계 · 병렬 2 · B-14 (69/200 교사 역전) & B-14b (king k16 62.5%) 성벽/투석기 정밀 해부 (읽기 전용)]` Claude (`S63`) — **새 Claude Code 채팅창 (1회 복붙)**

```text
[인수인계 프롬프트 — 새 채팅용]
1. 역할·범위: 너는 `vic666reg`의 **Claude(`S*`, 시뮬레이터·규칙·L1/L2 검증)** 담당이다. 이번 새 채팅에서는 과제 **`S63`** (방금 병합된 `S62` 성벽·투석기 해부 도구를 사용해 **`B-14` (`b14_conq`, 69/200 교사 역전) 전략 진화·L2 건전성**과 **`B-14b` (`b14b_s1_k8` 71.9% · `b14b_s2_k16` 62.5%)가 실제로 투석기 사격·성벽 파괴를 배웠는지** 정밀 검증하는 **완전 읽기 전용 분석 보고서**) 1건만 수행한다.
   - 기준 `main`: `A62`(#199)·`S62`(#200)·`H71` 병합 후 최신 `main` (`git checkout main && git pull origin main`)
   - 작업 브랜치: `s63-b14-teacher-overtake-and-k16-siege-audit`
   - 전담 경로(수정 허용): `docs/submissions/S63.md` (단독 보고서; 코드·규칙 변경 0건)
   - 수정 금지: `sim/`, `data/`, `tests/sim/`, `rl/`, `tests/rl/`, `bridge/`, `eval/`, `tests/eval/`, `.github/`, `docs/CONTRACT_v*.md`, `AGENTS.md`
2. 절대 원칙·제약 요약:
   - **시뮬레이터 규칙·관측·보상·`action_mask`·`data/`·도구 코드 변경 0건** (`git diff origin/main -- sim data tests/sim` 비어 있음 필수!).
   - 공개 정보(FoW) 엄수 · 재현 가능 SHA-256 표기 (`python -m eval.sync_ckpts pull --release-tag ckpt-b14 --dest runs/synced_ckpts`로 `b14_conq.pt`, `b14b_s1_k8.pt`, `b14b_s2_k16.pt` 확보).
3. 직전 맥락 요약:
   - `B-14` (`b14_conq`, `ckpt-b14`)가 `prince b1` 200시드에서 **`69/200 (34.5%, +0.275, 생존 93.0%, pWarW=28)`**로 승률·피트니스 모두 교사(`67/200 = 33.5%, +0.190`)를 역전했고, 32시드 카드에서 공성추(0.22)·공성탑(0.03)까지 자생 생산함!
   - `B-14b` (`b14b_s1_k8`, `b14b_s2_k16`)는 `king k8 71.9% (+0.606)` · `king k16 62.5% (+0.475)`를 10~15u 만에 돌파했으나 `king T1`은 `1/64 (pWarW=1, fit=-0.0469 교사 동점)`에 머무름.
   - `S62`(#200)에서 `ai_capital_walls`와 `sim/t1_anatomy.py` 성벽/투석기/개전 집결 지표가 `main`에 합류 완료.
4. 필독 최소 파일 목록 (저장소 전체 탐색 금지):
   - `AGENTS.md`, `docs/CONTRACT_v0.7.md`, `docs/submissions/S61.md`, `docs/submissions/S62.md`, `docs/submissions/H71.md`
   - `sim/t1_anatomy.py`, `eval/sync_ckpts.py`
5. 완료·제출 규칙:
   - `git diff origin/main -- sim data tests/sim` 비어 있음 확인, `ruff check sim tests/sim` (위반 0건)
   - `docs/submissions/S63.md` 작성 후 `S63: ...` 제목으로 `main` 대상 Ready PR 생성 (**Claude 자체 Merge 금지 — Gemini(`H*`)가 감사 후 자동 병합**)

[본 지시 — S63 읽기 전용 정밀 감사 요구사항]
- 예상 실행 시간 · 권장 `--jobs`: `sim/t1_anatomy.py --jobs 4` (로컬 `--jobs 2`), 총 4개 실행 약 5~8분.
1. [P0 · `B-14` (`b14_conq`, 69/200) 전략 진화 및 `prince b1~b5` 제로샷 전이 해부 (64시드 `200000..200063`)]
   - `S62` `sim/t1_anatomy.py`로 **`b14_conq`** vs **`VICClassicConquestPolicy`**를 **`prince b1` (64시드)** 및 **`prince b1~b5` (64시드)**에서 나란히 비교하세요:
     - ① `b12_t1` (`pWarW=0`) → `b13_conq` (`pWarW=19`) → `b14_conq` (`pWarW=28`)로 진화하며 **플레이어 개전 순간 집결 병력(승리 vs 비승리)**, `P(93|ready)`, 유닛 생산 구성(전사·투석기·망치·공성탑)이 어떻게 달라졌는지 규명하세요.
     - ② `prince b1~b5` 64시드에서 `b14_conq`가 `S61 §4`의 기준선(`b11_t1` 32/128, `b12b_t1` 25/128) 및 교사 대비 어떤 성적을 내는지(충성도 상실·전쟁 피로 포함) 측정하세요.
     - ③ L2 건전성(규칙 위반/버그 악용 0건) 재확인 + `prince` 규칙 한계 명시.
2. [P0 · `B-14b` (`b14b_s2_k16`, `king k16 62.5%`) 성벽 돌파 진위 검증 (`S61 §5.1` · `S62 §4.5` 핵심 질문!)]
   - **`b14b_s2_k16.pt`** (`ckpt-b14`)와 **`b14_conq.pt`**를 **`prince + --rules-on ai_capital_walls` (32시드 `200000..200031`)** 및 **`king b1` (32시드 `200000..200031`)**에 `S62` `sim/t1_anatomy.py`로 실행해 다음을 직접 판정하세요:
     - ① `b14b_s2_k16`이 `b13_conq` (`S62 §4`: 투석기 34기 중 1발, 망치 지원 0회, `walls_broken_games=1/32`) 대비 **실제로 투석기 성벽 사격 횟수, 망치/공성탑 지원 공격 횟수, `walls_broken_games`, `walls_broken_wins`를 늘렸는가?**
     - ② **결정적 `B-16b` 권고**: `A63`이 `--ai-capital-walls`를 연결한 직후, **`prince + ai_capital_walls` 릴레이(`k8→k16→k24→T1`)로 성벽 돌파를 먼저 완성하는 경로** vs **`king` 직행 (`k20→k24→k36→T1`)** 중 어느 쪽이 승산과 학습 효율이 높은지 데이터 기반으로 권고하세요!
```
