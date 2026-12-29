# 66단계 작업 프롬프트 (docs/PROMPTS_PHASE66.md)

> **실행 순서 안내 (`AGENTS.md §4.5` · `§4.6` 원스톱 자동화 적용 · `H72`)**:
> 1. **`[선행 자동 완료 — 사상 최초 king T1 5% 관문 돌파!! (9.4%, +0.0625)]`**:
>    - **`B-15b` (`b15b_k20`)**가 단 한 판의 `king T1` 학습도 없이 제로샷으로 **`king b1` 64시드 `6/64 (9.4%, 생존 96.9%, 피트니스 +0.0625)`**를 기록하며 **사상 최초로 `king` 5% 관문을 돌파**하고, `b14_king0` (`1.6%`)을 통계적으로 압승($p=0.0126$ ✅)·인간 교사 피트니스(`-0.0469`)도 `+0.109` 앞섰습니다! (32시드 로컬 `S62` 해부: `no_war=0`, 선포 `68.8%`, 전선 `8.0기`, 단 투석기 `2.22기/판` 생산에도 성벽 사격은 `0회`로 `S63 §3.3`의 **투석기 전선 미도달 병목** 재확인!)
>    - **`B-15` 400시드 공식 검증**: `b14_conq`가 `134/400 (33.5%, 생존 90.5%, 피트니스 +0.2400)`으로 교사(`141/400 = 35.2%, +0.2000`)와 400시드 동급·피트니스 우위를 확정해(`S63` 풀규칙 `b1~b5` 128시드도 `43/128, +0.242` 신기록!), 이제 **클라우드 연산 100%를 성벽 돌파로 전면 전환**합니다.
>    - **PR #202 (`A63` `--ai-capital-walls` 전 파이프라인 연결) · PR #203 (`S63` 성벽 돌파·투석기 이동 진단)** 자동 병합 완료 → 현재 Kaggle에서 **`B-16` (`b15b_k20` `king T1` + `k20/pw0` 80u, 128시드 `king` 공식 도전) ∥ `B-16b` (`prince + --ai-capital-walls` `k16/k24/pw0 + T1` 80u + `king` 교차 전이)** 가동 중!
> 2. **`[66단계 · 2-AI 새 채팅창 병렬 전달 (100% 상호 무충돌 설계)]`**:
>    - **섹션 1 (`A64` · 새 Codex 채팅창 · 병렬 1)**: `H72` 비편향 감사를 통과한 `S63 §4.3` 제안 ①·⑤ 구현 — **`rl/relay.py`에 공개 성벽 출발 필터 `--require-walled-target`** (특정 유닛 강제 금지! 오직 공개 `known_cities` 성벽 HP > 0만 선별) + **`rl/tactical_eval.py`에 성벽 남은 출발 승률 분리 보고** 추가.
>    - **섹션 2 (`S64` · 새 Claude Code 채팅창 · 병렬 2)**: 완전 읽기 전용(`sim/`·`data/` 수정 0건)으로 ① **`b15b_k20` (`king` 9.4%) 64시드 정밀 해부 + 왜 생산된 투석기(`2.22기/판`)가 전선 2칸에 도달하지 못하는지(이동력/지형/`obs_units_layout` 슬롯/행동 마스크/사격 규칙 중 진짜 병목)** 근본 원인 규명, ② **`S63 §2.3` 충성도 이탈 수도 승리 L2 규칙 확인**.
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

## `[66단계 · 병렬 1 · 공개 성벽 출발 필터 --require-walled-target + 성벽 출발 승률 분리 보고]` 6.3 아스트라 (`A64`) — **새 Codex 채팅창 (1회 복붙)**

```text
[인수인계 프롬프트 — 새 채팅용]
1. 역할·범위: 너는 `vic666reg`의 **6.3 아스트라(`A*`, 강화학습·PPO·릴레이 커리큘럼)** 담당이다. 이번 새 채팅에서는 과제 **`A64`** (`S63 §4.3` 제안 중 `H72` 비편향 감사를 통과한 ① 공개 성벽 출발 상태 필터 `--require-walled-target` + ⑤ `rl/tactical_eval.py`의 성벽 남은 출발 승률 분리 보고 구현) 1건만 수행한다.
   - 기준 `main`: `A63`(#202)·`S63`(#203)·`H72` 병합 후 최신 `main` (`git checkout main && git pull origin main`)
   - 작업 브랜치: `a64-walled-target-relay-and-eval`
   - 전담 경로(수정 허용): `rl/`, `tests/rl/`, `docs/submissions/A64.md`
   - 수정 금지: `sim/`, `data/`, `tests/sim/`, `bridge/`, `eval/`, `tests/eval/`, `.github/`, `docs/CONTRACT_v*.md`, `AGENTS.md`
2. 절대 원칙·제약 요약:
   - **공개 정보(FoW) & Anti-Bias 엄수**:
     - `--require-walled-target`는 **오직 플레이어가 공개적으로 볼 수 있는/기억하는 목표 적 수도의 성벽 HP > 0 (공개 관측/기억 `cities` 텐서 또는 `known_cities`의 공개 성벽 값)** 만 검사해야 함. 안개 속 미발견 성벽을 훔쳐보지 말 것!
     - **특정 유닛(투석기·망치 등) 보유 여부로 필터링 금지** (`H72` 인간 편향 감사 거부 항목 — 문제인 성벽만 제시하고 해법은 RL에 맡김!).
     - 교사 행동·로짓·승패 저장 금지, 보상·행동 마스크 변경 0건.
   - **100% 하위 호환**: `--require-walled-target` 기본값은 `False`이며, 미지정 시 기존 풀·체크포인트·**A56 고정 SHA-256 7종 및 A61/A62/A63 드라이런 출력이 1바이트도 바뀌지 않아야 함**.
   - `worker_torch=[False]`, RTX 3050 예산(VRAM ≤ 2.5 GB, RAM ≤ 4.0 GB), Ubuntu/Windows CI 100% 통과.
3. 직전 맥락 요약:
   - `A63`(#202) 병합 완료(`--ai-capital-walls` 전 파이프라인 연결).
   - `S63`(#203)이 `king k16` 풀의 20/32(62.5%)·`prince+성벽 k16` 풀의 25/32(78.1%)가 **출발 시 이미 성벽이 없는 상태**라 릴레이 승률이 성벽 없는 판으로 부풀어 오름을 규명함.
   - `B-15b` (`b15b_k20`)가 사상 최초로 `king T1` 5% 관문을 **`6/64 (9.4%, 생존 96.9%, 피트니스 +0.0625)`**로 돌파했고, 현재 `B-16` (`king T1`) ∥ `B-16b` (`prince + --ai-capital-walls`)가 가동 중임.
4. 필독 최소 파일 목록 (저장소 전체 탐색 금지):
   - `AGENTS.md`, `docs/CONTRACT_v0.7.md`, `docs/submissions/S63.md` (§3·§4), `docs/submissions/A63.md`, `docs/submissions/H72.md`
   - `rl/relay.py`, `rl/tactical_eval.py`, `rl/run_gate.py`, `tests/rl/test_a63_ai_capital_walls.py`
5. 완료·제출 규칙:
   - `ruff check rl tests/rl` · `ruff format --check rl tests/rl` (위반 0건)
   - 작업 중(반복): `python -m pytest -q -m "not slow" tests/rl/test_a64_walled_target_relay.py tests/rl/test_a63_ai_capital_walls.py`
   - 제출 직전(1회): `python -m pytest -q -m "not slow" tests/rl` (직렬, 0 failed)
   - `docs/submissions/A64.md` 작성 후 `A64: ...` 제목으로 `main` 대상 Ready PR 생성 (**아스트라 자체 Merge 금지 — Gemini(`H*`)가 감사 후 자동 병합**)

[본 지시 — A64 구현 요구사항]
- 예상 실행 시간 · 권장 `--jobs`: 신규 테스트 약 30~50초, `pytest -q -m "not slow" tests/rl` 직렬 약 5~7분.
1. [P0 · `rl/relay.py` (+ `rl/run_gate.py`): 공개 성벽 출발 상태 필터 `--require-walled-target`]
   - `rl/relay.py` (`capture_countdown` 및 `siege_contact` 대상, 기본 `False`)에 옵트인 **`--require-walled-target`** 를 추가하세요:
     - 복원 직후(또는 저장 시점) 공개 관측의 알려진 적 도시 중 **주요 문명 수도(또는 해당 카운트다운 대상 목표 도시)에 성벽이 실제로 남아 있는지(`wall_hp > 0`, 공개 관측/기억 기준!)** 확인해 성벽이 남은 스냅샷만 수확합니다.
     - `prince` 기본(성벽 꺼짐) 등 성벽이 나올 수 없는 설정이 아니면 정상 수확되며, 실제 `Civ6EraEnv`에서 **`prince b1 --ai-capital-walls` (`k16`, `256`시드) 및 `king b1` (`k16`, `256`시드)** 의 실제 수확률을 실측해 `A64.md`에 표로 보고하세요(`B-17` `--max-seeds` 예산 산정 근거!).
     - `--jobs 1` vs `2` 바이트 결정론성 및 기존 풀과의 호환성(`rl/ppo.py`에서 문제없이 로드·학습 가능)을 확인하세요.
   - `rl/run_gate.py` `gate_t120`에도 옵트인 `--require-walled-target` 패스스루를 추가하되, 활성화 시 기존 풀과 섞이지 않도록 경로 접미사(예: `_walled`)를 분리하고 미지정 시 기존 모든 드라이런 출력이 1바이트도 바뀌지 않게 하세요.
2. [P0 · `rl/tactical_eval.py`: 성벽 남은 출발 승률 분리 보고 (`S63 §4.3` 제안 ⑤)]
   - `rl/tactical_eval.py` 결과 JSON/표에 저장된 풀(또는 자체 수집 풀)의 각 시작 상태가 **출발 시 목표 도시에 성벽이 남아 있었는지(`walled_starts`, `walled_win_rate` / `walled_conquests`)** 공개 기준으로 집계해 함께 출력하세요(성벽 없는 풀이면 `walled_starts=0`으로 하위 호환 유지!).
3. [P1 · 단위·통합 테스트 (`tests/rl/test_a64_walled_target_relay.py`)]
   - ① 실제 `Civ6EraEnv` (`prince b1 --ai-capital-walls`)에서 `--require-walled-target --turns-before-capture 16 --size 2 --jobs 2` 수확 → 복원 시 모든 스냅샷이 공개적으로 성벽이 남은 목표 도시를 포함하는지 확인 + `--jobs 1` vs `2` 바이트 일치 + `rl.ppo` 1업데이트 학습(`worker_torch=[False]`) 통과 확인.
   - ② `rl.tactical_eval`에서 혼합 풀(성벽 있음 + 없음)에 대해 `walled_starts`와 `walled_conquests`가 정확히 분리 집계되는지 검증.
   - ③ **기존 A56 고정 SHA-256 7종 + A61/A62/A63 드라이런 출력 100% 바이트 불변** 회귀 검증.
```

---

## `[66단계 · 병렬 2 · b15b_k20 (king 9.4%) 64시드 해부 + 투석기 전선 미도달 근본 원인 진단 + 충성도 수도 L2 확인 (읽기 전용)]` Claude (`S64`) — **새 Claude Code 채팅창 (1회 복붙)**

```text
[인수인계 프롬프트 — 새 채팅용]
1. 역할·범위: 너는 `vic666reg`의 **Claude(`S*`, 시뮬레이터·규칙·L1/L2 검증)** 담당이다. 이번 새 채팅에서는 과제 **`S64`** (`B-15b` `b15b_k20`의 사상 최초 `king T1` 9.4% 돌파 정밀 해부 + **`S63 §3.3`이 포착한 "생산된 투석기(`2.22기/판`)가 왜 전선 2칸에 도달하지 못하는가"의 시뮬레이터/관측/행동 차원 근본 원인 규명** + `S63 §2.3` 충성도 수도 정복 승리 L2 규칙 확인 — **완전 읽기 전용 보고서**) 1건만 수행한다.
   - 기준 `main`: `A63`(#202)·`S63`(#203)·`H72` 병합 후 최신 `main` (`git checkout main && git pull origin main`)
   - 작업 브랜치: `s64-b15b-king-breakthrough-and-catapult-bottleneck`
   - 전담 경로(수정 허용): `docs/submissions/S64.md` (단독 보고서; 코드·규칙 변경 0건)
   - 수정 금지: `sim/`, `data/`, `tests/sim/`, `rl/`, `tests/rl/`, `bridge/`, `eval/`, `tests/eval/`, `.github/`, `docs/CONTRACT_v*.md`, `AGENTS.md`
2. 절대 원칙·제약 요약:
   - **시뮬레이터 규칙·관측·보상·`action_mask`·`data/`·도구 코드 변경 0건** (`git diff origin/main -- sim data tests/sim` 비어 있음 필수!).
   - 공개 정보(FoW) 엄수 · 재현 가능 SHA-256 표기 (`python -m eval.sync_ckpts pull --release-tag ckpt-b15 --dest runs/synced_ckpts`로 `b15b_k20.pt` 확보).
3. 직전 맥락 요약:
   - `B-15b` (`b15b_k20`, `ckpt-b15`, SHA-256 `4048af48f9...`)가 **제로샷으로 `king T1` 64시드 `6/64 (9.4%, 생존 96.9%, 피트니스 +0.0625)`**을 달성해 사상 최초로 `king` 5% 관문을 돌파함(`b14_king0` 대비 $p=0.0126$ ✅, 교사 피트니스 `-0.0469` 대비 `+0.109` 우위!).
   - 그러나 `H72`의 32시드 로컬 `S62` 해부에서 `b15b_k20`이 판당 **투석기 `2.22기`·망치 `0.62기`**를 생산하고도 성벽 타격 `174회`가 전부 전사(`3.1 피해/타`)였고 투석기 타격은 `0회`였음(`S63 §3.3`: 사격 기회가 오면 18회 중 15회 쏘는데, **투석기가 아예 적 수도 2칸 안에 도착하지 못함!**).
   - 또한 `S63 §2.3`에서 풀규칙 `b1~b5` 교사 1판(시드 `200024`, T73)이 충성도 이탈로 얻은 수도로 정복 승리한 사례가 보고됨(`⚠️ 확인 필요`).
4. 필독 최소 파일 목록 (저장소 전체 탐색 금지):
   - `AGENTS.md`, `docs/CONTRACT_v0.7.md`, `docs/submissions/S62.md`, `docs/submissions/S63.md`, `docs/submissions/H72.md`
   - `sim/t1_anatomy.py`, `sim/env.py` (유닛 관측 슬롯·이동/사격 액션 마스크 구간), `sim/world.py` (투석기 이동 후 사격 규칙·충성도 수도 승리 판정 구간), `eval/sync_ckpts.py`
5. 완료·제출 규칙:
   - `git diff origin/main -- sim data tests/sim` 비어 있음 확인, `ruff check sim tests/sim` (위반 0건)
   - `docs/submissions/S64.md` 작성 후 `S64: ...` 제목으로 `main` 대상 Ready PR 생성 (**Claude 자체 Merge 금지 — Gemini(`H*`)가 감사 후 자동 병합**)

[본 지시 — S64 읽기 전용 정밀 진단 요구사항]
- 예상 실행 시간 · 권장 `--jobs`: `sim/t1_anatomy.py --jobs 4` (로컬 `--jobs 2`), 64시드 + 투석기 추적 탐침 총 약 5~8분.
1. [P0 · `b15b_k20` (`king` 9.4%) 64시드 정밀 해부 (`200000..200063`, `king b1` & `prince + ai_capital_walls`)]
   - `b15b_k20.pt` (`ckpt-b15`)를 `king b1` 64시드 및 `prince + --rules-on ai_capital_walls` 64시드에서 `sim/t1_anatomy.py`로 실행해 다음을 밝히세요:
     - ① `king` 6승의 내역: 성벽 없는 T35 이전 속공 승 몇 판 vs 실제 성벽을 허문 승리(`walls_broken_wins`) 몇 판인가? (`b14b_s2_k16` 1승 대비 무엇이 바뀌어 6승으로 뛰었는가?)
     - ② `prince + ai_capital_walls` 64시드에서 `b15b_k20`이 `b14_conq` (3/64) 및 교사 (14/64) 대비 몇 승 / `walls_broken_games` / `walls_broken_wins`를 기록하는가?
2. [P0 · 핵심 미스터리 규명 — 왜 생산된 투석기(`2.22기/판`)가 전선 2칸에 도달하지 못하는가?]
   - `b15b_k20` (`king` 64시드)과 교사(`VICClassicConquestPolicy`, `king` 64시드)의 모든 투석기 유닛의 생애(생산 시점 → 턴당 이동/대기/요새화/사격 선택 비율 → 적 수도까지의 최소 거리 분포 → 사망 원인 및 사망 시점)를 읽기 전용 탐침으로 추적해 아래 4가설을 정량 분해하세요:
     - **가설 A (이동/대기 행동 쏠림)**: 투석기가 이동 대신 `PASS`/`FORTIFY`를 고르거나 반대 방향으로 가는가?
     - **가설 B (`obs_units_layout` / 관측 표현 한계)**: 전사 30~50기 사이에 투석기 2기가 끼었을 때, **현재 활성 유닛이 투석기(공성 클래스·사거리 2·이동 후 사격 불가 등)임을 `obs`가 명확히 구분해 주는가**? (유닛 관측 열과 `global`/활성 유닛 피처에서 투석기 식별 가능성 직접 점검!)
     - **가설 C (행동 규칙 제약)**: "이동 후 같은 턴 사격 불가" 규칙·지형(언덕/숲 이동력 소모)·전사 군집으로 인한 **길막(1유닛/타일 충돌)** 때문에 투석기가 전선 뒤에 갇히는가?
     - **가설 D (생존/호위 실패)**: 전선에 가다가 야만인·AI 원거리 반격에 먼저 파괴되는가?
   - 규명 결과에 따라 **`S65`/`A65`에 필요한 개선안(관측/표현/커리큘럼, 규칙 무변경·비편향 범위)**을 우선순위 1~2개로 제안하세요.
3. [P1 · `S63 §2.3` 충성도 이탈 수도 승리 L2 규칙 판정]
   - 실제 문명 6(Gathering Storm) 공개 규칙(문명백과/위키 기준)에서 **충성도 이탈로 자유도시를 거쳐 평화 편입한 타 문명의 원래 수도가 정복 승리(원래 수도 보유) 조건에 포함되는지** 확인해 `sim/world.py` 현재 동작이 `✅ 통과`(실제 규칙 일치)인지 `❌ 실패`(수정 필요)인지 판정하세요.
```
