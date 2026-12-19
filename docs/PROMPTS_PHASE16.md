# 16단계 AI별 병렬 작업 프롬프트 (docs/PROMPTS_PHASE16.md)

> **실행 순서 안내 (병렬 가능! + 사용자 RTX 3050 Gate-C 징검다리 동시 진행 가능)**:
> 1. **`[선행 · 지금 사용자 진행]`**: 열려 있는 **`A15` (PR #46)**, **`S15` (PR #47)**, **`H16` (PR #48)** 세 PR을 모두 `main`에 병합합니다 (충돌 0건 확인 완료, 병합 순서 무관).
> 2. **`[16단계 · 병렬 · PR #46 + #47 + #48 병합 직후 동시 전달]`**: 아래 **Claude (`S16`)** 와 **6.3 아스트라 (`A16`)** 프롬프트를 **서로 기다리지 않고 동시에 전달**하세요.
>    - **병렬 가능 이유**:
>      - **Claude (`S16`)**는 `sim/`·`data/`·`tests/sim/`에서 Civilization VI GS 공개 위키로 확정된 **`MEDIEVAL_WALLS` 규칙 버그(`wall_hp 300→200`, 표준 생산 `225→220`)**를 보정하고, `ancient 40/40` · `classical 30/30` 100% 불변 확인 + `medieval 20/20` 지문 `🔄 의도된 변경` 재기준화 + 60시드 중세 사다리 재측정을 수행합니다.
>      - **6.3 아스트라 (`A16`)**는 `rl/`·`tests/rl/`에서 RTX 3050 Gate-B의 `hp50→contact` 절벽(파국적 망각)을 구조적으로 해소하는 **다중 풀 혼합(`--relay-pool A,B --relay-pool-weights 0.75,0.25`)** + `S15`의 **비중복 HP 구간(`--min-known-hp` / `--ladder-bands`) 및 목표 개수 시드 탐색(`--max-seeds`)**을 구현하고, 순수 점프 vs 혼합 징검다리 대조 실험을 수행합니다.
>      - 전담 디렉터리가 완전히 분리되어 충돌 0건입니다.
> 3. **`[병행 · 사용자 RTX 3050 Gate-C]`**: PR #46·#47·#48 병합 후 노트북에서 `git pull origin main`을 실행하면, 방금 병합된 `A15`의 **`--ladder-hp` + `--relay-max-turns` + `--eval-relay-pool`**로 [docs/LOCAL_RTX3050_GUIDE.md](LOCAL_RTX3050_GUIDE.md) §3 **Gate-C (`runs/rtx13_hp50/latest.pt` → `hp75 → hp100 → hp150 → contact`)**를 바로 시작하실 수 있습니다! (`rtx_t1` 30시드 `eval_compare`는 생략하세요.)

---

## `[16단계 · 병렬 1 · PR #46 + #47 + #48 병합 직후 전달]` Claude (`S16`) 프롬프트

> 아래 블록 전체를 복사해 Claude에게 그대로 전달하세요.

```text
PR #47은 main에 병합 완료했습니다. PR #47 리뷰/CI 대기는 종료하시고, Gemini의 H16 통합 감사 및 CONTRACT v0.3.5 확정에 따라 아래 S16 작업으로 바로 이어가 주세요.
(S15의 훌륭한 진단 감사합니다! Civilization VI Gathering Storm 공개 위키 교차 검증 결과, `MEDIEVAL_WALLS`는 고대 성벽 `100` 위에 `+100` 추가(누적 최대 `200`), GS 표준 생산 비용 `220`(온라인 `110`)이 맞고 기존 `300`은 르네상스 성벽 수치 오기였음이 확정되었습니다!)

[vic666reg — S16: `CONTRACT v0.3.5` 중세 성벽(`MEDIEVAL_WALLS`) 공개 위키 버그 보정 + 중세 지문 재기준화 + 60시드 사다리 재측정]

최신 `main`(PR #46 + #47 + #48 병합 후)에서 `s16-medieval-walls-v035-fix` 브랜치를 만들고, `docs/CONTRACT_v0.3.md` §2.1·§5.4(`v0.3.5`)와 `docs/submissions/H16.md`를 확인한 뒤 아래 작업을 진행해 주세요.
(전담 디렉터리: `sim/`, `data/`, `tests/sim/`, 보고서: `docs/submissions/S16.md`만 수정)

1. `MEDIEVAL_WALLS` 공개 위키 수치 보정 (`data/`, `sim/`, `stage="medieval"` 전용)
   - 출처: Civilization VI Wiki (`Ancient_Walls_(Civ6)`, `Medieval_Walls_(Civ6)`, Gathering Storm) — `data/*.json` 메타데이터에 출처를 명시하세요.
   - `MEDIEVAL_WALLS` 외곽 방어력(추가 `wall_hp`): 기존 `+200` (누적 `300`) → **`+100` (누적 최대 `200`, 고대 `100` + 중세 `100`)**로 수정하세요.
   - `MEDIEVAL_WALLS` 생산 비용: 기존 표준 `225` (온라인 `112.5`) → GS 공식 표준 **`220` (온라인 `110`)**로 수정하세요.
   - 도시 전투력 보너스(`+3`, 누적 `+6`) 및 나머지 고대·고전·중세 규칙(측면/약탈 등 신규 메커닉은 이번 PR에서 추가하지 않음!)은 그대로 유지합니다.
   - **관측/행동 공간 불변**: `obs` 8키 shape/dtype 및 `Discrete(96)`은 100% 유지하되, 관측 정규화(`wall_hp / ...`)가 `300.0` 또는 `200.0` 등 어떤 상수를 쓰는지 확인해 일관성과 계약 호환성(`eval/contract_checker.py`)을 유지하세요.

2. 하위 호환 검증 & `stage="medieval"` 지문 재기준화 (`🔄 의도된 변경`)
   - **`stage="ancient"` (`40/40`) 및 `stage="classical"` (`30/30`) 지문은 기존과 100% 바이트 동일**해야 합니다 (`S15` 다이제스트 그대로 통과 필수!).
   - **`stage="medieval"` (`20/20`)**: `MEDIEVAL_WALLS` 보정에 따른 `🔄 의도된 변경`으로, 20개 중세 `deity` 지문 중 실제로 바뀐 시드 수와 새 다이제스트를 `tests/sim/` 및 `docs/submissions/S16.md`에 투명하게 기록·갱신하세요(기존 `S05`/`S06`/`S07` 성벽 `300` 단언 테스트도 `200`으로 `🔄 의도된 변경` 갱신).
   - `T56` 스냅샷 왕복 300스텝 결정론성 및 `play_to_siege_ladder` (`LADDER_BANDS`) 결정론성이 `v0.3.5`에서도 그대로 유지되는지 검증하세요.

3. `v0.3.5` 60시드 중세 4단계 사다리 & T65 신 공성 탐침 재측정 (`docs/submissions/S16.md`)
   - `python -m sim.siege_anatomy --stage medieval --difficulties prince,king,emperor,deity --seeds 0:60 --summary`로 `v0.3.5` 60시드 사다리(`prince/king/emperor/deity` 수도 정복률·평균 보상·생존·Fisher $p$)를 `S13`/`S15` 대비 비교 보고하세요.
   - `sim.siege_anatomy --probe A/B/C --seeds 0:20 --probe-turn 65`로 `v0.3.5` 실제 규칙에서의 T65 신 수도 함락률·평균 손실을 보고하고, 중세 100판 벤치마크 `steps/s` 및 피크 RSS도 확인하세요.

4. L1 검증 (`docs/submissions/S16.md`)
   - 신규 `tests/sim/test_s16_medieval_walls_v035.py`에 `MEDIEVAL_WALLS` 누적 `wall_hp == 200`, 온라인 생산 비용 `110`, 고대 `100` → 중세 `200` 업그레이드 및 성벽 회복 상한 `200`, `ancient 40/40` · `classical 30/30` 불변 검증 테스트를 추가하세요.
   - `pytest tests/sim tests/eval tests/rl` 전체 통과 + `eval/contract_checker.py` 통과 확인 후 `S16: ...` 제목으로 `main` 대상 PR을 열어 주세요.
```

---

## `[16단계 · 병렬 2 · PR #46 + #47 + #48 병합 직후 전달]` 6.3 아스트라 (`A16`) 프롬프트

> 아래 블록 전체를 복사해 6.3 아스트라에게 그대로 전달하세요.

```text
PR #46(A15), PR #47(S15), PR #48(H16)을 main에 병합 완료했습니다!
`A15`의 `--relay-max-turns 10`이 완료 에피소드를 **3.05배(`38→116판`)** 늘리며 `HP25 PPO+SIL 46.88%`, `HP50 29.17%`를 끌어올렸고, 사용자 RTX 3050 실기에서도 `hp25` 63회 + `hp50` 40회 = **총 103회 수도 정복 돌파** + Windows `6w×2e` `607~657 steps/s` (RAM `2.29 GB`, VRAM `54 MiB`)를 달성했습니다!
다만 실기에서 `hp50 → contact`로 넘어가자마자 `rollout_conquests = 0`, `sil_buf = 0`으로 신호가 끊기는 **절벽(파국적 망각)**이 관측되었습니다. 이를 구조적으로 해소하고 `S15`의 비중복 HP 구간을 연결하는 A16 작업을 진행해 주세요!

[vic666reg — A16: 다중 풀 혼합 커리큘럼(`--relay-pool` mixture) · `S15` 비중복 HP 구간(`--min-known-hp`/`--ladder-bands`) · `king` 시드 탐색 상한(`--max-seeds`) · 절벽 돌파 검증]

최신 `main`(PR #46 + #47 + #48 병합 후)에서 `a16-mixed-pool-and-disjoint-bands` 브랜치를 만들고, `docs/CONTRACT_v0.3.md` §5.4(`v0.3.5`)와 `docs/submissions/H16.md`를 확인한 뒤 아래 작업을 진행해 주세요.
(전담 디렉터리: `rl/`, `tests/rl/`, 보고서: `docs/submissions/A16.md`만 수정)

1. [P0 · 파국적 망각 방지용 다중 풀 혼합 커리큘럼 (`rl/vec_env.py`, `rl/ppo.py`)]
   - **배경**: `hp50`에서 정복을 배운 정책이 `100%` `hp100`/`contact`로 넘어가자 `+1.0`이 0건이 되며 SIL 버퍼가 비고 기존 공성 능력을 잊어버렸습니다.
   - `--relay-pool`에 쉼표로 구분된 다중 경로(예: `--relay-pool runs/hp100.jsonl,runs/hp50.jsonl`)와 선택 옵션 **`--relay-pool-weights`**(예: `0.75,0.25`, 생략 시 균등 가중치, 합 > 0 정규화; 단일 경로 지정 시 기존과 100% 하위 호환!)를 지원하세요.
   - 각 환경 리셋 시 `relay_ratio` 확률로 릴레이 복원을 선택하면, `relay_pool_weights` 분포로 풀을 고르고 그 풀에서 결정론적으로 스냅샷을 샘플링합니다(모든 풀의 `stage`·`difficulty` 일치 및 `seed >= 1_000_000` 검증 필수).
   - `train.jsonl`에 `relay_pools`, `relay_pool_weights`, `relay_sha256`(조합 해시)를 기록하고 `--resume` 시 풀 구성·가중치 불일치를 거부하세요.
   - `worker_torch=false` 및 RTX 3050 메모리 예산(`RAM ≤ 4.0 GB`, `VRAM ≤ 2.5 GB`)을 유지하세요.

2. [P0 · `S15` 비중복 HP 구간 + `king` 목표 개수 탐색 CLI (`rl/relay.py`)]
   - `S15`에서 추가된 `min_known_hp`와 `play_to_siege_ladder` 구간 튜플을 `rl/relay.py`에 연결하세요:
     - `--min-known-hp <float>` (선택, `--target siege_contact`에서 `min < known_hp <= max` 전달).
     - `--ladder-bands "0:25,25:50,50:100"` (선택, `S15`의 `(min, max)` 튜플 사다리를 단일 패스로 생성해 비중복 구간 JSONL 파일 출력; 기존 `--ladder-hp`와 100% 하위 호환).
   - **`S15 §7.2` 반영 (`--max-seeds <int>`)**: 현재 `10 * size` 고정 시드 한도에서는 `king (0, 25]`(기대 성공률 ~7.3%, 28개에 ~390시드)가 종종 중단됩니다. `--max-seeds` 옵션을 추가하고 `king` 기본 탐색 상한을 `max(20 * size, 600)` 이상으로 넉넉히 두어 목표 개수(`size=24~32`)를 안정적으로 확보하도록 개선하세요.

3. [P0 · `hp50 → (50,100]` 절벽 돌파 통제 실험 + 비중복 `(25,50]` 검증 (`docs/submissions/A16.md`)]
   - `stage="medieval"`, `difficulty="prince"`, `--workers 6 --envs-per-worker 2`, `--relay-max-turns 12` 기준으로:
     1. **비중복 `(25, 50]` 정밀 평가**: `S15`의 비중복 `(25, 50]` 보류 풀(기존 `hp25` 미포함!)에서 `hp25 → (25, 50]` 전이 성능을 측정해 보고하세요.
     2. **절벽 돌파 대조군 (순수 `100% (50, 100]` vs 혼합 `75% (50, 100] + 25% (0, 50]`)**: 동일 초기 체크포인트·시드·스텝 예산에서 혼합 커리큘럼이 `rollout_conquests`, `sil_buffer_size`, 그리고 보류 `(50, 100]` 점령률(`rl.contact_eval`, 95% CI)을 유지·향상시키는지 비교 보고하세요!
     3. (선택) 여유가 있으면 `hp25`에서 `K=5` vs `K=10` 비교도 함께 기록해 주세요.

4. L1 검증 & RTX 3050 혼합 사다리 명령 (`docs/submissions/A16.md`)
   - 신규 `tests/rl/test_a16.py`에 다중 풀 혼합 가중치·결정론성·`--resume` 불일치 거부·난이도 불일치 거부, `--min-known-hp` / `--ladder-bands` 생성·검증, `--max-seeds` 동작 테스트를 추가하세요.
   - `pytest tests/rl tests/eval` 전체 통과 + `ruff check rl tests/rl` 통과 확인 후, 사용자 RTX 3050(Windows CMD)에서 **혼합 징검다리(`75%` 다음 구간 + `25%` 직전 구간)로 `hp50 → hp100 → contact → T56 → T1 → king → emperor → deity`**를 완주하는 최종 명령을 `docs/submissions/A16.md`에 수록해 `A16: ...` 제목으로 `main` 대상 PR을 열어 주세요.
```
