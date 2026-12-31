# 시뮬레이터 ↔ 학습기 단일 인터페이스 계약서 (CONTRACT v0.7 — 공개 유닛 외교 18열 · 롤아웃 온도 제어 · T1 진단 정밀화)

> **문서 상태**: 확정 (`v0.7` · `H65` 승인 · `S56~S57` / `A56~A57` / `H64~H65` 기준 · 2026-12-27)  
> **상속 기준**: [CONTRACT v0.6](CONTRACT_v0.6.md) (및 `v0.1.1` · `v0.2.1` · `v0.3.5` · `v0.4`)의 모든 규칙·행동 공간(`Discrete(96)`)·20열 도시 관측·`deity 90/90` 지문·`v0.6a~b5` 해시를 **100% 그대로 계승**합니다.  
> **기본값 100% 하위 호환**: 모든 `v0.7` 옵션은 **기본 꺼짐(`obs_units_columns=16`, `rollout_temperature=1.0`)** 이며, 기본 실행 시 관측 형상·스냅샷·`state_hash()`·기존 7종 드라이런 SHA-256이 `v0.6`과 바이트 동일합니다.

---

## 1. 배경 및 도입 근거 (`S56` + `B-7` 128시드 감사)

1. **`obs_units_columns=18` 도입 (`S56 §4~5` · `S57 #184` · `A57 #183`)**:
   - `B-6 k48` 128시드 해부(`S56`)에서 화면에 보이는 외국 유닛의 **59%가 도시국가**, 전쟁 중에도 **29%가 비전쟁 외국 유닛**임에도 기존 16열에서는 모두 `owner = -0.5`로 합쳐져 비상대 타깃 혼동(`20%`)을 유발함이 규명되었습니다.
   - `B-7` 128시드 검증(`12/128 = 9.4% < 25%`)으로 `S56 §5` 도입 기준이 충족되어, 시뮬레이터 규칙·보상·마스크를 건드리지 않는 **표시 전용 옵트인 `obs_units_columns=18`** 을 채택했습니다.
2. **`--rollout-temperature` 도입 (`H64` · `A57 #183`)**:
   - `B-7`에서 훈련 중 탐험 엔트로피(`1.45 nats`, `temp=1.0`)가 120턴 장기 정복 성공률을 급락시켰고, `B-8`에서 엔트로피/로짓 평탄화 규제를 10배 낮추자 64시드 순수 `T1` 평가가 **`-0.031 → +0.141 (conq 20%, surv 94%)`** 로 반등했습니다.
   - `A57`은 수집(`collect`)·업데이트(`update`)·`SIL` 전체에 동일한 온도 스케일 `logits / T`를 적용해 **on-policy importance ratio `1.0` (`approx_kl == 0.0`)** 정합성을 보장합니다.

---

## 2. 유닛 관측 텐서 18열 확장 (`obs_units_columns`: 기본 `16`, 옵트인 `18`)

- **상수·설정**: `sim/env.py` `DEFAULT_OBS_UNITS_COLUMNS = 16`, `OBS_UNITS_COLUMNS = (16, 18)`. `"obs_units_columns"`는 `_NOT_STATE_CONFIG` 표시 전용 옵션으로 **스냅샷과 `state_hash()`에 절대 기록되지 않습니다.** (`16`/`18` 외 값 `ValueError` 거부, `load_snapshot()` 시 현재 `env.obs_units_columns` 유지.)
- **조합 지원**: `obs_units_columns=18`은 `obs_cities_columns=20` (`CONTRACT v0.6 §3`)과 동시에 활성화할 수 있으며, `0..15`열은 기본 16열과 바이트 동일합니다.

| 열 | 자국 유닛 (`col 1 = +1.0`) | 야만인 (`col 1 = -1.0`) | 도시국가 (`col 1 = -0.5`) | 주요 문명 (`col 1 = -0.5`) | 패딩 행 (`~units_mask`) |
|---:|---|---|---|---|---|
| `16` (`is_city_state`) | `0.0` | `0.0` | **`1.0`** | `0.0` | `0.0` |
| `17` (`diplo`) | `0.0` | `0.0` | `0.0` | **`1.0` (전쟁) / `-(truce_turns)/10.0` (휴전) / `0.0` (평화)** | `0.0` |

- **공개 정보(FoW) 불변성 (`eval/contract_checker.py` 자동 검증)**:
  - 현재 플레이어 시야(`w.visible`)에 보이는 유닛만 행에 포함되며, 안개 속 유닛·비공개 멸망 상태는 절대 노출하지 않습니다.
  - `17`열 `diplo`는 `obs_cities_columns=20`의 `19`열과 동일한 공유 함수 `Civ6EraEnv._diplo_value(owner)`를 사용해 유닛-도시 간 외교 표현이 100% 일관됩니다.
- **신경망 무손실 이식 (`rl/models.py` · `rl/ppo.py`, `A57`)**:
  - `obs_units_columns=18`은 `arch ∈ {v3, v4, v5, v6, v7, v8}`에서 지원(`v1`/`v2` 거부).
  - `16열` 체크포인트를 `18열` (및 `20열` 도시)로 `--init-weights` 로드 시 `units.0.weight` (및 `v6~v8` `critic.units.0.weight`)의 끝 2열을 `0.0`으로 패딩해 초기 로짓·가치함수 보존(`b6_k48.pt` 실환경 실측 `max_logit_diff = 1.19e-7`, `max_val_diff = 0.0`).
  - `--resume` 및 `eval_compare`/`tactical_eval`에서는 `obs_units_columns` 불일치를 거부합니다.

---

## 3. PPO 롤아웃 온도 제어 (`--rollout-temperature`, `A57`)

| 항목 | 규격 |
|---|---|
| CLI 플래그 | `rl.ppo` · `rl.run_gate` `--rollout-temperature` (기본 `1.0`, 허용 `(0.1, 2.0]`) |
| 분포 정합성 | `collect()` · `update()` · `sil_loss()` 모두 `logits / rollout_temperature`를 동일 적용 (`on-policy` 첫 스텝 `approx_kl == 0.0`, 편향 0) |
| 체크포인트·재개 | 체크포인트 및 `train.jsonl`에 `rollout_temperature` 기록; `--resume` 시 불일치 거부(`ValueError`) |
| 하위 호환 | 기본 `1.0`일 때 `scale_rollout_logits()`는 항등 반환, 기존 7종 드라이런 CLI·SHA-256 100% 불변 |

---

## 4. `T1` 대규모 평가 진단 정밀화 (`rl/eval_compare.py`, `A56` · `A57`)

1. **미학습 시드 구간 엄수**: `rl.eval_compare`는 held-out 평가 시드 `[200000, 300000)`만 허용(`ValueError` 강제).
2. **종료 프레임 제외 필터 (`A57`, `S56 §6` 반영)**: `T1DiagnosticsEnv.step()`은 결정 프레임(`not (term or trunc)`)에서만 `self.observe(obs)`를 호출해, 패배 직후 빼앗긴 자국 수도가 `enemy_city_sighted`로 오집계되는 현상을 차단합니다.
3. **공개 지표 확장 (`A56`)**: `win_rate` / `loss_rate` / `timeout_rate` 및 공개 퍼널(`met_major`, `enemy_city_sighted`, `enemy_cap_sighted`, `war_declared`) 기록.

---

## 5. L1 검증 도구 연계 (`H65`)

- `eval/contract_checker.py`: `validate_observation(..., contract_version="0.7", cities_columns=20, units_columns=18)` 및 `verify_env_contract(..., cities_columns=..., units_columns=...)` 지원(패딩·자국/야만인·도시국가·주요문명 `16..17`열 FoW/범위 자동 감사).
- `eval/sync_ckpts.py`: `kaggle-eval --obs-units-columns {16,18}` 패스스루 및 `manifest.json` 공개 스칼라(`obs_units_columns`, `rollout_temperature`) 기록.
- `sim/l2_runner.py`: `--obs-units-columns {16,18}` 옵트인 지원(기본 `16` 시 기존 출력 바이트 불변).

---

## 6. [H70 추록 · 승인 완료] `ai_capital_walls` 옵트인 규칙 규격 (`S61 §5.4` → `S62` 구현 · `A63` 연동)

- **배경**: `S61` 정밀 분해에서 `prince` 자생 정복 전략(`b11_t1`·`b12_t1`·`b13_conq`)과 `king` 정복 실패(`0~3.9%`)를 가르는 단일 장벽이 **AI 수도 고대 성벽(`ai_classical_capital_walls`, `T35~36`)** 임이 입증되었습니다. `king`의 산출·전투력·초기 유닛 보너스를 분리하고 **성벽 돌파 능력만 독립 학습·L2 검증**할 수 있도록 기본 꺼짐 옵트인 규칙 `ai_capital_walls`를 승인합니다.
- **설정 키 및 기본값**: `sim/env.py` `V06_DEFAULTS["ai_capital_walls"] = False` (bool).
  - **`False` (기본값)**: 기존 난이도 테이블(`data/game_constants.json` `difficulty.*.ai_classical_capital_walls`: `PRINCE=False`, `KING/EMPEROR/DEITY=True`)을 **100% 그대로 유지**합니다. 기본값 실행 시 관측·스냅샷·`state_hash()`·`deity 90/90` 지문·기존 `v0.6a~b5` 해시·7종 드라이런 SHA-256이 1바이트도 바뀌지 않습니다.
  - **`True` (옵트인, `--ai-capital-walls`)**: `World._ai_cls_walls = True`로 강제 활성화하여 **`PRINCE` 난이도에서도 AI 주요 문명 수도가 `KING`과 동일한 고전 성벽 규칙(`ai_behaviour.classical`)을 적용**받게 합니다(산출·전투력·초기 유닛 보너스는 `PRINCE` 그대로 유지). `KING`/`EMPEROR`/`DEITY`에서는 이미 `True`이므로 추가 변경 없이 호환됩니다.
- **상태·스냅샷 일관성**: `ai_capital_walls`는 규칙 옵션이므로 `_NOT_STATE_CONFIG`에 넣지 않습니다. 단, `False`(기본값)일 때는 기존 `v0.6` 기본 스냅샷·`state_hash()`와 바이트 동일성을 유지하고, `True`일 때만 규칙 상태에 반영합니다(`ai_noncapital_walls`와 동일 패턴).
- **병렬 안전 적용 순서**: `S62`가 `sim/env.py`·`sim/world.py`·`sim/t1_anatomy.py`·`tests/sim/`에 먼저 구현해 병합한 뒤, 후속 `A63`이 `rl/` CLI 패스스루를 연결합니다.

---

## 7. [H74 추록 · 승인 완료] `siege_no_move_and_fire` 옵트인 규칙 규격 (`S64 §4` → `S66` 구현 · 후속 `A67` 연동)

- **배경**: `S64` 감사 및 L3 실전 진입 준비 점검에서, 실제 문명 6(Gathering Storm)에서는 공성 원거리 병종(투석기 `CATAPULT` · 트레뷰셋 `TREBUCHET`)이 **이동한 턴에는 사격할 수 없으나**(이동력 전량 보유 시에만 사격 가능), 현재 시뮬레이터(`sim/world.py` `ranged_targets`)는 이동 후에도 남은 이동력이 1 이상이면 사격을 허용하고 있음이 확인되었습니다. 실제 게임(L3) 브리핑 전에 이 L2 규칙 차이를 정밀 검증·보정할 수 있도록 기본 꺼짐 옵트인 규칙 `siege_no_move_and_fire`를 승인합니다.
- **설정 키 및 기본값**: `sim/env.py` `V06_DEFAULTS["siege_no_move_and_fire"] = False` (bool).
  - **`False` (기본값)**: 기존 사격 규칙(`u["mp"] > 0`)을 **100% 그대로 유지**합니다. 기본값 실행 시 관측·행동 마스크·스냅샷·`state_hash()`·`deity 90/90` 지문·기존 `v0.6a~b5` 해시·7종 드라이런 SHA-256이 1바이트도 바뀌지 않습니다.
  - **`True` (옵트인, `--siege-no-move-and-fire` / `sim/t1_anatomy.py --rules-on siege_no_move_and_fire`)**:
    - 공성 원거리 병종(`self.it_bombard[ut] == True`, 즉 `CATAPULT`·`TREBUCHET`)은 해당 턴에 **한 번이라도 이동력(`mp`)을 소모했다면**(`u["mp"] < self.it_moves[ut]`) `ranged_targets(u)`가 빈 리스트 `[]`를 반환하여 `A_RANGED` 행동이 합법 마스크에서 차단됩니다.
    - **공정성(플레이어·AI 공통 적용)**: `World.ranged_targets(u)` 단일 지점에서 판정하므로 플레이어와 AI 주요 문명·도시국가·야만인 공성 유닛 모두에 동일하게 적용됩니다. *(단, 현재 시뮬레이터 AI는 투석기·트레뷰셋을 생산하지 않으므로 실효 제약은 현재 플레이어 공성 유닛에만 작용 — `S66` 확인.)*
    - **예외·경계 규칙**: 궁수·투석병·석궁병 등 일반 원거리(`it_bombard == False`)는 영향받지 않으며, `CATAPULT`/`TREBUCHET`도 턴 시작 직후 아직 이동하지 않은 상태(`mp == it_moves[ut]`)에서는 정상 사격할 수 있습니다. (현재 시뮬레이터에는 공성 이동후 사격 진급·위대한 장군이 없으므로 기본 이동력 기준과 정확히 일치합니다.)
- **상태·스냅샷 일관성**: 규칙 옵션이므로 `_NOT_STATE_CONFIG`에 넣지 않습니다. `False`(기본값)일 때는 기존 스냅샷·`state_hash()`와 바이트 동일성을 유지하고, `True`일 때만 규칙 상태에 반영합니다(`ai_capital_walls`와 동일 패턴).
- **병렬 안전 적용 순서**: `S66`(#212)이 `sim/env.py`·`sim/world.py`·`sim/t1_anatomy.py`·`tests/sim/`에 먼저 구현해 병합한 뒤, 후속 `A67`이 `rl/` CLI 패스스루를 연결합니다.

---

## 8. [H75 추록 · 승인 완료] 평가 시드 3구획 분리 · 평가 기준 통일 · 실험 운영 규범 (`P0-1~P2-4`)

1. **미학습 평가 시드 3구획 공식 분리 (`[200000, 300000)` 범위 내, `P1-3`)**:
   - **`200000..200399` (고정 회귀 구획 · `regression`)**: 기존 챔피언(`b14_conq`, `b15b_k20`, `b16b_conq` 등)과의 연속 회귀 비교 전용.
   - **`210000..219999` (개발 평가 구획 · `dev_eval`)**: 신규 실험(`B-19` 이후) 후보 비교·선별용 독립 평가 시드.
   - **`250000..259999` (봉인 최종 검증 구획 · `final_test`)**: L3 실전 브리핑 승격 직전 1,000판 최종 통계 검증 전용 — 개발·튜닝 단계에서 절대 열람 금지.
2. **전술 평가 · `T1` 평가 · 독립 평가 3단계 분리 (`P1-1`)**:
   - 전술 선발용 풀(`--eval-relay-pool`)을 최종 `rl.tactical_eval` 채점에 재사용하지 않고, 별도 시드 구간의 독립 전술 평가 풀로 일반화 성능을 측정합니다.
   - 전술 전문 모델(예: `b17_s1`)과 `T1` 챔피언(예: `b16b_conq`)을 별도 관리하며, `T1` 독립 평가 검증 전까지 기존 챔피언을 유지합니다.
3. **평가 도구 관측 레이아웃 기록·일치 의무 (`P0-1`)**:
   - `rl/eval_compare.py`와 `sim/t1_anatomy.py`는 체크포인트뿐 아니라 교사 기준선(`VIC-Classic`, `VIC-Classic-Conquest`)의 `obs_units_layout` / `obs_cities_layout`과 규칙 설정을 출력에 명시하고, 동일 조건 64판에서 시드별 승/무/패가 100% 일치함을 L1 회귀 시험으로 보증합니다(`S67`/`A67`).
4. **통계 판정·L3 승인 단일화 (`P0-2`)**:
   - `eval/discovery_report.py`는 `eval/ab_verifier.py`의 `compare_strategies()` 판정을 단일 진실 원천으로 사용하며, `difficulty`/`environment`/`official=True`가 모두 명시되지 않은 페이로드나 최소 표본 미달 결과는 진단용으로 분류해 L3 브리핑을 자동 보류합니다. 승률 검정(`win_rate_p_value`)과 피트니스 검정(`score_p_value`)을 분리 표기합니다.
5. **실행 재현성 & 문서 경량화 (`P0-3` · `P1-4` · `P2-1~P2-4`)**:
   - `eval/gh_merge.py ship`은 `A*`/`S*`/`H*` 모든 PR의 CI 등록·통과 확인 후 병합하고 병합된 정확한 커밋 SHA를 Kaggle `--git-ref`로 고정 전달하며, Kaggle 출력 `run_meta.json`에 `resolved_git_sha`를 기록합니다.
   - 매 단계 갱신은 `docs/HANDOFF.md` + `docs/submissions/H*.md` + `docs/PROMPTS_PHASE*.md`로 일원화하며, `README.md`·`docs/KAGGLE_GUIDE.md`는 챔피언 교체나 핵심 규칙/워크플로우 변경 시에만 갱신합니다.

---

## 9. [H77 추록 · 승인 완료] `ai_capital_wall_overflow_cap` 옵트인 규칙 규격 (`S68 §2.3 · §4 #3` → `S69` 구현 · 후속 `A70` 연동)

- **배경 (`S68` 감사 + `H77` 공개 문명백과·CivFanatics 대조 완료)**:
  - `S68` 감사에서 AI 수도 성벽(`ai_capital_walls`)은 `prince` 중앙 T41 / `king` 중앙 T39에 완성되며, 고대 성벽 생산비(80, 온라인 40)·외곽 HP(+100)·도시 전투력(+3)·2사거리 공격 개방은 공개 문명 6 기준과 일치함이 확인되었습니다(`H77` 원문 재확인 완료; 도시 원거리 위력이 최강 원거리 유닛 대신 도시 전투력을 쓰는 점은 `⚠️ 확인 필요` 이월).
  - 반면 AI 수도가 쉬는 턴 동안 생산력 `overflow`가 무제한 누적되어 `king`에서 AI 수도 성벽의 **14.5%(64/442)가 1턴 만에 완성**되는 비정상 동작이 발견되었습니다(`ai_noncapital_walls`에는 이미 `S43 §1.2`의 1턴 생산력 상한이 적용되어 있음).
- **설정 키 및 기본값**: `sim/env.py` `V06_DEFAULTS["ai_capital_wall_overflow_cap"] = False` (bool).
  - **`False` (기본값)**: 기존 수도 성벽 생산 누적 동작을 **100% 그대로 유지**합니다. 기본값 실행 시 관측·행동 마스크·스냅샷·`state_hash()`·`deity 90/90` 지문·기존 `v0.6a~b5` 해시·13종 드라이런 SHA-256이 1바이트도 바뀌지 않습니다.
  - **`True` (옵트인, `sim/t1_anatomy.py --rules-on ai_capital_wall_overflow_cap` 및 후속 `A70` `--ai-capital-wall-overflow-cap`)**: AI 주요 문명 수도가 성벽을 착공할 때 기존 `ai_noncapital_walls` (`S43 §1.2`)와 동일하게 이월 생산력(`overflow`)을 **최대 1턴 생산력**으로 상한 제한하여, 비정상적인 1턴 성벽 완성을 방지합니다.
- **상태·스냅샷 일관성**: 규칙 옵션이므로 `_NOT_STATE_CONFIG`에 넣지 않습니다. 단, `False`(기본값)일 때는 기존 스냅샷·`state_hash()`와 바이트 동일성을 유지하고, `True`일 때만 규칙 상태에 반영합니다(`ai_capital_walls`·`siege_no_move_and_fire`와 동일 패턴).
- **병렬 안전 적용 순서**: `S69`가 `sim/env.py`·`sim/world.py`·`sim/t1_anatomy.py`·`tests/sim/`에 먼저 구현해 병합한 뒤, 후속 `A70`이 `rl/` CLI 패스스루를 연결합니다.

---

## 10. [H80 추록 · 승인 완료] `support_melee_class_only` 옵트인 규칙 및 무잡음 공개 셰이핑 규격 (`S71 §5` → `S72` ∥ `A72` 병렬 구현)

### 10.1 `support_melee_class_only` 옵트인 규칙 (`S71 §5.1` 1순위, `S72` 구현)
- **배경**: `S71` 감사에서 공개 Civilopedia(Gathering Storm 및 본편 공통)는 망치(`BATTERING_RAM`)·공성탑(`SIEGE_TOWER`)의 성벽 돌파 지원을 **근접(`MELEE`)·대기병(`ANTI_CAVALRY`, 예: `SPEARMAN`·`PIKEMAN`) 공격에만 한정**하나, 현재 `sim/world.py` `siege_breach()`는 기병(`CAVALRY`)과 정찰병(`SCOUT`) 공격에도 `×1.0` 성벽 피해를 적용하고 있음이 확인되었습니다(`❌ 실패`). *(참고: `S71 §4` 도시 원거리 전투력은 AI 원거리 유닛 미생산 추상화와의 균형을 위해 현행 유지, 지원 유닛 `FORTIFY` 차단은 비편향 원칙에 따라 기각 확정.)*
- **설정 키 및 기본값**: `sim/env.py` `V06_DEFAULTS["support_melee_class_only"] = False` (bool).
  - **`False` (기본값)**: 기존 `siege_breach()` 동작을 **100% 그대로 유지**합니다. 기본값 실행 시 관측·행동 마스크·스냅샷·`state_hash()`·`deity 90/90` 지문·기존 `v0.6a~b5` 해시·13종 드라이런 SHA-256이 1바이트도 바뀌지 않습니다.
  - **`True` (옵트인, `sim/t1_anatomy.py --rules-on support_melee_class_only`)**: 근접 및 대기병 공격자(`MELEE`·`ANTI_CAVALRY` 분류 또는 `WARRIOR`/`SWORDSMAN`/`LEGION`/`MAN_AT_ARMS`/`SPEARMAN`/`PIKEMAN`)에만 인접 망치·공성탑 성벽 돌파 보너스를 부여하고, 기병·정찰병은 기본 성벽 배율(`×0.15`)을 적용합니다. `ancient` 단계에서는 거부합니다(`ai_capital_wall_overflow_cap`과 동일 패턴).
- **상태·스냅샷 일관성**: 규칙 옵션이므로 `_NOT_STATE_CONFIG`에 넣지 않으며, `False`일 때는 기존 스냅샷·`state_hash()`와 바이트 동일성을 유지합니다.

### 10.2 무잡음 공개 셰이핑 인터페이스 `known_foreign_capital_missing_hp` (`S71 §5.2 #3` → `S72` ∥ `A72` 병렬 구현)
- **배경**: `S71 §5.2 #3`에서 기존 `rl/rewards.py` `known_capital_hp(obs)`의 구조적 결함이 규명되었습니다:
  1. `obs["cities"]` 8행 상한 때문에 **활성 유닛이 바뀔 때마다 목록에 들어오는 적 수도가 교체되어, 공격이 아닌 `PASS`/`FORTIFY`/`MOVE` 행동에 거짓 셰이핑 잡음**이 발생합니다(`b16b_conq` T1 기준 비공격 `|셰이핑|` 합 `2.956` = 실제 수도 타격 합 `0.820`의 **3.6배**!).
  2. 기억한 적 수도 HP의 최솟값(`min`)을 쓰므로 두 번째 수도를 타격할 때 `king` 풀 근접 타격의 `17~21%`가 셰이핑 `0`으로 누락됩니다.
- **시뮬레이터 공개 진단 키 (`S72`, `sim/env.py` `_info()`)**:
  - `info["known_foreign_capital_missing_hp"]` (`float ≥ 0.0`, 읽기 전용 추가 키): 플레이어의 공개 지도 기억 **`w.known_cities`** 만 순회하여, 기억된 외국 주요 문명 수도(`owner < w.n_major`, `owner != PLAYER`, `capital == True`)들의 **`sum(max(0.0, remembered_max_hp - remembered_hp))`** 를 반환합니다.
  - **공개 정보 원칙(FoW) 엄수**: `fog_city_memory` 활성 시 실제 숨겨진 `w.cities`를 절대 읽지 않고 오직 `w.known_cities`만 사용합니다. 새 풀HP 수도를 처음 발견하거나 성벽이 완성되어 `remembered_hp`와 `remembered_max_hp`가 함께 오를 때도 `missing_hp`가 `0`이므로 거짓 셰이핑 튐이 발생하지 않습니다.
  - **완전 하위 호환**: `obs`·`legal_action_mask`·스냅샷·`state_hash()`·`deity 90/90` 지문을 1바이트도 변경하지 않으며, `check_public()` 금지 키 0건을 보장합니다.
- **RL 셰이핑 모드 (`A72`, `rl/rewards.py` · `rl/ppo.py` · `rl/run_gate.py`)**:
  - 선택적 CLI `--shaping-mode {legacy,public_damage}` (기본값 **`legacy`**, 기존 13종 드라이런 SHA-256 및 기존 동작 100% 불변).
  - **`public_damage`**: 잠재 함수 $\Phi(s) = \text{known\_foreign\_capital\_missing\_hp}(s) / 200.0$ (단, 흡수 종료 상태 $\Phi(s_{\text{term}}) = 0$)에 대한 순수 잠재 기반 셰이핑 $\text{coef} \cdot (\gamma \Phi(s') - \Phi(s))$ 를 계산합니다. (`info`에 키가 없는 `MockEnv`에서는 0.0으로 안전 폴백.)
  - **비편향 원칙 엄수**: 특정 유닛·빌드·행동에 대한 하드코딩 보상 없이 오직 공개 수도 피해량 잠재 함수만 사용하며, 비공격 `PASS`/`FORTIFY`/`MOVE` 행동의 거짓 셰이핑을 **`2.956 → 0.000`** 으로 완전 제거합니다.


