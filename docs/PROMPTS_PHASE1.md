# 1단계 AI별 착수 프롬프트 (docs/PROMPTS_PHASE1.md)

## 실행 순서 요약 (선행 · 병렬 의존성)

1. **`[0단계 · 선행 완료]`** Gemini (`H00`): `README.md`, `AGENTS.md`, `docs/ARCHITECTURE.md`, `docs/CONTRACT_v0.1.md` 확정 (본 저장소 기준 완료).
2. **`[1단계 · 병렬 · 지금 동시 전달]`** 아래 **Claude (`S01`)**와 **6.3 아스트라 (`A01`)** 프롬프트를 **서로 기다리지 않고 지금 바로 동시에 전달**합니다. 같은 시점에 Gemini (`H01`)는 `vic666idle` 자산 이식 및 L2 보정기/`VIC-Classic` 구축을 병행합니다.
   - **병렬 가능 이유**: 세 모듈이 모두 `docs/CONTRACT_v0.1.md`의 고정 규격(`Civ6EraEnv`, `Discrete(96)`, `obs` 7개 키, `l2_turn_summary`, `behavior_descriptor`)에만 의존하며 작업 디렉터리(`sim/`, `rl/`, `bridge/`)가 완전히 분리되어 충돌이 없습니다.
3. **`[2단계 · 1단계 완료 후 순차 전달]`** `S01` + `H01` 병합 후 Gemini(`H02`)가 L2 오차 리포트를 발행 → Claude(`S02`)가 규칙 버그 수정 → `S02` + `A01` 연결 후 아스트라(`A02`)가 실제 시뮬레이터 첫 백지 학습 실행.

---

## `[1단계 · 병렬 · 지금 전달]` Claude용 프롬프트 (`S01`: 고대 시대 MVP 시뮬레이터)

> 아래 블록을 그대로 복사해서 Claude에게 전달하세요.

```text
[과제 ID: S01 — 1단계 병렬 작업 (지금 바로 착수 가능)]
저장소: https://github.com/lywjkl2-rgb/vic666reg

먼저 저장소의 `AGENTS.md`, `docs/ARCHITECTURE.md`, `docs/CONTRACT_v0.1.md`를 모두 읽어주세요.
이 프로젝트에서 Claude는 고속 헤드리스 시뮬레이터와 규칙 엔진(`sim/`, `data/`, `tests/sim/`)을 전담합니다.
6.3 아스트라(`A01`)가 계약서 v0.1 기반 Mock 환경에서 학습 알고리즘을 동시에 개발 중이며, Gemini(`H01`)가 `vic666idle` 로그 기반 L2 보정기를 동시에 만들고 있습니다.

### 이번 과제(S01) 목표
`docs/CONTRACT_v0.1.md`를 100% 준수하는 **문명 6 고대 시대(T1~T30) 헤드리스 MVP 시뮬레이터**를 `Python 3.12 + NumPy`로 구축하세요.

### 필수 구현 범위
1. **공개 규칙 데이터 분리 (`data/*.json`)**
   - `data/game_constants.json`, `data/production_catalog.json`, `data/techs.json`, `data/civics.json`, `data/policies_pantheons.json`
   - 기본 프리셋: **문명 6 몰려드는 폭풍 / 로마(트라야누스) / 판게아 중형(84×54, 8문명·12도시국가) / 신 난이도 / 온라인 속도(0.5x, T1~T30)**.
   - 게임 원본 XML/SQLite 파일은 절대 포함하지 말고, 문명백과/공개 위키 출처를 메타데이터에 표기하세요.
2. **시뮬레이터 코어 (`sim/`)**
   - `sim/env.py`에 `Civ6EraEnv` 구현 (`reset`, `step`, `export_snapshot`, `state_hash`).
   - 로마(트라야누스) 핵심 특성 구현: 도시 건설 시 무료 기념비(+2 문화/턴), 수도 교역로 범위 내 자동 도로·교역소.
   - 신 난이도 AI(개척자 3·전사 5·건설자 2, 생산/골드 +100%, 과학/문화/신앙 +40%, 전투력 +4) 및 단순화된 확장·방어·야만인 주둔지·부족 마을 루프 구현.
   - **Fog of War 엄격 준수**: `obs["local_map"]`에서 `explored == 0`인 타일의 모든 비공개 채널은 `0.0`, 미조우/시야 밖 적 유닛·비공개 생산은 절대 노출 금지.
   - **인간 편향 배제**: `action_mask`는 게임 규칙상 불가능한 행동만 차단(벌목 vs 시설, 1턴 개척자 이동 등 합법 선택 자유 보장). 매 스텝 `action_mask.any() == True` 보장.
   - 턴 종료 시 `info["l2_turn_summary"]`, 에피소드 종료 시 `info["episode_metrics"]` 및 `info["behavior_descriptor"]`(4차원 `[0,1]`) 출력.
3. **무작위 기준선 및 성능 벤치마크 (`sim/random_agent.py`, `sim/benchmark.py`)**
   - `VIC-Random`으로 100에피소드(30턴) 완주 테스트 및 단일 프로세스 처리량(`steps/sec`, `episodes/sec`) 측정.
   - 가능하면 맵/시야/타일 산출을 NumPy 배열 기반으로 설계해 메모리와 연산 오버헤드를 최소화하세요(목표: 단일 코어 >= 500 env-steps/sec).
4. **L1 불변성 테스트 (`tests/sim/`)**
   - 결정론적 시드 재현성(`state_hash()` 2회 일치)
   - `CONTRACT_v0.1.md`의 모든 `obs` 키·`dtype`·`shape` 검증
   - Fog of War 누출 차단 테스트
   - 불법 행동 입력 시 `ValueError` 발생 검증
   - 자원 음수 방지·스냅샷 저장/복원(`export_snapshot` → `reset(options={"snapshot": ...})`) 검증

### 제출 규칙
- 최신 `main`에서 `s01-ancient-sim` 브랜치를 생성해 작업하고, `docs/submissions/S01.md` 보고서(실행한 L1 테스트 명령/결과, 속도 벤치마크 수치, 계약 v0.1 보완 제안 포함)를 작성한 뒤 `main` 대상 PR을 열어주세요.
- 타 담당 디렉터리(`rl/`, `bridge/`, `eval/`, `docs/CONTRACT_v0.1.md`)는 직접 수정하지 마세요.
```

---

## `[1단계 · 병렬 · 지금 전달]` 6.3 아스트라용 프롬프트 (`A01`: Action-Masked PPO + MAP-Elites 엔진)

> 아래 블록을 그대로 복사해서 6.3 아스트라에게 전달하세요.

```text
[과제 ID: A01 — 1단계 병렬 작업 (지금 바로 착수 가능)]
저장소: https://github.com/lywjkl2-rgb/vic666reg

먼저 저장소의 `AGENTS.md`, `docs/ARCHITECTURE.md`, `docs/CONTRACT_v0.1.md`를 모두 읽어주세요.
이 프로젝트에서 6.3 아스트라는 강화학습 알고리즘, 신경망 구조, 다양성 탐색(MAP-Elites), 병렬 롤아웃 연산 최적화(`rl/`, `tests/rl/`)를 전담합니다.
Claude(`S01`)가 현재 계약서 v0.1 기반의 실제 시뮬레이터를 동시에 개발 중이므로, 이번 단계에서는 계약 v0.1을 따르는 경량 Mock 환경 위에서 학습·탐색 엔진 코어를 완성하고 검증하세요.

### 핵심 하드웨어 및 설계 제약
- 실행 환경: **AMD Ryzen 5 5600H (6C/12T) / RAM 16 GB / NVIDIA RTX 3050 Laptop (전용 VRAM 4.0 GB)**, 외부 유료 API 0원.
- 기본 프로파일(`--profile local_rtx3050`): **GPU VRAM 상시 점유 2.5 GB 이하**, **CPU 병렬 워커 + 버퍼 총 RAM 4.0 GB 이하** 엄수.
- 인간 정석 주입 금지: 학습 알고리즘과 탐색 구조는 오직 `obs`, `action_mask`, `reward`, `episode_metrics`, `behavior_descriptor`만 사용합니다.

### 이번 과제(A01) 목표
`docs/CONTRACT_v0.1.md`를 준수하는 **Action-Masked PPO(`VIC-Zero`) + MAP-Elites 아카이브(`VIC-Diversity`) 코어**를 `Python 3.12 + PyTorch`로 구축하세요.

### 필수 구현 범위
1. **계약 v0.1 호환 고속 Mock 환경 (`rl/mock_env.py`)**
   - `CONTRACT_v0.1.md`의 `obs` 7개 키(`global`, `local_map`, `cities`, `cities_mask`, `units`, `units_mask`, `tech_civic`, `action_mask`), `Discrete(96)`, `episode_metrics`, `behavior_descriptor`를 정확히 생성하는 학습 수렴 검증용 Mock 환경(예: 자원 축적/확장/군사 트레이드오프가 있는 경량 의사 게임).
   - `S01`이 병합되면 환경 클래스만 `sim.env.Civ6EraEnv`로 교체(DI)할 수 있도록 깔끔하게 분리하세요.
2. **경량 멀티모달 Entity 정책·가치 신경망 (`rl/models.py`)**
   - 입력 분기: `local_map (17×17×14)` 경량 CNN/Residual 인코더 + `cities (8×16)`/`units (24×16)` Masked Self-Attention 또는 DeepSets 인코더 + `global (32)`/`tech_civic (32)` MLP 결합.
   - 출력: `logits (96)` + `value (1)`. 불법 행동(`action_mask == False`)에 `-1e9`(또는 `torch.finfo(dtype).min`) 마스킹 적용, NaN/Inf 수치 안정성 보장.
   - 파라미터 규모: 약 1M~3M 수준으로 설계해 RTX 3050 4GB에서 AMP(fp16/bf16) 또는 fp32로 쾌적하게 학습 가능해야 함.
3. **Action-Masked PPO 트레이너 + 병렬 롤아웃 (`rl/ppo.py`, `rl/vec_env.py`, `rl/rewards.py`)**
   - GAE, Clipped Surrogate Loss, Entropy Bonus(적응형/스케줄 가능), Value Clipping, Gradient Clipping.
   - 보상 어닐링 모듈(`rl/rewards.py`): `sparse` 모드와 `stage1_neutral_end` / 어닐링 모드를 시뮬레이터와 분리해 실험 가능하게 구현.
   - CPU 멀티프로세싱 벡터 환경 래퍼(`SubprocVecEnv` / `SyncVecEnv`, 기본 워커 4~8개 설정 가능).
   - 체크포인트 저장/복원 및 CSV/JSONL 학습 로그 출력.
4. **MAP-Elites 전략 다양성 아카이브 (`rl/map_elites.py`)**
   - `info["behavior_descriptor"]` (4D `[0,1]^4` 중 설정 가능한 2D/3D 투영, 기본 `bd_expansion × bd_military_share` 8×8 그리드 또는 CVT-MAP-Elites) 기반 아카이브.
   - 각 셀별 최고 정책 체크포인트 메타데이터, 피트니스, 행동 특성, 커버리지(QD-Score, Archive Coverage) 기록 및 변이/RL 하이브리드 루프 골격 구현.
5. **L1 검증 테스트 및 메모리 프로파일 (`tests/rl/`)**
   - 마스킹된 불법 행동 확률이 정확히 `0.0`이고 엔트로피/로그확률에 NaN이 없음을 검증.
   - Mock 환경에서 짧은 학습(예: 10~30초)으로 보상이 무작위 대비 유의미하게 상승하는지 스모크 테스트.
   - MAP-Elites 아카이브 삽입·갱신·저장/복원 테스트.
   - `local_rtx3050` 프로파일 기준 모델 파라미터 수, 추정/실측 VRAM 및 RAM 사용량 리포트 출력.

### 제출 규칙
- 최신 `main`에서 `a01-ppo-mapelites` 브랜치를 생성해 작업하고, `docs/submissions/A01.md` 보고서(실행한 L1 테스트 명령/결과, 모델 파라미터 수·메모리 프로파일, 계약 v0.1 보완 제안 포함)를 작성한 뒤 `main` 대상 PR을 열어주세요.
- 타 담당 디렉터리(`sim/`, `data/`, `bridge/`, `eval/`, `docs/CONTRACT_v0.1.md`)는 직접 수정하지 마세요.
```

---

## `[1단계 · 병렬 · 동시 진행]` Gemini 작업 요약 (`H01`: `vic666idle` 자산 이식 & L2 보정기)

- **전담 경로**: `bridge/`, `eval/`, `tests/eval/`
- **작업 내용**:
  1. `vic666idle`(`t07-journal`)의 실기 요약 데이터 포맷을 `CONTRACT_v0.1.md`의 `l2_turn_summary`와 비교하는 **L2 캘리브레이션 하네스(`bridge/l2_calibrator.py`)** 구축
  2. `vic666idle`의 `G01~G10` 정찰·위협 평가 로직 및 인간 정석 휴리스틱을 `Civ6EraEnv` 인터페이스에 연결하는 **`VIC-Classic` 기준선 어댑터(`bridge/classic_policy.py`)** 구축
  3. 2단계·3단계에서 사용할 **미학습 시드 A/B 통계 검증기(부트스트랩 95% 신뢰구간·승률 차 검정) 및 인간 편향 감사 체크리스트(`eval/ab_verifier.py`)** 초안 구현
- **선후행 연결**: Claude(`S01`)와 아스트라(`A01`)가 PR을 올리면, Gemini가 계약 준수 여부 교차 검증 + `H02`(L2 오차 대조 리포트)를 즉시 수행해 2단계 통합으로 넘깁니다.
