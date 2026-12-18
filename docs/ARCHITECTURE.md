# 시스템 아키텍처 (docs/ARCHITECTURE.md)

## 1. 전체 시스템 구조

`vic666reg`는 **시뮬레이터(`sim/`)**, **강화학습·탐색 엔진(`rl/`)**, **실기 보정·평가 브리지(`bridge/`, `eval/`)**가 단일 계약(`docs/CONTRACT_v0.1.md`)을 중심으로 느슨하게 결합된 3계층 구조입니다.

```mermaid
flowchart LR
    subgraph DATA["data/ (공개 규칙 테이블)"]
        JSON["units / techs / civics / terrain / difficulty JSON"]
    end

    subgraph SIM["sim/ (Claude 전담)"]
        ENV["Civ6EraEnv (Python + NumPy)"]
        MASK["Legal Action Mask & FoW Filter"]
        SNAP["Era Snapshot Save/Load"]
    end

    subgraph RL["rl/ (6.3 아스트라 전담)"]
        PPO["VIC-Zero (Action-Masked PPO)"]
        ME["VIC-Diversity (MAP-Elites Archive)"]
        NET["Compact Entity Encoder (RTX 3050 4GB)"]
    end

    subgraph HUB["bridge/ & eval/ (Gemini 전담)"]
        CAL["L2 Calibration Harness"]
        BASE["VIC-Classic & VIC-Random Baselines"]
        STAT["A/B Statistical Verifier & Bias Audit"]
    end

    subgraph REAL["vic666idle (외부 실기 저장소)"]
        LOGS["실기 관측 요약 / G01~G10 가중치"]
    end

    JSON --> ENV
    ENV --> MASK
    MASK -->|"Contract v0.1 (obs, mask, reward, info)"| PPO
    MASK -->|"Contract v0.1"| ME
    PPO --> NET
    ME --> NET
    ENV <--> SNAP
    LOGS -->|"L2 오차 대조"| CAL
    CAL -->|"규칙 보정 피드백"| ENV
    ENV --> BASE
    PPO --> STAT
    ME --> STAT
    BASE --> STAT
    STAT -->|"검증된 파격 전략 브리핑"| REAL
```

---

## 2. 시대 릴레이 커리큘럼 (Era Relay Curriculum)

온라인 속도(`0.5x`, 총 250턴)에서 문명 6의 각 세계 시대는 공식 규칙(`Eras_XP1` 40~60턴 × 0.5)에 따라 **20~30턴**입니다. 변수가 폭발하는 전체 250턴을 처음부터 학습하는 대신, **시대 단위로 점진 확장**하되 **대리 보상 편향(Proxy Reward Trap)**을 방지하도록 설계합니다.

| 단계 | 시뮬레이션 구간 | 핵심 규칙 범위 | 보상 및 탐색 전략 |
|---|---|---|---|
| **Stage 1 (고대)** | `T1 ~ T30` | 수도 건설(로마 무료 기념비), 정찰·안개, 부족 마을, 야만인 주둔지, 고대 기술/사회제도, 개척자·건설자·초반 유닛, 인접 AI 1차 조우/압박 | **파이프라인 검증 + 다양성 확보**: 단일 점수 대신 MAP-Elites로 다양한 고대 말기 상태(확장형/군사형/1도시형/황금기형 등) 보존 |
| **Stage 2 (고대+고전)** | `T1 ~ T55` | 고대→고전 시대 전환(황금기/암흑기·공약), 로마 **군단병(Legion)·목욕탕(Bath)**, 철기·궁수·성벽·도시 포위/점령, 초반 정복전 | **대리 보상 축소 → 객관 사건 연결**: 첫 인접 문명 수도 점령 / 생존 / 제국 붕괴 여부를 보상으로 연결해 고대 오프닝의 진짜 가치 검증 |
| **Stage 3 (중세~르네상스)** | `T55 ~ T100+` | 이전 시대 종료 스냅샷 풀에서 시작(**Checkpoint Start**), 중세/르네상스 유닛·특수지구 확장·다중 전선 정복 | **시대 릴레이 + End-to-End 연결**: 구간별 고속 학습 후 `T1~T100+` 연속 정책으로 통합 파인튜닝 |
| **Final (실전 환류)** | 미학습 시드 1,000판+ & 실기 L3 | `VIC-Zero` / `VIC-Diversity` vs `VIC-Classic` / 강제 정석 대조군 | 통계적 승률 우위(95% 신뢰구간) 확인 후 `vic666idle` 참모 브리핑으로 이식 |

### 대리 보상 편향을 막는 3중 안전장치
1. **고대 단독 점수로 최종 결론 금지**: Stage 1(`T1~T30`)은 시뮬레이터 속도와 L2 보정, 학습 수렴을 확인하는 무대이며, "파격 전략"의 공식 판정은 최소 Stage 2(`T1~T55`) 이상의 승패·정복 사건에서 내립니다.
2. **MAP-Elites 행동 다양성 아카이브**: PPO가 초기 대리 보상의 지역 최적해(인간 정석과 비슷한 안전 빌드)로만 쏠리는 것을 막기 위해, 행동 특성 공간(예: 도시 확장 속도 × 군사 투자 비율 × 기술/사회제도 집중도)의 셀마다 최고 정책을 별도 보관합니다.
3. **보상 어닐링 & 순수 희소 보상 대조군 유지**: 중간 보조 보상은 학습이 진행될수록 0으로 줄이고, Stage 2부터는 **중간 보상 0인 순수 승패 모델**을 반드시 병행 비교합니다.

---

## 3. 5개 AI 계통 운영 (비교 기준 체계)

| 계통명 | 구현 주체 | 역할 |
|---|---|---|
| `VIC-Random` | Claude (`sim/`) | 합법 행동 중 균등 무작위 선택 — 시뮬레이터 처리 속도(steps/sec) 및 최저 성능 하한선 측정 |
| `VIC-Classic` | Gemini (`bridge/`) | `vic666idle`의 `G01~G10` 평가 논리 및 인간 정석 휴리스틱 이식 — **인간 기준선** |
| `VIC-Zero` | 6.3 아스트라 (`rl/`) | 인간 기보·정석 주입 없는 순수 Action-Masked PPO — **백지 최적화** |
| `VIC-Diversity` | 6.3 아스트라 (`rl/`) | MAP-Elites + RL 하이브리드 — **파격적 플레이 스타일 탐색·보존** |
| `VIC-Verifier` | Gemini (`eval/`) | 미학습 시드 대조 실험(A/B 테스트, 95% 신뢰구간, 편향 감사) — **객관적 판정기** |

---

## 4. `vic666idle` 자산 재활용 맵

| 기존 `vic666idle` 자산 (`t07-journal`) | `vic666reg` 이식 대상 | 활용 목적 |
|---|---|---|
| `collector.py`, `scout.py`, `journal.py` | `bridge/idle_importer.py` | 실기 플레이 요약본(턴별 도시 수·인구·산출·조우·야만인·시대 점수)을 L2 보정 입력으로 변환 |
| `src/evaluator.py`, `src/g08.py`, `G10` 공식 | `bridge/classic_policy.py` | `VIC-Classic` 비교군 정책 및 정찰/위협 평가 기준선 |
| `AGENTS.md`, `docs/TESTING.md` | `AGENTS.md` | 공개 정보 원칙, 5종 판정 용어, L1~L3 체계, 토큰 위임 규칙 |

---

## 5. 언어·성능 및 로컬 하드웨어 설계

- **호환성 우선 1차 구현**: `Python 3.12 + NumPy` + `data/*.json`
  - 시뮬레이터의 맵·시야·타일 산출은 Python 객체 딕셔너리 중첩 대신 **고정형 NumPy 배열(`int16`/`float32`/`uint8`)**로 관리해 메모리와 복사 비용을 최소화합니다.
- **성능 목표 및 가속 경로**:
  - Stage 1 Python+NumPy 목표: 단일 프로세스 `>= 500 env-steps/sec`, Ryzen 5 5600H(8 워커) 기준 `>= 3,000 env-steps/sec` (에피소드당 ~150~300 결정 시 시간당 수만~수십만 턴).
  - 프로파일링 결과 병목 함수(경로 탐색, 시야 갱신, 전투 계산 등)가 발견되면 계약 인터페이스는 유지한 채 **`Numba @njit` 또는 `Rust(PyO3)`**로 해당 커널만 교체합니다.
- **RTX 3050 Laptop (VRAM 4GB) / RAM 16GB 예산**:
  - 정책/가치 신경망: 경량 Entity Encoder + Attention/MLP (**1M~3M 파라미터**, fp32 기준 가중치 ~12MB, 학습 시 옵티마이저·활성화 포함 **VRAM 1.0~2.0 GB 이내**).
  - 롤아웃 수집기: 8 워커 × 256~512 스텝 롤아웃 버퍼 → **RAM 1~2 GB 이내** 유지.
