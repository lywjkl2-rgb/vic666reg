# vic666reg

> **인간의 문명 6 전략적 통념에서 벗어나, 초고속 헤드리스 시뮬레이터 + 순수 강화학습(PPO) + 다양성 탐색(MAP-Elites)으로 파격적인 고승률 전략을 발굴하고, 실제 게임 기록(`vic666idle`)으로 검증하는 3-AI 공동 연구 프로젝트**

---

## 1. 프로젝트 동기 및 핵심 원칙

슬레이 더 스파이어 2 AI(`AlphaDefect` / `SpireNet`)가 인간의 공략을 학습하지 않고 초고속 시뮬레이터에서 순수 강화학습만으로 인간의 정석을 깨는 고승률 전략을 발굴한 사례에서 출발했습니다.

1. **규칙은 가르치되, 정답 전략은 가르치지 않는다**: "선 정찰병", "3도시 선확장", "캠퍼스 우선" 같은 인간 정석을 보상이나 규칙으로 주입하지 않습니다.
2. **공개 정보만 사용한다(Fog of War 준수)**: 플레이어가 게임 내에서 합법적으로 볼 수 있는 정보만 관측으로 제공합니다.
3. **시뮬레이터는 `vic666idle` 실기 로그로 보정한다**: 시뮬레이터 버그를 악용한 "가짜 파격 전략"을 막기 위해 [vic666idle](https://github.com/lywjkl2-rgb/vic666idle)의 실제 플레이 관측 로그와 대조(L2 Calibration)합니다.
4. **발굴된 전략은 미학습 시드 통계 실험과 실전으로 증명한다**: 기존 인간 정석 비교군(`VIC-Classic`) 및 무작위(`VIC-Random`) 대비 통계적 승률·성능 우위(신뢰구간 포함)를 검증합니다.

---

## 2. 기본 게임 프리셋 (Stage 1~최종 기준)

| 항목 | 확정 설정 | 비고 |
|---|---|---|
| **규칙셋** | 문명 6: 몰려드는 폭풍 (Gathering Storm) | 공개 위키·문명백과 수치 기준 (게임 원본 파일 미포함) |
| **플레이어 문명 / 지도자** | **로마 — 트라야누스 (Trajan)** | 도시 건설 즉시 무료 기념비(+2 문화), 수도 교역로 범위 내 자동 도로·교역소 |
| **지도 / 크기** | **판게아 · 중형 (Standard, 84×54)** | 주요 문명 8개(플레이어 1 + AI 7), 도시국가 12개 |
| **난이도** | **신 (Deity)** | AI 시작 개척자 3·전사 5·건설자 2, 생산/골드 +100%, 과학/문화/신앙 +40%, 전투력 +4, 도시국가 고대 성벽 시작 |
| **게임 속도** | **온라인 (`0.5x`, 총 250턴)** | **세계 시대당 20~30턴** (고대 ~25~30턴, 고전 이후 ~20~25턴) |

---

## 3. 세 AI 역할 분배 (균등 규모 · 디렉터리 분리)

| 담당 AI (과제 ID) | 핵심 책임 | 전담 경로 |
|---|---|---|
| **Claude (`S*`)** | 초고속 헤드리스 시뮬레이터, 문명 6 규칙 엔진, 합법 행동 마스크, L1 규칙 불변성 테스트, 속도 최적화 | `sim/`, `data/`, `tests/sim/` |
| **6.3 아스트라 (`A*`)** | 강화학습 알고리즘(Action-Masked PPO), 가변 엔티티 신경망(`v1~v8`), 역방향 카운트다운·시대 릴레이 커리큘럼, **MAP-Elites + RL 하이브리드**, 병렬 롤아웃·연산 최적화 | `rl/`, `tests/rl/` |
| **Gemini (`H*`)** | 1단계 원스톱 통합 감사·보고, 단일 인터페이스 계약 관리, **GitHub Actions CI · PR 자동 병합(`eval.gh_merge`) · 무브라우저 Kaggle 자동화(`eval.kaggle_runner`)**, `vic666idle` L2 보정 & `VIC-Classic` 기준선, 인간 편향 감사, A/B 통계 검증 | `docs/`, `bridge/`, `eval/`, `tests/eval/`, `.github/` |

> **기술 스택**: `Python 3.12 + NumPy + PyTorch` + `JSON 규칙 테이블 분리` (3개 AI 최고 호환성 확보, 추후 병목 함수만 `Numba JIT` / `Rust(PyO3)`로 부분 가속)

### 3.1. 3-AI 원스톱 자동화 협업 워크플로우 (유료 API 과금 0원)

사용자의 수동 중계·병합·파일 정리 부담을 최소화하기 위해 전 과정을 CLI 및 CI 파이프라인으로 자동화했습니다([AGENTS.md §4](AGENTS.md) 참조).

1. **1과제 = 1새 세션 독립 개발 (`docs/PROMPTS_PHASE*.md`)**: 장기 대화 토큰 누적을 막기 위해 **Claude(`S*`)** 와 **6.3 아스트라(`A*`)** 는 5항목 인수인계 블록만으로 새 세션에서 독립 개발·L1 검증을 마친 뒤 `main` 대상 Ready PR만 생성합니다(자체 병합 금지).
2. **GitHub Actions 자동 L1 CI & PR 순차 자동 병합 (`.github/workflows/ci.yml`, `python -m eval.gh_merge`)**: PR마다 `ruff` 정적 검사, 디렉터리 소유권(`AGENTS.md §2`)·금지 자산(`§1.3`) 감사, 병렬 L1 테스트(`tests/eval`, `tests/sim`, `tests/rl`)가 자동 실행되며, **Gemini(`H*`)** 가 교차 감사 후 `A*`/`S*` → `H*` 순서로 자동 병합 및 로컬 `main` 동기화까지 수행합니다.
3. **무브라우저 Kaggle 클라우드 실행 & 체크포인트 동기화 (`python -m eval.kaggle_runner`, `python -m eval.sync_ckpts`)**: 웹 브라우저 셀 복붙이나 수동 다운로드 없이 CLI로 백그라운드 커널 제출(`push`) → 상태 추적·완료 대기(`status` / `pull --wait`) → `.pt` 가중치 및 학습 요약 안전 추출 → GitHub Release(`ckpt-latest`) SHA-256 검증 동기화 → 대용량 `.tar.gz` 자동 삭제까지 일괄 처리합니다.
4. **Gemini(`H*`) 1단계 원스톱 감사·보고 체제**: 다단계 모델 전환 대기 없이 단 1회 작업으로 **통합 감사(계약·FoW·인간 편향·L2/A/B) → PR 자동 병합 → 클라우드 산출물 회수 → 다음 단계 지시서 갱신 및 요약 보고서 브리핑**을 완료합니다.

---

## 4. 전체 로드맵 (0단계 → 최종 단계 총정리)

> **실행 순서 원칙**: 선행 계약/보정이 필요한 구간은 **순차 실행**, 인터페이스 계약이 고정된 독립 모듈은 **3개 AI 병렬 실행**합니다.
>
> **현재 진행 요약 (`55단계 완료` · 최신 상태는 [docs/HANDOFF.md](docs/HANDOFF.md) 참조)**:
> - `0~55단계` (`PR #1~#172`) 병합 완료: 고대·고전·중세 시뮬레이터 및 역방향 카운트다운 게이트 **`Gate-G` (`prince`) · `Gate-H` (`king`) · `Gate-I` (`emperor`)** 3연속 정복 돌파.
> - [CONTRACT v0.6](docs/CONTRACT_v0.6.md) 장기 정복(`T120`)·평화 협정·충성도·쾌적도·전쟁 피로도(`b1~b5`, 20열 관측) 통합 완료 및 순차 역방향 커리큘럼(`k8 → k16 → k24 → k36 → k48 → T1`) 연결 진행 중.

### `[0단계 · 선행 · Gemini 완료]` 프로젝트 헌장 및 단일 인터페이스 계약 고정
- **목표**: Claude와 아스트라가 서로 대기하지 않고 동시에 개발할 수 있도록 뼈대와 입출력 규격을 확정합니다.
- **산출물**: `README.md`, `AGENTS.md`, `docs/ARCHITECTURE.md`, `docs/CONTRACT_v0.1.md`, `docs/HANDOFF.md`, `docs/PROMPTS_PHASE1.md`
- **선행 이유**: 관측·행동 마스크·보상·행동 특성 벡터(BD) 스키마가 먼저 고정되어야 재작업 없이 1단계 병렬 착수가 가능합니다.

### `[1단계 · 병렬 · 3개 AI 동시 진행]` 고대 시대(`T1~T30`) 핵심 모듈 독립 구축
- **Claude (`S01`)**: 계약 v0.1 기반 **고대 시대(`T1~T30`) MVP 시뮬레이터** + 로마(트라야누스)/신 난이도/판게아 중형/온라인 속도 규칙 구현 + `VIC-Random` 처리 속도 벤치마크 + L1 규칙 불변성 테스트
- **6.3 아스트라 (`A01`)**: 계약 v0.1 호환 Mock 환경 위에서 **Action-Masked PPO(`VIC-Zero`)** + 가변 엔티티 신경망(RTX 3050 4GB 경량 설계) + **MAP-Elites 아카이브(`VIC-Diversity`)** 골격 구현
- **Gemini (`H01`)**: [vic666idle](https://github.com/lywjkl2-rgb/vic666idle)(`t07-journal`)의 `collector`/`journal`/`G10` 자산을 이식해 **L2 실기 로그 대조기(Calibration Harness)**와 인간 정석 비교군 **`VIC-Classic`** 어댑터 구축

### `[2단계 · 순차 통합]` 시뮬레이터 L2 보정 → 고대 시대 첫 백지 학습
- **`[2단계-A · S01+H01 완료 후]` Gemini (`H02`) → Claude (`S02`)**: MVP 시뮬레이터 예측치와 `vic666idle` 실제 플레이 로그를 L2 대조해 오차·버그 리포트 발행 → Claude가 규칙 보정(버그 악용 가짜 전략 원천 차단)
- **`[2단계-B · S02+A01 완료 후]` 6.3 아스트라 (`A02`)**: 보정된 실제 시뮬레이터에 `VIC-Zero` 및 `VIC-Diversity` 연결 → 로컬 PC에서 고대 시대(`T1~T30`) 1차 대규모 학습 실행 → `VIC-Random` / `VIC-Classic` 대비 성능·전략 다양성 1차 비교

### `[3단계 · 병렬 확장]` 고대+고전 연결(`T1~T55`) & 대리 보상 편향 제거
- **왜 연결하는가?**: 고대 시대(`T1~T30`) 단독 구간은 아직 승패가 나지 않아 대리 점수 편향 위험이 있습니다. 고전 시대까지 이어 붙여 **첫 인접 문명 점령 / 수도 방어 / 황금기 유지**라는 객관적 사건으로 고대 오프닝의 진짜 가치를 역추적합니다.
- **Claude (`S03`)**: 고전 시대 규칙 추가(로마 군단병·목욕탕, 철기·기마·성벽·초반 정복전, `T1~T55` 지원) 및 속도 병목 최적화(Numba/Cython/Rust 부분 가속 검토)
- **6.3 아스트라 (`A03`)**: `T1~T55` 커리큘럼 확장, 중간 대리 보상 점진적 제거(Annealing → 희소 승패 보상 중심), MAP-Elites 전략 아카이브 본격 가동
- **Gemini (`H03`)**: 보상·행동 특성 축의 **인간 편향 감사**, 미학습 시드 1,000판 A/B 통계 검증 리포트 생성(신뢰구간·실패율 포함)

### `[4단계 · 병렬 확장]` 중세~르네상스(`T55~T100+`) 체크포인트 릴레이 학습
- **Claude (`S04`)**: 시대별 상태 스냅샷 저장/복원(Mid-game Checkpoint Start) + 중세·르네상스 규칙 및 신 난이도 AI 확장/전투 로직 고도화
- **6.3 아스트라 (`A04`)**: 이전 시대 종료 상태 스냅샷 풀에서 다음 시대를 바로 시작하는 **시대 릴레이(Era Relay) 학습** + 고대→르네상스 End-to-End 연결 파인튜닝
- **Gemini (`H04`)**: 시대별 시뮬레이터-실기 L2 보정 반복 및 시대별 전략 변화 리포트 작성

### `[최종 단계 · 실전 증명 및 환류]` 파격 전략 통계 증명 & `vic666idle` 실전 검증
- **통계 검증 (`H05`)**: 발견된 파격 전략(예: 비정석 빌드·개척자 지연·특수 타이밍 러시 등)에 대해 동일 시드 대조군(A: 발견 전략 / B: 강제 정석 / C: `VIC-Classic`) 1,000판+ 검증 및 자동 보고서 발행
- **실전 환류 (`vic666idle` 연동)**: 검증을 통과한 전략 인사이트와 정책 추천 근거를 `vic666idle` 참모 도구에 브리핑 형태로 제공해, 사용자의 실제 문명 6 자유 플레이에서 실전 유효성(L3)을 최종 확인

---

## 5. 실행 환경 및 하드웨어 제약 (무API 원칙)

- **기본 로컬 개발·검증·경량 학습 환경 (유료 LLM/클라우드 API 과금 0원)**:
  - CPU: AMD Ryzen 5 5600H (6코어 12스레드)
  - GPU: NVIDIA GeForce RTX 3050 Laptop GPU (**전용 VRAM 4.0 GB**, 상시 점유 `≤ 2.5 GB` / 실측 `~74~116 MiB`)
  - RAM: 16 GB (**워커 + 롤아웃 버퍼 합산 `≤ 4.0 GB` 예산** 엄수 / 실측 `~1.6~2.1 GB`, 워커 내 `torch` 미임포트 강제)
- **무료 클라우드 본학습·대규모 검증 옵션 (API 비용 0원 · CLI 자동 연동)**:
  1. **Kaggle Notebooks (무료 · 주력)**: 경량 엔티티 신경망(`arch=v8`, `~194k params`) 특성상 대기열 없는 **무료 CPU-only (`4 vCPU`, 12시간 백그라운드, 2~3병렬)** 를 주력으로 활용하며 필요 시 주당 30시간 무료 GPU(`T4×2 / P100`) 병행 — `eval.kaggle_runner` & `eval.sync_ckpts`로 무브라우저 제출·회수·GitHub Release 체크포인트 동기화 자동화
  2. **Google Colab**: PyTorch 기본 환경 보조 옵션 (2 vCPU)
  3. **Vast.ai / RunPod**: 초대규모 야간 배치가 꼭 필요한 경우에만 선택적 GPU 대여

---

## 6. 핵심 문서 바로가기

- [협업 헌장 및 검증 원칙 (AGENTS.md)](AGENTS.md)
- [시스템 아키텍처 및 시대 릴레이 설계 (docs/ARCHITECTURE.md)](docs/ARCHITECTURE.md)
- [시뮬레이터 ↔ 학습기 단일 계약서 v0.1.1 — 고대 (docs/CONTRACT_v0.1.md)](docs/CONTRACT_v0.1.md)
- [시뮬레이터 ↔ 학습기 단일 계약서 v0.2.1 — 고대+고전 정복전 (docs/CONTRACT_v0.2.md)](docs/CONTRACT_v0.2.md)
- [시뮬레이터 ↔ 학습기 단일 계약서 v0.3.5 — 시대 릴레이 & 중세 (docs/CONTRACT_v0.3.md)](docs/CONTRACT_v0.3.md)
- [시뮬레이터 ↔ 학습기 단일 계약서 v0.4 — 관측 번들 기본값 승격 (docs/CONTRACT_v0.4.md)](docs/CONTRACT_v0.4.md)
- [시뮬레이터 ↔ 학습기 단일 계약서 v0.6 — 장기 정복 · 외교 · 내정 옵트인 규격 통합 (docs/CONTRACT_v0.6.md)](docs/CONTRACT_v0.6.md)
- [진행 상황 및 인수인계 (docs/HANDOFF.md)](docs/HANDOFF.md)
- [6.3 아스트라 복귀 인수인계서 (docs/ASTRA_RETURN_HANDOFF.md)](docs/ASTRA_RETURN_HANDOFF.md)
- [56단계 AI별 착수 프롬프트 (docs/PROMPTS_PHASE56.md)](docs/PROMPTS_PHASE56.md)
- [Kaggle 무료 클라우드 학습·대규모 검증 가이드 (docs/KAGGLE_GUIDE.md)](docs/KAGGLE_GUIDE.md)
- [로컬 노트북(RTX 3050 4GB) 장기 학습 실행 가이드 (docs/LOCAL_RTX3050_GUIDE.md)](docs/LOCAL_RTX3050_GUIDE.md)
- [로컬 LLM 전환 및 RTX 3050 세팅 가이드 (docs/LOCAL_LLM_GUIDE.md)](docs/LOCAL_LLM_GUIDE.md)
- [제출물 관리 규칙 (docs/submissions/README.md)](docs/submissions/README.md)