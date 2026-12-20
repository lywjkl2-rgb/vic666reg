# `vic666reg` 로컬 LLM 전환 및 RTX 3050(4GB) 세팅 가이드 (docs/LOCAL_LLM_GUIDE.md)

> **작성 기준**: `H36` (`origin/main` `a4a5c88`, PR #98 `S32` · PR #100 `A31` · PR #101 `H35` 병합 이후) · 2026-12-20  
> **대상 환경**: Windows 11 · Ryzen 5 5600H (6C/12T) · RAM 16 GB · RTX 3050 Laptop `4096 MiB` VRAM (`torch 2.6.0+cu124`)  
> **관련 문서**: [AGENTS.md](../AGENTS.md) · [HANDOFF.md](HANDOFF.md) · [LOCAL_RTX3050_GUIDE.md](LOCAL_RTX3050_GUIDE.md) · [H35.md](submissions/H35.md) · [PROMPTS_PHASE34.md](PROMPTS_PHASE34.md) · [local_llm_draft.py](../eval/local_llm_draft.py)

---

## 핵심 요약

- **현실적 상한선**: **RTX 3050 Laptop 4GB VRAM / RAM 16GB**에서는 **2B~4B급 4-bit 양자화 모델**을 VRAM에 온전히 적재해 `25~60 tok/s`로 활용할 수 있습니다. 반면 **7B+ 이상 모델이나 64K 장기 컨텍스트 기반 다중 파일 자율 에이전트 루프는 부적합**합니다.
- **권장 하이브리드 전략**:
  - **로컬 LLM 일임**: 단일 파일 문서·보고서 초안, `rl.log_summary` / `pytest` / `ruff` 결과 요약, PR 제목·본문 초안, 인수인계 프롬프트 5항목 초안, 소규모 보일러플레이트·테스트 틀, CMD 플래그 조립.
  - **클라우드 3-AI 유지**: 시뮬레이터 규칙·Fog of War 무결성, `state_hash()`/`deity 90/90` 지문 변경, PPO/SIL 버그 근본 규명(`H35` 바이트 해부류), 신경망 아키텍처 설계(`A24`), 다중 파일 마이그레이션(`S33`), 통계·편향 감사 최종 판정.
- **추천 모델 조합**: `qwen2.5-coder:3b` (코딩·JSON·CMD, 1.9 GB) + `gemma3:4b` (한국어 문서·요약, 3.3~3.4 GB, `num_ctx 4096` 고정).
- **자원 공존 철칙**: `rl.run_gate` 등 **GPU PPO 학습과 로컬 LLM 추론은 동시에 실행하지 않습니다.** 학습 시작 전 반드시 `ollama stop`으로 VRAM을 회수하세요.

---

## 1. 노트북 환경 실측 및 자원 공존 제약

| 항목 | 실측 / 기준 사양 | 로컬 LLM 운영 시 의미 |
|---|---|---|
| **OS** | Windows 11 | PowerShell + `winget` 설치 및 사용자 환경변수 기반 운영 |
| **CPU** | AMD Ryzen 5 5600H (6C / 12T) | CPU 오프로드 시 느림(100% GPU VRAM 적재 유지 권장) |
| **GPU / VRAM** | NVIDIA GeForce RTX 3050 Laptop · **`4096 MiB`** (`3964 MiB` 가용) | **가중치 + KV 캐시 합계 ≤ ~3.5~3.7 GB**가 실질 상한 |
| **드라이버 / CUDA** | 드라이버 `566.07` · `torch 2.6.0+cu124` (`cuda True`) | Flash Attention 및 8-bit KV 캐시 양자화 지원 세대(Ampere) |
| **RAM** | **16 GB** (사용 가능 약 `15.4 GB`) | OS·브라우저·IDE 제외 실가용 약 `8~10 GB` |
| **디스크 (`C:\`)** | 총 `475.8 GB` / 여유 **`165.0 GB`** | 추천 모델 2~3개(합계 ~5.3~7.8 GB) 설치 여유 충분 |
| **Python** | `.venv` Python `3.12.10` | `eval/local_llm_draft.py`는 표준 라이브러리만 사용(추가 의존성 0개) |

> [!WARNING]
> **RTX 3050 PPO 학습과의 자원 공존 주의**  
> [LOCAL_RTX3050_GUIDE.md](LOCAL_RTX3050_GUIDE.md) 기준 `Gate-G` 학습(`GPU-21` 23차)은 VRAM `82.0 MiB` 예약, Windows 피크 RAM `2.62 GB`를 점유하며 예산은 VRAM ≤ 2.5 GB / RAM ≤ 4.0 GB입니다. 로컬 4B 모델(VRAM `2.5~3.4 GB`)이 상주한 채 학습을 돌리면 여유 메모리가 고갈될 수 있으므로 **`OLLAMA_KEEP_ALIVE=5m`** 설정과 **학습 전 `ollama stop`**을 루틴으로 지킵니다.

---

## 2. 0~34단계 업무 분류 (병합 완료 `S01~S32` · `A01~A31` · `H00~H35` 99건 + 진행 중 `A32`)

```mermaid
flowchart TD
    TASK["vic666reg 업무 입력"] --> CHECK{"복잡도 · 다중 파일 ·\n불변성/FoW 위험도?"}
    CHECK -->|"낮음: 단일 파일·정형 로그·초안"| L["로컬 LLM 일임\n(Ollama 2B~4B)"]
    CHECK -->|"중간: 소규모 패치·테스트 틀·체크리스트"| H["하이브리드\n(로컬 초안 → pytest/ruff → 클라우드 검수)"]
    CHECK -->|"높음: 원인 해부·아키텍처·규칙·지문·최종 감사"| C["클라우드 3-AI 전담\n(Claude · 6.3 아스트라 · Gemini)"]
    L --> VERIFY["pytest / ruff / git diff 확인"]
    H --> VERIFY
```

### A. 🟢 로컬 LLM 일임 가능

| 업무 유형 | 과거 사례 | 추천 모델 | 안전장치 |
|---|---|---|---|
| **학습 로그·실험 요약 초안** | `A10` 장기 로그 정리, `H*` 회차별 비교 문단 | `vic-docs` (`gemma3:4b`) | 숫자는 `rl.log_summary` 원본을 그대로 첨부 |
| **제출 보고서·PR 초안** | `docs/submissions/*.md` 골격, `HANDOFF.md` 행 초안, PR 제목·본문 | `vic-docs` / `vic-coder` | 5종 판정 용어·수치는 최종 확인 필수 |
| **단순 CLI 포매터·템플릿 정리** | `rl/log_summary.py`, `rl/export_summary.py`, `eval/discovery_report.py` 마크다운 문구 | `vic-coder` (`qwen2.5-coder:3b`) | `ruff` + 기존 `pytest` 통과 |
| **인수인계 프롬프트 초안 (`AGENTS.md` §4.5)** | `H29` 이후 `docs/PROMPTS_PHASE*.md` 상단 5항목 블록 | `vic-docs` | 기준 커밋·PR 번호·수정 금지 경로 대조 |
| **명세 고정 단위 테스트 틀** | 누락 키/빈 입력/타입 오류 경계값 테스트 스켈레톤 | `vic-coder` | `pytest` 실제 실행 확인 |
| **인라인 주석·독스트링·린트 단건 수정** | `ruff check` / `ruff format` 오류 단건, `git diff` 1줄 요약 | `vic-coder` | 100~300줄 단일 스니펫 단위 |
| **확정 플래그 기반 Windows CMD 조립** | `--run-tag`, `--init-weights` 치환 및 줄바꿈 정리 | `vic-coder` | `--dry-run` 선실행 |

### B. 🟡 조건부·하이브리드 보조 (로컬 초안 → 클라우드/사용자 최종 검수)

- 명확한 명세의 소규모 단일 파일 패치 (`A28` `--lr-max`, `A31` 상수 상향 등) → 인접 호출부 누락 방지 리뷰 필수.
- 정규식/스크립트 치환 후 개별 파일 보정 (`S33` 헬퍼 4곳·비교 env 9곳 등) → 전수 누락 확인은 클라우드 전담.
- 로깅 키 추가 (`A17`, `A32` 계측 항목) → 구형 로그 호환·분모 0 방어 확인 필수.
- 임시 코드 리뷰 1차 정적 스캔 → 제3 AI 독립 검토(`AGENTS.md` §5)는 반드시 클라우드가 수행.
- 전략 카드·리플레이 JSON 해설 → 상관관계를 인과로 과장하지 않도록 원본 수치와 1:1 대조.

### C. 🔴 로컬 LLM 불가 (클라우드 3-AI 전담 유지)

- **근본 원인 규명·바이트/물리 해부**: `H35` `sil.bin` min-heap 꼬리 절단 규명, `H25` 평균 풀링 병목 규명, `H30` `stochastic` 오판 규명, `S19` HP 절벽 물리 해부.
- **RL 알고리즘·아키텍처 설계**: `A01` PPO/MAP-Elites, `A13/A19/A24` SIL/셰이핑/`EntityAttention v2`, `A32` `episode_uniform` FIFO 퇴출.
- **시뮬레이터 규칙·비트 동일 최적화**: `S01~S16`, `S20/S27/S30` (단 1비트 차이에도 `state_hash()`·`deity 90/90` 지문 파손).
- **FoW 무결성·편향 감사**: `S25/S26/S28/S29`, `CONTRACT_v0.x` 정보 누출 검증.
- **공개 위키 수치 대조 및 L2 보정**: `H01/H02/S16` (오프라인 소형 모델은 정확한 수치 암기 신뢰도 낮음).
- **다중 파일 마이그레이션 및 3-AI PR 통합 감사**: `S33` (93건 실패 지점 전수 갱신), `H00~H35` 통합 감사, 최종 1,000판 통계·L3 판정.

---

## 3. 35단계부터 로컬 LLM 일임 로드맵

| 예상 흐름 | 클라우드 3-AI 유지 (`S*`/`A*`/`H*`) | **로컬 LLM 일임 항목** | 도구 / 모델 |
|---|---|---|---|
| **35단계 초 (`H37` · 24차 결과 감사 · `CONTRACT v0.4` 확정)** | `S33`·`A32` PR 감사, 24차 `k8/assembly/contact` 진단, `v0.4` 규범 확정 | `train.jsonl` 요약 비교 문단 초안, PR 제목·본문, `HANDOFF.md` 갱신 행 초안 | `eval.local_llm_draft log-summary` / `pr-draft` (`vic-docs`) |
| **35~36단계 (`deity` T1 A/B · `Gate-H king`)** | `ab_verifier` 통계 해석, `king` 성벽 대응 설계 | `discovery_report` 요약 윤문, `Gate-H` CMD 조립, `PROMPTS_PHASE35+.md` 5항목 인수인계 초안 | `eval.local_llm_draft handoff-draft` (`vic-docs` / `vic-coder`) |
| **37단계+ (`Gate-I emperor` · 장기 런 반복)** | 공성탑 우회 실패 진단, 보상/관측 변경 설계 | 런별 실험 카드 초안, `ruff` 단건 수정, 독스트링/주석 정비 | `vic-coder` + `ruff`/`pytest` |
| **최종 검증 (1,000판 통계 · `vic666idle` L3)** | 유의성·95% CI·편향 최종 감사 | 검증 완료 전략 JSON → 한국어 사용자 브리핑 초안, 경계값 테스트 틀 | `vic-docs` / `vic-coder` |

---

## 4. 4GB VRAM 맞춤 모델 추천 및 회피 목록

| Ollama 태그 | 크기 (Q4 기준) | 강점 | `vic666reg` 권장 용도 | 4GB 적합도 |
|---|---:|---|---|---|
| **`qwen2.5-coder:3b`** | `1.9 GB` | 코드 특화, 초고속, 8K~16K 여유 | **코딩 1순위 (`vic-coder`)**: 패치 초안·테스트 틀·CMD·`ruff` | ✅ 통과 |
| **`gemma3:4b`** | `3.3~3.4 GB` | 4B급 최상위 한국어 문장력·간결성 | **문서 1순위 (`vic-docs`)**: 보고서·로그 요약·인수인계 초안 | ⚠️ 확인 필요 (`num_ctx 4096` 고정) |
| **`qwen3:4b`** | `2.5 GB` | 텍스트 전용, 추론(`<think>`)·도구 호출 우수 | 선택 3순위: JSON 구조화·간단한 논리 확인 | ✅ 통과 |
| **`qwen3.5:2b`** | `~1.3~3.1 GB` *(태그 확인)* | 멀티모달·초경량 | RAM/VRAM 여유가 부족할 때 올인원 대안 | ✅ 통과 |
| **`phi4-mini`** | `2.5 GB` | 3.8B 수학·논리·코드 설명 | 영문 문서·수식 해설 보조 | ✅ 통과 |

**회피 권장 (4GB VRAM 부적합 / 정책 불일치)**:
- `qwen2.5-coder:7b` / `qwen3:8b` / `deepseek-r1:7b+` (4.5 GB+ → CPU 오프로드로 급격히 느려짐)
- `qwen3.5:4b` (Q4 `3.3~4.0 GB` → KV 캐시 포함 시 4GB 초과 위험)
- `gemma4` E2B/E4B (`4.6~6 GB+`), `devstral` (24B, 24GB+ VRAM 필요)
- `:cloud` 태그 모델 (외부 서버 전송 → 무API 오프라인 로컬 원칙에 부합하지 않음; `eval/local_llm_draft.py`에서 자동 차단)

---

## 5. Windows 11 Ollama 설치 · 최적화 · 전용 `Modelfile` 세팅

### Step 1. 설치 및 확인
```powershell
winget install --id Ollama.Ollama -e
ollama --version
```

### Step 2. 4GB VRAM 최적화 사용자 환경변수 설정 후 완전 재시작
```powershell
[Environment]::SetEnvironmentVariable("OLLAMA_FLASH_ATTENTION", "1", "User")
[Environment]::SetEnvironmentVariable("OLLAMA_KV_CACHE_TYPE", "q8_0", "User")
[Environment]::SetEnvironmentVariable("OLLAMA_KEEP_ALIVE", "5m", "User")
[Environment]::SetEnvironmentVariable("OLLAMA_NUM_PARALLEL", "1", "User")
[Environment]::SetEnvironmentVariable("OLLAMA_MAX_LOADED_MODELS", "1", "User")
```
트레이 아이콘 우클릭 → **Quit** → 작업 관리자에서 `ollama` 잔여 프로세스 종료 → 시작 메뉴에서 **Ollama** 재실행.

### Step 3. 모델 다운로드 및 전용 별칭(`vic-coder`, `vic-docs`) 생성
```powershell
ollama pull qwen2.5-coder:3b
ollama pull gemma3:4b
ollama list
```

`$env:USERPROFILE\.ollama-vic\Modelfile.coder`:
```dockerfile
FROM qwen2.5-coder:3b
PARAMETER num_ctx 8192
PARAMETER temperature 0.2
SYSTEM """
너는 vic666reg 저장소의 보조 로컬 코딩 도우미다.
절대 원칙:
1. Fog of War 공개 정보만 사용한다. 미탐험 타일·미조우 AI 정보·미래 시드를 노출하지 않는다.
2. 인간 정석 휴리스틱을 행동 마스크나 보상에 주입하지 않는다.
3. 제공된 파일 스니펫 밖의 함수명·파일명·수치를 지어내지 말고, 모르면 '확인 필요'라고 답한다.
4. 요청된 단일 파일/함수 범위만 최소 수정으로 답하고 한국어로 간결하게 설명한다.
"""
```

`$env:USERPROFILE\.ollama-vic\Modelfile.docs`:
```dockerfile
FROM gemma3:4b
PARAMETER num_ctx 4096
PARAMETER temperature 0.2
SYSTEM """
너는 vic666reg 프로젝트의 한국어 문서·로그 요약 보조다.
규칙:
1. 사용자가 입력한 로그·표의 숫자만 정확히 인용한다. 없는 수치나 원인을 절대 추정하지 않는다.
2. 판정 표기는 반드시 다음 5종만 사용한다: ✅ 통과 / ❌ 실패 / ⚠️ 확인 필요 / ⬜ 미관측 / 🔄 의도된 변경
3. 문장은 간결한 마크다운 표와 불릿으로 정리한다.
"""
```

```powershell
ollama create vic-coder -f "$env:USERPROFILE\.ollama-vic\Modelfile.coder"
ollama create vic-docs  -f "$env:USERPROFILE\.ollama-vic\Modelfile.docs"
```

### Step 4. GPU 적재 실측 검증 결과 & PPO 학습 전 언로드 루틴
```powershell
ollama ps
nvidia-smi --query-gpu=memory.used,memory.free,memory.total --format=csv
# RTX 3050 PPO 학습(rl.run_gate) 실행 직전 반드시 언로드:
ollama stop vic-coder
ollama stop vic-docs
```

**이 노트북(`Ollama v0.40.25`, 환경변수 5종 적용) 실측 결과**:

| 별칭 (기반 모델) | `num_ctx` | `size` / `size_vram` | GPU 적재율 | `nvidia-smi` VRAM | 실측 생성 속도 | 판정 |
|---|---:|---:|---:|---:|---:|---|
| **`vic-coder`** (`qwen2.5-coder:3b`, `Q4_K_M`) | `8192` | `2.03 / 2.03 GiB` | **`100% GPU`** | `2173 / 4096 MiB` (여유 `1792 MiB`) | **`62.5 tok/s`** | ✅ 통과 |
| **`vic-docs`** (`gemma3:4b` + `clip`, `Q4_K_M`) | `4096` | `3.18 / 1.52 GiB` | **`47.7% GPU`** (일부 CPU 오프로드) | `2479 / 4096 MiB` (여유 `1486 MiB`) | **`15.0 tok/s`** *(prompt `291.6 tok/s`)* | ⚠️ 확인 필요 |

- `vic-docs`는 멀티모달 `clip` 프로젝터(~`851 MB`)가 포함돼 절반 가까이 CPU로 오프로드되지만, 짧은 요약 초안(100~200토큰) 기준 약 `7~13초`로 실사용 가능합니다. 100% GPU 속도가 필요하면 텍스트 전용 `qwen3:4b`(2.5 GB)로 대체하세요.
- `ollama stop` 직후 `eval.local_llm_draft status`에서 `Loaded in memory: 0` 및 `OK` 확인 완료.
- **PowerShell 팁**: Windows PowerShell에서 `ollama run ... | Out-String`은 대화형 입력 대기로 멈출 수 있으므로, 자동화 스크립트는 `eval.local_llm_draft`처럼 HTTP `/api/chat` 경로를 사용하세요.

---

## 6. `eval/local_llm_draft.py` 무API 로컬 초안 생성기 사용법

외부 유료 API 호출 및 추가 패키지 없이 **loopback(`localhost` / `127.0.0.1` / `::1`) 전용**으로만 Ollama에 연결합니다. `:cloud` 태그 및 원본 게임/비밀 파일 확장자(`.sqlite`, `.civ6save`, `.xml`, `.dll`, `.env`)는 자동 차단합니다.

> 이제 **인자 없이 실행하면** 최신 `runs/**/train.jsonl`, 현재 git 브랜치·공통 조상 커밋, `AGENTS.md §2` 소유권 기본값, 출력 파일 경로(`runs\<prefix>_YYYYMMDD_HHMMSS.md`)를 자동 탐색합니다. 특정 값만 바꾸고 싶을 때 해당 옵션을 넘기면 수동 입력값이 우선 적용됩니다. Ollama를 호출하지 않고 전송될 요청 JSON만 미리 보려면 끝에 `--dry-run`을 붙이세요(stdout JSON 출력).

```bat
rem 1) Ollama 상태 점검 (GPU 학습 전 적재 모델 0건 확인용)
.venv\Scripts\python.exe -m eval.local_llm_draft status

rem 2) 최신 train.jsonl 자동 탐색 -> 요약 초안 (runs\log_summary_YYYYMMDD_HHMMSS.md 자동 저장)
.venv\Scripts\python.exe -m eval.local_llm_draft log-summary

rem 3) 현재 브랜치/커밋 자동 탐색 -> PR 제목·본문 초안 (runs\pr_draft_YYYYMMDD_HHMMSS.md 자동 저장)
.venv\Scripts\python.exe -m eval.local_llm_draft pr-draft

rem 4) AGENTS.md §4.5 5항목 인수인계 프롬프트 초안 (runs\handoff_YYYYMMDD_HHMMSS.md 자동 저장)
.venv\Scripts\python.exe -m eval.local_llm_draft handoff-draft
```

### 수동 덮어쓰기 옵션 (자동 탐색 대신 직접 지정하고 싶을 때만 사용)

| 서브커맨드 | 생략 시 자동 채움 | 수동 지정 예시 |
|---|---|---|
| **`status`** | *(없음)* | 인자 변경 없이 그대로 실행 |
| **`log-summary`** | `--log-file`=`runs/` 최신 `train.jsonl`, `--out`=`runs\log_summary_<시각>.md` | `--log-file runs\<런_폴더명>\train.jsonl --out runs\draft.md` *(또는 `--run-dir runs\<런_폴더명>`)* |
| **`pr-draft`** | `--task-id`=브랜치 대문자 ID(`S34`/`A33`/`H39`), `--base-ref`=`merge-base`, `--out`=`runs\pr_draft_<시각>.md` | `--task-id H39 --base-ref origin/main --out runs\pr_h39.md` |
| **`handoff-draft`** | `--branch`=현재 브랜치, `--task-id`=브랜치 ID, `--owner`=`S→claude / A→astra / H→gemini`, `--allowed`/`--forbidden`/`--files`/`--verify`=`AGENTS.md §2` 기본값, `--context`=최신 `train.jsonl` 마지막 줄, `--out`=`runs\handoff_<시각>.md` | `--task-id A34 --owner astra --context "핵심 요약" --dry-run` *(긴 내용은 `--context-file <경로>`)* |

### Windows CMD 입력 팁 및 활용 권장

- **줄바꿈·따옴표**: 여러 줄로 나눠 입력할 때 Windows CMD는 줄 끝에 `^`를, PowerShell은 `` ` ``를 사용합니다. 공백이나 쉼표가 들어가는 인자(`--allowed`, `--forbidden`, `--context`, `--files`, `--verify`)는 반드시 큰따옴표(`"..."`)로 감싸세요.
- **작업별 효율화**: `handoff-draft`처럼 인자 8개 이상을 직접 채워야 하는 작업은 이미 맥락이 열려 있는 클라우드 AI 창에서 바로 생성하는 편이 빠르며, 로컬 LLM은 주로 **`log-summary` 원클릭 요약**이나 **오프라인·한도 절약 보조**에 활용하는 것을 권장합니다.
- **GPU 학습 전 VRAM 회수**: 로컬 초안 생성 후 `rl.run_gate`를 실행하기 전에는 반드시 `ollama stop vic-docs` / `ollama stop vic-coder` 실행 후 `ollama ps` 공백(또는 `eval.local_llm_draft status` `OK`)을 확인하세요.

> **VS Code / 터미널 에이전트 참고**: `Continue` 확장은 단일 파일 채팅 용도로 `vic-coder`와 연결 가능하나 오픈소스 코어 저장소가 2026년 중반 유지보수(읽기 전용) 상태로 전환되었습니다. `ollama launch opencode` 등 다중 파일 자율 에이전트는 공식 권장 컨텍스트가 `64,000+` 토큰이므로 4GB VRAM(`4K~8K`)에서는 단일 파일 작업 외에는 권장하지 않습니다.

---

## 7. 트러블슈팅 요약

| 증상 | 원인 | 해결책 |
|---|---|---|
| 생성 속도 `2~5 tok/s` 급감 | VRAM 초과 → CPU/RAM 오프로드 | `ollama ps` 확인 → `num_ctx` 축소(`4096→2048`), `OLLAMA_KV_CACHE_TYPE=q8_0` 재확인 |
| `qwen3:4b` 응답이 장황함 | `<think>` 추론 토큰 과다 | `/no_think` 추가 또는 단순 작업은 `vic-coder` 사용 |
| `gemma3:4b` 일부 CPU 오프로드 | 브라우저·IDE가 VRAM 일부 점유 | `num_ctx 2048`로 축소 또는 텍스트 전용 `qwen3:4b` 전환 |
| PowerShell/CMD 한글·이모지 깨짐 | CP949 코드페이지 (`✅`/`⚠️`가 `?`로 치환) | `--out runs\draft.md` 파일 저장 권장, 콘솔 출력 시 CMD는 `chcp 65001` / PowerShell은 `[Console]::OutputEncoding = [System.Text.Encoding]::UTF8` (`eval/local_llm_draft.py` 자식 프로세스는 `H38`부터 `PYTHONUTF8=1`·`PYTHONIOENCODING=utf-8` 자동 강제) |
| `rl.run_gate` 메모리 경보 | Ollama 모델 잔류 | `ollama stop vic-coder` / `ollama stop vic-docs` 후 `ollama ps` 공백 확인 |
