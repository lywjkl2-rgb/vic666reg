# AI 결과물 제출 폴더 (`docs/submissions/`)

[프로젝트 개요](../README.md) · [협업 헌장](../AGENTS.md) · [진행 상황 및 인수인계](../HANDOFF.md) · [계약서 v0.1](../CONTRACT_v0.1.md)

## 담당자별 과제 ID 규칙

| 담당 AI | 과제 ID | 보고서 경로 | 전담 코드 경로 |
|---|---|---|---|
| **Claude** | `S01`, `S02`, ... | `docs/submissions/S번호.md` | `sim/`, `data/`, `tests/sim/` |
| **6.3 아스트라** | `A01`, `A02`, ... | `docs/submissions/A번호.md` | `rl/`, `tests/rl/` |
| **Gemini** | `H00`, `H01`, ... | `docs/submissions/H번호.md` | `docs/`, `bridge/`, `eval/`, `tests/eval/` |

## 제출 보고서 필수 포함 항목

1. **과제 ID · 제목 · 작성자 · 기준 브랜치/커밋**
2. **변경 요약 및 주요 산출물 경로**
3. **L1/L2 검증 실행 명령과 실제 결과** (5종 판정 용어 사용: `✅ 통과`, `❌ 실패`, `⚠️ 확인 필요`, `⬜ 미관측`, `🔄 의도된 변경`)
4. **성능/자원 측정치** (Claude: `steps/sec`, 아스트라: 파라미터 수·VRAM/RAM 프로파일, Gemini: L2 오차 지표·통계 신뢰구간)
5. **계약서(`CONTRACT_v*.md`) 보완 제안 및 다음 담당자가 확인할 점**

> **주의**: 공개 저장소입니다. 게임 원본 XML/SQLite, 실제 플레이 원본 로그·세이브·DB, 개인 정보, API 키, 대용량 모델 체크포인트(`.pt`/`.pth`)는 커밋하지 마세요.
