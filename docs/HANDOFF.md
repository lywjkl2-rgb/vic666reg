# 진행 상황 및 인수인계 (docs/HANDOFF.md)

[프로젝트 개요 및 전체 로드맵](../README.md) · [협업 헌장](../AGENTS.md) · [아키텍처](ARCHITECTURE.md) · [계약서 v0.2.1](CONTRACT_v0.2.md) · [계약서 v0.3.5](CONTRACT_v0.3.md) · [계약서 v0.4](CONTRACT_v0.4.md) · [계약서 v0.6](CONTRACT_v0.6.md) · **[계약서 v0.7](CONTRACT_v0.7.md)** · [Kaggle 가이드](KAGGLE_GUIDE.md) · **[72단계 프롬프트](PROMPTS_PHASE72.md)** · [로컬 GPU 가이드](LOCAL_RTX3050_GUIDE.md)

---

## 1. 현재 단계: **71단계 `A69`(#220)·`S69`(#221) 병합 완료 + `B-21b` `wcd16` 투석기 `FORTIFY` 돌파(`82.7%→53.9%`)·`dev 128` 14/128 신기록 (`H78`)** → **Kaggle `B-22` (`A69 rear_siege` 망치 돌파 A/B) ∥ `B-22b` (`king b1` 저릴레이 성벽 `k16` 최초 투입)** 가동 & **72단계(`S70` ∥ `A70`)** 착수!

| 단계 | 과제 ID | 담당 | 작업 요약 | 실행 순서 | 상태 |
|---|---|---|---|---|---|
| **0~70단계** | `H00~H77` | 3-AI | `Gate-G/H/I` 돌파, `CONTRACT v0.7` (§6~§9) 확정, `S68` 공성 `FORTIFY` 규명, `A68` 자체 릴레이·MAP-Elites 개통, PR #1~#219 병합 완료 | 완료 | ✅ 통과 |
| **71단계** | `A69` (#220) ∥ `S69` (#221) | **아스트라 ∥ Claude** | **`A69`**: `S68 §4 #1` 공성 전용 후방 출발 필터 `--min-rear-siege-dist` (`rl/relay.py` + `rl/tactical_eval.py`) 구현, `conquest k16` 성벽+거리 5 `22/512 (4.30%)` 확인 · **`S69`**: `CONTRACT v0.7 §9` `ai_capital_wall_overflow_cap` 구현(`king` 1턴 완성 `64→0`), `b17_s1`이 망치 `FORTIFY 63.9%→36.0%`로 `k16 62.5%` 달성함을 규명, `test_s53` slow 회귀 수정 | 완료 (자동 병합 `8bb7420`) | ✅ 통과 |
| **클라우드 대발견** | `B-21` (자체 vs 교사 릴레이) ∥ `B-21b` (저릴레이 `wcd16` vs `wrear24`) | **Gemini / Kaggle 무료** | **`B-21`**: 자체 릴레이(`b21_self_conq`)가 교사 대비 `decl 59.4% vs 24.2%`, `PASS 13.8%`, `dev 128 12/128`로 분포 일치 입증 + MAP-Elites `axes=0,3` 사상 첫 `best_diverse.pt` 추출 성공! · **`B-21b`**: **`wcd16` (`0.20→0.00`)이 `dev 128 14/128 (10.94%, +0.047)` 역대 신기록 + 독립 `k16 50.0%` + 투석기 `open_FORT 82.7%→53.9%`·접근 5배·성벽 파괴 `5→13판` 대돌파!** 단 망치는 여전히 `100% FORTIFY` | 완료 (`fdd9004bf02c`) | ⚠️ 확인 필요 (신기록 돌파, 공식 챔피언 `b16b_conq` 유지) |
| **71단계-마감** | `H78` | **Gemini** | `A69`(#220)·`S69`(#221) 감사·병합, `B-21`/`B-21b` 분석([H78.md](submissions/H78.md)), 주간 slow CI `.github/workflows/sim-slow.yml` 신설, `B-22`/`B-22b` 단일 변수 설계, [PROMPTS_PHASE72.md](PROMPTS_PHASE72.md) 작성 | 완료 (CI 통과 확인 후 병합) | ✅ 통과 |
| **클라우드 가동 중** | `B-22` (`prince+성벽` `rsiege16` A/B) ∥ `B-22b` (`king` 저릴레이 `wcd16`) | **Gemini / Kaggle 무료** | **`B-22`**: `init=b16b_conq`, 저릴레이(`0.20→0.00`, `size=16`, `archive-axes=0,3`), **표준 `wcd16` vs `A69 --min-rear-siege-dist 5`** 단일 변수 A/B로 망치 `100% FORTIFY` 격파 도전 · **`B-22b`**: `king b1`에 `B-21b` 우승 저릴레이 성벽 `k16` 최초 적용(**`b15b_k20` vs `b16b_conq`** 단일 변수 대조) | **병합 SHA 고정 원격 가동 중** | ⬜ 미관측 |
| **72단계 (대기)** | `S70` ∥ `A70` | **Claude ∥ 아스트라** | **`S70`**: `sim/t1_anatomy.py` 읽기 전용 `--pool-file` 모드 추가(`S69 §4 #4`) + `king` `ai_capital_wall_overflow_cap` OFF vs ON 128판(`210000`) 검증 · **`A70`**: `CONTRACT v0.7 §9` `--ai-capital-wall-overflow-cap` RL 전 모듈 CLI 패스스루 + `king` `A69 --min-rear-siege-dist 5` 512시드 수확률 실측 | **새 Claude / Codex 채팅 (병렬)** | ⬜ 미관측 |

---

## 2. 현행 공식 챔피언 & 평가 시드 구획 (`CONTRACT v0.7 §8`)

| 구분 | 현행 챔피언 (Release) | 회귀 시드 (`200000`) | 미사용 개발 시드 (`210000..210127`, 128판) | 비고 |
|---|---|---|---|---|
| `prince b1` (무성벽) | `b14_conq` (`ckpt-b14`) | `134/400 (33.5%, 패 38 vs 교사 61, +0.240)` | — (`prince+성벽`에서는 `6/128, -0.086`) | 패배 감소·피트니스 우위 확정 (승률 차 CI `[-7.75, +4.25]%p`) |
| `prince + ai_capital_walls` | **`b16b_conq`** (`ckpt-b16`) | `7/64 (10.9%, 패 2, +0.078)` | `10/128 (7.8%, 패 6, +0.031, pWarW=5/10)` | 도전자 `b21b_wcd16_conq`가 `dev 128` **`14/128 (+0.047)`** 신기록(`reg 4/64`, `p_w=0.526`) — `B-22`로 재현+확장 검증 중 |
| `king b1` | **`b15b_k20`** (`ckpt-b15`) | `9/128 (7.0%, 패 5, +0.031)` | `4/128 (3.1%, 패 5, -0.008, vs 교사 p_s=0.022 ✅)` | `B-22b`로 저릴레이 성벽 `k16` 최초 돌파 도전 중 |
| 성벽 전술 전문 후보 | `b17_s1` (`ckpt-b17`) | `k16` 선발풀 `14/16 (87.5%)` | 독립 `k16(5950000)` **`20/32 (62.5%, 후방 73.3%)`** | `S69` 해부: 망치 `FORTIFY 36.0%` 돌파(vs `b16b 63.9%`), 성벽 피해 92.5%가 보병+망치·궁수 |

- **시드 3구획**: `200000..200399` 고정 회귀 · `210000..219999` 개발 평가 · `250000..259999` 봉인 최종 검증(L3 직전 1,000판 전용, 개발 중 열람 금지).

---

## 3. 다음 실행 순서 (병렬 → 순차 원스톱)

1. **`[1단계 · 지금 바로 · 병렬 가능]`** *(수정 경로 `sim/` vs `rl/` 완전 분리 + Kaggle 백그라운드 동시 실행)*:
   - **병렬 1 (`S70` · 새 Claude 채팅창)**: [docs/PROMPTS_PHASE72.md](PROMPTS_PHASE72.md) 섹션 1 복붙 전달
   - **병렬 2 (`A70` · 새 Codex 채팅창)**: [docs/PROMPTS_PHASE72.md](PROMPTS_PHASE72.md) 섹션 2 복붙 전달
   - **병렬 3 (Kaggle 자동 가동 중)**: `B-22` ∥ `B-22b` 완료 대기 (약 3.5~4시간)
2. **`[2단계 · 1단계 완료 후 · 순차]`**:
   - **`H79` 원스톱 마감**: `S70`·`A70` PR과 Kaggle `B-22`·`B-22b`가 끝나면 **"확인하고 다음 단계 진행해줘"** 한 마디만 주세요.

---

## 4. L1 실행 규칙 (`Phase 42+` · `P1~P5`)

- **P1 (`pytest-xdist`)**: `tests/sim tests/eval` 클라우드 **`-n 4`** / 노트북 **`-n 2`**. `tests/rl` **1코어(직렬) 기본**.
- **P2 (`--pool-cache` / `--render-from`)**: `sim/siege_anatomy.py --pool-cache runs/pools_<난이도>.json.gz`, 표 재출력 시 **`--render-from <json>`** (0.17s).
- **P3 (`@pytest.mark.slow`)**: 작업 중 `-m "not slow"` + 관련 파일만, 제출 직전 전체 1회. (주간 slow CI `.github/workflows/sim-slow.yml` 자동 감시)
- **P4 (`deity 90/90` `session` fixture)**: `tests/sim/deity_fp.py` 통합 완료.
- **P5 (예상 시간·권장 `--jobs`)**: 모든 본 지시에 1줄 명시.
