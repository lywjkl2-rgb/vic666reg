# 진행 상황 및 인수인계 (docs/HANDOFF.md)

[프로젝트 개요 및 전체 로드맵](../README.md) · [협업 헌장](../AGENTS.md) · [아키텍처](ARCHITECTURE.md) · [계약서 v0.2.1](CONTRACT_v0.2.md) · [계약서 v0.3.5](CONTRACT_v0.3.md) · [계약서 v0.4](CONTRACT_v0.4.md) · [계약서 v0.6](CONTRACT_v0.6.md) · **[계약서 v0.7](CONTRACT_v0.7.md)** · [Kaggle 가이드](KAGGLE_GUIDE.md) · **[73단계 프롬프트](PROMPTS_PHASE73.md)** · [로컬 GPU 가이드](LOCAL_RTX3050_GUIDE.md)

---

## 1. 현재 단계: **72단계 `A70`(#223)·`S70`(#224) 병합 완료 + `B-22`/`B-22b` 투석기 `FORTIFY 39~42%` 돌파 & 개전율(`decl`) 붕괴 원인 확정 (`H79`)** → **Kaggle `B-23` (`rsiege+자체50%` 혼합 + `eval-seeds 128`) ∥ `B-23b` (`king` 성벽 이월 상한 ON 최초 투입)** 가동 & **73단계(`S71` ∥ `A71`)** 착수!

| 단계 | 과제 ID | 담당 | 작업 요약 | 실행 순서 | 상태 |
|---|---|---|---|---|---|
| **0~71단계** | `H00~H78` | 3-AI | `Gate-G/H/I` 돌파, `CONTRACT v0.7` (§6~§9) 확정, `B-21b wcd16` `dev 128` 14/128 신기록, `sim-slow.yml` 신설, PR #1~#222 병합 완료 | 완료 | ✅ 통과 |
| **72단계** | `A70` (#223) ∥ `S70` (#224) | **아스트라 ∥ Claude** | **`A70`**: `CONTRACT v0.7 §9` `--ai-capital-wall-overflow-cap` RL 전 모듈 연결 + 혼용 차단 + `king` `rear_siege` 512시드 수확률(`14/512 = 2.73%`) 실측 · **`S70`**: `sim/t1_anatomy.py --pool-file` 공식 모드 추가 + `king` `overflow_cap` OFF vs ON 128판 검증(1턴 완성 `116..120→0`, 승률 차 `0.00%p`) → `B-23+` `king` 기본 ON 권고 | 완료 (자동 병합 `6fe7a8c`) | ✅ 통과 |
| **클라우드 인과 확정** | `B-22` (`rsiege16` A/B) ∥ `B-22b` (`king` 부모 대조) | **Gemini / Kaggle 무료** | **`B-22`**: `rsiege16`이 독립 `k16` **`20/32 (62.5%, rear_siege 58.8% 🏆)`**, 투석기 `open_FORT 82.7%→39.0%`·전방 도달 4배 대돌파! 단 교사 단독 릴레이로 `decl 47.7%→25.0%`·`PASS 28.5%` 붕괴(`dev 6/128`), 망치 `100% FORTIFY` 잔존 · **`B-22b`**: `b16b_conq`가 `king` 최적 부모 확정(`reg 2→8/128 p_w=0.0076`, `dev +0.0000 vs 교사 p_s=0.0164`, 투석기 `FORT 41.7%` vs `b15b` `0/128·84.4%`), 단 역시 `decl 21.1%` 하락 | 완료 (`562a4fff01ee`) | ⚠️ 확인 필요 (인과 확정, 공식 챔피언 유지) |
| **72단계-마감** | `H79` | **Gemini** | `A70`(#223)·`S70`(#224) 감사·병합, `B-22`/`B-22b` 인과 분석([H79.md](submissions/H79.md)), `S70` 권고 반영 `B-23`/`B-23b` 단일 변수 설계(`--eval-seeds 128` + `S70 --pool-file` + `king overflow_cap=ON`), [PROMPTS_PHASE73.md](PROMPTS_PHASE73.md) 작성 | 완료 (CI 통과 확인 후 병합) | ✅ 통과 |
| **클라우드 가동 중** | `B-23` (`rsiege+자체50%`) ∥ `B-23b` (`king ovf_cap ON`) | **Gemini / Kaggle 무료** | **`B-23`**: `prince+성벽`, `init=b16b_conq`, `--eval-seeds 128`, **100% `rsiege_k16` vs 50% `rsiege_k16` + 50% 자체 `b16b k16`** 단일 변수 A/B + `S70 --pool-file` 해부 · **`B-23b`**: `king b1 + --ai-capital-wall-overflow-cap` ON 최초 학습(`init=b16b_conq`, `--eval-seeds 128`), **표준 `wcd12` vs `A69/A70 rsiege12`** + `king reg 128` ON 기준선 실측 | **병합 SHA 고정 원격 가동 중** | ⬜ 미관측 |
| **73단계 (대기)** | `S71` ∥ `A71` | **Claude ∥ 아스트라** | **`S71`**: 망치·공성탑 `100% FORTIFY` 근본 원인 감사(관측·행동 마스크·타일 겹치기/호위·셰이핑 읽기 전용) + `king rear_siege` `--pool-file` 해부 + `S68 §2.1` 도시 원거리 위력 감사 · **`A71`**: `rl/relay.py --checkpoint` 멀티워커 배치 추론 고속화(`worker_torch=[False]`) + `king overflow_cap=ON` 자체 vs 교사 512시드 수확률 실측 + `eval_compare` `eval_jobs` 기록 | **새 Claude / Codex 채팅 (병렬)** | ⬜ 미관측 |

---

## 2. 현행 공식 챔피언 & 평가 시드 구획 (`CONTRACT v0.7 §8`)

| 구분 | 현행 챔피언 (Release) | 회귀 시드 (`200000`) | 미사용 개발 시드 (`210000..210127`, 128판) | 비고 |
|---|---|---|---|---|
| `prince b1` (무성벽) | `b14_conq` (`ckpt-b14`) | `134/400 (33.5%, 패 38 vs 교사 61, +0.240)` | — (`prince+성벽`에서는 `6/128, -0.086`) | 패배 감소·피트니스 우위 확정 (승률 차 CI `[-7.75, +4.25]%p`) |
| `prince + ai_capital_walls` | **`b16b_conq`** (`ckpt-b16`) | `7/64 (10.9%, 패 2, +0.078)` | `10/128 (7.8%, 패 6, +0.031, pWarW=5/10)` | 도전자 `b21b_wcd16_conq` `dev 128` **`14/128 (+0.047)`** · `B-23` 자체 50% 혼합+`eval-seeds 128` 도전 중 |
| `king b1` | **`b15b_k20`** (`ckpt-b15`) | `9/128 (7.0%, 패 5, +0.031)` *(OFF)* | `4/128 (3.1%, 패 5, -0.008, vs 교사 p_s=0.024 ✅)` *(ON: `b16b` 8/128)* | `B-23b`로 `overflow_cap=ON` `reg 128` 기준선 + `b16b` 출발 돌파 도전 중 |
| 성벽 전술 전문 후보 | `b17_s1` (`ckpt-b17`) | `k16` 선발풀 `14/16 (87.5%)` | 독립 `k16(5950000)` **`20/32 (62.5%)`** · `king` `10/14 (71.4%)` | `B-22 rsiege16`도 독립 `k16 20/32 (rear_siege 58.8% 🏆)` 동률 돌파! 망치 `FORTIFY`만 `S71`로 해부 중 |

- **시드 3구획**: `200000..200399` 고정 회귀 · `210000..219999` 개발 평가 · `250000..259999` 봉인 최종 검증(L3 직전 1,000판 전용, 개발 중 열람 금지).

---

## 3. 다음 실행 순서 (병렬 → 순차 원스톱)

1. **`[1단계 · 지금 바로 · 병렬 가능]`** *(수정 경로 `sim/` vs `rl/` 완전 분리 + Kaggle 백그라운드 동시 실행)*:
   - **병렬 1 (`S71` · 새 Claude 채팅창)**: [docs/PROMPTS_PHASE73.md](PROMPTS_PHASE73.md) 섹션 1 복붙 전달
   - **병렬 2 (`A71` · 새 Codex 채팅창)**: [docs/PROMPTS_PHASE73.md](PROMPTS_PHASE73.md) 섹션 2 복붙 전달
   - **병렬 3 (Kaggle 자동 가동 중)**: `B-23` ∥ `B-23b` 완료 대기 (약 4.2~5시간)
2. **`[2단계 · 1단계 완료 후 · 순차]`**:
   - **`H80` 원스톱 마감**: `S71`·`A71` PR과 Kaggle `B-23`·`B-23b`가 끝나면 **"다음단계로가자"** 한 마디만 주세요.

---

## 4. L1 실행 규칙 (`Phase 42+` · `P1~P5`)

- **P1 (`pytest-xdist`)**: `tests/sim tests/eval` 클라우드 **`-n 4`** / 노트북 **`-n 2`**. `tests/rl` **1코어(직렬) 기본**.
- **P2 (`--pool-cache` / `--render-from`)**: `sim/siege_anatomy.py --pool-cache runs/pools_<난이도>.json.gz`, 표 재출력 시 **`--render-from <json>`** (0.17s).
- **P3 (`@pytest.mark.slow`)**: 작업 중 `-m "not slow"` + 관련 파일만, 제출 직전 전체 1회. (주간 slow CI `.github/workflows/sim-slow.yml` 자동 감시)
- **P4 (`deity 90/90` `session` fixture)**: `tests/sim/deity_fp.py` 통합 완료.
- **P5 (예상 시간·권장 `--jobs`)**: 모든 본 지시에 1줄 명시.
