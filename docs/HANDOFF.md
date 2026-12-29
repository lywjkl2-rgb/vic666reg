# 진행 상황 및 인수인계 (docs/HANDOFF.md)

[프로젝트 개요 및 전체 로드맵](../README.md) · [협업 헌장](../AGENTS.md) · [아키텍처](ARCHITECTURE.md) · [계약서 v0.2.1](CONTRACT_v0.2.md) · [계약서 v0.3.5](CONTRACT_v0.3.md) · [계약서 v0.4](CONTRACT_v0.4.md) · [계약서 v0.6](CONTRACT_v0.6.md) · **[계약서 v0.7](CONTRACT_v0.7.md)** · **[Kaggle 가이드](KAGGLE_GUIDE.md)** · **[68단계 프롬프트](PROMPTS_PHASE68.md)** · [로컬 GPU 가이드](LOCAL_RTX3050_GUIDE.md)

---

## 1. 현재 단계: **`B-17 S1` 성벽 전술 87.5%(14/16) 대돌파 & `T1` 선전포고 망각 원인 규명 (`H74`)** + `A65`(#208)·`S65`(#209) 병합 완료 → **Kaggle `B-18` (후방 행군 + 성벽 + `pw0` 2종 헤드투헤드) ∥ `B-18b` (`king` 후방+성벽+`pw0` 통합)** 가동 중 & 68단계(`S66` ∥ `A66`) 착수!

| 단계 | 과제 ID | 담당 | 작업 요약 | 실행 순서 | 상태 |
|---|---|---|---|---|---|
| **0~66단계** | `H00~H73` | 3-AI | `Gate-G/H/I` 돌파, `CONTRACT v0.7` (§6 포함) 확정, `B-14` (`134/400, +0.240`), `B-15b` (`king 9.4%, +0.0625`), `B-16b` (`prince+성벽 10.9%, +0.0781`), `A64`/`S64` 포함 PR #1~#207 병합 완료 | 완료 | ✅ 통과 |
| **67단계** | `A65` (#208) ∥ `S65` (#209) | **아스트라 ∥ Claude** | **`A65`**: 공개 후방 거리 필터 `--min-rear-unit-dist`/`--min-rear-unit-frac` (`prince+성벽 k24` 거리만 `3.91%` / 결합 `1.17%`, `king k24` `2.34%` 실측, FoW·비편향·CI 통과) · **`S65`**: `sim/t1_anatomy.py` `summary.march.wait`/`reach` 정식 탑재 + 기준선 확정(`b16b_conq` `9~15칸` 대기 **`57.1%`**, `b15b_k20` **`53.8%`** → 목표 `≤ 30%`) | 완료 (자동 병합) | ✅ 통과 |
| **클라우드 성벽 실험** | `B-17` (`prince+성벽` 순수 성벽) ∥ `B-17b` (`king` 성벽+장거리) | **Gemini / Kaggle 무료** | **`B-17 S1` (`b17_s1`)**: `k16` 순수 성벽 **`14/16 (87.5%)`**(교사 `50%`·`b16b` `56.2%` 압도, `≥9칸` 대기 **`75.1%→43.3%`**, 선봉 전멸 `0건`) 대돌파! 단 `T1` 전환 시 `pw0` 부재로 정찰(`70%→27%`)·선전포고(`52%→1.6%`) 망각(`2/64`) · **`B-17b`**: `b17b_s2_conq` `king` 128판 **`9/128 (7.0%)`** 승률 동률(`walls_broken_wins=3`)이나 역시 `pw0` 부재로 `PASS 40.5%` 한계 · `ckpt-b17` 백업 완료 | **`B-18` (`from_b16b` vs `rescue_b17s1`) ∥ `B-18b` (`king` 후방+성벽+`pw0`)** | ✅ 통과 (`b17_s1` 성벽 전술 대성공 / `T1`은 `pw0` 누락 교훈) |
| **67단계-마감** | `H74` | **Gemini** | `A65`(#208)·`S65`(#209) 통합 감사 및 자동 병합 + `B-17`/`B-17b` 인과 분석 + `ckpt-b17` 동기화 + `CONTRACT v0.7 §7` (`siege_no_move_and_fire`) 확정 + `eval/kaggle_runner.py` **`b18`/`b18b`** 추가 + [PROMPTS_PHASE68.md](PROMPTS_PHASE68.md) 작성 | 완료 (1회 일괄 마감) | ✅ 통과 |
| **클라우드 가동 중** | `B-18` (`prince+성벽` 후방+`pw0`) ∥ `B-18b` (`king` 후방+`pw0`) | **Gemini / Kaggle 무료** | **`B-18`**: `A65` 후방 `k24` + `A65+A64` 결합 + `A64` 성벽 `k16` + **`pw0`** 풀에서 `from_b16b`(60u) vs `rescue_b17s1`(50u) 헤드투헤드 + `S65` `9~15칸` 대기율 64시드 검증 · **`B-18b`**: `b15b_k20` → `king` **`pw0(35%) + A65 rear_k24(25%) + walled k16/k24(30%) + k36(10%)`** 80u 통합 + 128시드 비교 + `S65` 64시드 검증 | **무브라우저 자동 가동 중** | ⬜ 미관측 |
| **68단계 (대기)** | `S66` ∥ `A66` | **Claude ∥ 아스트라** | `S66`: `CONTRACT v0.7 §7` `siege_no_move_and_fire=False` 구현(L3 전 마지막 핵심 L2 규칙) + `b17_s1`/`b17_s2_conq`/`b17b_s2_conq` `S65` 64시드 해부 · `A66`: `rl/tactical_eval.py` 후방 전술 평가 + `rl/ppo.py` `pass`/`fort`/`decl` 조기경보 로그 + `rl/run_gate.py` `--t1-pw0-weight` | **새 Claude / Codex 채팅 (병렬)** | ⬜ 미관측 |

---

## 2. 다음 실행 순서 (최소 승인 2회 체제: `intake` 1회 + `ship --merge-pr` 1회)

1. **`[68단계 병렬 · S66 ∥ A66]`**: [docs/PROMPTS_PHASE68.md](docs/PROMPTS_PHASE68.md)의 블록 2개를 새 Claude(`S66`)·새 Codex(`A66`) 채팅창에 각각 전달합니다.
2. **`[68단계 + Kaggle B-18/B-18b 원스톱 마감]`**: Kaggle `B-18`·`B-18b`(약 3.5시간 소요)와 `S66`·`A66` PR이 마무리될 즈음 **"확인하고 다음 단계 진행해줘"** 한 마디만 주세요. (`intake` 1회 + `ship --merge-pr` 1회로 총 2회 승인만으로 전체 마감합니다.)

---

## 3. L1 실행 규칙 (`Phase 42+` · `P1~P5`)

- **P1 (`pytest-xdist`)**: `tests/sim tests/eval` 클라우드 **`-n 4`** / 노트북 **`-n 2`**. `tests/rl` **1코어(직렬) 기본**.
- **P2 (`--pool-cache` / `--render-from`)**: `sim/siege_anatomy.py --pool-cache runs/pools_<난이도>.json.gz`, 표 재출력 시 **`--render-from <json>`** (0.17s).
- **P3 (`@pytest.mark.slow`)**: 작업 중 `-m "not slow"` + 관련 파일만, 제출 직전 전체 1회.
- **P4 (`deity 90/90` `session` fixture)**: `tests/sim/deity_fp.py` 통합 완료.
- **P5 (예상 시간·권장 `--jobs`)**: 모든 본 지시에 1줄 명시.
