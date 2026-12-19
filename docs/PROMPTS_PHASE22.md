# 22단계 작업 프롬프트 (docs/PROMPTS_PHASE22.md)

> **실행 순서 안내 (정상 3-AI 병렬 + RTX 3050 Gate-G 무인 실행 동시 진행)**:
> 1. **`[선행 · 사용자 수동 병합]`**: 열려 있는 **`A20` (PR #63)**, **`S21` (PR #64)**, **`H22` (PR #65)** 세 PR을 최종 검토 후 `main`에 병합합니다 (충돌 0건, 순서 무관).
> 2. **`[즉시 병행 · 사용자 RTX 3050 Gate-G]`**: `git pull origin main` 후 [docs/LOCAL_RTX3050_GUIDE.md](LOCAL_RTX3050_GUIDE.md) §2의 **`python -m rl.run_gate --preset gate_g --sil-balance-pools --shaping-coef 0.05`**를 실행합니다! (`--force` 없이 실행해 기존 `c15_*_contact` 재사용)
> 3. **`[22단계 · 병렬 착수 · 파일 소유권 100% 분리]`**:
>    - **6.3 아스트라 (`A21` · `rl/`, `tests/rl/`)**: `S21 §5.1` **`--preset gate_h` (`king`)** + 13차 실측 후반 drift 방지 **`--stop-on-gate-pass`** (옵트인) + 학습된 RL 체크포인트의 `summarize_traces` JSON 내보내기(**`rl/export_summary.py`** → `S20 --compare-json` & `H19 --strategy-diff` 직접 연결!).
>    - **Claude (`S22` · `sim/`, `data/`, `tests/sim/`)**: `S21 §5.3 #2` `king` vs `prince` 집결 풀 **$n=100$ 통계 확정** + **`emperor` (`T62` 중세 성벽 + 무료 업그레이드 ON)** 시간 계단/집결 채집률·예산 선제 진단 + `deity 90/90` 지문 불변 검증.

---

## `[22단계 · 병렬 1]` 6.3 아스트라 (`A21`) 프롬프트

> 아래 블록 전체를 복사해 6.3 아스트라(ChatGPT/Codex)에 그대로 전달하세요.

```text
PR #63(A20), PR #64(S21), PR #65(H22) 모두 main에 병합 완료했습니다!
그리고 방금 완료된 RTX 3050 13차 실측(Gate-F2: `rl.run_gate --preset gate_f --sil-balance-pools --shaping-coef 0.05 --force`)에서 **`f18_hp100`이 `60/554` (지속 공성 28승 46.7%), 보류 `best=0.250` (iter 15)으로 최초 숙련도 게이트를 돌파**했고, `rl/run_gate.py`가 자동으로 `f18_hp125` 승급 후 안전 중단까지 완벽히 동작했습니다! (피크 RAM 2220.49 MiB, VRAM 54.00 MiB)

이제 사용자가 RTX 3050에서 `Gate-G`를 돌리는 동안, 다음 단계(`king` 성벽 난이도 `Gate-H`, 후반 drift 절감, 그리고 RL 전략 카드 비교 연결)를 준비하는 `A21`을 Claude `S22`와 병렬로 진행해 주세요.

[vic666reg — A21: `king` 무인 프리셋(`--preset gate_h`) + 후반 drift 방지(`--stop-on-gate-pass`) + RL 체크포인트 전략 요약 내보내기(`rl/export_summary.py`)]

최신 `main`(PR #63 + #64 + #65 병합 후)에서 `a21-gate-h-early-stop-and-summary-export` 브랜치를 만들고 `docs/CONTRACT_v0.3.md` (`v0.3.5`), `docs/submissions/S21.md` (§5.1~§5.2), `docs/submissions/H22.md`, `docs/LOCAL_RTX3050_GUIDE.md` (§3)를 확인한 뒤 아래 작업을 진행해 주세요.
(파일 소유권 엄수: 전담 디렉터리 `rl/`, `tests/rl/`, 보고서 `docs/submissions/A21.md`만 수정 · `sim/`은 Claude가 병렬로 `S22` 작업 중이므로 건드리지 마세요! Zero Information Leakage · `worker_torch=[False]` · RTX 3050 예산 VRAM ≤ 2.5 GB / RAM ≤ 4.0 GB · 기존 CLI 기본값 100% 하위 호환을 준수하세요.)

1. [P0 · `S21 §5.1`] `rl/run_gate.py --preset gate_h` (`difficulty="king"`, `T35` 고대 성벽 ON) 추가
   - 기존 `--preset gate_f` 및 `--preset gate_g`는 100% 불변 유지하면서 `king`용 `--preset gate_h`를 추가하세요:
     - 풀 생성(`difficulty="king"`, 시드 대역 `5100000+` / 보류 `5200000+`, `S21 §5.1` 권장 **`--max-seeds >= size * 10`** 기본 반영):
       - `capture_countdown` (`k=1,2,4,8`, 훈련 32 / 보류 16)
       - `siege_contact` `hp150` (`--max-known-hp 150`, 훈련 32 / 보류 16 — `S21`에서 `k8 93% → assembly 33%` 낙차 완충용으로 제안한 중간 단계!)
       - `assembly` (`--min-units 4 --max-dist 2`, 훈련 32 / 보류 16)
       - `contact` (`--min-units 2 --max-dist 3`, 훈련 32 / 보류 16)
     - 7단계 순차 학습(`--sil-balance-pools`, `--shaping-coef`, 선택적 `--init-weights`로 `Gate-G` 최종 `best_ppo.pt` 승계 지원, 직전 단계 20% 혼합 `0.80,0.20`):
       - `k1`(창 4, `best >= 0.50`, `pool_conq["0"] >= 25`) → `k2`(창 6, `0.50`) → `k4`(창 10, `0.48`) → `k8`(창 16, `0.47`) → `hp150`(창 18, `0.20`) → `assembly`(창 22, `0.17`) → `contact`(창 30, `0.13`).

2. [P0 · 13차 실측 후반 drift 대응] 옵트인 조기 승급 종료 (`--stop-on-gate-pass`)
   - **배경**: 13차 실측 `f18_hp100`이 iter 15에 `best=0.250` 정점을 찍고도 iter 35까지 20회 더 돌며 `0.0625`로 하락(drift)하고 시간을 소모했습니다.
   - `rl/ppo.py`에 선택적 조기 종료 옵션(`--stop-best-fitness <float>`, `--stop-min-pool0-conquests <int>`, 기본 `None` → 완전 OFF, 기존 동작 100% 불변)을 추가하고, `rl/run_gate.py`에 **`--stop-on-gate-pass`**(기본 `False`) 플래그를 연결하세요:
     - 활성화 시, 보류 평가 직후 `best_ppo_fitness >= stop_best_fitness` (및 지정 시 누적 `pool_conq["0"] >= stop_min_pool0_conquests`)를 충족하면 즉시 현재 스텝을 정상 완료(`best_ppo.pt` 보존)하고 다음 단계로 넘어갑니다.
     - `rl/run_gate.py`의 완료 스킵 판정도 조기 종료 플래그(`stopped_on_gate_pass: true`를 `train.jsonl` 마지막 행에 기록)를 인식해 재실행 시 불필요한 재학습을 방지하세요.

3. [P1 · 전략 발굴 파이프라인 완성] RL 체크포인트 `summarize_traces` JSON 내보내기 (`rl/export_summary.py`)
   - **목적**: `Gate-G`/`Gate-H`에서 발굴된 RL 체크포인트(`best_ppo.pt`)를 `sim/replay_inspector.py --compare-json` 및 `eval/discovery_report.py --strategy-diff`에 바로 넣어 `VIC-Classic` / `VIC-Classic-Conquest`와 오프닝·도시 타이밍·벌목·유닛 비율을 정량 비교할 수 있게 합니다.
   - CLI: `python -m rl.export_summary runs/g20_contact/best_ppo.pt --stage medieval --difficulty prince --seeds 0:30 --policy-name VIC-Zero-GateG --eval-policy greedy --out runs/g20_summary.json`
   - `sim.replay_inspector.record_episode_trace` + `summarize_traces`를 읽기 전용으로 호출해 실제 `vic666reg.strategy_summary/1` JSON(금지 키 0건, 공식 `T1` 시작)을 저장하세요.

4. L1 검증 및 제출 (`docs/submissions/A21.md`)
   - 신규 `tests/rl/test_a21.py`에 ① `--preset gate_h --dry-run` 및 7단계 게이트 분기·`--init-weights` 전달, ② `--stop-on-gate-pass` 조기 종료 및 재실행 스킵 검증(기본 `False` 불변), ③ `rl/export_summary.py`가 출력한 JSON이 `sim.replay_inspector.compare_summary_cards` 및 `eval.discovery_report.build_strategy_diff_markdown`을 금지 키 0건으로 통과하는 종단간 테스트를 추가하세요.
   - `ruff check rl tests/rl` (0건), `ruff format --check rl tests/rl`, `pytest -q tests/rl tests/eval` (가능하면 전체 `tests/sim tests/eval tests/rl`) 통과 확인 후 `docs/submissions/A21.md` 작성, `A21: ...` 제목으로 `main` 대상 PR을 열어 주세요.
```

---

## `[22단계 · 병렬 2]` Claude (`S22`) 프롬프트

> 아래 블록 전체를 복사해 Claude Code에 그대로 전달하세요.

```text
PR #63(A20), PR #64(S21), PR #65(H22) 모두 main에 병합 완료했습니다. PR #64 리뷰/CI 대기는 종료하시고, S21 §5.3 #2에서 제안해 주신 `king` vs `prince` $n=100$ 통계 확정과 다음 난이도 사다리(`emperor`) 선제 진단을 `S22`로 진행해 주세요!
(참고: RTX 3050 13차 실측 Gate-F2에서 `f18_hp100`이 `60/554`·지속 28승·`best=0.250`으로 최초 숙련도 게이트를 돌파했고, 이제 사용자가 `A20`의 `Gate-G` 6단계 무인 실행에 진입하며, 아스트라는 `A21`로 `S21 §5.1`의 `king` `Gate-H` 프리셋을 병렬 구현합니다.)

[vic666reg — S22: `king` vs `prince` 집결 풀 $n=100$ 통계 확정(`S21 §5.3 #2`) + `emperor` (`T62` 중세 성벽 ON) 채집률·예산 선제 진단 + `deity 90/90` 불변 검증]

최신 `main`(PR #63 + #64 + #65 병합 후)에서 `s22-king-n100-and-emperor-anatomy` 브랜치를 만들고 `docs/CONTRACT_v0.3.md` (`v0.3.5`), `docs/submissions/S21.md`, `docs/submissions/H22.md`를 확인한 뒤 아래 작업을 진행해 주세요.
(파일 소유권 엄수: 전담 디렉터리 `sim/`, `data/`, `tests/sim/`, 보고서 `docs/submissions/S22.md`만 수정 · `rl/`은 아스트라가 병렬로 `A21` 작업 중이므로 건드리지 마세요! **게임 규칙·관측·보상·마스크 및 `deity 90/90` 지문은 절대 변경하지 마세요!**)

1. [P0 · `S21 §5.3 #2`] `king` vs `prince` 집결 풀(`contact` / `assembly` / `hp150`) $n=100$ 재측정으로 통계적 유의성 확정
   - `S21`에서 $n=30$에서는 `king`이 일관되게 낮았지만 Fisher $p = 0.58 / 0.43 / 0.12$로 `⚠️ 확인 필요`였습니다.
   - `sim/siege_anatomy.py --cliff --cliff-set assembly --cliff-n 100`으로 `prince`와 `king`을 같은 시드 대역에서 각 100스냅샷(정복 1회 + 무작위 5~10회, 30턴 상한)으로 측정하고:
     - 3개 지점(`contact`, `assembly`, `hp150`)의 함락률, Wilson 95% CI, Fisher exact `p`-value, 성벽 잔존율·공성추 동반율·턴당 피해량 차이를 `docs/submissions/S22.md`에 표로 확정하세요(`⚠️ 확인 필요` → `✅ 통과` 또는 통계적 결론 명시).

2. [P0 · 다음 난이도 사다리 선제 진단] `difficulty="emperor"` (`T35` 고대 성벽 + `T62` 중세 성벽 + 무료 업그레이드 ON) 채집률 & 공성 물리 스모크
   - 중세 `difficulty="emperor"`에서 시드 `1,600,000+` (예산 500~1,000판)로:
     1. `play_to_capture_countdown` ($k=1,2,4,8$) 채집 성공 판수(시드당 점령률)와 `assembly(4,2)` / `contact` 채집 성공률을 측정해 향후 `Gate-I` (`emperor`) 풀 생성에 필요한 `--max-seeds` 예산과 실현 가능성을 정량 판정하세요.
     2. 채집된 `emperor` `assembly`/`contact` (최대 20~30스냅샷)의 성벽 레벨(`wall_hp=100` vs `200`), 공성추/공성탑/투석기 동반율, `conquest` 30턴 함락률을 `king`과 비교해 `docs/submissions/S22.md` §5에 `emperor` 커리큘럼 설계 제안을 남겨 주세요.

3. L1 검증 및 제출 (`docs/submissions/S22.md`)
   - 신규 `tests/sim/test_s22_emperor_siege_anatomy.py`에 `emperor` 성벽(`wall_hp` 100/200) 공성 지표 정합성·훅 비간섭·결정론성 및 **`deity 90/90` 지문(`ancient 522adbe59994506f4e863abd` / `classical 4c70e4350cc987b356eb48ee` / `medieval 8df6b35e20d7fa73cd062995`) 바이트 불변** 테스트를 추가하세요.
   - `ruff check` (수정 파일 0건) + `pytest tests/sim tests/eval tests/rl` 전체 통과 확인 후 `docs/submissions/S22.md` 작성, `S22: ...` 제목으로 `main` 대상 PR을 열어 주세요.
```
