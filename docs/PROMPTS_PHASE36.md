# 36단계 작업 프롬프트 (docs/PROMPTS_PHASE36.md)

> **실행 순서 안내**:
> 1. **`[선행 · 사용자 수동 병합]`**: GitHub에서 **`H39` PR (Gemini)** 을 검토 후 `main`에 병합합니다(`A33` #106 · `S34` #107 · `H38` #108은 이미 `main` `3fcb449`에 병합 완료).
> 2. **`[36단계 · 2-AI 새 채팅창 병렬 전달 · AGENTS.md §4.5]`**:
>    - **섹션 1 · 6.3 아스트라 (`A34` · 새 Codex 채팅창 · P0 최우선)**: **`rl/models.py` `--arch v3` (`SpatialEntityPolicy`: `17×17` 공간 엔티티 스캐터 + 육각 방향 가중치 공유 액션 헤드) + 옵트인 `--critic-warmup-updates` + `--sil-max-adv`** (`v2`의 근접 이탈 `27~44%` · `dist 4..8` 무작위 배회 `31~35%` · `pingpong 23~32%` 병목 근본 돌파!)
>    - **섹션 2 · Claude (`S35` · 새 Claude Code 채팅창 · P1 병렬)**: **`sim/siege_anatomy.py` 읽기 전용 근접·행군 기하 진단 + `Gate-H (king) assembly` 고대 성벽·공성추·공성 원거리 L2 위키 대조** (실기 `Gate-H` 진입 전 시뮬레이터 규칙 오차 0건 확정!)
> 3. **`[RTX 3050 GPU]`**: `A34` PR 병합 직후 **27차 `GPU-25` (`--arch v3`, `--no-bootstrap-on-truncation`, `--entropy-coef 0.005`, `k1 → k2 → k4 → k8 → assembly → contact`)** 를 실행합니다(실행 전 `ollama ps` / `eval.local_llm_draft status`로 VRAM 점유 0 확인!).

---

## `[36단계 · 최우선 1]` 6.3 아스트라 (`A34`) 프롬프트 — **새 Codex 채팅창 전용!**

```text
[인수인계 프롬프트 — 새 Codex 채팅용 · A34]
- 역할·범위: 너는 `vic666reg` 프로젝트의 **6.3 아스트라(`A*`, 강화학습·PPO·신경망 아키텍처)** 담당이다. 이번 새 채팅에서는 과제 **`A34`** 1건만 수행한다.
  - 기준 `main`: `PR #106 (A33)`, `PR #107 (S34)`, `PR #108 (H38)`, `H39` PR 병합 후 최신 `main`
  - 작업 브랜치: `a34-v3-spatial-entity-policy-and-critic-warmup` (최신 `main`에서 분기)
  - 전담 경로(수정 허용): `rl/`, `tests/rl/`, `docs/submissions/A34.md`
  - 수정 금지: `sim/`, `data/`, `tests/sim/` (Claude `S35` 병렬 작업 중!), `bridge/`, `eval/`, `tests/eval/`, `docs/CONTRACT_v*.md`
- 절대 원칙·제약:
  - 공개 정보 원칙(Zero Information Leakage): `CONTRACT v0.4` 공개 `obs` 딕셔너리(`local_map`, `cities`, `cities_mask`, `units`, `units_mask`, `global`, `tech_civic`, `action_mask`)만 사용하며 `sim/`과 계약 텐서 shape/dtype을 절대 변경하지 않음.
  - 인간 정석 비주입(Anti-Bias): "적 수도로 접근하라", "적 수도를 공격하라" 같은 휴리스틱 규칙·보상·마스크 편향을 절대 하드코딩하지 않음! 오직 CNN의 평행이동 등변성 / AlphaStar의 공간 스캐터와 같은 **순수 신경망 공간 귀납 편향(Spatial Entity Scatter + 6방향 가중치 공유 액션 헤드)** 만 구현하고 모든 행동 의미는 순수 희소 RL(`+1/0/-1`)로 학습!
  - `worker_torch=[False]`, RTX 3050 Laptop 4GB 예산 준수(VRAM ≤ 2.5 GB, CPU RAM ≤ 4.0 GB)
  - 모든 신규 CLI(`--arch v3`, `--critic-warmup-updates`, `--sil-max-adv`)는 옵트인! `v1`/`v2` 가중치·출력 및 Gate-F~I 기본 드라이런 SHA-256 4종 100% 불변!
- 직전 맥락 요약 (과거 채팅 이력 불필요):
  - `A33`(#106)은 25차(`sil=0.05`)·26차(`sil=0`)에서 완벽히 작동함: `rollout_v_timeout_end` `+0.44→+0.005`, `FORTIFY` `51.5%→6.4%`, `PASS` `34.4%→15.3%`, `RANGED ATK` `89.6%`, `pool 0 (k8)` 훈련 정복 역대 최고 `201/1029 (19.53%, 지속 137승)`.
  - 그럼에도 `22차(11/32)`, `25차(10/32)`, `26차(7/32)` 모두 `k8` 통과선 `0.40`에 못 미친 진짜 근본 원인을 `H39` CUDA 32시드 공간 해부로 100% 확정:
    1. **`v2` (`EntityAttentionPolicy`) 공간-행동 병목**: `obs["local_map"]`에는 유닛·도시 채널이 없고, `v2`는 `cities`/`units`의 상대 좌표 `(Δr/16, Δc/16)`를 단일 1D 벡터로 뭉갠 뒤 비구조 `Linear(512, 96)`에 넘김. 그 결과 `mask`가 표적을 골라주는 원거리(`a7..a24`)는 `90~93%` 학습하지만, 4~6방향이 동시에 열리는 근접·이동(`a1..a6`)은 **적 수도 인접 시 `ATK_CAP 48~67%` (`MOVE_AWAY 27~44%`)**, **`dist 4..8` `CLOSER 31~35%` (무작위 수준)**, **`pingpong 23~32%`**, **`a1 31%` vs `a5 4%` 고정 방향 편향**에 갇힘!
    2. **26차 `u=1..5` 크리틱 쇼크**: `bootstrap=True` 체크포인트(`Vto=+0.37`)를 `--no-bootstrap --sil-coef 0`으로 승계 시 크리틱 안정화 전 액터가 훼손됨(`0.3125→0.1562`, `ATK_CAP 67%→48%`).
    3. **25차 unclipped SIL `PASS` 팽창**: `V`가 `0.45→0.09`로 내려오며 `sil_loss`의 `(R - V)+`가 3배 급등해 `PASS 42%` 유발.
- 필독 최소 파일 (저장소 전체 탐색 금지):
  - `AGENTS.md`
  - `docs/submissions/H39.md`, `docs/CONTRACT_v0.4.md`
  - `rl/models.py`, `rl/sil.py`, `rl/ppo.py`, `rl/run_gate.py`
- 완료·제출 규칙:
  - `ruff check rl tests/rl` (0건), `ruff format --check rl tests/rl`, `pytest -q tests/rl tests/eval` (0 failed)
  - `docs/submissions/A34.md` 작성 후 `A34: ...` 제목으로 `main` 대상 Ready PR 생성 (**Merge 금지** — 사용자 최종 검토·병합)

---

[본 지시 — A34: `--arch v3` (`SpatialEntityPolicy`: `17×17` 공간 엔티티 스캐터 + 6방향 가중치 공유 액션 헤드) + `--critic-warmup-updates` + `--sil-max-adv`]

1. [P0 · `rl/models.py` `--arch v3` (`SpatialEntityPolicy`) 구현 — `v1`/`v2` 100% 불변!]
   - `sim/hexgrid.py`와 동일한 육각 좌표계 규약(`DIRS = [(0,1), (-1,1), (-1,0), (0,-1), (1,-1), (1,0)]` → `a1..a6`, `RANGED_OFFSETS` 18칸 → `a7..a24`, `local_map` 중심 `(8, 8)`)을 순수 좌표 기하 상수로만 사용해 `SpatialEntityPolicy` (`arch = "v3"`)를 구현하세요.
   - **핵심 구성 2가지 (100% 공개 `obs` · 순수 신경망 구조 · 인간 휴리스틱 0건)**:
     1. **공간 엔티티 스캐터 (`17×17` Grid Scatter)**:
        - `obs["cities"]` (`8×16`, 상대 좌표 `[:, 4:6] * 16`)와 `obs["units"]` (`24×16`, 상대 좌표 `[:, 9:11] * 16`)를 각각 경량 임베딩(`16 → C_e`, 예: `C_e = 32` 또는 `24`)한 뒤, `valid_mask & (|dr| <= 8) & (|dc| <= 8)`인 엔티티를 `(8 + dr, 8 + dc)` 픽셀에 `scatter_add` (또는 `scatter_add` + 점유 카운트/별도 city·unit 평면)로 투영하세요.
        - 투영된 공간 평면을 `obs["local_map"]` (`14` ch)과 채널 결합해 `Conv2d` 공간 인코더에 통과시키세요. (`local_map`의 `(8 + dr_d, 8 + dc_d)` 인접 6칸이 지형·소유권·도시·유닛 임베딩을 1:1로 직접 정렬하게 됩니다!)
     2. **육각 방향 가중치 공유 액션 헤드 (`a1..a6`, 선택적으로 `a7..a24`도 동일 공간 리드아웃)**:
        - **인접 6칸 공간 리드아웃**: `17×17` 공간 피처맵(스캐터 직후 원시 평면 + 1층 Conv 피처)에서 6방향 `d ∈ {0..5}`의 정확히 `(8 + dr_d, 8 + dc_d)` 위치 피처 `s_d`를 추출하세요.
        - **원거리(`dist = 1..40` 전 범위) 방향 정렬 엔티티 컨텍스트**: 모든 유효 `cities`/`units` 엔티티 `(dr, dc)`에 대해 방향 `d`의 순수 육각 기하 스칼라(예: 현재 육각 거리 대비 `d` 이동 후 거리 변화 `d_after - d_before ∈ {-1, 0, +1}`, 정규화 내적, 정확히 인접 일치 여부 `(dr == dr_d) & (dc == dc_d)`, 정규화 거리 `1 / (1 + dist)`)를 엔티티 임베딩과 결합·풀링(Attention 또는 Max/Mean)해 방향별 컨텍스트 `e_d`를 만드세요.
        - **6방향 공유 스코어러**: `f_move(h_trunk, s_d, e_d) → scalar logit`을 **6개 방향 `d = 0..5`에 완전히 동일한 가중치로 적용**해 `logits[:, 1:7]`을 산출하세요! (어느 엔티티를 향해 갈지/피할지/공격할지는 100% 학습 가중치가 결정하며, 특정 목표를 하드코딩하지 않습니다!)
        - 원거리 공격 `a7..a24`도 `(8 + dr_k, 8 + dc_k)` 공간 피처 + 공유 스코어러(또는 `actor(h)` 잔차)로 결합하고, 나머지 액션(`a0`, `a25..a95`)은 `actor(h)`로 산출하세요.
   - `rl/models.py`, `rl/ppo.py`, `rl/run_gate.py`, `rl/eval_compare.py`, `rl/contact_eval.py` 등 `--arch` choices가 있는 모든 곳에 `"v3"`를 일관 지원하고, 체크포인트(`arch="v3"`) 저장/복원 자동 감지를 보장하세요.
   - **단위 테스트 증명 (필수!)**:
     1. **방향 등변성/대칭성 테스트**: 초기화 직후 무작위 가중치 `v3`에서 `cities`/`units` 좌표와 `local_map`을 육각 60° 회전(방향 순열)했을 때 `logits[:, 1:7]`이 **정확히 동일 순열로 회전(오차 `< 1e-5`)** 함을 증명하세요(고정 방향 편향 `a1 31% vs a5 4%` 원천 차단 입증!).
     2. **공간 네비게이션 학습력 비교 테스트 (CPU 고속 합성 환경, < 10초)**: 무작위 방향의 목표 엔티티(`dist 1..8`)에 `a1..a6`로 접근·도달하는 최소 합성 Mock 환경에서 `v3`가 `v2` 대비 압도적으로 빠르게 높은 접근률/성공률에 수렴함을 확인하세요.
     3. **`v1`/`v2` 하위 호환**: 기존 `v1`/`v2` 체크포인트 로드 및 출력 100% 불변!

2. [P0 · 옵트인 `--critic-warmup-updates <N>` (`rl/ppo.py`, `rl/run_gate.py`)]
   - 기본값 `0` (`>= 0` 정수 검증, 미지정 시 기존 동작 및 Gate-F~I 기본 드라이런 SHA-256 4종 100% 불변).
   - `local_iteration <= critic_warmup_updates` 동안은 롤아웃 수집 후 **크리틱 손실(`0.5 * critic`)만 역전파**하고 액터 업데이트·KL 중단·SIL 모방을 건너뜁니다(로그에 `critic_warmup=True/False` 기록).
   - 단위 테스트: `critic_warmup_updates=2`일 때 초반 2회 동안 `actor` 가중치 변화 `0.0`, `critic` 가중치만 갱신되고 3회차부터 액터가 정상 갱신됨을 검증하세요.

3. [P1 · 옵트인 `--sil-max-adv <float>` (`rl/sil.py`, `rl/ppo.py`, `rl/run_gate.py`)]
   - 기본값 `None` (`> 0` 유한 실수 검증, 미지정 시 기존 `sil_loss`와 100% 동일).
   - 지정 시 `sil_loss`에서 `advantage = (returns - values).clamp(min=0.0, max=sil_max_adv)`로 상한을 클립해 `--no-bootstrap-on-truncation` 병행 시 SIL 그래디언트 폭주(`0.35 → 1.15`)를 억제합니다.

4. [L1 검증 · RTX 3050 메모리·속도 프로파일 · 27차 `GPU-25` CMD]
   - 신규 `tests/rl/test_a34_v3_spatial_policy_and_warmup.py`로 1~3항 전체 + Gate-F~I 기본 드라이런 SHA-256 4종 불변 + Mock 6워커×2환경 `--arch v3 --steps 512 --amp --no-bootstrap-on-truncation --entropy-coef 0.005` 실측(`worker_torch=[False]`, CUDA VRAM 피크 ≤ 2.5 GB, RAM ≤ 4.0 GB, `v2` 대비 스텝 처리량 비교)을 보고하세요.
   - `docs/submissions/A34.md`에 **27차 `GPU-25` Windows CMD** (`--preset gate_g --train-size 128 --val-size 32 --arch v3 --run-tag a34_r27_v3 --steps 512 --updates 70 --obs-units-layout nearest_14_10 --obs-cities-layout cap_reserve_1 --no-bootstrap-on-truncation --entropy-coef 0.005 --sil-eviction episode_uniform --sil-max-per-episode 64 --sil-balance-pools --sil-max-per-seed 4 --sil-coef 0.02 --sil-max-adv 0.3 --shaping-coef 0.05 --weight-decay 0.0001 --lr 1e-4 --lr-max 1e-4 --eval-policy greedy --stop-on-gate-pass` — `--dry-run` 통과 확인!)를 수록하고 `A34: ...` Ready PR을 열어 주세요.
```

---

## `[36단계 · 병렬 2]` Claude (`S35`) 프롬프트 — **새 Claude Code 채팅창 전용!**

```text
[인수인계 프롬프트 — 새 Claude 채팅용 · S35]
- 역할·범위: 너는 `vic666reg` 프로젝트의 **Claude(`S*`, 시뮬레이터·규칙·L1/L2 검증)** 담당이다. 이번 새 채팅에서는 과제 **`S35`** 1건만 수행한다.
  - 기준 `main`: `PR #106 (A33)`, `PR #107 (S34)`, `PR #108 (H38)`, `H39` PR 병합 후 최신 `main`
  - 작업 브랜치: `s35-king-walls-l2-audit-and-tactical-geometry` (최신 `main`에서 분기)
  - 전담 경로(수정 허용): `sim/`, `tests/sim/`, `docs/submissions/S35.md`
  - 수정 금지: `rl/`, `tests/rl/` (6.3 아스트라 `A34` 병렬 작업 중!), `data/`, `bridge/`, `eval/`, `tests/eval/`, `docs/CONTRACT_v*.md`
- 절대 원칙·제약:
  - 공개 정보 원칙(Zero Information Leakage) 및 인간 정석 비주입(Anti-Bias) 엄수
  - **시뮬레이터 규칙·보상·마스크·`state_hash()`·`deity 90/90` legacy 60건 및 `v0.4` 기본 번들 3종 지문 100% 불변!** (만약 L2 위키 대조 중 실제 시뮬레이터 규칙 버그가 발견되면 임의로 규칙을 바꾸지 말고, 재현 증거와 수정 제안을 `docs/submissions/S35.md`에 보고!)
  - 진단 메트릭은 개발자 보고용(읽기 전용)이며 절대 `obs`/`reward`/`action_mask`에 넣지 않음.
- 직전 맥락 요약 (과거 채팅 이력 불필요):
  - `S34`(#107)가 `Gate-H (king)` 사전 해부에서 **`assembly` 절벽**(고대 성벽 잔존 `61~72%`, 교사 `conquest` 승률 `57.8% → 14.1%`, `p = 3.6×10⁻⁷`; 3칸 내 공성추 동반 `31~47%`, 투석기·트레뷰셋 `≤ 5%`)을 포착함.
  - `H39`에서 `Gate-G (prince) k8`의 `v2` 정책을 해부한 결과, 원거리 공격(`a7..a24`)이 아닌 근접·행군(`a1..a6`)의 `CAPTURE_CAP`, `MELEE_ADJ_CAP`, `MARCH dist 2..3 / 4..8 / >=9`, `pingpong` 지표가 결정적 진단 도구임을 확인함.
  - `AGENTS.md §3`: "시뮬레이터 버그가 발견되면 학습보다 보정을 우선합니다." `A34`가 `v3`로 `Gate-G`를 돌파한 직후 `Gate-H (king)`에 진입하기 전에, `king assembly` 절벽이 순수 Civ 6 규칙(성벽+공성추) 때문인지, 교사(`conquest`) 행동 한계인지, 아니면 `sim/world.py` 성벽/공성추/호위 구현 오차인지 사전에 확정해야 함.
- 필독 최소 파일 (저장소 전체 탐색 금지):
  - `AGENTS.md`
  - `docs/submissions/S34.md`, `docs/submissions/H39.md`, `docs/CONTRACT_v0.4.md`
  - `sim/world.py`, `sim/siege_anatomy.py`, `data/rules_medieval.json` (읽기 전용 확인)
- 완료·제출 규칙:
  - `ruff check` (수정·신규 파일 0건) + `pytest -q tests/sim tests/eval` 100% 통과(0 failed, Windows CRLF 주의 — `_sha` LF 정규화 패턴 유지!)
  - `docs/submissions/S35.md` 작성 후 `S35: ...` 제목으로 `main` 대상 Ready PR 생성 (**Merge 금지** — 사용자 최종 검토·병합)

---

[본 지시 — S35: 읽기 전용 전술 기하 감사(`sim/siege_anatomy.py`) + `Gate-H (king) assembly` 고대 성벽·공성추·공성 원거리 L2 규칙 대조]

1. [P1 · `Gate-H (king) assembly` 절벽 원인 분해 & Civ 6 공개 위키 L2 규칙 대조 (읽기 전용!)]
   - `sim/world.py`와 `data/rules_medieval.json`의 **고대 성벽(Ancient Walls) · 공성추(Battering Ram) · 공성탑(Siege Tower) · 투석기/트레뷰셋(Catapult/Trebuchet) · 도시 방어/회복(+20 HP/턴, 피격 시 회복 차단 여부, 포위(Siege) 회복 차단 여부)** 공식을 Civ 6 공개 위키(문명백과) 기준과 항목별로 대조 표로 정리하세요.
   - `king assembly` 64트레인/32밸리데이션 시드에서 교사(`conquest`)가 실패한 `85.9%` 판을 원인별로 정량 분해하세요:
     - ① 성벽 미파괴(공성추 미인접 / 근접 피해 감쇄), ② 공성추 호위/이동 실패(유닛 겹침·이동력·AI 사격에 의한 파괴), ③ AI 수비군·도시 포격에 의한 근접 유닛 손실, ④ 도시 매턴 회복 / 포위 미성립, ⑤ 80턴 지평 종료.
   - **판정 원칙**: 각 규칙 항목에 5종 판정(`✅ 통과` / `❌ 실패` / `⚠️ 확인 필요` / `⬜ 미관측` / `🔄 의도된 변경`)을 매기고, 만약 시뮬레이터 규칙 오차(예: 공성추 인접 판정 버그, 피해 공식 불일치 등)가 발견되면 **코드를 임의 수정하지 말고** `docs/submissions/S35.md` 변경 제안 섹션에 근거와 보정안을 명시하세요.

2. [P1 · 재사용 가능한 읽기 전용 전술 기하 감사 유틸리티 (`sim/siege_anatomy.py` 확장)]
   - 임의 정책(`policy_fn(obs) -> int`)을 받아 릴레이 풀 또는 시드 목록에서 아래 전술 기하 지표를 산출하는 읽기 전용 함수(및 선택 CLI 플래그)를 `sim/siege_anatomy.py`에 추가하세요(`state_hash()` 100% 불변!):
     - `capture_cap_rate` (`MK_CAPTURE_CITY` 가능 시 실제 점령 선택률),
     - `melee_adj_cap_rate` (`MK_ATTACK_CITY` on AI capital 가능 시 `ATK_CAP` / `MOVE_AWAY` / `PASS`),
     - `ranged_atk_rate` (`A_RANGED` 합법 시 공격 선택률),
     - `march_by_dist` (`dist 2..3`, `dist 4..8`, `dist >= 9` 별 `CLOSER` / `SAME` / `FARTHER` / `PASS` / `FORT`),
     - `pingpong_rate` (전투 유닛 2스텝 왕복 비율) 및 `dir_hist` (`a1..a6` 분포).
   - 기준선 정책(`conquest` vs `eps50` vs `random`)의 `prince k8` 전술 기하 기준표를 `docs/submissions/S35.md`에 기록해 두면, 이후 27차 `GPU-25` (`A34 v3`) 실측 시 즉시 동일 기준으로 비교할 수 있습니다!

3. [L1 검증 및 제출 (`docs/submissions/S35.md`)]
   - 신규 `tests/sim/test_s35_king_walls_l2_and_tactical_geometry.py`로 ① 전술 기하 감사 훅 전/후 `state_hash()` 100% 동일, ② `conquest`가 `prince k8`에서 `capture_cap_rate`·`melee_adj_cap_rate`·`march_by_dist`를 정상 집계, ③ 기존 `deity 90/90` 지문(legacy 60건 + `v0.4` 기본 번들 3종) 100% 불변, ④ Windows CRLF 안전성을 검증하고 `S35: ...` Ready PR을 열어 주세요.
```
