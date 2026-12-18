# 로컬 노트북(RTX 3050 4GB) 장기 학습 실행 가이드 (docs/LOCAL_RTX3050_GUIDE.md)

이 가이드는 사용자 노트북(**Windows 11 · Ryzen 5 5600H · RAM 16GB · RTX 3050 Laptop 4GB**)에서 **PR #27(`A09`) + PR #28(`S09`) + PR #29(`H10`) 병합 이후** 초고속 장기 학습(고전·중세 정복 돌파 & 파격 전략 발굴)을 실행하는 공식 매뉴얼입니다.

---

## 0. 누적 실기 실측 요약 & `S09 + A09` 가속 효과

| 항목 | 1차 `a02_sim` | 2차 `a03_ancient` | 3차 `a05_rtx` (512k 스텝) | **`S09 + A09` 장기 학습(신규)** |
|---|---|---|---|---|
| **GPU VRAM (`reserved` / `allocated`)** | `54.0` / `41.4 MiB` | `74.0` / `48.2 MiB` | **`54.0` / `42.2 MiB`** | `<= 100 MiB` 예상 (예산 `2,500 MiB`) |
| **Windows 4워커 피크 RAM** | `3.11 GB` | `3.31 GB` | **`1.89 GB` (`-43%`)** | `<= 2.2 GB` 예상 (예산 `4.0 GB`) |
| **시뮬레이터 + 평가 속도** | 기준 `1.0x` | 기준 `1.0x` | 200회 `1,600판` 1코어 평가 | **`S08+S09` 시뮬 ~2.3배 × `A09` 평가 `-41.5%` = 체감 3~5배 가속!** |
| **KL 미니배치 처리율 / 리셋** | — | `~20%` (`target-kl 0.01`) | 순수 `T31` 릴레이 (`T1` 망각) | **`90~95%` (`adaptive` LR) + `--relay-ratio 0.75` 혼합 리셋** |

---

## 1. 시작 전 1회 준비 (CMD 또는 PowerShell)

1. 최신 코드(`PR #27 + #28 + #29` 병합 후)를 받고 가상환경을 켭니다:
```bat
cd %USERPROFILE%\vic666reg
git pull origin main
.venv\Scripts\activate
```
2. **장기(밤샘) 학습 전 Windows 체크리스트**:
   - 전원 어댑터 연결 + Windows 설정 → 전원 및 배터리 → **절전 모드: 사용 안 함** (학습 중 PC가 잠들지 않게).
   - 브라우저·게임 등 대용량 메모리 앱을 닫아 여유 RAM `6 GB+` 확보.
   - 출력 폴더(`--out runs/...`)는 매번 **새 폴더명**을 사용합니다(중단 후 이어할 때만 `--resume` 추가).

---

## 2. [트랙 A · 1순위 추천] 고전 정복 돌파 장기 학습 (`T1~T55`, 총 512,000 스텝)

기존 3차 실기에서 확보한 최고 가중치(`runs/a05_rtx_relay/best_ppo.pt`)에서 이어서 학습합니다. *(완전 백지 시작을 원하시면 2번째 명령에서 `--init-weights runs/a05_rtx_relay/best_ppo.pt` 부분만 빼고 `--out runs/a09_rtx_blank`처럼 새 폴더명으로 실행하세요.)*

아래 **5개 명령을 위에서부터 한 줄씩** 실행하세요:

```bat
python -m rl.relay --stage classical --target-era 1 --policies classic,conquest,random --size 36 --seed-start 1170000 --output runs/a09_t31.jsonl
python -m rl.ppo --env sim --stage classical --profile local_rtx3050 --init-weights runs/a05_rtx_relay/best_ppo.pt --mode stage3_conquest_anneal --relay-pool runs/a09_t31.jsonl --relay-ratio 0.75 --eval-interval 5 --eval-jobs 4 --eval-seeds 8 --lr 1e-4 --lr-schedule adaptive --target-kl 0.02 --amp --workers 4 --steps 512 --updates 200 --env-seed-start 4000000 --out runs/a09_rtx_mix
python -m rl.ppo --env sim --stage classical --profile local_rtx3050 --init-weights runs/a09_rtx_mix/best_ppo.pt --mode sparse --eval-interval 5 --eval-jobs 4 --eval-seeds 8 --lr 1e-4 --lr-schedule adaptive --target-kl 0.02 --amp --workers 4 --steps 512 --updates 50 --env-seed-start 4500000 --out runs/a09_rtx_full
python -m rl.eval_compare runs/a09_rtx_full --env sim --stage classical --eval-policy both --seed-start 240000 --jobs 4 --strategy-card-out runs/a09_rtx_card.md --output runs/a09_rtx_eval.json
python -m eval.discovery_report runs/a09_rtx_eval.json --strategy-card runs/a09_rtx_card.md --out runs/a09_rtx_discovery.md
```

- **무엇을 하는가?**
  1. `rl.relay`: 수정된 정복 기준선(`conquest`, 군단병 포함) + `classic` + `random`으로 `T31` 스냅샷 36개 생성.
  2. `a09_rtx_mix` (`200 updates = 409,600 스텝`): 75% `T31` 릴레이 + 25% `T1` 혼합 리셋으로 `T1` 정착을 유지하면서 고전 정복 집중 학습(`--eval-interval 5 --eval-jobs 4` 고속 평가).
  3. `a09_rtx_full` (`50 updates = 102,400 스텝`): `best_ppo.pt`에서 순수 `sparse`(+1/-1) 보상으로 `T1~T55` 전체 파인튜닝.
  4. `eval_compare`: 미학습 30시드 공식 평가 + 대표 전략 카드(`runs/a09_rtx_card.md`) 자동 생성.
  5. `discovery_report`: 통계적 승률/점수 검정 + 행동 L2 편차 + 전략 카드를 한 파일(`runs/a09_rtx_discovery.md`)로 완성!

---

## 3. [트랙 B · 2순위] 중세 정복전(`T1~T80`, 총 716,800 스텝) 장기 학습

트랙 A를 마친 뒤(`runs/a09_rtx_full/best_ppo.pt` 확보 후) 중세(`T56` 릴레이 200회 → `T1~T80` 전이 150회)까지 확장할 때 사용하세요:

```bat
python -m rl.relay --stage medieval --target-era 2 --policies classic,conquest,random --checkpoint runs/a09_rtx_full/best_ppo.pt --size 40 --seed-start 1270000 --output runs/a09_t56.jsonl
python -m rl.ppo --env sim --stage medieval --profile local_rtx3050 --init-weights runs/a09_rtx_full/best_ppo.pt --mode stage3_conquest_anneal --relay-pool runs/a09_t56.jsonl --relay-ratio 0.75 --eval-interval 5 --eval-jobs 4 --eval-seeds 8 --lr 1e-4 --lr-schedule adaptive --target-kl 0.02 --amp --workers 4 --steps 512 --updates 200 --env-seed-start 5000000 --out runs/a09_rtx_med_mix
python -m rl.ppo --env sim --stage medieval --profile local_rtx3050 --init-weights runs/a09_rtx_med_mix/best_ppo.pt --mode sparse --eval-interval 5 --eval-jobs 4 --eval-seeds 8 --lr 1e-4 --lr-schedule adaptive --target-kl 0.02 --amp --workers 4 --steps 512 --updates 150 --env-seed-start 6000000 --out runs/a09_rtx_med_full
python -m rl.eval_compare runs/a09_rtx_med_full --env sim --stage medieval --eval-policy both --seed-start 260000 --jobs 4 --strategy-card-out runs/a09_rtx_med_card.md --output runs/a09_rtx_med_eval.json
python -m eval.discovery_report runs/a09_rtx_med_eval.json --strategy-card runs/a09_rtx_med_card.md --out runs/a09_rtx_med_discovery.md
```

---

## 4. [트랙 C · 선택] 학습 완료 후 MAP-Elites 파격 전략 다양성 확장

트랙 A 또는 B 완료 후, `VIC-Diversity` 아카이브를 8×8 전체로 넓혀 비정석 전략 후보를 추가 탐색할 때 실행합니다:

```bat
python -m rl.evolve runs/a09_rtx_full --rounds 24 --seed 73 --mutation-std 0.4 0.8 1.6 --mutation-layers actor --eval-seeds 8
```

---

## 5. 중단 시 이어하기(`--resume`) & 결과 공유 방법

- **중간에 `Ctrl+C`로 멈췄다가 이어하기**: 실행하던 `rl.ppo` 명령 뒤에 **`--resume`** 만 붙여 같은 `--out` 폴더로 다시 실행하면 마지막 `latest.pt`와 옵티마이저·아카이브부터 정확히 이어갑니다.
- **완료 후 공유할 내용**: 지금처럼 보조 채팅으로 정리해 주시거나, 생성된 **`runs/a09_rtx_discovery.md`** 전문 + `train.jsonl` 마지막 평가 행(`evaluated: true`)을 복사해 올려주시면 바로 분석해 드립니다!
