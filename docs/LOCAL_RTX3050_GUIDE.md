# 로컬 노트북(RTX 3050 4GB) 장기 학습 실행 가이드 (docs/LOCAL_RTX3050_GUIDE.md)

이 가이드는 사용자 노트북(**Windows 11 · Ryzen 5 5600H · RAM 16GB · RTX 3050 Laptop 4GB**)에서 고전·중세 장기 학습, 실시간 진행률 모니터링, 결과 자동 요약을 실행하는 공식 매뉴얼입니다.

---

## 0. RTX 3050 Laptop 4GB 실기 실측 누적 기록 (2026-12-18)

| 회차 | 실험 | VRAM (`reserved`/`alloc`) | Windows 4워커 피크 RAM | 핵심 성과 | 판정 |
|---|---|---|---|---|---|
| 1차 | `a02_sim` (고대 FP32) | `54.0` / `41.4 MiB` | `3.11 GB` | `best_ppo_fitness 0.6767` | ✅ 통과 |
| 2차 | `a03_ancient` (고대 AMP) | `74.0` / `48.2 MiB` | `3.31 GB` | MAP-Elites `6/64` (`qd_score +42%`) | ✅ 통과 |
| 3차 | `a05_rtx` (고전 512k · `A05`) | `54.0` / `42.2 MiB` | **`1.89 GB` (`-43%`)** | `VIC-Diversity (greedy)` `30/30` 동률 · 최초 군단병 | ✅ 통과 |
| **4차** | **`a09_rtx` 트랙 A (고전 512k · `S09+A09`)** | **`54.0` / `42.2 MiB`** | **`2.10 GB`** (종료 `1.94 GB`) | **`VIC-Zero (greedy)` `30/30` 생존(`VIC-Classic` 동률) + 행동 편차 `L2=0.624`**, 전 RL군 `Random`·`Conquest` 상회, **`kl_stop_rate 96% → 16.0%`** | ✅ 통과 |

---

## 1. 최신 코드 업데이트 (`PR #30 + #31 + #32` 병합 후)

```bat
cd %USERPROFILE%\vic666reg
git pull origin main
.venv\Scripts\activate
```

---

## 2. 실시간 진행률 모니터링 (별도 CMD 창에서 실행)

장기 학습이 돌아가는 동안 새 CMD 창을 열어 실행하면 10초마다 현재 회차·진행률·최고 점수·RAM을 깔끔하게 한 줄로 볼 수 있습니다 (`p=` 경로와 `tot=` 총 회차만 현재 실행에 맞게 수정; **`A11` 병합 후에는 `python -m rl.watch`로 더 짧게 실행 가능!**):

```bat
.venv\Scripts\python -c "import json,time; p='runs/a09_rtx_med_full/train.jsonl'; tot=150; [print(time.strftime('%H:%M:%S'), '{}/{} ({:.1f}%) | best={} | RAM={:.2f}GB'.format(d['iteration'], tot, d['iteration']/tot*100, d['best_ppo_fitness'], d['rss_bytes']/1e9), flush=True) or time.sleep(10) for _ in iter(int,1) for d in [json.loads(open(p).readlines()[-1])]]"
```

---

## 3. 학습 완료 후 1줄 자동 결과 요약 (`A10` 신규 기능!)

`A10`(PR #31) 병합 후부터는 복잡한 CMD 로그를 따로 복사할 필요 없이 아래 1줄로 **Markdown 결과표 + MAP-Elites 8×8 그리드**를 바로 뽑아 공유할 수 있습니다:

```bat
python -m rl.log_summary runs/a09_rtx_med_full/train.jsonl --archive runs/a09_rtx_med_full/archive.json
```

또한 `rl.eval_compare --strategy-card-out`이 이제 **기본 8판 다중 시드 전략 요약 카드(15줄)**를 생성해 `eval.discovery_report`에 자동 삽입합니다:

```bat
python -m rl.eval_compare runs/a09_rtx_med_full --env sim --stage medieval --eval-policy both --seed-start 260000 --jobs 4 --strategy-card-out runs/a09_rtx_med_card.md --output runs/a09_rtx_med_eval.json
python -m eval.discovery_report runs/a09_rtx_med_eval.json --strategy-card runs/a09_rtx_med_card.md --out runs/a09_rtx_med_discovery.md
```

---

## 4. 트랙 B 마무리 & 트랙 C (MAP-Elites 다양성 확장)

현재 진행 중인 트랙 B(`a09_rtx_med_full`, 150회)가 끝나면 위 §3의 `log_summary` + `eval_compare` + `discovery_report`를 실행한 뒤, 이어서 트랙 C를 돌리실 수 있습니다:

```bat
python -m rl.evolve runs/a09_rtx_med_full --rounds 24 --seed 73 --mutation-std 0.4 0.8 1.6 --mutation-layers actor --eval-seeds 8
python -m rl.log_summary runs/a09_rtx_med_full/train.jsonl --archive runs/a09_rtx_med_full/archive.json
```

- **중단 시 이어하기**: 실행하던 `rl.ppo` 명령 뒤에 `--resume`만 붙이면 마지막 `latest.pt`부터 이어갑니다.
- **다음 정복 돌파 장기 학습 (`S11 + A11` 병합 후 예정)**: `Prince → Emperor → Deity` 공식 난이도 커리큘럼 + `conquest_draw_penalty` + `python -m rl.watch` + `--compact-log`가 반영되면 `0/30` 수도 정복 벽 돌파에 본격 투입합니다!
