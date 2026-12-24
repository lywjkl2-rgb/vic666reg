# Kaggle 무료 클라우드 학습 · 대규모 검증 가이드 (docs/KAGGLE_GUIDE.md)

> **목적**: `GPU-31` 실측 결과 우리 프로젝트는 **GPU 병목이 아닌 CPU 병목**(`VRAM 62 MiB`, `collect 65% + eval 25%`)입니다. 노트북을 점유하지 않고 **무료로 야간 12시간 장기 학습 및 200~1,000시드 대규모 검증**을 수행하기 위한 실전 가이드입니다. (`AGENTS.md` 무API·보안 원칙 준수)

---

## 1. 무료 클라우드 환경 비교 (`GPU-31` 실측 기준)

| 환경 | 무료 사양 | 연속 실행 | 적합성 |
|---|---|---|---|
| **Google Colab 무료** | **2 vCPU**, T4 16GB, 12GB RAM | ~2~4시간(유휴 끊김) | ⚠️ 비추천 (2 vCPU라 노트북 6C/12T보다 2~3배 느림) |
| **Kaggle Notebooks 무료** | **4 vCPU**, T4×2 / P100, **30 GB RAM** | **12시간 백그라운드 (`Save & Run All`)**, 주 30시간 GPU | **✅ 1순위 추천** (장기 학습 · 200~1,000시드 대규모 검증) |
| **로컬 노트북 (RTX 3050)** | 6C/12T, 4GB VRAM, 16GB RAM | 무제한 | ✅ 빠른 10~30분 실험·디버깅 1순위 |

---

## 2. Kaggle 노트북 기본 세팅 (`Settings` 패널)

1. **Accelerator**:
   - **학습 (`rl.run_gate` / `rl.ppo`)**: `GPU T4 x2` 또는 `GPU P100`
   - **대규모 검증 (`rl.eval_compare`)**: `None (CPU)` *(무료 주간 GPU 쿼터를 아끼고 4 vCPU로 병렬 실행!)*
2. **Internet**: `On` (`git clone` 및 패키지 설치용)
3. **보안 주의 (`AGENTS.md §1.3`)**: 원본 게임 파일, 개인 API 키, 실제 플레이 원본 로그·세이브·DB는 절대 업로드하지 않습니다.

---

## 3. 실행 셀 템플릿

### 셀 1. 저장소 클론 및 환경 설치
```bash
!git clone https://github.com/lywjkl2-rgb/vic666reg.git
%cd vic666reg
!pip install -q gymnasium numpy psutil pytest ruff
```

### 셀 2. [용도 A] 200~1,000시드 대규모 검증 (CPU-only 권장 · 무제한)
학습 중에는 부하를 줄이고(`--eval-interval 10 --eval-seeds 64`), 완료된 체크포인트만 업로드(Kaggle Dataset)해서 대규모 A/B 검증을 돌립니다.
```bash
!python -m rl.eval_compare \
  --extra-checkpoints cand=/kaggle/input/vic666-ckpt/best_ppo.pt,base=/kaggle/input/vic666-ckpt/legacy_best.pt \
  --env sim --stage medieval --difficulty prince \
  --seed-start 276000 --episodes 200 --eval-policy greedy --jobs 4 \
  --output /kaggle/working/ab_200seeds.json
!python -m eval.discovery_report /kaggle/working/ab_200seeds.json \
  --out /kaggle/working/ab_200seeds.md
```
*(팁: 1,000시드 검증 시 `--episodes 1000`으로 확장하고, `Save Version → Save & Run All (Commit)`을 누르면 브라우저를 닫아도 백그라운드로 완주됩니다.)*

### 셀 3. [용도 B] 장기 학습 (GPU T4 / P100 · 최대 12시간)
```bash
!python -m rl.run_gate --preset gate_g --train-size 128 --val-size 32 \
  --arch v7 --gamma-mode turn --gamma 0.98 --gae-lambda-mode turn --gae-lambda 0.95 \
  --run-tag kaggle_v7_long --handover-weights best --min-stage-updates 10 \
  --workers 4 --envs-per-worker 3 --steps 512 --updates 150 \
  --eval-interval 10 --eval-seeds 64 --eval-jobs 4 \
  --obs-units-layout nearest_14_10 --obs-cities-layout cap_reserve_1 \
  --no-bootstrap-on-truncation --critic-warmup-updates 3 --entropy-coef 0.002 \
  --sil-eviction episode_uniform --sil-max-per-episode 64 --sil-balance-pools \
  --sil-max-per-seed 4 --sil-coef 0 --shaping-coef 0.05 --weight-decay 0.0001 \
  --lr 1e-4 --lr-max 1.5e-4 --eval-policy greedy --stop-on-gate-pass
!tar -czf /kaggle/working/vic666_runs.tar.gz runs/
```

---

## 4. 결과 회수

- 실행 완료 후 Kaggle 오른쪽 **Output** 탭에서 `vic666_runs.tar.gz` (또는 `ab_200seeds.json/.md`)를 다운로드해 로컬 `runs/`에 압축 해제하면 기존 `rl.tactical_eval` · `H*` 감사 스크립트로 그대로 분석할 수 있습니다.
