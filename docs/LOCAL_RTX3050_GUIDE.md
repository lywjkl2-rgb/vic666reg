# 로컬 노트북(RTX 3050 4GB) 장기 학습 실행 가이드 (docs/LOCAL_RTX3050_GUIDE.md)

> **최신화 기준**: `PR #63 (A20)` + `PR #64 (S21)` + `PR #65 (H22)` 병합 기준 (`CONTRACT v0.3.5` · 2026-12-19)  
> **대상 환경**: Windows 11 · Ryzen 5 5600H (6C/12T) · RAM 16 GB · RTX 3050 Laptop 4 GB (예산: **VRAM ≤ 2.5 GB**, **CPU RAM ≤ 4.0 GB**)

---

## 0. RTX 3050 Laptop 4GB 실기 실측 누적 기록 (1차~13차)

| 회차 | 실험 | VRAM (`reserved`) | Windows 피크 RAM | 핵심 성과 | 판정 |
|---|---|---|---|---|---|
| 1~4차 | `a02` · `a03` · `a05` · `a09` 트랙 A | `54~74 MiB` | `1.89~3.31 GB` | 고대·고전 `30/30` 생존 · `L2=0.624` · RAM `-43%` | ✅ 통과 |
| 5차 | `a09_rtx_med` 트랙 B (중세 716.8k) | `54.0 MiB` | `2.10 GB` (4w) | **`VIC-Diversity (greedy)` 중세 신 `29/30 (96.7%)` · `VIC-Classic` (`28/30`) 첫 추월 + `L2=0.402`!** | ✅ 통과 (정복 ⬜ 미관측) |
| 6차 | `a09_rtx_med_full` 트랙 C (`rl.evolve`) | `74.0 MiB` | `1.69 GB` (4w) | **MAP-Elites `2/64 → 8/64` (4배)**, `VIC-Diversity (stoch)` 군단병 **`0.233`/판(7배)** | ✅ 통과 (정복 ⬜ 미관측) |
| 7차 | `a12_rtx_prince` Gate-1 (왕자 T56) | `54.0 MiB` | `1.95 GiB` (4w) | `captured_ai_capitals 0/0` → Step 2 생략 확정 | ✅ 통과 (정복 ⬜ 미관측) |
| 8차 | Gate-A (`hp25→hp50`) + Gate-B (`6w×2e`) | `54.0 MiB` | `2.289 GB` (`6w×2e`) | **최초 RTX 3050 정복 103회 돌파(`hp25` 63 + `hp50` 40)** · Windows `6w×2e` `607~657 steps/s` | ✅ 통과 |
| 9차 | Gate-C (`c15_hp75→hp100→hp150→contact`) | `54.0 MiB` | `2.308 GB` (`6w×2e`) | `hp75` 71승(`best 31.25%`) → `hp100` 19승 → `hp150` 2승 → **`contact` 1승(최초 무제한 접촉 돌파!)** | ✅ 통과 |
| 10차 | Gate-D (`A16` 다중 풀 혼합 `d16_hp100→hp150→contact`) | `54.0 MiB` | `2.344 GB` (`6w×2e`) | `d16_hp100` 52승(2.7배↑), `d16_hp150` 23승(11.5배↑ · 최초 보류 `best=6.25%` 돌파!), `d16_contact` 4승(4배↑) | ✅ 통과 (`hp150` 보류 돌파!) |
| 11차 | Gate-E (`e17_contact` 3-풀 혼합 `50/30/20`, 40회) | `54.0 MiB` | `2.276 GiB` (`6w×2e`) | `A17` 풀별 로깅으로 SIL 독점 포착: `hp75` `21/97 (95.5%)`, `hp150` `1/128`, `contact` `0/237` | ⚠️ 확인 필요 (SIL 독점 진단 완료) |
| 12차 | Gate-F Step 1~2 (`f18_hp100`, `80/20`, 35회) | `54.0 MiB` | `2228.15 MiB` | `A18` RAM `-47.85 MiB` 실증 · `hp100` `38/504`, 보류 `best=0.125` 안전 중단 | ⚠️ 확인 필요 |
| **13차** | **Gate-F2 (`rl.run_gate`, 균형 SIL + 셰이핑 `0.05`)** | **`54.0 MiB`** | **`2220.49 MiB`** (`worker_torch=false`) | **`f18_hp100` 최초 숙련도 게이트 돌파(`60/554` · 지속 `28승 46.7%` · `best=0.250`)** · 자동 승급 후 `f18_hp125` `24승(지속 10)`/`best=0.125` 안전 중단 | **✅ 통과 (`hp100` 돌파 · 무인 러너 검증!)** |

---

## 1. 최신 코드 동기화 (`PR #63 + #64 + #65` 병합 후)

```bat
cd %USERPROFILE%\vic666reg
git pull origin main
.venv\Scripts\activate
```

---

## 2. [Gate-G · 지금 바로 무인 실행!] `S20` 시간 계단 + 집결 풀 6단계 (`A20`)

> **주의**: 기존 `runs/c15_tr_contact.jsonl` · `runs/c15_va_contact.jsonl`을 자동 재사용합니다. **`--force`를 주면 이 두 파일까지 백업 후 재생성**하므로, 첫 실행에는 **`--force` 없이** 실행하세요!

```bat
rem 1) 사전 점검 (Torch 미로드, 풀 생성·스텝·게이트 조건 확인)
python -m rl.run_gate --preset gate_g --sil-balance-pools --shaping-coef 0.05 --dry-run

rem 2) Gate-G 6단계 무인 자동 실행 (k1 → k2 → k4 → k8 → assembly → contact)
python -m rl.run_gate --preset gate_g --sil-balance-pools --shaping-coef 0.05
```

- 별도 CMD 창 실시간 감시 / 완료 후 요약:
  ```bat
  python -m rl.watch runs/g20_k1 --total 35 --interval 10
  python -m rl.log_summary runs/g20_k1/train.jsonl
  ```
- **Gate-G 6단계 확정 조건 (`A20` · 단계당 35회, 직전 풀 `20%` 혼합 `0.80,0.20`)**:

| 단계 | 턴 상한 | 승급 하한 (`best`) | 추가 조건 | 학습 풀 |
|---|---:|---:|---|---|
| `k1` | `4` | `0.50` | `pool_conq["0"] >= 25` | `g20_tr_cd_k1` (백지 시작) |
| `k2` | `6` | `0.50` | — | `g20_tr_cd_k2` + `k1` |
| `k4` | `10` | `0.45` | — | `g20_tr_cd_k4` + `k2` |
| `k8` | `16` | `0.40` | — | `g20_tr_cd_k8` + `k4` |
| `assembly` | `22` | `0.25` | — | `g20_tr_assembly` + `k8` |
| `contact` | `30` | `0.1875` | — | `c15_tr_contact` + `assembly` |

---

## 3. [Gate-H 예고 · `A21` 병합 후] `difficulty="king"` (`T35` 고대 성벽 ON, `S21 §5.1`)

`S21` 실측 결과 `king`은 `prince`와 함락 중앙값이 같아(`1/2/4/8`턴) 창은 동일하게 쓰되, 고대 성벽(`T35`) 때문에 시드당 점령률이 `12.6%`로 낮아져 풀 생성 시도 예산 `size × 10` 이상과 낮춘 상대 게이트가 필요합니다(`A21` `--preset gate_h`로 제공 예정):

| 단계 | 풀 (`king`, `S21 §5.1`) | 정복 기준선 / 무작위 | `relay_max_turns` | 승급 게이트 |
|---|---|---:|---:|---:|
| 1 | $k=1$ | `100%` / `10.0%` | `4` | `0.50` |
| 2 | $k=2$ | `100%` / `6.0%` | `6` | `0.50` |
| 3 | $k=4$ | `97%` / `0.7%` | `10` | `0.48` |
| 4 | $k=8$ | `93%` / `0.0%` | `16` | `0.47` |
| (선택) 4.5 | `hp150` | `40%` / `0.7%` | `18` | `0.20` |
| 5 | `assembly` (`4기·2칸`) | `33%` / `0.7%` | `22` | `0.17` |
| 6 | `contact` (`2기·3칸`) | `27%` / `0.0%` | `30` | `0.13` |
