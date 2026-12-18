# 로컬 노트북(RTX 3050 4GB) 실행 가이드 (docs/LOCAL_RTX3050_GUIDE.md)

이 가이드는 사용자 노트북(**Windows · Ryzen 5 5600H · RAM 16GB · RTX 3050 Laptop 4GB**)에서 **CMD(명령 프롬프트)** 또는 **PowerShell**로 강화학습과 GPU VRAM 실측을 실행하는 가장 쉬운 순서입니다.

---

## 1. 최초 1회 설치 (CMD 열어서 순서대로 복사·붙여넣기)

1. Windows 시작 메뉴에서 **`cmd`**를 검색해 **명령 프롬프트**를 엽니다.
2. 저장소를 내려받을 폴더로 이동 후 클론합니다(이미 클론했다면 `git pull`만 실행):

```bat
cd %USERPROFILE%
git clone https://github.com/lywjkl2-rgb/vic666reg.git
cd vic666reg
```

3. Python 3.12 가상환경(`.venv`)을 만들고 **CUDA용 PyTorch**(RTX 3050 GPU 가속)와 필수 패키지를 설치합니다:

```bat
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install --index-url https://download.pytorch.org/whl/cu124 torch
pip install numpy gymnasium psutil pytest
```

4. RTX 3050 GPU가 PyTorch에 정상 인식되는지 1줄로 확인합니다(`True`와 `RTX 3050`이 출력되면 성공!):

```bat
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

---

## 2. 첫 GPU 학습 및 VRAM 실측 실행 (50회 업데이트 · 약 2~5분)

학습 전 브라우저 탭·게임 등 메모리를 많이 쓰는 프로그램을 잠시 닫아 **여유 RAM 6GB 이상**을 확보한 뒤, 같은 CMD 창(`.venv` 활성화 상태)에서 아래 명령을 실행하세요:

```bat
python -m rl.ppo --env sim --profile local_rtx3050 --workers 4 --steps 256 --updates 50 --mode stage1_neutral_end --out runs/a02_sim
```

- **실시간 VRAM 확인 방법(선택)**: 학습이 돌아가는 동안 새 CMD 창을 하나 더 열어 아래를 입력하면 실제 RTX 3050 VRAM 점유량(목표 `<= 2500 MiB`)을 바로 볼 수 있습니다:
  ```bat
  nvidia-smi
  ```
- **결과 확인 방법**: 학습이 끝나면 `runs\a02_sim\train.jsonl` 파일의 마지막 줄을 복사해 Gemini에게 붙여넣어 주시면 `cuda_peak_reserved`, `rss_bytes`, `fitness`, `coverage`를 바로 분석해 드립니다!

---

## 3. 최신 코드 업데이트 방법 (PR 병합 후)

새로운 PR을 `main`에 병합한 뒤에는 CMD에서 아래 2줄만 치면 최신 코드로 갱신됩니다:

```bat
cd %USERPROFILE%\vic666reg
git pull origin main
```
