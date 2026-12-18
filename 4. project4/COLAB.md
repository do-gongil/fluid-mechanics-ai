# Google Colab 실행 가이드

> Project 4-1 PINN을 Colab T4 GPU 환경에서 실행하기 위한 단계별 안내.

---

## 1. 프로젝트 폴더를 Google Drive에 업로드

가장 간단한 방법: **로컬 `4. project4` 폴더 전체를 Google Drive에 그대로 업로드**.

추천 경로 (Drive 안):
```
MyDrive/KNU_4_1/1.유체역학/4. project4/
```

업로드해야 할 최소 파일:
- `src/`         (7개 .py 모듈)
- `requirements.txt`
- `make_figures.py`
- `notebooks/colab_runner.ipynb` ← 본 노트북

선택 (이미 학습 결과를 그대로 보고 싶다면):
- `data/`        (해석해 .npz — 셀 4가 다시 생성하므로 없어도 됨)
- `results/`    (셀 5-7이 새로 생성하므로 없어도 됨)

> **압축 업로드 팁**: 로컬에서 `4. project4` 폴더를 zip → Drive 업로드 → Drive 웹에서 압축 해제. 수십 개 파일을 한 번에 옮기는 데 가장 빠름.

---

## 2. Colab 노트북 열기

1. https://colab.research.google.com 접속 → "Open Notebook" → "Upload" 또는 "Google Drive"
2. `notebooks/colab_runner.ipynb` 열기
3. 메뉴 **런타임 → 런타임 유형 변경 → 하드웨어 가속기: T4 GPU** 선택

---

## 3. 셀 순서대로 실행

| 셀 | 역할 | 예상 소요 |
|---|---|---|
| 1 | Python/PyTorch/GPU 확인 | < 5초 |
| 2 | Google Drive 마운트, `PROJECT_DIR` 진입 | 인증 클릭 포함 ~30초 |
| 3 | `pip install -r requirements.txt` | ~30초 (대부분 사전 설치됨) |
| 4 | 해석해 grid 생성 (`src/analytic.py`) | ~5초 |
| 5 | **Poiseuille 메인 학습** (Adam 5000 + L-BFGS 500) | T4 GPU에서 **~1~2분** |
| 6 | **Couette 메인 학습** | 동일 |
| 7 | λ_c ablation 3종 (Adam 3000 each) | 각 ~30초 = 총 ~1.5분 |
| 8 | 최종 지표 표 출력 | < 1초 |
| 9 | `make_figures.py` 실행 + 그림 인라인 표시 | ~10초 |
| 10 | Rubric A 자기점검 | < 1초 |

**전체 소요 시간 약 7~10분** (Drive 마운트 + 학습 5종 + 그림).

---

## 4. PROJECT_DIR 변수만 본인 환경에 맞춰 수정

셀 2의 첫 줄:
```python
PROJECT_DIR = '/content/drive/MyDrive/KNU_4_1/1.유체역학/4. project4'
```
업로드한 실제 경로로 변경. 한글 폴더명이라도 그대로 사용 가능.

> 한글 폴더명 + 공백("4. project4") 조합이 동작하는지 검증 완료. 단, 셀에서 shell 명령 (`!python ...`)을 쓸 때 경로가 한 토큰이라면 인용 부호 없이도 동작하지만, 셀 안 `os.chdir(PROJECT_DIR)`로 미리 진입했으므로 모든 후속 셀은 상대 경로로 안전.

---

## 5. 학습 결과는 Drive에 영구 저장됨

`results/poiseuille/model.pt`, `training_log.csv`, `final_metrics.yaml`, `prediction.npz` 모두 Drive 위에 저장되므로:
- Colab 세션이 종료되어도 결과 유지
- 로컬에서 다운로드해 보고서에 사용 가능
- 다시 학습할 필요 없이 셀 8~10만 실행해서 그림과 점검 결과 재확인 가능

---

## 6. GPU vs CPU 결과 차이

- **bit-for-bit 동일은 보장되지 않음** — float32 연산 순서가 GPU/CPU 간에 다르고, CuDNN의 결정성 옵션을 끄지 않으면 미세한 차이 발생.
- 그러나 **수렴 결과 (L2 오차, divergence)는 동일 자릿수까지 일치**. Rubric A 통과 여부에는 영향 없음.
- 동일 seed (42) → 수렴 trajectory도 거의 동일.

---

## 7. 자주 발생하는 이슈

### Q1. "No GPU detected"
→ 런타임 → 런타임 유형 변경 → 하드웨어 가속기를 **T4 GPU**로 설정. Colab 무료 사용자는 GPU 사용 시간이 제한되니, 학습이 끝나면 런타임 종료를 권장.

### Q2. Drive 마운트 후 폴더가 보이지 않음
→ `print(sorted(os.listdir('.')))` 출력에서 `src`, `requirements.txt` 등이 보여야 함. 안 보이면 `PROJECT_DIR` 경로 오타 확인. `!ls "/content/drive/MyDrive"`로 실제 구조 확인.

### Q3. `python: command not found`
→ Colab 노트북 셀에서 `!python ...` 대신 `!python3 ...` 시도. 단 일반적으로 `python`이 Colab에서 동작.

### Q4. ImportError: scipy.stats.qmc 없음
→ scipy 버전 < 1.7. Colab은 보통 1.11+이지만 만약 발생하면 `!pip install -q --upgrade scipy`.

### Q5. 메모리 부족
→ 본 프로젝트는 모델이 작아 (5163 파라미터) T4 GPU 16GB에 비해 매우 여유. 다른 노트북이 GPU 점유 중이면 충돌 가능, 다른 세션 종료.

---

## 8. 빠른 실행을 원하면 (~3분)

GPU에서도 시간을 더 줄이고 싶다면 셀 5/6의 명령을 다음으로 변경:
```bash
!python src/train.py --case poiseuille --out results/poiseuille \\
    --adam-epochs 2000 --lbfgs-iters 200 --seed 42 --device auto
```
이 설정으로도 L2(u) < 1% 달성 (CPU 5000+500 epoch 결과 0.07% → 2000+200 epoch에서도 < 1% 수준).

---

## 9. 결과 확인 후 다운로드

학습이 끝나면 Drive에서 `results/figures/*.png`와 `report/report.md`를 로컬로 다운로드하여 보고서 PDF로 변환:
```
# 로컬에서
pandoc report/report.md -o report/report.pdf --pdf-engine=xelatex -V mainfont="NanumGothic"
```
또는 VSCode "Markdown PDF" 확장 사용.
