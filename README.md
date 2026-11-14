# 느타리 갓 측정 웹앱 (생육진단 1단계)

다발 사진을 찍으면 YOLO11-seg 모델이 갓을 하나씩 찾아 윤곽을 그리고, 갓 개수·면적·등가 직경·장경/단경을 기록합니다. 저장한 기록은 CSV(측정값)와 ZIP(재학습용 사진+라벨)으로 내보낼 수 있습니다.

## 파일 구성

| 파일 | 역할 |
|---|---|
| `index.html` | 단독 실행용 페이지 (GitHub Pages 첫 화면) |
| `growth.js` | 화면과 동작 (측정·기록·설정 탭) |
| `growth-core.js` | 모델 출력 해석, 마스크·윤곽, 크기 계산 (화면과 무관한 계산) |
| `growth.css` | 스타일 (모두 `.gm-root` 안으로 한정) |
| `models/cap_seg.onnx` | <u>학습한 갓 분할 모델을 이 이름으로 넣어야 함 (현재 비어 있음)</u> |
| `tools/fit_weight_formula.py` | 실측 무게로 무게 환산식 계수(a, b) 계산 |

## 1. 모델 준비

자동 라벨링한 갓 데이터를 YOLO 분할 형식(폴리곤)으로 학습합니다.

```python
from ultralytics import YOLO
model = YOLO("yolo11n-seg.pt")          # 휴대폰 속도 우선이면 n, 정확도 우선이면 s
model.train(data="data.yaml", imgsz=640, epochs=100)

best = YOLO("runs/segment/train/weights/best.pt")
best.export(format="onnx", imgsz=640, opset=12, simplify=True)
```

만들어진 `best.onnx`를 `models/cap_seg.onnx`로 이름을 바꿔 넣습니다.

- <u>반드시 분할(-seg) 모델이어야 합니다.</u> 탐지 전용 모델(병해진단용 YOLO11 detect)은 박스만 나오므로 갓 면적을 잴 수 없습니다.
- <u>export 시 imgsz는 640으로 맞춰 주세요.</u> 다르게 내보냈다면 `index.html`의 `GM_CONFIG`에 `inputSize: 값`을 추가합니다.
- GitHub 파일 한도(100MB) 안이면 됩니다. yolo11n-seg는 약 11MB, s-seg는 약 40MB입니다.
- 모델 파일을 올리기 전에도 앱의 **설정 > 모델 파일 선택**으로 PC나 휴대폰에 있는 .onnx를 직접 불러와 시험할 수 있습니다.

## 2. GitHub Pages 배포

기존 병해진단 앱과 같은 방식입니다. 새 저장소(예: `mushroom-growth`)에 폴더 전체를 올리고 Settings > Pages에서 main 브랜치를 지정하면 `https://pehssg.github.io/mushroom-growth/` 주소로 열립니다. 휴대폰 카메라 촬영은 https 주소에서만 정상 동작합니다.

## 3. 현장 사용 순서

1. **촬영** 또는 **사진 불러오기** → 자동으로 갓을 찾아 노란 윤곽과 번호 표시
2. 처음 한 번은 **기준 길이 지정**: 사진 속 자의 두 지점을 누르고 실제 길이(mm) 입력 → 이후 사진에도 같은 축척 적용
3. 잘못 잡힌 갓(배지, 겹친 부분 등)은 사진에서 눌러 제외 (표의 ‘포함’ 체크로도 가능)
4. 배지·다발 번호, 생육 일차, 품종 입력 → **기록 저장**

<u>크기를 비교하려면 카메라 높이와 각도를 매번 같게 고정해야 합니다.</u> 높이가 바뀌면 기준 길이를 다시 지정하세요. 촬영대(삼각대)와 배지 옆 고정 눈금자를 함께 쓰는 것을 권장합니다.

## 4. 데이터 보관과 재학습

<u>기록은 해당 기기의 브라우저 안(IndexedDB)에만 저장됩니다.</u> 브라우저 데이터를 지우거나 다른 기기로 바꾸면 보이지 않으므로, 측정이 끝날 때마다 **기록** 탭에서 내보내 보관하세요.

- **측정값 CSV**: 갓 1개가 1행. 엑셀에서 바로 열리며, 맨 끝 `실측무게_g` 칸은 비워 둔 채로 나옵니다.
- **학습 데이터셋 ZIP**: `images/`, `labels/`(YOLO 분할 형식), `data.yaml`, `measurements.csv`. 사용자가 제외한 갓은 라벨에서 빠지므로, 앱에서 검수한 결과가 그대로 재학습 데이터가 됩니다. <u>학습 전에 일부를 라벨링 도구에서 한 번 더 확인하는 것을 권장합니다.</u>

## 5. 무게 환산식 (2단계 준비)

1. 촬영 직후 갓을 하나씩 잘라 무게를 재고, CSV의 `실측무게_g` 칸에 갓 번호에 맞춰 입력
2. `python tools/fit_weight_formula.py 측정값.csv` 실행 → 면적 기준과 직경 기준의 a, b, R², 평균 오차율 출력
3. 더 잘 맞는 쪽을 앱의 **설정 > 무게 환산식**에 입력하면 표와 요약에 추정 무게가 표시됨

<u>작은 갓부터 큰 갓까지 고르게, 최소 30개 이상(가능하면 100개 이상)</u> 실측해야 식이 안정됩니다. 다발 전체 무게를 예측하려면 다발 단위 갓 면적 합계와 다발 실측 무게로 같은 방식의 식을 따로 만들어 비교해 보세요.

## 6. 나중에 병해진단 앱에 탭으로 합치기

이 모듈은 한 줄로 어디에나 붙도록 만들어져 있습니다. 기존 앱에서 할 일은 세 가지입니다.

1. `growth-core.js`, `growth.js`, `growth.css`, `models/cap_seg.onnx`를 기존 저장소로 복사
2. 기존 앱 `<head>`에 `<link rel="stylesheet" href="growth.css">`, 아래쪽에 onnxruntime-web·JSZip(이미 있으면 생략)과 두 js 파일 추가
3. ‘생육측정’ 탭 영역을 만들고 `GrowthModule.mount(document.getElementById('생육측정-탭-영역'))` 호출

- <u>onnxruntime-web 버전은 기존 앱과 하나로 맞추세요.</u> 두 번 불러오면 충돌할 수 있습니다.
- 스타일은 `.gm-root` 안에만 적용되고 저장소 이름도 `gm-` 접두어를 써서, 기존 앱의 화면이나 저장 데이터와 섞이지 않습니다.
- 같은 주소(pehssg.github.io)로 합치면 브라우저 저장 공간이 바뀌므로, <u>합치기 전에 별도 앱의 기록을 ZIP으로 내보내 두세요.</u>
