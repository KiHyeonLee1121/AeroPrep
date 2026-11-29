# AeroPrep

드론과 항공 이미지의 CVAT 백업 ZIP을 학습용 데이터셋으로 준비하는 로컬 도구입니다. 여러 Task에서 내려받은 데이터를 합칠 때 원본과 라벨의 출처를 추적하고, 같은 장소의 이미지가 학습용과 평가용에 섞이지 않도록 하는 것이 목표입니다.

## 개발 단계

| 단계 | 범위 | 상태 |
| --- | --- | --- |
| 1. 백업 읽기 및 진단 | 여러 Task 백업 ZIP 열기, 이미지와 프레임 라벨 연결, 클래스·라벨 유형 집계, 동일 파일과 입력 오류 보고 | 구현 |
| 2. 병합 및 라벨 검수 | ZIP 간 클래스 매핑, 동일 이미지의 라벨 충돌 비교, 겹치는 항공 장면 후보 검토 | 예정 |
| 3. 현장별 분할 및 출력 | 현장·촬영 묶음 단위의 `train/val/test` 분할, YOLO Detection·Segmentation 및 COCO 출력, 분할 근거 기록 | 예정 |
| 4. 데스크톱 앱 | Windows GUI에서 파일 선택, 검수, 분할과 내보내기 진행, 설치용 패키징 | 예정 |

## 1단계 실행

Python 3.11 이상을 설치한 다음, 저장소 폴더에서 실행합니다. Python 표준 라이브러리만 사용합니다.

```powershell
py -3 -m aeroprep inspect "roof-a.zip" "roof-b.zip" --report "inspection.json"
```

Linux와 macOS에서는 `py -3` 대신 `python3`을 사용합니다. `--report`를 생략하면 간략한 결과만 터미널에 표시됩니다. 기존 보고서는 덮어쓰지 않습니다.

입력은 CVAT에서 **Tasks → Actions → Backup task**를 선택하고 **Use lightweight backup whenever possible**을 끈 이미지 Task 백업 ZIP입니다. ZIP은 풀 필요가 없습니다.

### 보고서 내용

- Task마다 클래스 이름과 설정 유형, 프레임별 원본 경로와 라벨, 클래스별·도형별 라벨 수
- 라벨이 없는 프레임, 삭제 상태, 일부 Rectangle·Polygon 좌표 형식 경고
- 여러 ZIP을 통틀어 파일 바이트가 정확히 동일한 이미지 묶음
- 입력 오류와 해당 ZIP 이름. 일부 ZIP에 오류가 있어도 나머지 ZIP의 검사 결과를 보고서에 남기고 종료 코드 `1`을 반환합니다.

### 지원 범위

Task 백업 버전 `1.0`의 일반 이미지 라벨링 Job을 대상으로 합니다. `data/manifest.jsonl`이 있으면 파일과 크기 정보를 읽습니다. CVAT 설정이 사전 지정 또는 무작위 순서이면 manifest의 순서를 사용하고, 사전식 정렬이면 CVAT 설정에 따라 이미지 경로를 정렬합니다. manifest 없이 사전식 정렬인 경우, 이미지 크기는 보고서에서 `null`입니다. 프레임 목록과 Job 범위가 일치할 때만 연결합니다.

입력 이미지는 JPG, JPEG, PNG, BMP, TIFF, WebP를 지원합니다. 영상, Project 백업, 자연 정렬, 프레임 오프셋·샘플링, 사용자 지정 Job 매핑, GT/합의 Job은 1단계 지원 범위 밖입니다. 보고서의 라벨 수는 Job에 저장된 기록 기준입니다. Job이 겹칠 때는 동일 프레임의 기록을 모두 보관합니다.

## 테스트

```text
python -m unittest discover -s tests -v
```

CVAT [백업 형식](https://docs.cvat.ai/docs/dataset_management/backup/)과 [이미지 manifest 명세](https://docs.cvat.ai/docs/dataset_management/dataset_manifest/)를 기준으로 입력을 검사합니다.
