# 재현 안내 v0.1

명령은 Linux 또는 WSL의 Bash에서 **팀 허브 루트**를 기준으로 실행한다. 결과 열람과 표 검산, 저장된 자세로부터의 재계산, 원본 영상 재추출 중 가진 자료에 맞는 경로를 선택한다.

## 1. 공개 결과 검산

```bash
git clone --branch research/nova77-pose-validation-v0.1 https://github.com/LEETAEHOON4663/gait-plugins.git
cd gait-plugins
R=research/nova77_validation_v0_1
python3 "$R/verify_v0_1.py"
```

Python 표준 라이브러리만 필요하다. 이 단계는 공개 집계에서 핵심 결과를 다시 계산한다. 아래 단계는 별도 원자료에서 집계 자체를 다시 만든다.

## 2. 환경과 입력

검증 환경은 Linux, Python 3.12, PyTorch 2.14.0+cu130이다. 분석용 가상환경을 만들고 장비에 맞는 PyTorch 2.14.0 빌드를 설치한다. 아래는 CPU 실행 예시다. CUDA 빌드를 설치했다면 전체 분석에 `--device cuda`를 사용할 수 있다. [분석 패키지 버전](requirements_v0_1.txt)

```bash
python3.12 -m venv "$R/.venv"
source "$R/.venv/bin/activate"
python -m pip install torch==2.14.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r "$R/requirements_v0_1.txt"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 NVIDIA_TF32_OVERRIDE=0
export GAIT_INPUT_ROOT="$PWD/data/nova77_full"
export GAIT_GPJATK="$GAIT_INPUT_ROOT/datasets/GPJATK"
```

실제 경로가 다르면 환경변수나 `--gpjatk`, `--input-root`, `--pilot-poses`, `--heldout-poses`를 지정한다. GPJATK 원자료를 D 드라이브에 둔 WSL에서는 `GAIT_GPJATK=/mnt/d/ComputerVision/datasets/GPJATK`로 지정할 수 있다.

| 입력 | 기본 경로와 형태 | 사용하는 단계 |
| --- | --- | --- |
| GPJATK | `$GAIT_GPJATK/ListOfSequences.txt`, `Sequences/<trial>/Calibration/c1.xml` 등 카메라 XML, `MoCap/<trial>.c3d`. 영상 재추출 시 `Images/*.avi`도 필요 | pilot, geometry, full |
| 기존 4명의 Nova-77 | `$GAIT_INPUT_ROOT/frame_reports/mocap_nova77_v0_1/gpjatk/<trial>/<camera>/{calibrated,default}.jsonl`, 8보행 × 4대 × 2조건 | pilot, geometry, full |
| 새 8명의 Nova-77 | `$GAIT_INPUT_ROOT/frame_reports/nova77_bias_validation_v0_1/heldout_pose/<trial>/<camera>/calibrated.jsonl`, 8보행 × 4대 | geometry, full |
| KOA-PD-NM | `$GAIT_INPUT_ROOT/frame/KOA-PD-NM/` 아래 JSONL. `frame_reports/video_metadata_v0_1.csv`의 `output`은 `frame/`에 대한 상대경로, `batch_status_v0_1.jsonl`은 각 파일의 너비·높이 포함 | full |
| Sabo 원저자 모델 | 원저자 저장소의 3D 체크포인트 및 AlphaPose·Detectron의 10개 폴드 | full |
| TOAGA | `$GAIT_INPUT_ROOT/frame/TOAGA_c/OAW01-bottom.jsonl` 형태의 28편, 연구 배포 `PoseTracking` 폴더 | full의 선택 옵션 |

JSONL 한 줄은 프레임 하나다. 0부터 시작하는 `frame_id`, `time_ms`, `detections`가 있으며 검출 실패 프레임은 빈 배열로 남긴다. GPJATK의 3D 좌표는 m, C3D는 mm이며 평가 코드가 단위를 변환한다. 원자료·개별 임상 점수·모델 가중치는 각 제공자의 조건에 따라 별도로 준비한다. 참가자 ID는 분할에, 파일명은 자료 연결에 사용한다. 진단이 들어 있는 파일명과 프레임 추적 ID를 질병 모델의 입력 특징으로 사용하면 정답이 유출될 수 있다. [GPJATK](https://zenodo.org/records/15130800) · [KOA-PD-NM](https://data.mendeley.com/datasets/44pfnysy89/1) · [TOAGA](https://doi.org/10.6084/m9.figshare.c.5515953.v1)

전체 분석용 Sabo 원본을 준비하는 명령이다. 이미 고정 버전이 있으면 `GAIT_SABO`에 그 경로를 지정한다. 3D 체크포인트의 SHA-256은 `80b91176ecd46f52b26b16f8816060851f4a868923a17a89aee4fe545072a49c`다. [Sabo 모델과 사용 조건](https://github.com/TaatiTeam/stgcn_parkinsonism_prediction/tree/8474ae57655aebe65fadfd5c63c0261a193f852f)

```bash
export GAIT_SABO="$PWD/third_party/stgcn_parkinsonism_prediction"
git clone https://github.com/TaatiTeam/stgcn_parkinsonism_prediction.git "$GAIT_SABO"
git -C "$GAIT_SABO" checkout 8474ae57655aebe65fadfd5c63c0261a193f852f
```

## 3. 저장된 자세에서 재계산

```bash
# 기존 4명의 광학 거리, 리듬, 각도, 좌우 비대칭
python "$R/reproduce_v0_1.py" pilot --output "$R/runs/pilot"
python "$R/verify_v0_1.py" --stage pilot --run "$R/runs/pilot"

# 새 8명의 광학 비교, 방위각·모양·초점거리 대조
python "$R/reproduce_v0_1.py" geometry --output "$R/runs/geometry"
python "$R/verify_v0_1.py" --stage geometry --run "$R/runs/geometry"

# 광학 + 모델 특징·판정 + 임상 참가자 단위 교차검증 + TOAGA
python "$R/reproduce_v0_1.py" full --device cpu --output "$R/runs/full" \
  --toaga-tracks "$GAIT_INPUT_ROOT/datasets/TOAGA/extracted/PoseTracking"
python "$R/verify_v0_1.py" --stage full --run "$R/runs/full" --toaga
```

TOAGA가 없으면 마지막 두 명령에서 각각 `--toaga-tracks 경로`, `--toaga`를 생략한다. 출력은 `pilot/`, `model_pose_error/`, `direction_bias/` 아래에 생성된다. 검산기는 공개 표·계수의 행, 키, 숫자를 비교하고 부동소수점 차이에는 절대·상대 허용오차 1e−6을 쓴다. 전체 실행에서는 종전 ±오차 주입 점수 1,416개도 검사한다. 개인별 점수와 폴드 배정은 로컬 실행 폴더에 저장된다. 새 조건은 새 출력 폴더를 사용한다.

이 엄격한 대조는 **같은 추출본으로 계산을 반복한 경우**에 사용한다. 원본 RGB부터 새로 추론하면 같은 장비에서도 관절 좌표에 작은 차이가 생겼다. 다른 팀원이 새로 추출한 경우에는 먼저 참가자·영상 수를 맞추고, 아래처럼 방법별 위치 오차 차이를 mm로 확인할 수 있다. 이 반복 차이에 대한 임상 허용 기준은 정하지 않았다.

```bash
python - "$R" "$R/runs/full" <<'PY'
import sys
from pathlib import Path
import pandas as pd

experiment, run = map(Path, sys.argv[1:])
name = "correction_summary_v0_1.csv"
columns = ["n_subject", "n_clips", "mpjpe"]
def heldout(path):
    rows = pd.read_csv(path).query("split == 'heldout'")
    return rows.set_index("method")[columns]

result = heldout(experiment / "published" / name).join(
    heldout(run / "direction_bias" / name), how="outer",
    lsuffix="_published", rsuffix="_rerun",
)
result["delta_mm"] = result.mpjpe_rerun - result.mpjpe_published
print(result.round(3).to_string())
PY
```

## 4. 원본 영상에서 Nova-77 만들기

이미 JSONL이 있다면 3절부터 실행한다. 재추출은 CUDA GPU, FFmpeg(libx264), 로컬 NVIDIA Body Pose NIM 1.0.1, 동작하는 공식 Python gRPC 클라이언트가 필요하다. 이 실험의 NIM 이미지 digest는 `sha256:d16067a1088e68af9590a43a40d576401038f47fc3991cdf0f76c08af6f34df8`이고 클라이언트 커밋은 `d02b7d57541b8598ac4c057947b10b2e42ccb1ee`다. WSL 실험 장비는 CUDA IPC 오류 때문에 프레임을 호스트 메모리를 통해 내부 Triton에 전달했다. 다른 서버 구성에서는 먼저 대표 영상의 결과를 대조한다. [NVIDIA NIM 안내](https://docs.nvidia.com/nim/maxine/body-pose/latest/basic-inference.html) · [클라이언트](https://github.com/NVIDIA-Maxine/nim-clients)

추출 환경에서 OpenCV(시험 버전 5.0.0.93), YOLO 추적에는 Ultralytics 8.4.220, KOA 박스 생성에는 MediaPipe 1.2.2와 Pose Landmarker Full 모델을 준비한다. FFmpeg는 9.0.2를 사용했다. 소스별 추적기가 다르므로 GPJATK와 KOA에 같은 박스 생성기를 적용하면 기존 결과와 달라진다. 아래의 장비별 경로와 전용 컨테이너 이름은 실제 값으로 바꾼다.

```bash
export GAIT_NIM_CLIENT=/path/to/nim-clients/body-pose
export GAIT_NIM_CONTAINER=body-pose-nim-wsl-v01
export GAIT_YOLO_WEIGHTS=/path/to/yolo26s.pt
export GAIT_LANDMARKER=/path/to/pose_landmarker_full.task
export CV_NOVA_FFMPEG="$(command -v ffmpeg)"
```

**GPJATK.** 25 FPS·960×540에서 YOLO26s와 BoT-SORT로 추적하고 가장 긴 트랙을 선택한다. 검출 프로세스가 종료된 뒤 NIM 추론을 시작한다. 원본 4명에는 기본·실측 초점거리, 새 8명에는 실측 초점거리를 적용한다. 한 영상만 시험하려면 `track`과 `infer` 양쪽 명령에 예를 들어 `--trial p2s1 --camera c1`을 추가한다. [추출기](extract_gpjatk_v0_2.py)

**KOA-PD-NM.** 원본을 `$GAIT_INPUT_ROOT/datasets/KOA-PD-NM/extracted` 아래에 원래 하위 폴더 구조로 준비한다. 추출기는 30 FPS로 변환하고 MediaPipe로 박스를 만든 뒤 Nova-77을 호출한다. 원본 실험에서는 189편의 JSONL을 얻었고 이후 서로 다른 모델의 입력 적격 조건을 적용했다. 실패 내역은 배치 상태 로그에서 확인한다. 기존 메타데이터에서는 이번 입력과 같은 출력 경로의 행만 갱신한다. [추출기](extract_koa_v0_3.py)

```bash
python "$R/extract_gpjatk_v0_2.py" track --weights "$GAIT_YOLO_WEIGHTS"
(
  set -e
  state=$(docker inspect --format '{{.State.Status}}' "$GAIT_NIM_CONTAINER")
  [[ "$state" == exited || "$state" == created ]]
  docker start "$GAIT_NIM_CONTAINER"
  trap 'docker stop "$GAIT_NIM_CONTAINER" >/dev/null' EXIT
  curl --retry 120 --retry-all-errors --retry-delay 2 -fsS http://127.0.0.1:8000/v1/health/ready
  python "$R/extract_gpjatk_v0_2.py" infer --client "$GAIT_NIM_CLIENT" --ffmpeg "$CV_NOVA_FFMPEG"
  python "$R/extract_koa_v0_3.py"
)
docker inspect --format '{{.State.Status}}' "$GAIT_NIM_CONTAINER"
```

**TOAGA.** 28개 MP4는 `$GAIT_INPUT_ROOT/datasets/TOAGA/extracted/Videos/Videos`에 둔다. CFR 30 FPS·406×720 변환 후 YOLO26s로 일괄 추적하고, 검토한 트랙 구간을 선택해 Nova-77로 일괄 추론한다. 저장한 선택 규칙은 원래 검출기 버전·가중치·영상에 대응한다. 환경을 바꿔 ID가 달라지면 review 결과로 보행자를 다시 식별하고 `GAIT_TOAGA_SELECTION`에 새 선택 JSON 경로를 지정한다. NIM 단계는 정지한 전용 컨테이너를 직접 시작하고 성공·실패 시 종료한다. [검출 설정·가중치 해시](published/toaga_detection_settings_v0_1.json) · [영상별 선택 규칙](toaga_tracks_v0_1.json)

```bash
python "$R/track_toaga_v0_2.py" prepare
python "$R/track_toaga_v0_2.py" detect
python "$R/track_toaga_v0_2.py" review
python "$R/extract_toaga_v0_2.py" --resume
```

## 팀 공유본에서 확인한 범위

저장된 JSONL과 광학 원자료에서 CUDA로 모델 점수를 계산한 실행과, 별도 빈 출력 폴더에서 README의 CPU 전체 명령으로 계산한 실행 모두 공개 기준 표·계수 15개와 허용오차 내에서 일치했다. 두 실행 모두 TOAGA 28편과 KOA 오차 주입 점수 1,416개를 포함했다. 기존 TOAGA 박스에 이 버전의 보행자 선택 규칙을 적용했을 때 28편에서 59,453프레임이 선택됐다. TOAGA 원본 28편 전체의 GPU 재추출은 이번 배포 검산에서 반복하지 않았다.

GPJATK와 KOA-PD-NM은 원본 영상부터 각각 한 편을 다시 추출했다. 두 경우 모두 원래 추출본과 프레임 번호·시각·검출 유무가 일치했다. 아래 거리는 검출된 모든 영상 프레임의 Nova-77 3D 점을 원래 추출본의 같은 프레임·같은 점과 비교한 값이다. GPU 재추론의 반복 차이와 Vicon 대비 오차는 다른 측정값이다.

| 대표 입력 | 검출 프레임 / 전체 | 관절당 평균 거리 | 단일 점 최대 거리 |
| --- | ---: | ---: | ---: |
| GPJATK 홀드아웃 p2s1, c1 | 155/155 | 0.0385 mm | 0.560 mm |
| KOA-PD-NM 1편, 두 번 재실행 | 두 번 모두 180/256 | 0.0946–0.1091 mm | 1.931–1.933 mm |

GPJATK의 YOLO26s 박스·선택 ID도 기존 기록과 일치했다. 두 영상 처리 후 전용 NIM 컨테이너 상태는 `exited`였다.
