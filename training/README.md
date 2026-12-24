# Push-T 추가학습

공개된 IMLE-VLA DROID 체크포인트를 UR5 Push-T 시연 47개로 추가학습한다. IMLE-VLA 저장소 코드는 고치지 않는다.

| 파일 | 하는 일 |
|---|---|
| `npz_to_lerobot.py` | 변환된 시연(`episode_XXXX.npz`)을 검사하고 학습용 LeRobot 데이터셋으로 바꾼다 |
| `pusht_config.py` | 학습 설정 (논문 DROID 설정을 기준으로 데이터·고정 범위·학습 길이만 바꿈) |
| `train_pusht.py` | 데이터 점검과 학습 실행 |
| `compare_checkpoints.py` | 저장된 모델의 예측을 시연과 비교 (도커 안에서 실행) |
| `predict_scenes.py` | 고른 시연의 모든 장면에서 예측을 저장 (도커 안에서 실행) |
| `run_pusht.sh` | 학습된 모델을 로봇에서 실행 (랩실 PC) |
| `docker/` | RTX 5090용 도커 이미지와 실행 스크립트 |

## 실행 순서 (랩실 PC, `imle-vla-droid` 환경)

세 파일은 `~/pusht_train`에 있다. **1~5번은 2026-12-23에 끝냈고**, 변환된 데이터는 `~/pusht_lerobot`에 있다.

```bash
cd ~/pusht_train
OPENPI=~/Documents/IMLE-VLA/openpi
CKPT=~/Documents/IMLE-VLA/lerobot/ckpt/droid/jax/57000
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1   # 랩실 PC에서 TITAN RTX만 쓰기
RUN="python train_pusht.py --openpi $OPENPI --ckpt $CKPT --data $HOME/pusht_lerobot"

# 1. 버전 확인: lerobot 0.3.3, jax 0.5.3 이어야 한다
pip list | grep -iE "^(lerobot|jax|jaxlib|pyarrow|numpy) "

# 2. 시연 검사만 (아무것도 쓰지 않음) → "47/47 episodes ok, 18686 steps" 가 나와야 한다
DEMOS=~/Documents/IMLE-VLA/lerobot/pusht_teleop/demos_pusht_droid
python npz_to_lerobot.py $DEMOS --out ~/pusht_lerobot --check-only

# 3. 변환
python npz_to_lerobot.py $DEMOS --out ~/pusht_lerobot

# 4. 학습에 들어가는 값 확인 (GPU 안 씀)
$RUN --check

# 5. 짧은 시험 학습: 30스텝, 배치 2. 다른 터미널에서 nvidia-smi 로 메모리를 본다
$RUN pusht_imle_smoke

# 6. 본 학습 (5090)
$RUN pusht_imle --exp-name first
```

## RTX 5090 서버에서 도커로 실행

`~/pusht` 아래에 `code/openpi`, `code/pusht_train`(이 폴더), `data/ur5_pusht`(3번의 결과), `ckpt/57000`을 둔다. `run.sh`가 이 폴더를 컨테이너의 `/work`로 연결한다.

```bash
docker build -t pusht:v1 docker/          # 처음 한 번
cd ~/pusht && mkdir -p checkpoints cache
nvidia-smi                                       # 빈 GPU 번호 확인
GPU=1 DETACH=1 NAME=pusht ./docker/run.sh python code/pusht_train/train_pusht.py \
    --openpi code/openpi --ckpt ckpt/57000 --data data pusht_imle --exp-name first
docker logs -f pusht                            # 진행 확인, 멈추기: docker stop pusht
```

`DETACH=1`이면 끝난 뒤 컨테이너와 함께 로그도 지워진다. 로그를 남기려면 `DETACH` 없이 `nohup ... > train.log 2>&1 < /dev/null &`로 실행한다.

### 처음 보는 시연으로 검증

`--hold-out`에 적은 시연은 학습에서 빠진다. 비교 코드에 같은 번호를 주면 빠진 시연과 학습한 시연을 따로 잰다.

```bash
GPU=1 NAME=pusht_val ./docker/run.sh python code/pusht_train/train_pusht.py --openpi code/openpi --ckpt ckpt/57000 \
    --data data --hold-out 28,29,35,49,55,58,59 pusht_imle --exp-name holdout7
GPU=1 PREALLOCATE=false NAME=pusht_val_cmp ./docker/run.sh python code/pusht_train/compare_checkpoints.py checkpoints/pusht_imle/holdout7/4999 28,29,35,49,55,58,59
```

순간별로 비교하고 영상으로 보려면, 두 모델의 예측을 저장한 뒤 [`analysis/scene_analysis.py`](../analysis/scene_analysis.py)에 넣는다.

```bash
GPU=1 PREALLOCATE=false NAME=pusht_scene ./docker/run.sh python code/pusht_train/predict_scenes.py checkpoints/pusht_imle/holdout7/4999 28,29,35,49,55,58,59 new.npz
GPU=1 PREALLOCATE=false NAME=pusht_scene ./docker/run.sh python code/pusht_train/predict_scenes.py ckpt/57000 28,29,35,49,55,58,59 old.npz
python analysis/scene_analysis.py --demos <원본 시연> --droid <변환된 시연> --new new.npz --old old.npz --csv scene_analysis.csv --video videos
```

## 참고

- 4번에서 `LOOK AT THIS` 가 붙은 줄이 있으면 학습하지 말고 원인부터 찾는다.
- 끊겼을 때 이어서: 6번 명령 끝에 `--resume`.
- 메모리가 부족하면: `--batch-size 8`처럼 줄인다. 설정값은 모두 명령줄에서 바꿀 수 있다.
- `numpy`가 2.x로 올라가거나 `pyarrow requires NumPy 2.0` 오류가 나면: `pip install "pyarrow<22" "numpy<2"`.
- 체크포인트는 `./checkpoints/pusht_imle/first/<스텝>/`에 1,000스텝마다 저장되고 모두 남는다. 하나에 약 9GB라서 5,000스텝이면 45GB쯤 쓴다.

## 학습된 모델을 로봇에서 실행

랩실 PC의 터미널에서 실행한다. `run_pusht.sh`가 카메라, 그리퍼, 옵션을 확인한 뒤 실행 코드를 부른다.

```bash
cd ~/pusht_train
./run_pusht.sh preview new        # 로봇에 연결하지 않고 카메라와 모델만 확인
./run_pusht.sh robot   new C01    # 추가학습 모델로 로봇 실행 (C01은 기록용 배치 번호)
./run_pusht.sh robot   old C01    # 학습 전 공개 모델로 같은 조건에서 실행
```

- **멈추기**: `Q`. 소프트웨어 정지이므로 비상정지 버튼에 항상 손이 닿게 한다. 모델은 작업이 끝났는지 판단하지 못하므로, T가 맞춰지면 사람이 `Q`로 멈춘다.
- **그리퍼는 닫고 시작한다.** 시연을 모두 닫고 찍었고, 열린 채로 시작하면 4999 모델의 그리퍼 출력이 0.4까지 흔들린다. 열려 있으면 스크립트가 물어보고 닫는다.
- **높이 제한은 60mm.** 닫힌 그리퍼는 TCP 약 53mm에서 책상에 닿는다. 실행 코드의 기본값 25mm를 쓰면 안 된다.
- **`--held-state-min 0`**: 시연에는 그리퍼 실측값(47개 모두 0.89)이 들어 있으므로 1.0으로 바꾸지 않는다.
- **카메라 위치**: USB를 다시 꽂으면 바뀐다. 스크립트가 시작할 때 사진을 띄우니 씬과 손목이 맞는지 본다. 바뀌었으면 `ls /dev/v4l/by-path`로 찾아 `SCENE=... WRIST=... ./run_pusht.sh ...`로 실행한다.
- T는 배치 목록 C에서 팔이 닿는 30개 위치에 놓는다. C06 C07 C08 C14 C22 C23 C24 C30 C31 C40은 뺀다.

## 설정에서 정한 것

| 항목 | 값 | 이유 |
|---|---|---|
| 모델, IMLE 후보 수, 행동 16스텝 | 논문과 동일 (k=2) | 실행 코드에서 그대로 불러오기 위해 |
| 시작 가중치 | 공개 IMLE-VLA DROID 57000 | 논문의 시작점(pi05_droid)보다 우리 로봇 실행 조건에 가깝다 |
| 행동 | 현재 관절 기준 변위, 그리퍼는 절대값 | 논문 DROID 설정과 동일. openpi의 `pi05_droid_finetune`은 관절 **속도**를 가정하므로 쓰면 안 된다 |
| 정규화 값 | 체크포인트에 든 값 그대로 | 다시 계산하면 모델이 배운 단위가 달라진다 |
| 고정(학습 안 함) | 언어 모델 + 이미지 인코더 | 논문은 언어 모델만 고정. 시연이 47개뿐이라 이미지 인코더도 고정했다 |
| 멈춘 프레임 | 뽑지 않음 | 논문 DROID 학습처럼, 다음 16스텝 동안 움직임이 없는 시점을 뺀다 |
| 이미지 증강 | openpi 기본값 | 학습 때 자동 적용: 씬 카메라는 자르기·회전·색, 손목 카메라는 색만 |
| 배치 16, 5,000스텝, 학습률 1.75e-5 → 1.75e-6 | 시작값 | 튜닝한 값이 아니다. 저장된 1,000스텝 단위 체크포인트를 로봇에서 비교해 고른다 |

## 확인한 것과 아직 아닌 것

노트북(CPU)에서 시뮬레이션 시연 2개(779스텝)로 확인했다. 버전은 저장소가 지정한 lerobot 0.3.3, jax 0.5.3이다.

- 변환 → 다시 읽기: 뽑아 본 10개 시점(에피소드 끝 포함)에서 이미지·상태·행동·문장이 논문 DROID 설정의 처리 결과와 차이 0으로 같다.
- 불량 데이터(속도로 저장된 행동, 관절 급변, 빈 화면, NaN, 다른 주기)는 변환 전에 걸러진다.
- 전체 모델 기준 학습되는 파라미터는 4.3억, 고정은 29.2억이다.
- **아주 작은 모델**로 학습 4스텝 → 저장 → 이어서 2스텝 → 실행 코드와 같은 방식으로 불러오기까지 됐다. 고정한 가중치는 바뀌지 않았다.

랩실 PC(TITAN RTX)에서 실제 시연과 실제 모델로 확인했다 (2026-12-23).

- 시연 47/47개 변환, 18,686스텝(멈춘 440스텝 제외하고 18,246스텝 학습). `--check`에서 범위를 크게 벗어난 값은 0.0%.
- 배치 2로 30스텝 학습과 저장 성공. GPU 메모리 최대 13.7GB, 스텝당 약 4.2초, 저장 한 번에 약 4분, 저장할 때 PC 메모리 약 21GB 사용.

RTX 5090(32GB) 도커 안에서 본 학습까지 끝냈다 (2026-12-23).

- 배치 16, 5,000스텝: 약 2시간 40분, 스텝당 약 1.85초, 모델이 쓰는 GPU 메모리 최대 17.4GB. 저장 한 번에 약 1분 20초, 8.8GB.
- 저장된 모델 5개를 로봇 실행 코드와 같은 방식으로 불러와 시연 200장면과 비교했다. 평균 관절 오차는 학습 전 0.063, 1,000스텝 0.026, 4,999스텝 0.015 rad (가만히 있을 때 0.035).
- 검증 학습(2026-12-24): 시연 7개(28 29 35 49 55 58 59)를 빼고 같은 설정으로 다시 학습했다. 처음 보는 7개에서 평균 관절 오차는 학습 전 0.058, 1,000스텝 0.031, 2,000스텝 0.029, 4,999스텝 0.028 rad (가만히 있을 때 0.037). 학습한 40개에서는 4,999스텝 0.014 rad. 2,000스텝부터는 거의 줄지 않는다.
- 순간별 분석(같은 7개, 2,742장면): 사람과 45° 이내로 가려 한 비율은 다가가기 82%, 밀기 62%, 자리 옮기기 65% (학습 전 21%, 14%, 11%).

아직 확인하지 않은 것:

- 추가학습이 Push-T 성공률을 올리는지. 학습 전 체크포인트의 성공률도 함께 재야 비교할 수 있다.
