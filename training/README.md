# Push-T 추가학습

공개된 IMLE-VLA DROID 체크포인트를 UR5 Push-T 시연 47개로 추가학습한다. IMLE-VLA 저장소 코드는 고치지 않는다.

| 파일 | 하는 일 |
|---|---|
| `npz_to_lerobot.py` | 변환된 시연(`episode_XXXX.npz`)을 검사하고 학습용 LeRobot 데이터셋으로 바꾼다 |
| `pusht_config.py` | 학습 설정 (논문 DROID 설정을 기준으로 데이터·고정 범위·학습 길이만 바꿈) |
| `train_pusht.py` | 데이터 점검과 학습 실행 |
| `compare_checkpoints.py` | 저장된 모델의 예측을 시연과 비교 (도커 안에서 실행) |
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

## 참고

- 4번에서 `LOOK AT THIS` 가 붙은 줄이 있으면 학습하지 말고 원인부터 찾는다.
- 끊겼을 때 이어서: 6번 명령 끝에 `--resume`.
- 메모리가 부족하면: `--batch-size 8`처럼 줄인다. 설정값은 모두 명령줄에서 바꿀 수 있다.
- `numpy`가 2.x로 올라가거나 `pyarrow requires NumPy 2.0` 오류가 나면: `pip install "pyarrow<22" "numpy<2"`.
- 체크포인트는 `./checkpoints/pusht_imle/first/<스텝>/`에 1,000스텝마다 저장되고 모두 남는다. 하나에 약 9GB라서 5,000스텝이면 45GB쯤 쓴다.

## 학습된 모델을 로봇에서 실행

모델 구조와 행동 정의가 논문 설정과 같아서, 기존 실행 코드에 체크포인트 경로와 문장만 바꿔 넣는다. 다른 옵션은 시연을 변환할 때와 같게 둔다.

```bash
python droid_ur5_confirm_each_step.py --checkpoint ~/pusht_train/checkpoints/pusht_imle/first/4999 \
    --prompt "Push the T-shaped block to the target." --held-state-min 0   # + 평소 쓰던 옵션
```

**`--held-state-min 0`을 꼭 붙인다.** 실행 코드는 물체를 잡았다고 판단하면 그리퍼 상태를 1.0으로 바꿔 넣는데, 시연에는 실측값(47개 모두 0.89)이 들어 있다. 이 옵션을 0으로 두면 바꾸지 않고 실측값을 그대로 넣는다.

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

아직 확인하지 않은 것:

- 학습에 쓰지 않은 시연에서의 오차. 위 값은 모두 학습에 쓴 시연으로 쟀다.
- 추가학습이 Push-T 성공률을 올리는지. 학습 전 체크포인트의 성공률도 함께 재야 비교할 수 있다.
