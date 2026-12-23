#!/usr/bin/env bash
# Push-T를 UR5에서 실행한다 (랩실 PC의 터미널에서).
#
#   ./run_pusht.sh preview new        로봇에 연결하지 않고 카메라와 모델만 확인
#   ./run_pusht.sh robot   new C01    추가학습 모델(4999)로 로봇 실행, C01은 기록용 배치 번호
#   ./run_pusht.sh robot   old C01    학습 전 공개 모델로 같은 조건에서 실행
#
# 멈추기: Q (소프트웨어 정지). 위험하면 비상정지 버튼.
# 모델 자리에 체크포인트 폴더 경로를 직접 넣어도 된다. 로그는 실행 코드 폴더에 droid_pusht_*.log로 남는다.
set -eo pipefail

LEROBOT=${LEROBOT:-~/Documents/IMLE-VLA/lerobot}
NEW=${NEW:-~/pusht_train/checkpoints/pusht_imle_first/4999}
OLD=${OLD:-$LEROBOT/ckpt/droid/jax/57000}
# 카메라를 다시 꽂으면 바뀐다: ls /dev/v4l/by-path
SCENE=${SCENE:-/dev/v4l/by-path/pci-0000:0a:00.3-usb-0:2:1.0-video-index0}
WRIST=${WRIST:-/dev/v4l/by-path/pci-0000:05:00.1-usb-0:6.3:1.0-video-index0}
# 닫힌 그리퍼는 TCP 약 53 mm에서 책상에 닿는다. 시연도 60 mm 제한으로 찍었다. 실행 코드의 기본값 25 mm를 쓰면 안 된다.
MIN_Z=0.060

mode=$1; model=$2; layout=${3:-none}
case "$mode" in preview|robot) ;; *) sed -n '2,10p' "$0"; exit 1;; esac
case "$model" in
  new) ckpt=$NEW;; old) ckpt=$OLD;;
  */*) ckpt=$(realpath -m "$model"); model=$(basename "$ckpt");;
  *) sed -n '2,10p' "$0"; exit 1;;
esac
[ -d "$ckpt/params" ] || { echo "모델 폴더가 없어요: $ckpt"; exit 1; }
[ -t 0 ] || { echo "Q로 멈출 수 있도록 터미널에서 직접 실행하세요."; exit 1; }
for cam in "$SCENE" "$WRIST"; do
  [ -e "$cam" ] || { echo "카메라가 없어요: $cam"; echo "지금 연결된 카메라:"; ls /dev/v4l/by-path | grep -v usbv2 | grep index0
    echo "USB를 확인하고, 위치가 바뀌었으면 SCENE=/dev/v4l/by-path/... WRIST=/dev/v4l/by-path/... 를 명령 앞에 붙이세요."; exit 1; }
done

source ~/miniconda3/etc/profile.d/conda.sh
conda activate imle-vla-droid

# 1. 카메라 두 대를 한 장으로 찍어서 보여준다
shot=/tmp/pusht_cameras_$USER.jpg
python - "$SCENE" "$WRIST" "$shot" <<'P'
import sys, cv2, numpy as np
out = []
for name, dev in (('SCENE', sys.argv[1]), ('WRIST', sys.argv[2])):
    cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG')); cap.set(3, 640); cap.set(4, 480)
    frame = None
    for _ in range(25):
        ok, f = cap.read()
        frame = f if ok else frame
    cap.release()
    if frame is None:
        sys.exit(f'{name} 카메라에서 화면이 안 와요: {dev}')
    if frame.mean() < 15:
        print(f'주의: {name} 카메라 화면이 거의 까매요. 불이 켜져 있는지, 렌즈가 가려졌는지 보세요.')
    cv2.putText(frame, name, (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
    out.append(cv2.resize(frame, (640, 480)))
cv2.imwrite(sys.argv[3], np.hstack(out))
P
echo "카메라 사진: $shot"
[ -z "$DISPLAY" ] || xdg-open "$shot" >/dev/null 2>&1 &
read -rp "왼쪽이 씬 카메라, 오른쪽이 손목 카메라가 맞으면 Enter, 아니면 Ctrl+C > "

args=(--checkpoint "$ckpt" --exterior "$SCENE" --wrist "$WRIST" --prompt "Push the T-shaped block to the target."
      --held-state-min 0 --min-tcp-z $MIN_Z --grip-close-threshold 0.5 --sparse-waypoints --auto)

if [ "$mode" = robot ]; then
  # 2. 시연은 모두 그리퍼를 닫고 찍었다. 열려 있으면 닫고 시작한다.
  ip=${ROBOT_IP:-$(sed -nE "s/.*'--ip', default='([0-9.]+)'.*/\1/p" "$LEROBOT/droid_ur5_confirm_each_step.py")}
  PYTHONPATH=$LEROBOT python - "$ip" <<'P'
import sys, time
from robotiq_drawer_gripper import RobotiqDrawerGripper
g = RobotiqDrawerGripper(sys.argv[1])
closed = lambda: g.read_register('PRE') == 255 and g.read_register('POS') >= 200
try:
    g.check_ready()
    if not closed():
        with open('/dev/tty') as tty:
            print('그리퍼가 열려 있어요. 손과 물건을 치우고 Enter를 누르면 닫아요 > ', end='', flush=True); tty.readline()
        g.send_target(255, 0)
        end = time.time() + 6
        while not closed():
            if time.time() > end:
                sys.exit(f"그리퍼가 끝까지 닫히지 않았어요 (위치 {g.read_register('POS')}/255). 사이에 물건이 있는지 보세요.")
            time.sleep(.2)
    print(f"그리퍼 닫힘 확인 (위치 {g.read_register('POS')}/255)")
except (OSError, RuntimeError) as error:
    sys.exit(f'그리퍼에 연결할 수 없어요: {error}\n로봇 전원, 그리퍼 활성화, 네트워크를 확인하세요. 로봇은 움직이지 않았어요.')
P
  echo
  echo "모델: $model | 배치: $layout | 높이 제한: 60 mm"
  echo "Enter를 누르면 팔이 시작 자세로 이동하고, 모델을 불러온 뒤 바로 움직여요."
  read -rp "주변을 비우고 비상정지 버튼에 손이 닿으면 Enter, 아니면 Ctrl+C > "
  args+=(--ip "$ip" --execute)
fi
exec "$LEROBOT/run_droid_ur5.sh" "pusht_${mode}_${model}_${layout}" "${args[@]}"
