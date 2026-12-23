# 2. 시뮬레이션의 움직임을 UR5로 옮기기

[← 논문 공부](1-papers.md) · [다음: 실제 카메라로 집기 →](3-droid-on-ur5.md)

## UR5 기본기

정책을 실행하기 전에 로봇을 직접 다루는 방법부터 익혔습니다.

- Python으로 현재 관절각과 그리퍼 기준점(TCP)을 읽고, 원하는 자세로 이동
- 역기구학으로 "이동 → 하강 → 집기 → 상승"을 수행하는 고정 동작 작성
- ROS 2와 RViz를 연결해, 실제 팔을 손으로 움직이면 화면 속 모델과 좌표가 함께 바뀌는 것을 확인

| UR5와 Robotiq 그리퍼 | 실제 팔과 RViz 모델 |
|:---:|:---:|
| ![UR5와 그리퍼](images/ur5_gripper.jpg) | ![RViz에 표시된 UR5](images/ros2_rviz.jpg) |

TCP는 이후 모든 단계에서 **Franka와 UR5를 잇는 공통 기준**이 됐습니다. 관절 구조가 달라도 "그리퍼가 어디에 어떤 방향으로 있는가"는 서로 비교할 수 있기 때문입니다.

## 공개 모델을 시뮬레이션에서 실행

LIBERO 시뮬레이션에서 공개 모델을 추가학습 없이 실행했습니다.

| 작업 | 결과 |
|---|---|
| LIBERO Spatial 10개 작업, 각 1회 | 10회 모두 성공 |
| 접시를 스토브 앞으로 밀기, 1회 | 성공 (120스텝 기록) |

작업당 한 번씩 돌린 초기 확인이라, 논문의 평균 성공률과 비교할 수 있는 값은 아닙니다. 원본 값은 [`results/libero_eval.json`](../results/libero_eval.json)에 있습니다.

## 가상 Franka를 실제 UR5가 따라 하기

![시뮬레이션을 따라 움직이는 UR5](images/sim_follow.gif)

*화면 속 Franka의 동작을 뒤쪽의 실제 UR5와 그리퍼가 따라 합니다. (4배속)*

1. **저장 후 재생:** Franka의 TCP 경로를 CSV로 저장하고, UR5 역기구학으로 바꿔 재생했습니다.
2. **실시간 추종:** 시뮬레이션이 한 스텝 진행될 때마다 TCP와 그리퍼 명령을 바로 UR5에 보냈습니다.

여기서 Franka 기준의 출력을 TCP로 바꾸면 UR5에서도 실행할 수 있다는 것을 확인했습니다.

## 관련 코드

- [`run_plate_tcp.py`](../robot/run_plate_tcp.py): 시뮬레이션을 실행하며 TCP 기록
- [`ur5_fullscale_blended.py`](../robot/ur5_fullscale_blended.py): 저장한 경로를 이어진 동작으로 재생
- [`run_drawer_follow_live.py`](../robot/run_drawer_follow_live.py), [`ur5_drawer_follower.py`](../robot/ur5_drawer_follower.py): 실시간 추종
