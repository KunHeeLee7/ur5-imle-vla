# 1. 논문 공부

[← 처음으로](../README.md) · [다음: 시뮬레이션 따라 하기 →](2-simulation-to-ur5.md)

## 출발점이 된 질문

T자 블록을 목표로 밀 때는 왼쪽으로 돌아가도, 오른쪽으로 돌아가도 정답입니다. 그런데 행동 하나만 예측하는 모델은 두 정답의 평균인 가운데로 가서 실패할 수 있습니다. **여러 정답을 뭉개지 않으면서 빠르게 행동을 만드는 방법**이 논문을 읽는 기준이 됐습니다.

## 읽은 순서와 이어진 점

| 논문 | 핵심 | 이 연구에 준 영향 |
|---|---|---|
| Diffusion Policy (RSS 2023) | 노이즈를 여러 번 걷어내며 행동을 생성. 다양하지만 느림 | 비교 기준 |
| IMLE Policy (RSS 2025) · 발표 | 후보를 여러 개 만들고 시범과 가장 가까운 것만 학습. 한 번의 계산으로 생성 | 핵심 원리. 실제 Push-T를 시범 17~35개로 학습한 점을 참고 |
| RS-IMLE (ECCV 2024) · 발표 | 이미 충분히 가까운 후보를 빼서, 학습되지 않은 빈 영역을 줄임 | 후보 수와 기준값의 의미 이해 |
| A Survey of Robotic Manipulation (2026) · 발표 | 로봇마다 구조가 달라 정책을 옮기기 어려움 | Franka 정책을 UR5로 옮기는 문제의식 |
| Robomimic (CoRL 2021) · 발표 | 시범 품질, 손목 카메라, 모델 선택이 성공률을 크게 바꿈. 검증 오차가 가장 낮은 모델이 가장 잘하는 모델은 아니었음 | 시연 수집과 검토 기준, 로봇 평가의 필요성 |
| IMLE-VLA (2026) · 최종 발표 | 사전학습 모델 π0.5의 행동 부분을 IMLE로 학습해 15 Hz에서 55 Hz로 빨라짐 | 실제로 실행하고 추가학습한 모델 |

## 배운 점

- 하나의 아이디어(IMLE)가 이미지 생성, 로봇 정책, 대형 모델로 옮겨 가며 새 논문이 되는 흐름을 따라가 봤습니다.
- 후보 수는 많을수록 좋은 것이 아니었습니다. RS-IMLE를 발표하며 누적분포함수로 직접 계산해 본 내용이 IMLE-VLA의 실험(후보 1개 93.0%, 2개 98.0%, 5개 97.6%)에서도 비슷하게 나타났습니다.
- 논문의 속도와 성공률은 정해진 장비와 환경에서 잰 값입니다. 실제 로봇에서는 다른 요소가 더 크게 작용한다는 것을 [3단계](3-droid-on-ur5.md)에서 확인했습니다.

## 참고문헌

1. C. Chi et al., "Diffusion Policy: Visuomotor Policy Learning via Action Diffusion," RSS 2023.
2. K. Rana et al., "IMLE Policy: Fast and Sample Efficient Visuomotor Policy Learning via Implicit Maximum Likelihood Estimation," RSS 2025.
3. C. Vashist, S. Peng, K. Li, "Rejection Sampling IMLE: Designing Priors for Better Few-Shot Image Synthesis," ECCV 2024.
4. Peng et al., "A Survey of Robotic Manipulation: From Bottom-Up Approaches to End-to-End Paradigms with LLMs," Neurocomputing, 2026.
5. A. Mandlekar et al., "What Matters in Learning from Offline Human Demonstrations for Robot Manipulation," CoRL 2021.
6. K. Hosseinkhani et al., "IMLE-VLA: Fast Single-Step Action Generation for Vision-Language-Action Policies," 2026.
