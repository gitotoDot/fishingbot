# FishingBot 🐱🎣

구동 기능과 로봇팔을 활용해 고양이와 놀아주는 낚시 장난감 봇입니다.
구동부와 로봇팔을 연동해 낚시 장난감을 다양한 패턴으로 움직이며,
고양이의 호기심과 사냥 본능을 자극하는 것을 목표로 합니다.

## 개발 상태

초기 개발 단계입니다.
이번 검토 범위는 MuJoCo에서 지정 장난감의 탐색·인식·접근·파지·유지, 파지 후 이동과 장애물 회피입니다.
최신 설계 기준은 커스텀 3륜 본체·4축 로봇팔·평행 집게와 전후방 카메라 2대의 180° 어안 RGB·깊이 정보입니다.
형상·초기 배치와 로컬에서 확인한 장면은 [D07 장면 구성표](docs/scene-configuration.md)를 참고하세요.
이번 반영은 문서 개정이며, 장면·제어 코드의 변경은 별도로 반영합니다.

## 개발 계획

- 소프트웨어 요구사항 및 제어 구조 설계
- 구동부와 로봇팔의 동작 모델 정의
- 낚시 장난감의 움직임과 놀이 패턴 제어 로직 구현
- MuJoCo에서 구동부와 로봇팔을 연동한 시뮬레이션 환경 구성
- 시뮬레이션에서 움직임 패턴, 작동 범위 및 정지 동작 검증

## 프로젝트 문서

- [팀 차터](docs/charter.md)
- [산출물 등록부](docs/register.md)
- [문제 정의 (Problem Definition)](docs/problem.md)
- [요구사항 (Requirements)](docs/requirements.md)
- [기능 분해](docs/functions.md)
- [개념 설계](docs/concept.md)
- [시스템 설계](docs/system-architecture.md)
- [소프트웨어 구조서](docs/software.md)
- [개발 환경 명세](docs/env.md)
- [로봇 외형 및 내부 배치 기준안](docs/robot-concept.md)
- [D07 장면 구성](docs/scene-configuration.md)

안전 개념 문서는 개정 대기 중입니다.

## 원시 MuJoCo 시제품 동작

MuJoCo 4.0.1과 NumPy가 설치된 Python 환경에서 저장소 루트 기준으로 실행한다.

```powershell
python assets\mujoco\run_pickup_demo.py
python assets\mujoco\run_pickup_demo.py --view
```

시제품은 낚싯대의 시뮬레이션 좌표를 사용해 접근하고, 양쪽 집게 접촉을 확인한 뒤 파지 결합을 활성화한다.
낚싯대 축을 약 60도 들어 올리고 차체를 좌우로 두 번 흔든다. 카메라 인식 제어가 아니며,
반복 시험을 위해 낚싯대의 회전 감쇠와 파지 결합을 사용한다. 결과는 실제 파지나 안전성을 보증하지 않는다.
