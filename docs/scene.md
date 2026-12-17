# D07 장면 구성표 — FishingBot primitive prototype

D07 · 장면 구성표 · 상태 작성 초안 · v0.1 · 작성일 2026-12-17

## 장면 구성표

| 항목 | 내용 |
| --- | --- |
| 장면 XML | [`scenes/fishingbot_primitive_prototype.xml`](../scenes/fishingbot_primitive_prototype.xml) — asset 원본을 바탕으로 한 독립 장면. D07 후방 카메라 추가는 로컬 모델·장면에만 반영 |
| 로봇 모델 | 기본 도형 기반 이동 로봇: 좌우 구동 바퀴 2개와 앞 캐스터 1개, 3축 팔, 양쪽 손가락 집게 |
| 기구 설계 모델 | [`models/fishingbot_arm_v1.xml`](../models/fishingbot_arm_v1.xml)과 [`models/fishingbot_arm_v2.xml`](../models/fishingbot_arm_v2.xml) — 전완 길이 비교 및 목표점 도달 확인 |
| 작업 물체 | 고양이 낚싯대 장난감 1세트: 손잡이 지름 3cm·길이 10cm, 막대 지름 8mm·길이 20cm, 줄 길이 20cm, 지름 5cm 공. 손잡이·막대 0.04kg, 줄·공 0.06kg |
| 고정물 | 바닥 평면과 방향광. 별도 선반·장애물은 없음 |
| 센서 | 본체 고정 전·후방 MuJoCo 원근 RGB 카메라 `front_camera`, `rear_camera`; MuJoCo Renderer로 얻는 가상 깊이; 물리 시뮬레이션 접촉 정보 |
| 기본 배치 | 장난감 몸체 초기 위치 (-0.95, 0, 0.25)m. 물리 진행 후 자세는 달라질 수 있음 |
| 무작위로 바꿀 값 | 픽업 데모의 `--random-toy-position`으로 장난감 위치를 반경 0.85~1.35m와 0~360° 범위에서 변경 |
| MuJoCo 렌더링 | ![FishingBot 로봇의 집게가 고양이 낚싯대 장난감 손잡이를 잡아 들어 올린 MuJoCo 장면](../scenes/fishingbot_primitive_prototype.png) |

렌더링 이미지는 복사한 XML로 YOLO 픽업 데모를 실행해 양쪽 집게가 손잡이를 잡고
장난감을 들어 올린 직후 캡처했다. MuJoCo 4.0.1 시뮬레이션에서 손잡이 높이는
0.015m에서 0.529m로 바뀌었고, 낚싯대 기울기는 58.8°였다.
이미지는 시뮬레이션 결과이며, 실물 로봇의 성능이나 인식 정확도를 보증하지 않는다.

## D07 구동·센서 설계 확인

D07 확인용 팔 토크 계산은 [`fishingbot_arm_v2.xml`](../models/fishingbot_arm_v2.xml)의
3축 팔과 0.100 kg 장난감 세트 하중을 기준으로 한다. v2 모델 및 독립 장면 XML에
본체 고정 후방 카메라를 추가해 전·후방 카메라 배치를 구성했다. 실제 제품이나
실물 구동기 사양을 확정한 것은 아니다.

![MuJoCo에서 전·후방 카메라로 각각 렌더링한 RGB 및 가상 깊이 확인 영상](../scenes/d07-sensor-view-check.png)

![팔 관절별 중력 토크 계산과 2배 설계 여유 제안](../scenes/d07-drive-torque-check.png)

MuJoCo Renderer의 RGB·깊이 출력과 정적 토크 표본화 확인 절차 및 한계는
[`scripts/check_drive_sensors.py`](../scripts/check_drive_sensors.py),
[구동 설계서](drive.md), [센서 설계서](sensors.md), [BOM 초안](bom.md)에 기록한다.
현재 XML 카메라는 70° 원근 카메라다. 요구사항의 180° 등거리 어안 재투영,
검출·깊이 정확도, 이동부 동역학 및 실제 센서 성능은 이 확인에서 검증하지 않았다.
그림의 전방·후방 영상은 각 카메라의 시야를 보기 위해 장난감 위치를 따로 바꾼 렌더링이며,
같은 순간에 두 카메라가 하나의 공통 장면을 관측한 결과는 아니다.

이 primitive 3축 팔·원근 카메라 장면은 별도
[장면 구성 초안](scene-configuration.md)의 TidyBot 기반 4축 팔·180° 어안 설계와
같은 모델 버전이 아니다. 팀이 기준 모델을 승인하기 전까지 양 문서의 모델 차이를
유지하며, 본 D07 토크·렌더 확인 결과를 다른 모델의 검증 근거로 전용하지 않는다.

## 확인 코드와 기대값

저장소 루트에서 아래 코드로 장난감에 속한 지오메트리 개수와 몸체 질량 합을 확인한다.

```python
import mujoco

model = mujoco.MjModel.from_xml_path(
    "scenes/fishingbot_primitive_prototype.xml"
)
toy = model.body("cat_fishing_toy_set").id
bodies = {toy}
for body in range(toy + 1, model.nbody):
    if int(model.body_parentid[body]) in bodies:
        bodies.add(body)
geoms = [
    model.geom(i).name
    for i in range(model.ngeom)
    if int(model.geom_bodyid[i]) in bodies
    and model.geom(i).name.startswith("toy_")
]
mass = float(model.body_mass[list(bodies)].sum())
print(len(geoms), round(mass, 3))
```

```text
5 0.1
```

지오메트리는 손잡이, 중앙 표식, 막대, 줄, 공이다. 표시용 중앙 표식은 질량에 포함되지 않는다.

## 로봇팔 기구 도달성 확인

[기구 설계서](mechanism.md)에 기록한 상부 접근점과 최종 파지점을 기준으로
전완 v1(0.100 m)과 v2(0.250 m)의 관절 제한 내 도달성을 확인한다.
이 검사는 정적 기구학 표본화이며, 실제 파지·하중·충돌 없는 경로의 검증과 구분한다.

![로봇팔 v1/v2의 작업공간과 접근·파지 목표점](../scenes/mechanism-reach-check.png)

저장소 루트에서 아래 명령으로 수치 결과와 그림을 다시 생성한다.

```powershell
python scripts\check_mechanism_reach.py
```

## 로봇팔 기구 설계서

관절 자유도·범위, 목표점 도출, v1에서 v2로의 수정 근거 및 검증 한계는
[기구 설계서](mechanism.md)를 참조한다.

## YOLO 시뮬레이션 확인

기존 픽업 데모와 학습된 `handle` 탐지 가중치로 MuJoCo 시뮬레이션을 실행했다.
데모 스크립트는 `assets/mujoco/fishingbot_primitive_prototype.xml`을 불러오며,
장면 폴더에 복사한 XML과 복사 시점의 SHA-256이 일치함을 확인했다. 이후 D07
카메라 추가는 독립된 `models/`·`scenes/` 복사본에만 적용했으며 asset 원본은 수정하지 않았다.

```powershell
python assets\mujoco\run_pickup_demo.py --yolo-weights assets\mujoco\runs\grasp_settled\weights\best.pt
```

실행 결과: YOLO가 손잡이를 탐지했고(신뢰도 0.670, 0.500), 양쪽 집게 접촉으로 파지를 확인했다.
이후 장난감을 약 58.8°로 들어 올리고, 파지를 유지한 채 좌우 흔들기 20.5°를 수행했다.
이 결과는 해당 시뮬레이션 실행의 성공이며, 실제 로봇의 성능이나 일반 환경에서의 성공을 보증하지 않는다.
