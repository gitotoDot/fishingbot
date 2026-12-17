# 개발 환경 명세 — FishingBot

개발 환경 명세 · 작성 김성중 · 검토 팀 전원 · 상태 작성 초안 · v0.1 · 기준일 2026-12-17

## 1. 목적과 범위

본 문서는 팀원이 FishingBot 저장소의 MuJoCo 시뮬레이션과 선택 기능을 준비·실행할 때 필요한
개발 환경, 설치 절차 및 확인된 버전을 기록한다. 현재 저장소의 의존성 파일과
[README 실행 안내](../README.md), [시뮬레이션 요구사항](requirements.md#7-시뮬레이션-및-검증-환경)을 근거로 한다.

표에 적힌 로컬 버전은 2026-12-17에 확인한 개발 머신의 값이다. 의존성 파일에 선언된 범위와
구분하며, 미확정된 버전은 팀 전체의 호환성 보증이나 시험 통과 기준으로 해석하지 않는다.
시뮬레이션의 실제 시험 범위와 한계는 [문제 정의서](problem.md#6-검증-한계)를 따른다.

## 2. 기준 환경과 버전 현황

| 항목 | 저장소 선언 | 2026-12-17 로컬 관측 | 상태·비고 |
| --- | --- | --- | --- |
| 운영체제 | 미지정 | Windows 11 | 저장소가 요구하는 최소·지원 OS 버전은 미정 |
| Python | 미지정 | 3.12.10 | 로컬 기준 버전이며 프로젝트의 공식 최소·최대 지원 범위는 미정 |
| MuJoCo | `mujoco==4.0.1` | 4.0.1 | `requirements-sim.txt`에서 고정 |
| Pillow | `Pillow==13.0.0` | 13.0.0 | `requirements-sim.txt`에서 고정 |
| NumPy | 직접 버전 선언 없음 | 2.5.5 | MuJoCo 의존성으로 설치된 로컬 버전 |
| Ultralytics | `ultralytics>=8.3,<9` | 8.4.229 | YOLO 선택 기능; `requirements-yolo.txt`에서 범위 선언 |
| OpenCV | 직접 버전 선언 없음 | `opencv-python` 5.1.0.95 | YOLO 또는 영상 도구의 간접 의존성으로 설치될 수 있음 |
| pytest | 선언 없음 | 설치되지 않음 | 저장소에 시험 의존성 명세가 없고 `tests/`에 시험 파일이 확인되지 않음 |

위의 로컬 버전 확인은 현재 Python 환경을 조회한 결과이며, 새 가상환경에 동일한 전이 의존성이
설치되거나 프로젝트 전체 시험을 통과했다는 뜻은 아니다.

## 3. 의존성 파일

| 파일 | 용도 | 선언 내용 |
| --- | --- | --- |
| `requirements-sim.txt` | 기본 MuJoCo 시뮬레이션 | MuJoCo 4.0.1, Pillow 13.0.0 |
| `requirements-yolo.txt` | YOLO·영상 처리 선택 기능 | `requirements-sim.txt` 포함, Ultralytics 8.3 이상 9 미만 |

NumPy·OpenCV 및 시험 도구의 직접 버전은 현재 프로젝트 의존성 파일에서 고정하지 않는다.
새 팀원 환경에서 완전히 동일한 설치를 보장하려면 Python 버전과 전이·개발 의존성을 별도 합의해
명세 파일에 반영해야 한다.

## 4. Windows PowerShell 설치

저장소 루트에서 프로젝트별 가상환경을 만들고 기본 시뮬레이션 의존성을 설치한다.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-sim.txt
```

YOLO 기반 영상 처리 기능이 필요한 경우 선택 의존성을 추가 설치한다.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-yolo.txt
```

현재 `requirements-yolo.txt`는 `ultralytics` 버전 범위를 지정하지만, 사전학습 가중치·학습 데이터와
실험 결과의 준비 방법까지 고정하지 않는다. 해당 파일과 데이터는 각 실험 절차에 따로 기록한다.

## 5. 실행 방법

README에 안내된 원시 MuJoCo 픽업 데모는 저장소 루트에서 실행한다.

```powershell
.\.venv\Scripts\python.exe assets\mujoco\run_pickup_demo.py
```

대화형 시뮬레이터 화면을 열려면 다음과 같이 실행한다.

```powershell
.\.venv\Scripts\python.exe assets\mujoco\run_pickup_demo.py --view
```

이 데모는 현재 시뮬레이터의 대상 좌표를 사용하며 카메라 기반 인식·접근 통합 제어의 검증 결과가 아니다.
화면 표시 옵션은 그래픽 화면을 사용할 수 있는 데스크톱 세션에서 실행한다.

## 6. 시험·재현성 상태와 미확정 항목

- 현재 저장소에는 `pytest` 의존성 파일과 `tests/` 내 시험 파일이 확인되지 않았다. 시험 도구와 시험 실행 방법은 팀에서 확정해야 한다.
- 운영체제 지원 범위, Python 버전 범위, NumPy·OpenCV·전이 의존성의 잠금 방식은 미정이다.
- YOLO 가중치·데이터·난수 시드·모델 파일 해시와 실행 결과는 시험별 기록에 남긴다. 같은 이름의 파일이 같거나 재현 가능한 버전임을 보장하지 않는다.
- 팀원이 재실행할 때 Python 및 주요 패키지 버전, 저장소 커밋 또는 소스 버전, 실행 명령과 설정, 모델·데이터 식별자, 난수 시드를 기록한다.
- 환경 버전이 명세 범위 밖이거나 실행 중 물리 경고·오류가 발생하면 결과를 정상 통과 근거로 사용하지 않는다.

따라서 이 문서는 현재 설치 가능한 환경과 실행 절차의 초안이며, 요구사항 SIM-09의 재현성 검증은
팀 표준 버전과 시험 기록 형식을 확정한 뒤 수행한다.

## 7. 관련 문서

- [요구사항 명세서](requirements.md): SIM-01, SIM-08, SIM-09 및 환경 확정 항목
- [기능 분해](functions.md): 시뮬레이션 실행·시험 기록 기능
- [시스템 설계서](system-architecture.md): 시뮬레이션 모듈과 시험 결과 기록
- [산출물 등록부](register.md): 문서 상태 및 버전
