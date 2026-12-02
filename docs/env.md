# FishingBot 개발 환경

## 1. 기준 및 현황

이 문서는 저장소의 설정 파일과 실행 절차에서 확인되는 환경을 정리한다.
팀 공통 개발 환경 중 설정 파일에 명시되지 않은 항목은 미확정으로 표시하며, 검증된 설치 조합으로 간주하지 않는다.

| 항목 | 현재 기준 | 상태·비고 |
| --- | --- | --- |
| 시뮬레이터 | MuJoCo `4.0.1` | [장면 구성 문서](scene-configuration.md)에 현재 XML 로드 확인으로 기록 |
| Python 패키지 | `mujoco==4.0.1`, `Pillow==13.0.0` | [requirements-sim.txt](../requirements-sim.txt)에 고정 |
| 수치 처리 | NumPy 사용 | 장면 생성·검사 코드에서 사용하나 버전은 고정되지 않음 |
| 운영체제 | Windows 개발 명령 예시 제공 | 팀원별 운영체제·버전 기준은 별도 합의 필요 |
| Python 버전 | 미기재 | 지원·검증 버전을 확정하고 환경별 실행 확인 필요 |
| 에디터·IDE | 미기재 | 특정 제품이나 설정을 필수로 지정하지 않음 |
| 소스 모델 | MuJoCo Menagerie의 Stanford TidyBot | 고정 revision과 파일 SHA-256을 `models/tidybot-source.json`에 기록 |
| 실제 장면 | `scenes/fishingbot.xml`, `scenes/tidybot_robot.xml` | 원본 모델을 가져온 뒤 `scripts/build_scene.py`로 생성 |

현재 저장소에는 장면 로드·정적 검사 도구가 있지만, 카메라 인식과 이동·팔 제어 기능을 완성한 실행 환경은 아니다.
환경 문서의 패키지 설치나 장면 검사가 전체 기능 구현을 뜻하지 않는다.

## 2. 설치 및 장면 생성

프로젝트 디렉터리(`fishingbot`)에서 PowerShell로 실행한다.

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements-sim.txt
.venv\Scripts\python.exe scripts\fetch_tidybot.py
.venv\Scripts\python.exe scripts\build_scene.py
```

`.venv`가 이미 있고 의존성이 설치되어 있으면 기존 환경을 재사용할 수 있다.
모델 가져오기 단계는 Menagerie의 기록된 revision에서 MJCF·메시·라이선스 파일을 내려받는다.
원본 자산은 Git 제외 대상이므로 새 환경에서 필요하다.

## 3. 실행 및 확인

```powershell
.venv\Scripts\python.exe scripts\scene.py
```

`scene.py`는 `home` 키프레임에서 초기화한 뒤 XML 로드, 장면 구성, 3초 물리 진행, 카메라 RGB·깊이 렌더링 등을 검사하고 결과를 `output/scene`에 기록한다.
대화형 뷰어 실행은 다음과 같다.

```powershell
.venv\Scripts\python.exe scripts\scene.py --view
```

이 검사는 장면 안정성·기하 구성 확인이다. 영상의 표식 가시성은 인식 정확도를, 접촉 센서는 파지 제어 성공을, 장면 안정성은 로봇의 실제 안전성을 각각 입증하지 않는다.
현재 미검증 항목은 [장면 구성 문서](scene-configuration.md)와 [요구사항](requirements.md)에 기록한다.

## 4. 버전 및 재현성 관리

- MuJoCo와 Pillow 버전은 `requirements-sim.txt`에서 관리한다.
- NumPy와 Python의 호환 버전은 현재 별도로 고정되어 있지 않다. 팀 실행 검증 후 필요한 경우 의존성 정책에 반영한다.
- Stanford TidyBot 원본 revision과 다운로드 파일 해시는 `models/tidybot-source.json`에서 확인한다.
- 시험 결과를 비교할 때는 장면 버전, 초기 조건, 설정값, 입력 출처와 난수 시드를 함께 기록한다.
- MuJoCo 네이티브 뷰어 사용 시 준비된 `home` 키프레임을 적용한다. 기본 영 관절 자세에서 재생한 결과는 문서화된 시작 조건과 같지 않다.
