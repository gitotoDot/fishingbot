# 산출물 등록부 — FishingBot

산출물 등록부 · 작성 이성용 · 검토 팀 전원 · 상태 검토용 초안 · v0.2 · 기준일 2026-12-17

저장소 주소: [https://github.com/gitotoDot/fishingbot](https://github.com/gitotoDot/fishingbot)

이 등록부는 1일차 자료의 D01–D08 산출물 체계를 기준으로 현재 저장소의 문서 상태를 관리한다.
작성자·검토자·상태·버전은 각 문서 머리말을 우선하며, 아직 정해지지 않은 담당자나 버전은 임의로 채우지 않는다.

## 단계별 산출물

| ID | 산출물 | 실무 명칭 | 스테이지 | 작성 | 검토 | 상태 | 버전 | 관련 요구사항 | 파일 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| D01 | 문제 정의서 | Problem Statement | 01 Discovery | 김성중 | 팀 전원 | 작성 | v3 | 사용자 문제·프로젝트 범위 | [problem.md](problem.md) |
| D02 | 팀 차터 | Project Charter | 01 Discovery | 김성중 | 팀 전원 | 작성 | v3 | 프로젝트 목표·범위·협업 기준 | [charter.md](charter.md) |
| D03 | 요구사항 명세서 | PRD / SRS | 02 Requirements | 김성중 | 팀 전원 | 작성 | v3 | VIS, SEQ, DR, AR, OBS, CTL, SIM | [requirements.md](requirements.md) |
| D04 | 요구사항 추적표·시험 시나리오 | Traceability Matrix / Test Scenarios | 02 Requirements | QA 역할(제안) | 개발·시뮬레이션 역할(제안) | 검토용 초안 | v0.2 | 요구사항·상태 전이별 시험 계획 | [requirements.md](requirements.md), [tests.md](tests.md) |
| D05 | 계획·WBS·위험 목록 | Project Plan / WBS / Risk Register | 02 Requirements | PM 역할(제안) | 팀 전원 | 검토용 초안 | v0.1 | 일정·작업·위험과 요구사항 추적 | [plan.md](plan.md), [wbs.md](wbs.md) |
| D06 | 시스템 구조·인터페이스 | System Architecture / ICD | 03 Design | 김성중 | 팀 전원 | 작성 | v5 | VIS, SEQ, DR, AR, OBS, CTL, SIM | [system-architecture.md](system-architecture.md) |
| D06 보충 | 소프트웨어 구조서 | Software Structure | 03 Design | 미기재 | 팀 전원 | 검토용 초안 | v0.2 | VIS, SEQ, DR, AR, OBS, CTL, SIM | [software.md](software.md) |
| D07 | 장면 구성표 | Simulation Scene / BOM 대응 | 03 Design | 김성중 | 팀 전원 | 수정 초안 | v0.12 | VIS, SEQ, DR, AR, OBS, SIM | [scene.md](scene.md) |
| D07 보충 | 구동·센서·BOM 초안 | Drive / Sensors / BOM | 03 Design | 미기재 | 팀 전원 | 검토용 초안 | v0.1 | DR, AR, VIS, OBS, SIM | [drive.md](drive.md), [sensors.md](sensors.md), [bom.md](bom.md) |
| D08 | 안전 개념·위험 평가 | Safety Concept / Risk Assessment | 03 Design | 미정 | 팀 전원 | 검토용 초안 | v0.1 | CTL, AR, OBS, SIM | [risk.md](risk.md) |
| D08 보충 | 동작 설계 | Behavior / State Machine | 03 Design | 미정 | 팀 전원 | 검토용 초안 | v0.1 | SEQ, DR, AR, OBS, CTL, SIM | [behavior.md](behavior.md) |

`D06 보충`은 소프트웨어 구조서가 시스템 설계서의 모듈·인터페이스 내용을 구체화하는 문서임을 나타낸다. 별도의 D 번호를 부여한 것이 아니다.

## 참고 문서

| 문서 | 역할 | 상태·버전 |
| --- | --- | --- |
| [functions.md](functions.md) | 기능 분해 및 요구사항 연결 | 작성 초안 · v7 |
| [concept.md](concept.md) | 개념 대안 비교 및 선택 근거 | 검토용 초안 · v5 |
| [robot-concept.md](robot-concept.md) | 로봇 외형·내부 배치 기준 | 콘셉트 채택 · v1 |
| [env.md](env.md) | 개발 환경·설치·실행 절차 | 작성 초안 · v0.1 |
| [scene.md](scene.md) | primitive prototype 장면·구동·센서 확인 | 작성 초안 · v0.1 |
| [behavior.md](behavior.md) | 상태·전이·시간 제한 및 예외 흐름 | 검토용 초안 · v0.1 |
| [tests.md](tests.md) | D04 시험 목록 v2: 단위·전이·통합·시스템·조건 시험 | 검토용 초안 · v0.2 |
| [wbs.md](wbs.md) | D05 상세 작업 분해와 개발 기준 후보·변경 절차 | 검토용 초안 · v0.1 |

## 갱신 기준

- 문서를 만들거나 개정할 때 파일 머리말과 이 등록부의 상태·버전을 함께 갱신한다.
- 상태는 `작성`, `검토`, `승인`, `미작성`으로 구분하고, 팀 검토 전에는 승인으로 표시하지 않는다.
- 새 산출물의 ID, 작성자, 검토자, 관련 요구사항은 팀에서 합의한 뒤 등록한다.
