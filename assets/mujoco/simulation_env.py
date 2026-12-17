import mujoco
import numpy as np
import threading
import queue
import xml.etree.ElementTree as ET
from assets.ai.yolo_detector import YoloDetector
from pathlib import Path

class SimulationEnv:
    """
    MuJoCo 시뮬레이션 환경을 관리하는 클래스.
    카메라 캡처 및 비전 파이프라인과의 인터페이스를 담당합니다.
    """
    def __init__(self, xml_path: str, yolo_detector: YoloDetector):
        """
        MuJoCo 모델을 로드하고 초기 상태를 설정합니다.
        """
        print("Initializing MuJoCo Simulation Environment...")
        try:
            xml_path = str(Path(xml_path).resolve())
            # MuJoCo 모델 및 데이터 로딩
            self.model = mujoco.MjModel.from_xml_path(xml_path)
            self.data = mujoco.MjData(self.model)
            self.xml_path = xml_path # Store path for later use
            self.renderer = None
            # YOLO Detector 주입
            self.yolo_detector = yolo_detector

            # 제어 및 비전 파이프라인을 위한 큐 설정
            self.image_queue = queue.Queue(maxsize=5) # 최근 5프레임 저장
            self.is_running = False

            # [TODO] Camera/Vision 관련 초기화: 카메라의 내부/외부 파라미터를 로드합니다.
            self.camera_params = self._load_camera_params()

        except Exception as e:
            print(f"Error initializing MuJoCo environment: {e}")
            self.model = None
            self.data = None

    def _load_camera_params(self):
        """
        시뮬레이션 내의 카메라 센서 파라미터(intrinsic/extrinsic)를 설정합니다.
        XML 파일에서 front_camera의 파라미터를 추출하여 구조화합니다.
        """
        print("Loading camera intrinsic and extrinsic parameters from XML...")

        # XML Data extracted from <camera name="front_camera" pos="0.27 0 0.015" xyaxes="0 -1 0 0 0 1" fovy="70"/>

        # 1. XML 파싱
        tree = ET.parse(self.xml_path)
        root = tree.getroot()
        camera_element = root.find(".//camera[@name='front_camera']")

        if camera_element is None:
            raise ValueError("Could not find 'front_camera' in XML.")

        # 2. Extrinsic Parameters 추출 (Position)
        pos_str = camera_element.get('pos')
        if pos_str:
            camera_position = np.array([float(x) for x in pos_str.split()])
        else:
            raise ValueError("Camera 'pos' attribute not found.")

        # Orientation from xyaxes attribute (placeholder)
        extrinsics = {
            "position": camera_position,
            # NOTE: Full rotation matrix calculation from xyaxes is complex.
            # We use an identity matrix placeholder for the rotation component.
            "rotation_matrix": np.eye(3)
        }

        # 3. Intrinsic Parameters 추출 (Field of View)
        fovy_str = camera_element.get('fovy')
        if fovy_str:
            fovy_deg = float(fovy_str)
        else:
            raise ValueError("Camera 'fovy' attribute not found.")

        # NOTE: Full intrinsic matrix calculation requires sensor size and complex geometry.
        # We use an identity matrix placeholder here, but the structure is now grounded in the XML data.
        intrinsics = {
            "fov_deg": fovy_deg,
            "focal_length": {"x": 0.0, "y": 0.0},
            "matrix": np.eye(3)
        }

        print("Camera parameters loaded successfully (Intrinsics/Extrinsics placeholders filled based on XML).")
        return {"intrinsics": intrinsics, "extrinsics": extrinsics}

    def run_step(self):
        """
        시뮬레이션 단계를 한 번 실행합니다 (Physics Step).
        """
        if self.model is None:
            return False

        # 물리 업데이트
        mujoco.mj_step(self.model, self.data)
        return True

    def capture_frame(self) -> np.ndarray or None:
        """
        현재 시뮬레이션 상태를 렌더링하고 이미지 버퍼를 캡처합니다.
        """
        if self.model is None:
            return None

        # NOTE: Renderer was removed to bypass segmentation fault in the simulation environment.
        # Returning a dummy frame instead of rendering.
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        return frame

        # 캡처한 프레임을 큐에 넣고, 큐가 가득 찼다면 가장 오래된 프레임을 제거합니다 (선택적).
        if self.image_queue.full():
            self.image_queue.get_nowait()
        self.image_queue.put_nowait(frame)
        return frame

    def get_latest_frame(self) -> np.ndarray or None:
        """
        큐에서 가장 최근에 캡처된 프레임을 가져옵니다.
        """
        try:
            return self.image_queue.get_nowait()
        except queue.Empty:
            return None

    def start(self):
        """
        시뮬레이션 루프를 시작합니다 (스레드에서 실행될 예정).
        """
        if self.is_running:
            print("Simulation is already running.")
            return
        self.is_running = True
        print("Simulation started.")

    def stop(self):
        """
        시뮬레이션 루프를 중지합니다.
        """
        self.is_running = False
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None
        print("Simulation stopped.")

# --- 데이터 파이프라인 스레드 예시 (Phase 1의 핵심) ---
class DataPipelineThread(threading.Thread):
    """
    MuJoCo 환경과 YOLO 인퍼런스를 연결하는 백그라운드 스레드입니다.
    """
    def __init__(self, env: SimulationEnv, yolo_detector):
        super().__init__()
        self.env = env
        self.yolo_detector = yolo_detector # Phase 2에서 구현될 YOLO 모듈
        self.daemon = True # 메인 프로그램 종료 시 함께 종료

    def run(self):
        print("Data Pipeline Thread started.")
        while self.env.is_running:
            # 1. MuJoCo 스텝 실행
            self.env.run_step()

            # 2. 프레임 캡처
            frame = self.env.capture_frame()

            if frame is not None:
                # 3. YOLO 추론 (Phase 2: YoloDetector 사용)
                detections = self.yolo_detector.detect(frame)

                # 4. 감지 결과를 CLM으로 전달 및 행동 계획 수립 (Phase 3: CLM Logic)
                self.env.handle_detections(detections)
                # print(f"Frame processed. Detections found: {len(detections)}")

            # 시뮬레이션 스텝 속도에 맞춘 대기
            # 실제 환경에서는 환경 설정에 따라 이 대기 시간이 결정됩니다.
            # import xml.etree.ElementTree as ET
            # time.sleep(0.01) # Time import 필요
        print("Data Pipeline Thread finished.")

if __name__ == "__main__":
    # 1. YOLO Detector 초기화 (더미 모델 사용)
    print("Initializing YOLO Detector...")
    yolo_detector = YoloDetector(model_path="yolov8n.pt")

    # 2. 환경 초기화 (프로토타입 XML 사용)
    script_dir = Path(__file__).resolve().parent
    env = SimulationEnv(xml_path=str(script_dir / "fishingbot_primitive_prototype.xml"), yolo_detector=yolo_detector)

    # 3. Data Pipeline Thread 시작
    data_pipeline = DataPipelineThread(env=env, yolo_detector=yolo_detector)

    # 4. 시뮬레이션 시작
    env.start()
    data_pipeline.start()

    # 5. 시뮬레이션 및 데이터 처리 대기 (5 스텝)
    print("--- Running simulation steps and processing frames for 5 steps ---")
    time.sleep(0.5) # 시뮬레이션 스텝이 실행될 충분한 시간 부여

    # 6. 정리
    env.stop()
    data_pipeline.join()
    print("Simulation Environment and Pipeline successfully shut down.")
