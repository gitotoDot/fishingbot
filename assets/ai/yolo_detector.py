import numpy as np
from ultralytics import YOLO
import torch
import cv2
from typing import List, Dict

class YoloDetector:
    """
    YOLO 모델 기반 객체 감지 모듈의 계약(interface)을 구현합니다.
    ultralytics 라이브러리를 사용하여 실제 YOLOv8 추론을 수행합니다.
    """
    def __init__(self, model_path: str, confidence_threshold: float = 0.25, device: str = 'cpu'):
        """
        YOLO Detector를 초기화하고 모델을 로드합니다.

        Args:
            model_path: 훈련된 YOLO 모델 가중치 파일 경로 (예: 'yolov8n.pt').
            confidence_threshold: 감지를 보고할 최소 신뢰도 점수.
            device: 추론을 실행할 장치 ('cpu' 또는 'cuda').
        """
        self.confidence_threshold = confidence_threshold
        self.device = device
        self.model = None
        self._load_model(model_path)
        print(f"YOLO Detector initialized. Model loaded on {self.device} with confidence threshold {self.confidence_threshold}.")

    def _load_model(self, model_path: str):
        """
        YOLO 모델을 메모리에 한 번 로드합니다 (One-time heavy operation).
        """
        try:
            # YOLO(model_path)는 모델을 로드합니다.
            self.model = YOLO(model_path)

            # 장치 설정 (GPU 사용 가능 시 CUDA로, 아니면 CPU로)
            if torch.cuda.is_available() and self.device == 'cuda':
                self.model.to(self.device)
                print("CUDA available, model moved to GPU.")
            elif self.device == 'cpu':
                 print("Running inference on CPU.")
            else:
                 # Fallback to default if device specified incorrectly
                 print("Warning: CUDA requested but not available. Falling back to CPU.")
                 self.device = 'cpu'
                 self.model = YOLO(model_path) # Re-load if needed

        except Exception as e:
            print(f"CRITICAL ERROR: Failed to load YOLO model from {model_path}. Check path and dependencies. Error: {e}")
            raise RuntimeError(f"YOLO Model loading failed.")


    def detect(self, frame: np.ndarray) -> List[Dict]:
        """
        입력 프레임에서 객체를 감지하고 결과를 지정된 형식으로 반환합니다.

        Args:
            frame: MuJoCo에서 캡처된 이미지 프레임 (numpy array).

        Returns:
            감지된 객체 목록 (각 객체는 bbox, label, confidence를 포함하는 딕셔너리).
        """
        if self.model is None:
            raise RuntimeError("YOLO Model has not been initialized.")

        # OpenCV는 보통 BGR을 사용하므로, 모델이 RGB를 기대한다면 변환이 필요할 수 있습니다.
        # 이 단계에서는 모델이 어떤 색 공간을 기대하는지 확인해야 하지만,
        # ultralytics는 보통 입력 형태를 자동으로 처리하므로, 일단 원본 프레임을 사용합니다.

        try:
            # 1. 추론 실행: conf=를 사용하여 신뢰도 필터링을 수행합니다.
            results = self.model(frame, conf=self.confidence_threshold, verbose=False)
        except Exception as e:
            print(f"Inference error during YOLO prediction: {e}")
            return []

        detected_objects = []

        # 2. 결과 처리 및 형식 변환
        if results and len(results) > 0:
            # 일반적으로 하나의 프레임당 하나의 결과 객체만 반환됩니다.
            result = results[0]

            # boxes: [x1, y1, x2, y2] 형태의 경계 상자 (normalized or absolute, depends on model config)
            boxes = result.boxes.xyxy.cpu().numpy().astype(int)
            confidences = result.boxes.conf.cpu().numpy()
            class_ids = result.boxes.cls.cpu().numpy().astype(int)

            # 클래스 이름 맵핑
            class_names = result.names

            for i in range(len(boxes)):
                bbox = boxes[i].tolist()
                confidence = float(confidences[i])
                label = class_names[class_ids[i]]

                # SimulationEnv가 기대하는 최종 형식에 맞춤
                detected_objects.append({
                    "bbox": bbox,
                    "label": label,
                    "confidence": confidence
                })

        return detected_objects

# 예시: 실제 환경에서 모델을 테스트하기 위한 테스트 코드를 포함할 수 있습니다.
if __name__ == "__main__":
    # 테스트 실행을 위한 가짜 프레임 생성
    dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)

    # 실제 모델 경로와 가상의 설정값을 사용합니다.
    # 실제 환경에서는 이 경로가 유효해야 합니다.
    DUMMY_MODEL_PATH = "yolov8n.pt"

    try:
        detector = YoloDetector(
            model_path=DUMMY_MODEL_PATH,
            confidence_threshold=0.5,
            device='cpu' # 테스트 환경에서는 CPU를 지정하는 것이 안전합니다.
        )

        # 실제 추론 테스트
        print("\n--- Running Dummy Inference Test ---")
        detections = detector.detect(dummy_frame)

        if detections:
            print(f"✅ Test successful. Detected {len(detections)} objects:")
            for det in detections:
                print(f"  - Label: {det['label']}, Confidence: {det['confidence']:.2f}, BBOX: {det['bbox']}")
        else:
            print("✅ Test successful. No objects detected (expected for dummy frame).")

    except RuntimeError as e:
        print(f"\n❌ Test Failed: {e}")
        print("Please ensure dependencies (ultralytics, torch, opencv-python) are installed and the model_path is correct.")