"""Show YOLO detections on the MuJoCo front-camera feed."""
import argparse
from pathlib import Path
import time

import cv2
import mujoco
from ultralytics import YOLO

SCRIPT_DIR = Path(__file__).resolve().parent
MODEL_PATH = SCRIPT_DIR / "fishingbot_primitive_prototype.xml"
DEFAULT_WEIGHTS = SCRIPT_DIR / "runs" / "grasp_settled" / "weights" / "best.pt"
CAMERA_NAME = "front_camera"
WINDOW_NAME = "MuJoCo front_camera - YOLO"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--weights",
        type=Path,
        default=DEFAULT_WEIGHTS,
        help="Trained YOLO weights",
    )
    parser.add_argument("--width", type=int, default=640, help="Camera image width")
    parser.add_argument("--height", type=int, default=480, help="Camera image height")
    parser.add_argument("--imgsz", type=int, default=320, help="YOLO inference size")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument(
        "--device",
        help="Inference device, such as 'cpu' or '0' (default: automatic)",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Stop after this many frames; 0 runs until q or Esc is pressed",
    )
    args = parser.parse_args()
    if args.width <= 0 or args.height <= 0 or args.imgsz <= 0:
        parser.error("--width, --height, and --imgsz must be positive")
    if not 0 <= args.conf <= 1:
        parser.error("--conf must be between 0 and 1")
    if args.max_frames < 0:
        parser.error("--max-frames cannot be negative")
    if not args.weights.is_file():
        parser.error(f"YOLO weights do not exist: {args.weights}")

    detector = YOLO(str(args.weights))
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    renderer = mujoco.Renderer(model, height=args.height, width=args.width)
    prediction_options = {
        "imgsz": args.imgsz,
        "conf": args.conf,
        "verbose": False,
    }
    if args.device is not None:
        prediction_options["device"] = args.device

    frame_count = 0
    previous_frame_time = time.perf_counter()
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    try:
        while args.max_frames == 0 or frame_count < args.max_frames:
            mujoco.mj_step(model, data)
            renderer.update_scene(data, camera=CAMERA_NAME)
            rgb_frame = renderer.render()
            bgr_frame = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2BGR)
            result = detector.predict(bgr_frame, **prediction_options)[0]
            display_frame = result.plot()

            now = time.perf_counter()
            fps = 1 / max(now - previous_frame_time, 1e-6)
            previous_frame_time = now
            status = f"FPS: {fps:.1f} | detections: {len(result.boxes)}"
            cv2.putText(
                display_frame,
                status,
                (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.imshow(WINDOW_NAME, display_frame)
            frame_count += 1
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
    finally:
        renderer.close()
        cv2.destroyAllWindows()

    print(f"Displayed {frame_count} MuJoCo camera frames.")


if __name__ == "__main__":
    main()
