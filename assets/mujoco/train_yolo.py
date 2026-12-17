"""Train a YOLO teaser detector using the generated MuJoCo dataset."""
import argparse
from pathlib import Path

from ultralytics import YOLO

SCRIPT_DIR = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=SCRIPT_DIR / "yolo_dataset" / "data.yaml",
        help="YOLO dataset configuration file",
    )
    parser.add_argument(
        "--model",
        default="yolo11n.pt",
        help="Ultralytics pretrained model or local model weights",
    )
    parser.add_argument("--epochs", type=int, default=100, help="Training epochs")
    parser.add_argument("--imgsz", type=int, default=640, help="Training image size")
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    parser.add_argument(
        "--project",
        type=Path,
        default=SCRIPT_DIR / "runs",
        help="Directory for training outputs",
    )
    parser.add_argument("--name", default="grasp_settled", help="Training run name")
    parser.add_argument(
        "--device",
        help="Training device, such as 'cpu', '0', or '0,1' (default: automatic)",
    )
    args = parser.parse_args()
    if args.epochs <= 0 or args.imgsz <= 0 or args.batch <= 0:
        parser.error("--epochs, --imgsz, and --batch must be positive")
    if not args.data.is_file():
        parser.error(f"Dataset config does not exist: {args.data}")

    model = YOLO(args.model)
    train_options = {
        "data": str(args.data.resolve()),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "project": str(args.project.resolve()),
        "name": args.name,
    }
    if args.device is not None:
        train_options["device"] = args.device

    model.train(**train_options)
    run_dir = Path(model.trainer.save_dir)
    best_weights = run_dir / "weights" / "best.pt"
    if not best_weights.is_file():
        raise FileNotFoundError(f"Training completed without best weights: {best_weights}")
    print(f"Best model weights: {best_weights.resolve()}")


if __name__ == "__main__":
    main()
