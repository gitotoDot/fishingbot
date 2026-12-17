"""Locate the simulated teaser in the front camera image using MuJoCo segmentation."""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw

MODEL_PATH = Path(__file__).with_name("fishingbot_primitive_prototype.xml")
CAMERA_NAME = "front_camera"
TARGET_GEOMS = ("toy_handle", "toy_rod_shaft", "toy_line", "toy_teaser_ball")


def detect_target(model, segmentation):
    geom_ids = np.array([model.geom(name).id for name in TARGET_GEOMS])
    target_pixels = (
        (segmentation[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM))
        & np.isin(segmentation[..., 0], geom_ids)
    )
    rows, columns = np.nonzero(target_pixels)
    if len(columns) == 0:
        raise RuntimeError(
            f"No target pixels found in camera {CAMERA_NAME!r}; "
            "the teaser may be outside the camera view or occluded."
        )

    height, width = target_pixels.shape
    x_min, x_max = int(columns.min()), int(columns.max()) + 1
    y_min, y_max = int(rows.min()), int(rows.max()) + 1
    return {
        "bbox_xyxy": [x_min, y_min, x_max, y_max],
        "center_px": [(x_min + x_max) / 2, (y_min + y_max) / 2],
        "center_normalized": [
            (x_min + x_max) / (2 * width),
            (y_min + y_max) / (2 * height),
        ],
        "visible_pixels": int(len(columns)),
        "image_size": [width, height],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=int, default=640, help="Rendered image width")
    parser.add_argument("--height", type=int, default=480, help="Rendered image height")
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional path for an annotated camera image",
    )
    args = parser.parse_args()
    if args.width <= 0 or args.height <= 0:
        parser.error("--width and --height must be positive")

    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    renderer = mujoco.Renderer(model, height=args.height, width=args.width)
    try:
        renderer.update_scene(data, camera=CAMERA_NAME)
        renderer.enable_segmentation_rendering()
        segmentation = renderer.render()
        detection = detect_target(model, segmentation)

        if args.output is not None:
            renderer.disable_segmentation_rendering()
            renderer.update_scene(data, camera=CAMERA_NAME)
            image = Image.fromarray(renderer.render())
            draw = ImageDraw.Draw(image)
            x_min, y_min, x_max, y_max = detection["bbox_xyxy"]
            center_x, center_y = detection["center_px"]
            draw.rectangle((x_min, y_min, x_max - 1, y_max - 1), outline="red", width=2)
            draw.ellipse(
                (center_x - 4, center_y - 4, center_x + 4, center_y + 4),
                fill="red",
            )
            args.output.parent.mkdir(parents=True, exist_ok=True)
            image.save(args.output)
            detection["annotated_image"] = str(args.output.resolve())

        print(json.dumps(detection, indent=2))
    finally:
        renderer.close()


if __name__ == "__main__":
    main()
