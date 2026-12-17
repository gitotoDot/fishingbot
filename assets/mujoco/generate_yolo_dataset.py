"""Generate YOLO detection images and labels from the MuJoCo prototype."""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

import run_pickup_demo

MODEL_PATH = Path(__file__).with_name("fishingbot_primitive_prototype.xml")
CAMERA_NAME = "front_camera"
TARGET_GEOMS = ("toy_handle", "toy_rod_shaft", "toy_line", "toy_teaser_ball")
HANDLE_GEOMS = ("toy_handle",)
MIN_VISIBLE_PIXELS = 5
SETTLE_DURATION = 3.0


def geometry_mask(model, segmentation, geom_names):
    geom_ids = np.array([model.geom(name).id for name in geom_names])
    return (
        (segmentation[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM))
        & np.isin(segmentation[..., 0], geom_ids)
    )


def bbox_from_mask(mask, width, height):
    rows, columns = np.nonzero(mask)
    if len(columns) < MIN_VISIBLE_PIXELS:
        return None
    x_min, x_max = int(columns.min()), int(columns.max()) + 1
    y_min, y_max = int(rows.min()), int(rows.max()) + 1
    return (
        (x_min + x_max) / (2 * width),
        (y_min + y_max) / (2 * height),
        (x_max - x_min) / width,
        (y_max - y_min) / height,
    )


def randomize_scene(model, data, rng):
    base_joint = model.joint("base_free").id
    base_qpos = model.jnt_qposadr[base_joint]
    toy_joint = model.joint("cat_fishing_toy_free").id
    toy_qpos = model.jnt_qposadr[toy_joint]
    arm_qpos, arm_dofs, _ = run_pickup_demo.joint_addresses(
        model, run_pickup_demo.ARM_JOINTS
    )

    base_yaw = rng.uniform(-0.35, 0.35)
    data.qpos[base_qpos:base_qpos + 7] = (
        rng.uniform(-0.1, 0.1),
        rng.uniform(-0.1, 0.1),
        0.15,
        np.cos(base_yaw / 2),
        0,
        0,
        np.sin(base_yaw / 2),
    )

    distance = rng.uniform(0.65, 1.35)
    lateral = rng.uniform(-0.45, 0.45)
    forward = np.array([np.cos(base_yaw), np.sin(base_yaw)])
    side = np.array([-np.sin(base_yaw), np.cos(base_yaw)])
    position = data.qpos[base_qpos:base_qpos + 2] + distance * forward + lateral * side
    toy_yaw = rng.uniform(-np.pi, np.pi)
    data.qpos[toy_qpos:toy_qpos + 7] = (
        position[0],
        position[1],
        rng.uniform(0.24, 0.34),
        np.cos(toy_yaw / 2),
        0,
        0,
        np.sin(toy_yaw / 2),
    )
    data.qvel[:] = 0
    data.ctrl[:] = 0
    data.qpos[arm_qpos] = 0
    mujoco.mj_forward(model, data)
    for _ in range(round(SETTLE_DURATION / model.opt.timestep)):
        run_pickup_demo.set_arm_control(model, data, np.zeros(3))
        mujoco.mj_step(model, data)

    data.qpos[arm_qpos] = run_pickup_demo.TRAVEL_POSE
    data.qvel[arm_dofs] = 0
    run_pickup_demo.set_arm_control(model, data, run_pickup_demo.TRAVEL_POSE)
    mujoco.mj_forward(model, data)


def render_visible_sample(model, data, renderer, rng, width, height):
    for _ in range(50):
        randomize_scene(model, data, rng)
        renderer.enable_segmentation_rendering()
        try:
            renderer.update_scene(data, camera=CAMERA_NAME)
            segmentation = renderer.render()
        finally:
            renderer.disable_segmentation_rendering()

        teaser_bbox = bbox_from_mask(
            geometry_mask(model, segmentation, TARGET_GEOMS), width, height
        )
        handle_bbox = bbox_from_mask(
            geometry_mask(model, segmentation, HANDLE_GEOMS), width, height
        )
        if teaser_bbox is None or handle_bbox is None:
            continue

        renderer.update_scene(data, camera=CAMERA_NAME)
        image = renderer.render()
        return image, ((0, teaser_bbox), (1, handle_bbox))
    raise RuntimeError(
        "Could not place the teaser visibly in front_camera after 50 attempts. "
        "Check the camera and target geometry in the model."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=200, help="Number of images")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).with_name("yolo_dataset"),
        help="Dataset output directory",
    )
    parser.add_argument("--width", type=int, default=640, help="Image width")
    parser.add_argument("--height", type=int, default=480, help="Image height")
    args = parser.parse_args()
    if args.samples < 2 or args.width <= 0 or args.height <= 0:
        parser.error(
            "--samples must be at least 2; --width and --height must be positive"
        )

    output_dir = args.output_dir.resolve()
    rng = np.random.default_rng(args.seed)
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    toy_free_dof = model.jnt_dofadr[model.joint("cat_fishing_toy_free").id]
    model.dof_damping[toy_free_dof + 3:toy_free_dof + 6] = (
        run_pickup_demo.TOY_ROTATIONAL_DAMPING
    )
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height=args.height, width=args.width)

    try:
        for index in range(args.samples):
            image, labels = render_visible_sample(
                model, data, renderer, rng, args.width, args.height
            )
            split = "val" if index % 5 == 0 else "train"
            stem = f"teaser_{index:05d}"
            image_path = output_dir / "images" / split / f"{stem}.jpg"
            label_path = output_dir / "labels" / split / f"{stem}.txt"
            image_path.parent.mkdir(parents=True, exist_ok=True)
            label_path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(image).save(image_path, quality=95)
            label_lines = [
                f"{class_id} " + " ".join(f"{value:.6f}" for value in bbox)
                for class_id, bbox in labels
            ]
            label_path.write_text("\n".join(label_lines) + "\n", encoding="utf-8")
    finally:
        renderer.close()

    (output_dir / "data.yaml").write_text(
        f"path: {json.dumps(str(output_dir))}\n"
        "train: images/train\n"
        "val: images/val\n"
        "names:\n"
        "  0: teaser\n"
        "  1: handle\n",
        encoding="utf-8",
    )
    print(f"Generated {args.samples} images and YOLO labels in: {output_dir}")
    print(f"Dataset config: {output_dir / 'data.yaml'}")


if __name__ == "__main__":
    main()
