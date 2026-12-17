"""Measure static arm gravity torques and render front/rear RGB-depth examples."""
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "fishingbot_arm_v2.xml"
TORQUE_IMAGE = ROOT / "scenes" / "d07-drive-torque-check.png"
SENSOR_IMAGE = ROOT / "scenes" / "d07-sensor-view-check.png"
ARM_JOINTS = ("shoulder_joint", "elbow_joint")
ACTUATORS = {"shoulder_joint": "shoulder_motor", "elbow_joint": "elbow_motor"}
TOY_MASS_KG = 0.100
DESIGN_MARGIN = 2.0
SAMPLE_COUNTS = (221, 341)


def measure_torques():
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    joint_ids = [model.joint(name).id for name in ARM_JOINTS]
    qpos_addresses = np.array(
        [model.jnt_qposadr[joint_id] for joint_id in joint_ids], dtype=int
    )
    dof_addresses = np.array(
        [model.jnt_dofadr[joint_id] for joint_id in joint_ids], dtype=int
    )
    limits = model.jnt_range[joint_ids]
    angles = [
        np.linspace(low, high, count)
        for (low, high), count in zip(limits, SAMPLE_COUNTS)
    ]
    site_id = model.site("grasp_site").id
    site_body = int(model.site_bodyid[site_id])
    payload_force = np.array((0.0, 0.0, -TOY_MASS_KG * 9.81))
    no_payload_torque = np.zeros(3)
    payload_qfrc = np.zeros(model.nv)
    peaks = {
        name: {"model_Nm": 0.0, "loaded_Nm": 0.0, "angles_rad": (0.0, 0.0)}
        for name in ARM_JOINTS
    }

    for shoulder in angles[0]:
        for elbow in angles[1]:
            data.qpos[qpos_addresses] = (shoulder, elbow)
            mujoco.mj_forward(model, data)
            payload_qfrc.fill(0.0)
            mujoco.mj_applyFT(
                model,
                data,
                payload_force,
                no_payload_torque,
                data.site_xpos[site_id],
                site_body,
                payload_qfrc,
            )

            model_torque = np.abs(data.qfrc_bias[dof_addresses])
            loaded_torque = np.abs(
                data.qfrc_bias[dof_addresses] - payload_qfrc[dof_addresses]
            )
            for index, name in enumerate(ARM_JOINTS):
                result = peaks[name]
                result["model_Nm"] = max(result["model_Nm"], model_torque[index])
                if loaded_torque[index] > result["loaded_Nm"]:
                    result["loaded_Nm"] = float(loaded_torque[index])
                    result["angles_rad"] = (float(shoulder), float(elbow))

    for name in ARM_JOINTS:
        actuator_id = model.actuator(ACTUATORS[name]).id
        ctrl_max = float(np.max(np.abs(model.actuator_ctrlrange[actuator_id])))
        gear = float(abs(model.actuator_gear[actuator_id, 0]))
        peaks[name]["design_Nm"] = peaks[name]["loaded_Nm"] * DESIGN_MARGIN
        peaks[name]["model_actuator_cap_Nm"] = ctrl_max * gear

    return model, peaks


def render_torque_figure(peaks):
    image = Image.new("RGB", (1100, 520), (248, 249, 251))
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    draw.text(
        (36, 24),
        "FishingBot v2 static gravity torque sample | payload 0.100 kg | 2x design margin",
        fill=(25, 35, 45),
        font=font,
    )
    draw.rectangle((50, 58, 68, 74), fill=(47, 127, 193))
    draw.text((78, 60), "estimated output torque incl. payload x 2", fill=(55, 65, 75), font=font)
    draw.rectangle((380, 58, 398, 74), fill=(232, 153, 57))
    draw.text((408, 60), "MuJoCo motor control cap (not a hardware rating)", fill=(55, 65, 75), font=font)

    baseline = 410
    plot_top = 115
    plot_height = baseline - plot_top
    max_value = max(
        max(peaks[name]["design_Nm"], peaks[name]["model_actuator_cap_Nm"])
        for name in ARM_JOINTS
    ) * 1.18
    draw.line((90, baseline, 1010, baseline), fill=(130, 140, 150), width=2)
    for tick in range(0, int(max_value) + 1, 5):
        y = baseline - tick / max_value * plot_height
        draw.line((90, int(y), 1010, int(y)), fill=(225, 229, 233))
        draw.text((54, int(y) - 5), str(tick), fill=(90, 100, 110), font=font)
    draw.text((35, 92), "Nm", fill=(55, 65, 75), font=font)

    centers = {"shoulder_joint": 350, "elbow_joint": 750}
    for name in ARM_JOINTS:
        values = peaks[name]
        center = centers[name]
        for x, key, color in (
            (center - 55, "design_Nm", (47, 127, 193)),
            (center + 15, "model_actuator_cap_Nm", (232, 153, 57)),
        ):
            value = values[key]
            top = baseline - value / max_value * plot_height
            draw.rectangle((x, int(top), x + 48, baseline), fill=color)
            draw.text((x - 3, int(top) - 18), f"{value:.2f}", fill=(35, 45, 55), font=font)
        draw.text((center - 48, baseline + 18), name, fill=(35, 45, 55), font=font)
        draw.text(
            (center - 95, baseline + 42),
            f"sample peak: {values['loaded_Nm']:.2f} Nm; 2x={values['design_Nm']:.2f} Nm",
            fill=(70, 80, 90),
            font=font,
        )

    draw.text(
        (36, 490),
        "Static gravity only; no acceleration, friction, thermal limits, or hardware efficiency.",
        fill=(95, 70, 45),
        font=font,
    )
    image.save(TORQUE_IMAGE)


def render_sensor_figure(model):
    image = Image.new("RGB", (1040, 865), (248, 249, 251))
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    draw.text(
        (30, 20),
        "MuJoCo 4.0.1 front/rear perspective RGB and renderer depth examples",
        fill=(25, 35, 45),
        font=font,
    )

    toy_joint = model.joint("cat_fishing_toy_free").id
    toy_qpos = int(model.jnt_qposadr[toy_joint])
    rendered = {}
    depth_ranges = {}

    for camera, direction, x_position, y_position in (
        ("front_camera", "front", 0.85, 0.30),
        ("rear_camera", "rear", -0.85, 0.0),
    ):
        data = mujoco.MjData(model)
        mujoco.mj_resetData(model, data)
        data.qpos[toy_qpos : toy_qpos + 7] = (
            x_position,
            y_position,
            0.25,
            1.0,
            0.0,
            0.0,
            0.0,
        )
        mujoco.mj_forward(model, data)
        with mujoco.Renderer(model, height=240, width=320) as renderer:
            renderer.update_scene(data, camera=camera)
            rgb = renderer.render().copy()
            renderer.enable_depth_rendering()
            renderer.update_scene(data, camera=camera)
            depth = renderer.render().copy()

        valid = np.isfinite(depth) & (depth > 0)
        if not valid.any():
            raise RuntimeError(f"No valid depth pixels for {camera}")
        low, high = 0.0, 3.0
        normalized = np.clip((depth - low) / (high - low), 0.0, 1.0)
        depth_rgb = np.repeat((255 * (1.0 - normalized))[:, :, None], 3, axis=2).astype(np.uint8)
        rendered[f"{direction}_rgb"] = Image.fromarray(rgb)
        rendered[f"{direction}_depth"] = Image.fromarray(depth_rgb)
        depth_ranges[direction] = (float(low), float(high), int(valid.sum()))

    panels = (
        ("Front camera - RGB", "front_rgb", 30, 65),
        ("Front camera - depth visualization", "front_depth", 530, 65),
        ("Rear camera - RGB", "rear_rgb", 30, 445),
        ("Rear camera - depth visualization", "rear_depth", 530, 445),
    )
    for label, key, x, y in panels:
        draw.text((x, y), label, fill=(35, 45, 55), font=font)
        image.paste(rendered[key].resize((480, 360)), (x, y + 22))
    draw.text(
        (30, 840),
        "Target is offset from the arm centerline; depth is grayscale (near=white, 3m or farther=black), not a physical sensor.",
        fill=(95, 70, 45),
        font=font,
    )
    image.save(SENSOR_IMAGE)
    return depth_ranges


def main():
    model, peaks = measure_torques()
    if model.ncam != 2:
        raise RuntimeError(f"Expected front and rear cameras, found {model.ncam}")

    render_torque_figure(peaks)
    depth_ranges = render_sensor_figure(model)
    for name, result in peaks.items():
        print(
            f"{name}: model_gravity_peak={result['model_Nm']:.3f} Nm, "
            f"loaded_static_peak={result['loaded_Nm']:.3f} Nm, "
            f"2x_design={result['design_Nm']:.3f} Nm, "
            f"MuJoCo_motor_cap={result['model_actuator_cap_Nm']:.3f} Nm, "
            f"peak_sample_angles={result['angles_rad']}"
        )
    for direction, values in depth_ranges.items():
        print(
            f"{direction}: depth visualization window={values[0]:.1f}..{values[1]:.1f} m, "
            f"valid_pixels={values[2]}"
        )
    print(f"torque image: {TORQUE_IMAGE.relative_to(ROOT)}")
    print(f"sensor image: {SENSOR_IMAGE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
