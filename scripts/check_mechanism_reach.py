"""Measure the FishingBot arm's kinematic reach and render a comparison image."""
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
MODEL_PATHS = {
    "v1": ROOT / "models" / "fishingbot_arm_v1.xml",
    "v2": ROOT / "models" / "fishingbot_arm_v2.xml",
}
OUTPUT_PATH = ROOT / "scenes" / "mechanism-reach-check.png"
JOINT_NAMES = ("shoulder_joint", "elbow_joint", "wrist_roll_joint")
SAMPLE_COUNTS = (221, 341)
POSITION_TOLERANCE_M = 0.004


def evaluate_model(path: Path) -> dict:
    model = mujoco.MjModel.from_xml_path(str(path))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    toy_qpos = int(model.jnt_qposadr[model.joint("cat_fishing_toy_free").id])
    data.qpos[toy_qpos : toy_qpos + 7] = (0.45, 0.0, 0.015, 1.0, 0.0, 0.0, 0.0)
    mujoco.mj_forward(model, data)

    handle_center = data.geom_xpos[model.geom("toy_handle").id].copy()
    shoulder_origin = data.xpos[model.body("upper_arm").id].copy()
    targets_world = {
        "approach": handle_center + np.array((0.0, 0.0, 0.155)),
        "grasp": handle_center + np.array((0.0, 0.0, 0.070)),
    }
    targets_local = {
        name: target - shoulder_origin for name, target in targets_world.items()
    }

    joint_ids = [model.joint(name).id for name in JOINT_NAMES]
    qpos_addresses = np.array(
        [model.jnt_qposadr[joint_id] for joint_id in joint_ids], dtype=int
    )
    limits = model.jnt_range[joint_ids]
    shoulder_angles = np.linspace(
        limits[0, 0], limits[0, 1], SAMPLE_COUNTS[0]
    )
    elbow_angles = np.linspace(limits[1, 0], limits[1, 1], SAMPLE_COUNTS[1])
    site_id = model.site("grasp_site").id

    workspace = []
    best = {
        name: {"error": float("inf"), "site": None}
        for name in targets_local
    }
    for shoulder_angle in shoulder_angles:
        for elbow_angle in elbow_angles:
            data.qpos[qpos_addresses] = (shoulder_angle, elbow_angle, 0.0)
            mujoco.mj_forward(model, data)
            site_local = data.site_xpos[site_id] - shoulder_origin
            workspace.append((site_local[0], site_local[2]))
            for name, target in targets_local.items():
                error = float(np.linalg.norm(site_local - target))
                if error < best[name]["error"]:
                    best[name] = {"error": error, "site": site_local.copy()}

    forearm_length = float(model.body("gripper").pos[0])
    return {
        "forearm_length": forearm_length,
        "targets": targets_local,
        "best": best,
        "workspace": np.asarray(workspace),
    }


def render_comparison(results: dict) -> None:
    image = Image.new("RGB", (1480, 760), (248, 249, 251))
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    draw.text(
        (40, 22),
        "FishingBot arm reach check (shoulder frame, m; check tolerance 4 mm)",
        fill=(25, 35, 45),
        font=font,
    )
    draw.ellipse((41, 47, 51, 57), fill=(37, 127, 196))
    draw.text((57, 47), "approach target", fill=(55, 65, 75), font=font)
    draw.ellipse((155, 47, 165, 57), fill=(231, 126, 34))
    draw.text((171, 47), "grasp target", fill=(55, 65, 75), font=font)

    x_bounds = (-0.75, 0.75)
    z_bounds = (-0.65, 0.50)
    panels = {
        "v1": (45, 80, 710, 680),
        "v2": (765, 80, 1430, 680),
    }
    workspace_colors = {"v1": (97, 139, 173), "v2": (68, 151, 139)}
    target_colors = {"approach": (37, 127, 196), "grasp": (231, 126, 34)}

    for version, bounds in panels.items():
        left, top, right, bottom = bounds
        plot = (left + 45, top + 50, right - 18, bottom - 50)
        plot_left, plot_top, plot_right, plot_bottom = plot
        draw.rectangle(plot, outline=(160, 170, 180), width=1, fill=(255, 255, 255))

        def pixel(point):
            x = plot_left + (point[0] - x_bounds[0]) / (x_bounds[1] - x_bounds[0]) * (plot_right - plot_left)
            y = plot_bottom - (point[1] - z_bounds[0]) / (z_bounds[1] - z_bounds[0]) * (plot_bottom - plot_top)
            return int(x), int(y)

        origin = pixel((0.0, 0.0))
        draw.line((origin[0], plot_top, origin[0], plot_bottom), fill=(215, 220, 225))
        draw.line((plot_left, origin[1], plot_right, origin[1]), fill=(215, 220, 225))
        for x_tick in (-0.5, 0.0, 0.5):
            x, y = pixel((x_tick, z_bounds[0]))
            draw.text((x - 10, plot_bottom + 2), f"{x_tick:.1f}", fill=(85, 95, 105), font=font)
        for z_tick in (-0.5, 0.0, 0.5):
            x, y = pixel((x_bounds[0], z_tick))
            draw.text((plot_left - 34, y - 4), f"{z_tick:.1f}", fill=(85, 95, 105), font=font)

        cloud = results[version]["workspace"][::4]
        color = workspace_colors[version]
        for point in cloud:
            x, y = pixel(point)
            if plot_left <= x <= plot_right and plot_top <= y <= plot_bottom:
                draw.point((x, y), fill=color)

        for name, target in results[version]["targets"].items():
            x, y = pixel((target[0], target[2]))
            marker_color = target_colors[name]
            draw.ellipse((x - 6, y - 6, x + 6, y + 6), fill=marker_color, outline=(35, 40, 45), width=1)
            error_mm = results[version]["best"][name]["error"] * 1000
            label = f"{name}: {error_mm:.1f} mm"
            draw.text((plot_left + 8, plot_top + 8 + (0 if name == "approach" else 18)), label, fill=marker_color, font=font)

        forearm = results[version]["forearm_length"]
        draw.text((left + 45, top + 14), f"Arm {version.upper()} | links 0.31 + {forearm:.2f} m", fill=(25, 35, 45), font=font)
        draw.text((plot_left, plot_bottom + 12), "x forward (m)", fill=(55, 65, 75), font=font)
        draw.text((left + 4, plot_top + 8), "z up (m)", fill=(55, 65, 75), font=font)

    image.save(OUTPUT_PATH)


def main() -> None:
    results = {version: evaluate_model(path) for version, path in MODEL_PATHS.items()}
    for version, result in results.items():
        for target, measurement in result["best"].items():
            error_mm = measurement["error"] * 1000
            print(
                f"{version} forearm={result['forearm_length']:.2f} m "
                f"{target}: nearest error={error_mm:.3f} mm"
            )

    assert results["v1"]["best"]["approach"]["error"] <= POSITION_TOLERANCE_M
    assert results["v1"]["best"]["grasp"]["error"] > 0.010
    assert results["v2"]["best"]["approach"]["error"] <= POSITION_TOLERANCE_M
    assert results["v2"]["best"]["grasp"]["error"] <= POSITION_TOLERANCE_M

    render_comparison(results)
    print(f"reach check image: {OUTPUT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
