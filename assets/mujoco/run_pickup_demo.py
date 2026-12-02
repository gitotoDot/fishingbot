"""Use the simulated rod pose (not camera perception) to approach and grasp it."""
import argparse
import math
from pathlib import Path
import time

import mujoco
import numpy as np

MODEL_PATH = Path(__file__).with_name("fishingbot_primitive_prototype.xml")
ARM_JOINTS = ("shoulder_joint", "elbow_joint", "wrist_roll_joint")
ARM_ACTUATORS = ("shoulder_motor", "elbow_motor", "wrist_roll_motor")
TRAVEL_POSE = np.array([-0.35, -1.10, 0.0])
ARM_KP = np.array([80.0, 55.0, 18.0])
ARM_KD = np.array([18.0, 12.0, 4.0])
# Stabilize this loose prop for repeatable grasp trials; this is not physical toy damping.
TOY_ROTATIONAL_DAMPING = 10.0
LIFT_ANGLE = math.radians(60.0)
SWAY_AMPLITUDE = math.radians(10.0)
SWAY_CYCLES = 2


def joint_addresses(model, names):
    joints = [model.joint(name).id for name in names]
    return (
        np.array([model.jnt_qposadr[joint] for joint in joints]),
        np.array([model.jnt_dofadr[joint] for joint in joints]),
        np.array([model.jnt_range[joint] for joint in joints]),
    )


def set_arm_control(model, data, target):
    qpos, dofs, limits = joint_addresses(model, ARM_JOINTS)
    target = np.clip(target, limits[:, 0] + 0.01, limits[:, 1] - 0.01)
    for index, name in enumerate(ARM_ACTUATORS):
        actuator = model.actuator(name).id
        torque = (
            ARM_KP[index] * (target[index] - data.qpos[qpos[index]])
            - ARM_KD[index] * data.qvel[dofs[index]]
            + data.qfrc_bias[dofs[index]]
        )
        gear = model.actuator_gear[actuator, 0]
        ctrlrange = model.actuator_ctrlrange[actuator]
        data.ctrl[actuator] = np.clip(torque / gear, *ctrlrange)


def step(model, data, count, viewer=None, arm_pose=None):
    for _ in range(count):
        if arm_pose is not None:
            set_arm_control(model, data, arm_pose)
        mujoco.mj_step(model, data)
        if viewer is not None and viewer.is_running():
            viewer.sync()
            time.sleep(model.opt.timestep)


def yaw_of(data, body_id):
    rotation = data.xmat[body_id].reshape(3, 3)
    return math.atan2(rotation[1, 0], rotation[0, 0])


def wrap_angle(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi


def drive_to_approach(model, data, goal, goal_yaw, arm_pose, viewer=None):
    base = model.body("chassis").id
    base_dof = model.jnt_dofadr[model.joint("base_free").id]
    left_dof = model.jnt_dofadr[model.joint("left_wheel_joint").id]
    right_dof = model.jnt_dofadr[model.joint("right_wheel_joint").id]
    left_motor = model.actuator("left_drive_motor").id
    right_motor = model.actuator("right_drive_motor").id
    wheel_radius = model.geom("left_wheel").size[0]
    wheel_track = 0.454

    for _ in range(12_000):
        position = data.xpos[base, :2]
        delta = goal - position
        distance = float(np.linalg.norm(delta))
        bearing = math.atan2(delta[1], delta[0])
        heading = bearing if distance > 0.025 else goal_yaw
        yaw_error = wrap_angle(heading - yaw_of(data, base))
        speed = (
            min(0.18, 0.9 * distance)
            if distance > 0.025 and abs(wrap_angle(bearing - yaw_of(data, base))) < 0.20
            else 0.0
        )
        turn_rate = float(np.clip(2.0 * yaw_error, -0.45, 0.45))
        left_speed = speed / wheel_radius - turn_rate * wheel_track / (2 * wheel_radius)
        right_speed = speed / wheel_radius + turn_rate * wheel_track / (2 * wheel_radius)
        data.ctrl[left_motor] = np.clip(
            1.4 * (left_speed - data.qvel[left_dof]),
            *model.actuator_ctrlrange[left_motor],
        )
        data.ctrl[right_motor] = np.clip(
            1.4 * (right_speed - data.qvel[right_dof]),
            *model.actuator_ctrlrange[right_motor],
        )
        set_arm_control(model, data, arm_pose)
        mujoco.mj_step(model, data)
        if viewer is not None and viewer.is_running():
            viewer.sync()
            time.sleep(model.opt.timestep)

        base_speed = float(np.linalg.norm(data.qvel[base_dof:base_dof + 2]))
        if distance < 0.03 and abs(yaw_error) < 0.02 and base_speed < 0.03:
            break
    else:
        final_position = data.xpos[base, :2]
        final_yaw = yaw_of(data, base)
        raise RuntimeError(
            f"Base failed to reach approach point {goal.tolist()}; "
            f"stopped at {final_position.round(3).tolist()} "
            f"(yaw {final_yaw:.3f}, position error {np.linalg.norm(goal - final_position):.3f} m)"
        )

    data.ctrl[left_motor] = 0
    data.ctrl[right_motor] = 0
    step(model, data, 250, viewer, arm_pose)


def solve_ik(model, data, target, seed):
    qpos, dofs, limits = joint_addresses(model, ARM_JOINTS)
    site = model.site("grasp_site").id
    jacobian = np.zeros((3, model.nv))
    jacobian_rotation = np.zeros((3, model.nv))
    candidate = seed.copy()
    original = data.qpos[qpos].copy()

    try:
        for _ in range(160):
            data.qpos[qpos] = candidate
            mujoco.mj_forward(model, data)
            error = target - data.site_xpos[site]
            if np.linalg.norm(error) < 0.004:
                return candidate

            mujoco.mj_jacSite(model, data, jacobian, jacobian_rotation, site)
            arm_jacobian = jacobian[:, dofs]
            regularized = arm_jacobian @ arm_jacobian.T + 0.0025 * np.eye(3)
            update = arm_jacobian.T @ np.linalg.solve(regularized, error)
            update_norm = float(np.linalg.norm(update))
            if update_norm > 0.10:
                update *= 0.10 / update_norm
            candidate = np.clip(candidate + update, limits[:, 0] + 0.02, limits[:, 1] - 0.02)

        data.qpos[qpos] = candidate
        mujoco.mj_forward(model, data)
        error = float(np.linalg.norm(target - data.site_xpos[site]))
        raise RuntimeError(f"Grasp point is outside the arm workspace (IK error {error:.3f} m)")
    finally:
        data.qpos[qpos] = original
        mujoco.mj_forward(model, data)


def path_is_clear(model, data, start, end):
    qpos, _, _ = joint_addresses(model, ARM_JOINTS)
    original = data.qpos[qpos].copy()
    toy_bodies = {
        model.body("cat_fishing_toy_set").id,
        model.body("toy_line_and_ball").id,
    }
    arm_bodies = {
        model.body("upper_arm").id,
        model.body("forearm").id,
        model.body("gripper").id,
        model.body("left_finger").id,
        model.body("right_finger").id,
    }
    finger_bodies = {
        model.body("left_finger").id,
        model.body("right_finger").id,
    }
    handle_geom = model.geom("toy_handle").id
    grasp_lock = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_EQUALITY, "grasp_lock"
    )
    grasp_attached = grasp_lock >= 0 and data.eq_active[grasp_lock]
    toy_qpos = model.jnt_qposadr[model.joint("cat_fishing_toy_free").id]
    toy_original = data.qpos[toy_qpos : toy_qpos + 7].copy()
    gripper = model.body("gripper").id
    relative_position = model.eq_data[grasp_lock, 3:6].copy() if grasp_attached else None
    relative_quat = model.eq_data[grasp_lock, 6:10].copy() if grasp_attached else None

    try:
        for fraction in np.linspace(0.0, 1.0, 31):
            data.qpos[qpos] = start + fraction * (end - start)
            mujoco.mj_forward(model, data)
            if grasp_attached:
                gripper_rotation = data.xmat[gripper].reshape(3, 3)
                data.qpos[toy_qpos : toy_qpos + 3] = (
                    data.xpos[gripper] + gripper_rotation @ relative_position
                )
                mujoco.mju_mulQuat(
                    data.qpos[toy_qpos + 3 : toy_qpos + 7],
                    data.xquat[gripper],
                    relative_quat,
                )
                mujoco.mj_forward(model, data)
            for contact in data.contact:
                body1 = model.geom_bodyid[contact.geom1]
                body2 = model.geom_bodyid[contact.geom2]
                if body1 not in arm_bodies and body2 not in arm_bodies:
                    continue
                if (
                    grasp_attached
                    and body1 in finger_bodies
                    and body2 in finger_bodies
                ):
                    continue
                arm_body, obstacle_body = (
                    (body1, body2) if body1 in arm_bodies else (body2, body1)
                )
                contact_geoms = {contact.geom1, contact.geom2}
                if (
                    obstacle_body in toy_bodies
                    and arm_body in finger_bodies
                    and handle_geom in contact_geoms
                    and (grasp_attached or fraction > 0.95)
                ):
                    continue
                if contact.dist < -0.001:
                    return False
        return True
    finally:
        data.qpos[qpos] = original
        data.qpos[toy_qpos : toy_qpos + 7] = toy_original
        mujoco.mj_forward(model, data)


def move_joints(model, data, end, viewer=None, duration=1.5):
    qpos, _, _ = joint_addresses(model, ARM_JOINTS)
    start = data.qpos[qpos].copy()
    _, _, limits = joint_addresses(model, ARM_JOINTS)
    end = np.clip(end, limits[:, 0] + 0.02, limits[:, 1] - 0.02)
    if not path_is_clear(model, data, start, end):
        raise RuntimeError("Arm path would collide with the fishing rod; movement cancelled")

    frames = round(duration / model.opt.timestep)
    for frame in range(frames):
        fraction = (frame + 1) / frames
        set_arm_control(model, data, start + fraction * (end - start))
        mujoco.mj_step(model, data)
        if viewer is not None and viewer.is_running():
            viewer.sync()
            time.sleep(model.opt.timestep)

    set_arm_control(model, data, end)
    step(model, data, 300, viewer, end)
    tracking_error = float(np.linalg.norm(data.qpos[qpos] - end))
    if tracking_error > 0.08:
        raise RuntimeError(
            f"Arm did not reach its commanded joint target (error {tracking_error:.3f} rad)"
        )
    return end


def fingers_touch_handle(model, data):
    handle = model.geom("toy_handle").id
    fingers = {
        model.body("left_finger").id,
        model.body("right_finger").id,
    }
    touching = set()
    for contact in data.contact:
        if contact.geom1 == handle:
            other = model.geom_bodyid[contact.geom2]
        elif contact.geom2 == handle:
            other = model.geom_bodyid[contact.geom1]
        else:
            continue
        if other in fingers:
            touching.add(other)
    return len(touching) == 2, touching


def latch_grasp(model, data):
    success, _ = fingers_touch_handle(model, data)
    if not success:
        raise RuntimeError("Cannot latch the toy before both fingers contact its handle")

    gripper = model.body("gripper").id
    toy = model.body("cat_fishing_toy_set").id
    rotation = data.xmat[gripper].reshape(3, 3)
    relative_position = rotation.T @ (data.xpos[toy] - data.xpos[gripper])
    inverse_gripper_quat = np.zeros(4)
    relative_quat = np.zeros(4)
    mujoco.mju_negQuat(inverse_gripper_quat, data.xquat[gripper])
    mujoco.mju_mulQuat(relative_quat, inverse_gripper_quat, data.xquat[toy])

    equality = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, "grasp_lock")
    if equality < 0:
        raise RuntimeError("Model is missing the grasp_lock weld constraint")
    model.eq_data[equality, 3:6] = relative_position
    model.eq_data[equality, 6:10] = relative_quat
    data.eq_active[equality] = 1
    mujoco.mj_forward(model, data)
    return equality


def rod_pitch(model, data):
    shaft = model.geom("toy_rod_shaft").id
    axis = data.geom_xmat[shaft].reshape(3, 3)[:, 2]
    return math.atan2(axis[2], math.hypot(axis[0], axis[1]))


def rod_azimuth(model, data):
    shaft = model.geom("toy_rod_shaft").id
    axis = data.geom_xmat[shaft].reshape(3, 3)[:, 2]
    return math.atan2(axis[1], axis[0])


def turn_base_to(model, data, target_yaw, arm_pose, viewer=None):
    base = model.body("chassis").id
    base_dof = model.jnt_dofadr[model.joint("base_free").id]
    left_dof = model.jnt_dofadr[model.joint("left_wheel_joint").id]
    right_dof = model.jnt_dofadr[model.joint("right_wheel_joint").id]
    left_motor = model.actuator("left_drive_motor").id
    right_motor = model.actuator("right_drive_motor").id
    wheel_radius = model.geom("left_wheel").size[0]
    wheel_track = 0.454

    for _ in range(5000):
        error = wrap_angle(target_yaw - yaw_of(data, base))
        turn_rate = float(np.clip(2.0 * error, -0.30, 0.30))
        left_speed = -turn_rate * wheel_track / (2 * wheel_radius)
        right_speed = turn_rate * wheel_track / (2 * wheel_radius)
        data.ctrl[left_motor] = np.clip(
            1.4 * (left_speed - data.qvel[left_dof]),
            *model.actuator_ctrlrange[left_motor],
        )
        data.ctrl[right_motor] = np.clip(
            1.4 * (right_speed - data.qvel[right_dof]),
            *model.actuator_ctrlrange[right_motor],
        )
        set_arm_control(model, data, arm_pose)
        mujoco.mj_step(model, data)
        if viewer is not None and viewer.is_running():
            viewer.sync()
            time.sleep(model.opt.timestep)

        if abs(error) < 0.01 and abs(data.qvel[base_dof + 5]) < 0.03:
            break
    else:
        raise RuntimeError(f"Base failed to turn to yaw {target_yaw:.3f} rad")

    data.ctrl[left_motor] = 0
    data.ctrl[right_motor] = 0
    step(model, data, 150, viewer, arm_pose)


def run_demo(view=False):
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    toy_free_dof = model.jnt_dofadr[model.joint("cat_fishing_toy_free").id]
    model.dof_damping[toy_free_dof + 3:toy_free_dof + 6] = TOY_ROTATIONAL_DAMPING
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    viewer = None

    def run(viewer_handle=None):
        nonlocal viewer
        viewer = viewer_handle
        if viewer is not None:
            viewer.cam.lookat[:] = [0.55, 0, 0.32]
            viewer.cam.distance = 2.2
            viewer.cam.azimuth = 135
            viewer.cam.elevation = -22

        print("1/7 낚싯대가 바닥에 안정되기를 기다립니다.")
        set_arm_control(model, data, np.zeros(3))
        step(model, data, round(3.0 / model.opt.timestep), viewer, np.zeros(3))
        handle_geom = model.geom("toy_handle").id
        handle_position = data.geom_xpos[handle_geom].copy()

        print("2/7 이동 중 팔이 물체에 닿지 않도록 접습니다.")
        move_joints(model, data, TRAVEL_POSE, viewer, duration=2.0)

        print("3/7 낚싯대 앞의 접근 위치로 이동합니다.")
        rod_axis = data.geom_xmat[handle_geom].reshape(3, 3)[:, 2].copy()
        rod_axis[2] = 0.0
        axis_length = float(np.linalg.norm(rod_axis))
        if axis_length < 1e-6:
            rod_axis = np.array([1.0, 0.0, 0.0])
        else:
            rod_axis /= axis_length
        if rod_axis[0] < 0:
            rod_axis *= -1
        goal = handle_position[:2] - 0.50 * rod_axis[:2]
        goal_yaw = math.atan2(rod_axis[1], rod_axis[0])
        drive_to_approach(model, data, goal, goal_yaw, TRAVEL_POSE, viewer)
        handle_position = data.geom_xpos[handle_geom].copy()
        print(
            f"  차체 {data.xpos[model.body('chassis').id, :2].round(3).tolist()}, "
            f"손잡이 {handle_position.round(3).tolist()}"
        )

        print("4/7 충돌 없는 상부 접근 경로를 확인하고 집게를 손잡이로 이동합니다.")
        qpos, _, _ = joint_addresses(model, ARM_JOINTS)
        current = data.qpos[qpos].copy()
        above = handle_position + np.array([0.0, 0.0, 0.155])
        above_seed = current.copy()
        above_seed[1] = 1.1
        above_pose = solve_ik(model, data, above, above_seed)
        if not path_is_clear(model, data, current, above_pose):
            raise RuntimeError("Approach path to the rod is obstructed; movement cancelled")
        move_joints(model, data, above_pose, viewer)

        grasp_position = data.geom_xpos[handle_geom].copy() + np.array([0.0, 0.0, 0.07])
        grasp_pose = solve_ik(model, data, grasp_position, above_pose)
        if not path_is_clear(model, data, data.qpos[qpos].copy(), grasp_pose):
            raise RuntimeError("Final grasp path would collide with the rod; movement cancelled")
        move_joints(model, data, grasp_pose, viewer, duration=1.0)

        print("5/7 집게를 닫아 손잡이를 잡습니다.")
        data.ctrl[model.actuator("gripper_left_motor").id] = -0.8
        data.ctrl[model.actuator("gripper_right_motor").id] = 0.8
        step(model, data, round(1.0 / model.opt.timestep), viewer, grasp_pose)
        success, touching = fingers_touch_handle(model, data)
        print(
            f"손잡이 접촉: {'성공' if success else '미확인'} "
            f"(양쪽 집게 접촉 {len(touching)}/2), "
            f"차체 위치 {data.xpos[model.body('chassis').id].round(3).tolist()}, "
            f"손잡이 위치 {data.geom_xpos[handle_geom].round(3).tolist()}"
        )
        if not success:
            raise RuntimeError("Both gripper fingers did not make contact with the handle")

        grasp_lock = latch_grasp(model, data)
        print("6/7 파지 결합을 켜고 낚싯대 축을 약 60도로 들어 올립니다.")
        handle_height_before = float(data.geom_xpos[handle_geom, 2])
        target_pitch = LIFT_ANGLE
        lift_pose = data.qpos[qpos].copy()
        for attempt in range(3):
            pitch_error = wrap_angle(target_pitch - rod_pitch(model, data))
            if abs(pitch_error) < math.radians(2.0):
                break
            lift_pose = data.qpos[qpos].copy()
            lift_pose[0] -= pitch_error / 2
            lift_pose[1] -= pitch_error / 2
            move_joints(
                model, data, lift_pose, viewer,
                duration=5.0 if attempt == 0 else 2.0,
            )
        final_pitch = rod_pitch(model, data)
        handle_height_after = float(data.geom_xpos[handle_geom, 2])
        if abs(wrap_angle(target_pitch - final_pitch)) > math.radians(8.0):
            raise RuntimeError(
                f"Toy lift angle missed 60 degrees (reached {math.degrees(final_pitch):.1f})"
            )
        if handle_height_after < handle_height_before + 0.15:
            raise RuntimeError("Toy was tilted but not lifted clear of the floor")
        print(
            f"  손잡이 높이 {handle_height_before:.3f} -> {handle_height_after:.3f} m, "
            f"실제 각도 {math.degrees(final_pitch):.1f}도"
        )

        print("7/7 차체를 좌우로 두 번 흔들어 낚싯대를 왕복시킵니다.")
        base = model.body("chassis").id
        center_yaw = yaw_of(data, base)
        sway_azimuths = []
        for _ in range(SWAY_CYCLES):
            for offset in (-SWAY_AMPLITUDE, SWAY_AMPLITUDE):
                turn_base_to(model, data, center_yaw + offset, lift_pose, viewer)
                sway_azimuths.append(rod_azimuth(model, data))
                step(model, data, 100, viewer, lift_pose)
        turn_base_to(model, data, center_yaw, lift_pose, viewer)
        sway_azimuths.append(rod_azimuth(model, data))
        sway_range = float(np.ptp(np.unwrap(sway_azimuths)))
        final_sway_pitch = rod_pitch(model, data)
        print(
            f"  낚싯대 좌우 왕복 {math.degrees(sway_range):.1f}도, "
            f"최종 기울기 {math.degrees(final_sway_pitch):.1f}도, "
            f"손잡이 높이 {data.geom_xpos[handle_geom, 2]:.3f} m"
        )
        if not data.eq_active[grasp_lock]:
            raise RuntimeError("Grasp latch released during the side-to-side swing")
        if sway_range < math.radians(12.0):
            raise RuntimeError("The toy did not swing far enough from side to side")
        if abs(wrap_angle(target_pitch - final_sway_pitch)) > math.radians(8.0):
            raise RuntimeError("The toy did not maintain its lift angle during the swing")

    if view:
        from mujoco import viewer as mujoco_viewer
        with mujoco_viewer.launch_passive(model, data) as viewer_handle:
            run(viewer_handle)
            while viewer_handle.is_running():
                viewer_handle.sync()
                time.sleep(0.02)
    else:
        run()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--view", action="store_true", help="Show the motion in MuJoCo Viewer")
    args = parser.parse_args()
    run_demo(args.view)


if __name__ == "__main__":
    main()
