"""Convert phone-teleop UR5 demonstrations into DROID policy inputs/actions.

Inverse of the mapping used by droid_ur5_confirm_each_step.py at inference:
  inference : Franka joints q --FK--> Panda TCP delta --yaw frame--> added to UR5 TCP
  here      : UR5 TCP (measured) --minus start reference--> Panda TCP target --IK--> Franka q

Per output step (default 15 Hz, DROID's control rate):
  observation/exterior_image_1_left  uint8 [224,224,3] RGB, resize-with-pad like inference
  observation/wrist_image_left       uint8 [224,224,3] RGB
  observation/joint_position         float32 [7]   Franka q solved from the measured UR5 TCP
  observation/gripper_position       float32 [1]   Robotiq POS / 255
  actions                            float32 [8]   q at the next step (absolute joints, the way the
                                                   runner reads action[:7]) + commanded gripper (0/1)
  prompt                             str
UR5-native copies are saved next to them (not used by DROID, kept so a UR5-space policy can be
trained later without re-converting): ur5_tcp_pose [T,6], ur5_joint_position [T,6] (rad),
ur5_cmd_velocity [T,3] (operator's base-frame XYZ command, m/s), ur5_action_tcp_pose [T,6]
(measured UR5 TCP at the next step).

Every step is checked by a round trip: the solved Franka q is mapped back the way the runner does
at inference (Panda FK -> delta from the reference -> UR5 TCP) and compared to the recorded UR5 TCP.
If the demo folder holds review.json (or --review is given), only its "train" episodes are converted.

Output: <out>/episode_XXXX.npz (one per demo) and <out>/conversion_summary.json.
With --lerobot-repo-id the same frames are also written as a LeRobot dataset (needs the
`lerobot` package; check the feature names against the training config before use).

Kinematics: --fk mujoco loads the same droid_panda_fk.xml as the runner (use on the lab server).
--fk dh uses the published Franka DH parameters in numpy (for machines without mujoco/the XML).
With orientation held fixed during teleop, the tool-offset length does not change the solved q.
"""
import argparse
import csv
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT_REFERENCE = HERE.parent / 'droid_ur5_start_reference_yaw_m90.json'
PANDA_LIMITS = np.array([[-2.8973, 2.8973], [-1.7628, 1.7628], [-2.8973, 2.8973], [-3.0718, -0.0698],
                         [-2.8973, 2.8973], [-0.0175, 3.7525], [-2.8973, 2.8973]])
IMAGE_KEYS = ('observation/exterior_image_1_left', 'observation/wrist_image_left')


# ----------------------------------------------------------------------------- rotations

def rotvec_to_matrix(rv):
    return cv2.Rodrigues(np.asarray(rv, dtype=float).reshape(3, 1))[0]


def matrix_to_rotvec(m):
    return cv2.Rodrigues(np.asarray(m, dtype=float))[0].ravel()


def rotz(deg):
    a = math.radians(deg)
    return np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])


def matrix_to_quat(m):
    w = math.sqrt(max(0., 1 + m[0, 0] + m[1, 1] + m[2, 2])) / 2
    x = math.sqrt(max(0., 1 + m[0, 0] - m[1, 1] - m[2, 2])) / 2
    y = math.sqrt(max(0., 1 - m[0, 0] + m[1, 1] - m[2, 2])) / 2
    z = math.sqrt(max(0., 1 - m[0, 0] - m[1, 1] + m[2, 2])) / 2
    x = math.copysign(x, m[2, 1] - m[1, 2])
    y = math.copysign(y, m[0, 2] - m[2, 0])
    z = math.copysign(z, m[1, 0] - m[0, 1])
    q = np.array([w, x, y, z])
    return q / np.linalg.norm(q)


def quat_to_matrix(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def slerp(qa, qb, t):
    dot = float(np.dot(qa, qb))
    if dot < 0:
        qb, dot = -qb, -dot
    if dot > .9995:
        q = qa + t * (qb - qa)
        return q / np.linalg.norm(q)
    theta = math.acos(dot)
    return (math.sin((1 - t) * theta) * qa + math.sin(t * theta) * qb) / math.sin(theta)


def angle_between(ma, mb):
    return math.degrees(np.linalg.norm(matrix_to_rotvec(ma.T @ mb)))


# ----------------------------------------------------------------------------- Panda kinematics

class DHPanda:
    """Franka Panda forward kinematics, modified DH (Craig) from Franka's documentation."""
    DH = [(0, .333, 0), (0, 0, -math.pi / 2), (0, .316, math.pi / 2), (.0825, 0, math.pi / 2),
          (-.0825, .384, -math.pi / 2), (0, 0, math.pi / 2), (.088, 0, math.pi / 2)]

    # 0.107 m flange + 0.0965 m to gripper0_grip_site: reproduces the stored reference target
    # (franka_ik_target_xyz_m in the start-reference JSON) to 1e-5 mm.
    def __init__(self, tool_z=.107 + .0965):
        self.limits = PANDA_LIMITS
        self.tool_z = tool_z
        self.name = f'dh (flange+tool {tool_z:.4f} m)'

    def pose(self, q):
        t = np.eye(4)
        for (a, d, alpha), theta in zip(self.DH, q):
            ca, sa, ct, st = math.cos(alpha), math.sin(alpha), math.cos(theta), math.sin(theta)
            t = t @ np.array([[ct, -st, 0, a], [st * ca, ct * ca, -sa, -d * sa],
                              [st * sa, ct * sa, ca, d * ca], [0, 0, 0, 1]])
        tool = np.eye(4)
        tool[:3, :3] = rotz(-45)
        tool[2, 3] = self.tool_z
        t = t @ tool
        return t[:3, 3].copy(), t[:3, :3].copy()


class MujocoPanda:
    """Same model and site as PandaKinematics in droid_ur5_confirm_each_step.py."""

    def __init__(self, xml_path):
        import mujoco
        self.mujoco = mujoco
        self.model = mujoco.MjModel.from_xml_path(str(xml_path))
        self.data = mujoco.MjData(self.model)
        ids = [self.model.joint(f'robot0_joint{i}').id for i in range(1, 8)]
        self.addresses = self.model.jnt_qposadr[ids]
        self.limits = self.model.jnt_range[ids]
        self.site = self.model.site('gripper0_grip_site').id
        self.base = self.model.body('robot0_base').id
        self.name = f'mujoco ({xml_path})'

    def pose(self, q):
        self.data.qpos[self.addresses] = q
        self.mujoco.mj_kinematics(self.model, self.data)
        base = self.data.xmat[self.base].reshape(3, 3)
        xyz = base.T @ (self.data.site_xpos[self.site] - self.data.xpos[self.base])
        return xyz, base.T @ self.data.site_xmat[self.site].reshape(3, 3)


def solve_ik(kin, target_xyz, target_rot, q_seed, q_rest, rest_gain=.1, iters=150):
    """Levenberg-Marquardt on the 6-D pose error; the pull toward q_rest acts only in the
    Jacobian null space, so it keeps the redundant elbow natural without costing accuracy.
    The damping adapts per step, so it also converges next to the shoulder singularity
    (Franka q2 ~ 0, where joints 1 and 3 line up - right below the start pose)."""
    q = np.clip(np.asarray(q_seed, dtype=float), kin.limits[:, 0], kin.limits[:, 1])
    lam, eps = 1e-4, 1e-6

    def residual(qv):
        xyz, rot = kin.pose(qv)
        return np.r_[xyz - target_xyz, .3 * matrix_to_rotvec(target_rot @ rot.T)]

    r = residual(q)
    for _ in range(iters):
        if np.linalg.norm(r[:3]) < 1e-5 and np.linalg.norm(r[3:]) < 1e-5:
            break
        jac = np.empty((6, 7))
        for i in range(7):
            dq = np.zeros(7)
            dq[i] = eps
            jac[:, i] = (residual(q + dq) - r) / eps
        pinv = jac.T @ np.linalg.inv(jac @ jac.T + lam * np.eye(6))
        null = np.eye(7) - pinv @ jac
        task = pinv @ -r
        accepted = False
        # with the rest pull first; with heavy damping it is no longer a pure null-space motion,
        # so fall back to the task step alone before increasing the damping
        for step in (task + null @ (-rest_gain * (q - q_rest)), task):
            q_new = np.clip(q + step, kin.limits[:, 0], kin.limits[:, 1])
            r_new = residual(q_new)
            if np.linalg.norm(r_new) < np.linalg.norm(r) or np.linalg.norm(r_new) < 1e-6:
                q, r, lam, accepted = q_new, r_new, max(lam * .3, 1e-9), True
                break
        if not accepted:
            lam = min(lam * 10, 1.)
    xyz, rot = kin.pose(q)
    return q, np.linalg.norm(xyz - target_xyz), angle_between(rot, target_rot)


# ----------------------------------------------------------------------------- demo loading

def read_csv(path):
    with open(path, newline='') as f:
        rows = list(csv.DictReader(f))
    return rows


def number(value, default=np.nan):
    return float(value) if value not in ('', None) else default


def load_episode(folder):
    meta = json.loads((folder / 'meta.json').read_text(encoding='utf-8'))
    rows = read_csv(folder / 'robot.csv')
    if len(rows) < 5:
        raise ValueError('robot.csv has fewer than 5 rows')
    t = np.array([float(r['t_mono']) for r in rows])
    pose = np.array([[float(r[k]) for k in ('tcp_x', 'tcp_y', 'tcp_z', 'tcp_rx', 'tcp_ry', 'tcp_rz')] for r in rows])
    joints = np.array([[float(r[f'q{i}']) for i in range(6)] for r in rows])
    cmd = np.array([[number(r.get(k), 0.) for k in ('cmd_vx', 'cmd_vy', 'cmd_vz')] for r in rows])
    grip_pos = np.array([number(r.get('grip_pos')) for r in rows])
    grip_target = np.array([number(r.get('grip_target')) for r in rows])
    cams = {}
    for name in ('exterior', 'wrist'):
        stamps = folder / f'{name}_timestamps.csv'
        if not stamps.exists():
            raise ValueError(f'missing {name} video timestamps')
        cams[name] = (folder / f'{name}.mp4', np.array([float(r['t_mono']) for r in read_csv(stamps)]))
    return meta, t, pose, joints, cmd, grip_pos, grip_target, cams


def read_frames(path, indices):
    """Decode only the needed frame indices (sequential read; videos are short)."""
    wanted = sorted(set(int(i) for i in indices))
    cap = cv2.VideoCapture(str(path))
    frames, index, pointer = {}, 0, 0
    while pointer < len(wanted):
        ok, frame = cap.read()
        if not ok:
            break
        if index == wanted[pointer]:
            frames[index] = frame
            while pointer < len(wanted) and wanted[pointer] == index:
                pointer += 1
        index += 1
    cap.release()
    missing = [i for i in wanted if i not in frames]
    if missing:
        raise ValueError(f'{path.name}: could not decode frames {missing[:3]}... (video has {index})')
    return frames


def resize_with_pad(image, size=224):
    try:
        from openpi_client.image_tools import resize_with_pad as openpi_resize
        return np.asarray(openpi_resize(image, size, size))
    except ImportError:
        h, w = image.shape[:2]
        scale = size / max(h, w)
        nh, nw = int(round(h * scale)), int(round(w * scale))
        resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR)
        out = np.zeros((size, size, 3), np.uint8)
        top, left = (size - nh) // 2, (size - nw) // 2
        out[top:top + nh, left:left + nw] = resized
        return out


# ----------------------------------------------------------------------------- conversion

class Mapper:
    """UR5 TCP -> Panda TCP target, identical to initial_joints_from_ur5 in the runner."""

    def __init__(self, kin, reference):
        self.kin = kin
        self.frame = rotz(float(reference['frame_yaw_deg']))
        self.ur5_ref = np.asarray(reference['ur5_pose'], dtype=float)
        self.ur5_ref_rot = rotvec_to_matrix(self.ur5_ref[3:])
        self.q_ref = np.asarray(reference['franka_reference_q'], dtype=float)
        self.panda_ref_xyz, self.panda_ref_rot = kin.pose(self.q_ref)

    def panda_target(self, xyz, rot):
        target_xyz = self.panda_ref_xyz + self.frame.T @ (xyz - self.ur5_ref[:3])
        ur5_delta = rot @ self.ur5_ref_rot.T
        return target_xyz, self.frame.T @ ur5_delta @ self.frame @ self.panda_ref_rot

    def ur5_from_panda(self, xyz, rot):
        """Inverse of panda_target: what the runner turns a Franka pose into on the UR5."""
        ur5_xyz = self.ur5_ref[:3] + self.frame @ (xyz - self.panda_ref_xyz)
        delta = self.frame @ rot @ self.panda_ref_rot.T @ self.frame.T
        return ur5_xyz, delta @ self.ur5_ref_rot


def trim_idle(t_grid, xyz, grip_cmd, keep=3, speed=.002):
    """Drop stationary frames at the start/end (no motion > speed m/s and no gripper change)."""
    moving = np.zeros(len(t_grid), bool)
    v = np.linalg.norm(np.diff(xyz, axis=0), axis=1) / np.diff(t_grid)
    moving[1:] |= v > speed
    moving[1:] |= np.diff(grip_cmd) != 0
    idx = np.flatnonzero(moving)
    if len(idx) == 0:
        return 0, len(t_grid)
    return max(0, idx[0] - keep), min(len(t_grid), idx[-1] + keep + 1)


def convert_episode(folder, mapper, args):
    meta, t, pose, joints, cmd, grip_pos, grip_target, cams = load_episode(folder)
    notes = []
    home = np.asarray(meta['home_tcp_pose'])
    d_mm = np.linalg.norm(home[:3] - mapper.ur5_ref[:3]) * 1000
    d_deg = angle_between(rotvec_to_matrix(home[3:]), mapper.ur5_ref_rot)
    if d_mm > 5 or d_deg > 3:
        notes.append(f'start pose differs from DROID start reference by {d_mm:.1f} mm / {d_deg:.1f} deg')

    t0 = max(t[0], cams['exterior'][1][0], cams['wrist'][1][0])
    t1 = min(t[-1], cams['exterior'][1][-1], cams['wrist'][1][-1])
    if t1 - t0 < 1.:
        raise ValueError('less than 1 s of overlapping robot/camera data')
    grid = np.arange(t0, t1, 1. / args.fps)

    # robot state at grid times: linear XYZ, slerp rotation, last-known gripper
    xyz = np.stack([np.interp(grid, t, pose[:, i]) for i in range(3)], axis=1)
    ur5_q = np.stack([np.interp(grid, t, joints[:, i]) for i in range(6)], axis=1)
    ur5_cmd = np.stack([np.interp(grid, t, cmd[:, i]) for i in range(3)], axis=1)
    quats = [matrix_to_quat(rotvec_to_matrix(p[3:])) for p in pose]
    rots = []
    for g in grid:
        j = int(np.clip(np.searchsorted(t, g) - 1, 0, len(t) - 2))
        a = (g - t[j]) / max(t[j + 1] - t[j], 1e-9)
        rots.append(quat_to_matrix(slerp(quats[j], quats[j + 1], float(np.clip(a, 0, 1)))))
    last = np.clip(np.searchsorted(t, grid, side='right') - 1, 0, len(t) - 1)

    def hold(values, fill):
        """Last known value at each grid time; `fill` before the first known value."""
        out = values.copy()
        good = ~np.isnan(out)
        if not good.any():
            return np.full(len(grid), fill)
        first = np.flatnonzero(good)[0]
        out[:first] = fill
        for i in range(first + 1, len(out)):
            if np.isnan(out[i]):
                out[i] = out[i - 1]
        return out[last]

    grip_obs = hold(grip_pos, 0.) / 255.
    grip_cmd = hold(grip_target, np.nan)
    # before the first button press there is no command: use the measured gripper state
    grip_cmd = np.where(np.isnan(grip_cmd), grip_obs * 255, grip_cmd)
    grip_cmd = (grip_cmd >= 128).astype(np.float32)

    # nearest camera frame for each grid time
    frame_idx, gaps = {}, []
    for name, (_, stamps) in cams.items():
        idx = np.clip(np.searchsorted(stamps, grid), 1, len(stamps) - 1)
        idx = np.where(np.abs(stamps[idx - 1] - grid) <= np.abs(stamps[idx] - grid), idx - 1, idx)
        gaps.append(np.abs(stamps[idx] - grid).max())
        frame_idx[name] = idx
    if max(gaps) > args.max_frame_gap:
        notes.append(f'largest camera/robot time gap {max(gaps) * 1000:.0f} ms')

    if args.trim_idle:
        a, b = trim_idle(grid, xyz, grip_cmd)
        grid, xyz, rots, grip_obs, grip_cmd = grid[a:b], xyz[a:b], rots[a:b], grip_obs[a:b], grip_cmd[a:b]
        ur5_q, ur5_cmd = ur5_q[a:b], ur5_cmd[a:b]
        frame_idx = {k: v[a:b] for k, v in frame_idx.items()}

    # Franka joints for every step (warm-started, regularised toward the reference posture)
    qs, worst_mm, worst_deg = [], 0., 0.
    q = mapper.q_ref.copy()
    for p, r in zip(xyz, rots):
        target_xyz, target_rot = mapper.panda_target(p, r)
        q, err_m, err_deg = solve_ik(mapper.kin, target_xyz, target_rot, q, mapper.q_ref)
        worst_mm, worst_deg = max(worst_mm, err_m * 1000), max(worst_deg, err_deg)
        qs.append(q.copy())
    qs = np.asarray(qs, np.float32)
    round_trip_mm, round_trip_deg = 0., 0.
    for q_i, p, r in zip(qs, xyz, rots):
        u_xyz, u_rot = mapper.ur5_from_panda(*mapper.kin.pose(q_i.astype(float)))
        round_trip_mm = max(round_trip_mm, np.linalg.norm(u_xyz - p) * 1000)
        round_trip_deg = max(round_trip_deg, angle_between(u_rot, r))
    limit_margin_deg = float(np.degrees(np.min(np.minimum(qs - mapper.kin.limits[:, 0], mapper.kin.limits[:, 1] - qs))))
    if limit_margin_deg < 2:
        notes.append(f'Franka joint within {limit_margin_deg:.1f} deg of its limit')
    if round_trip_mm > args.max_ik_error_mm or round_trip_deg > args.max_ik_error_deg:
        raise ValueError(f'round trip back to UR5 off by {round_trip_mm:.2f} mm / {round_trip_deg:.2f} deg')
    if worst_mm > args.max_ik_error_mm or worst_deg > args.max_ik_error_deg:
        raise ValueError(f'IK error {worst_mm:.2f} mm / {worst_deg:.2f} deg exceeds limits')

    actions = np.concatenate([np.vstack([qs[1:], qs[-1:]]), grip_cmd[:, None]], axis=1).astype(np.float32)

    images = {}
    for name, key in zip(('exterior', 'wrist'), IMAGE_KEYS):
        decoded = read_frames(cams[name][0], frame_idx[name])
        stack = []
        for i in frame_idx[name]:
            image = cv2.cvtColor(decoded[int(i)], cv2.COLOR_BGR2RGB)
            if name == 'wrist' and args.rotate_wrist:
                image = cv2.rotate(image, cv2.ROTATE_180)
            stack.append(resize_with_pad(image, args.image_size))
        images[key] = np.asarray(stack, np.uint8)

    return {
        **images,
        'observation/joint_position': qs,
        'observation/gripper_position': grip_obs[:, None].astype(np.float32),
        'actions': actions,
        'prompt': args.prompt,
        'ur5_tcp_pose': (ur5_pose := np.concatenate([xyz, [matrix_to_rotvec(r) for r in rots]], axis=1).astype(np.float32)),
        'ur5_joint_position': ur5_q.astype(np.float32),
        'ur5_cmd_velocity': ur5_cmd.astype(np.float32),
        'ur5_action_tcp_pose': np.vstack([ur5_pose[1:], ur5_pose[-1:]]),
        't_rel': (grid - grid[0]).astype(np.float32),
    }, {
        'episode': folder.name, 'frames': len(qs), 'duration_s': round(float(grid[-1] - grid[0]), 2),
        'outcome': meta.get('outcome'), 'layout': meta.get('layout'),
        'ik_max_error_mm': round(worst_mm, 4), 'ik_max_error_deg': round(worst_deg, 4),
        'round_trip_max_mm': round(round_trip_mm, 4), 'round_trip_max_deg': round(round_trip_deg, 4),
        'franka_limit_margin_deg': round(limit_margin_deg, 1),
        'max_radius_m': round(float(np.hypot(xyz[:, 0], xyz[:, 1]).max()), 3),
        'gripper_commands': int(np.abs(np.diff(grip_cmd)).sum()), 'notes': notes,
    }


def write_lerobot(repo_id, root, episodes, fps, image_size):
    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
    features = {
        'exterior_image_1_left': {'dtype': 'image', 'shape': (image_size, image_size, 3), 'names': ['height', 'width', 'channel']},
        'wrist_image_left': {'dtype': 'image', 'shape': (image_size, image_size, 3), 'names': ['height', 'width', 'channel']},
        'joint_position': {'dtype': 'float32', 'shape': (7,), 'names': ['joint_position']},
        'gripper_position': {'dtype': 'float32', 'shape': (1,), 'names': ['gripper_position']},
        'actions': {'dtype': 'float32', 'shape': (8,), 'names': ['actions']},
    }
    dataset = LeRobotDataset.create(repo_id=repo_id, root=root, fps=fps, robot_type='panda', features=features)
    for data in episodes:
        for i in range(len(data['actions'])):
            frame = {'exterior_image_1_left': data[IMAGE_KEYS[0]][i], 'wrist_image_left': data[IMAGE_KEYS[1]][i],
                     'joint_position': data['observation/joint_position'][i],
                     'gripper_position': data['observation/gripper_position'][i], 'actions': data['actions'][i]}
            try:
                dataset.add_frame({**frame, 'task': data['prompt']})
            except (TypeError, KeyError, ValueError):
                dataset.add_frame(frame)
        try:
            dataset.save_episode()
        except TypeError:
            dataset.save_episode(task=data['prompt'])
    return dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('demos', type=Path, help='folder with episode_XXXX/ from pusht_phone_teleop.py')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--reference', type=Path, default=DEFAULT_REFERENCE,
                        help='UR5/Franka start pair used at inference (default: yaw -90 reference)')
    parser.add_argument('--fk', choices=('mujoco', 'dh'), default='mujoco')
    parser.add_argument('--panda-xml', type=Path, default=Path('droid_panda_fk.xml'))
    parser.add_argument('--prompt', default='Push the T-shaped block to the target.')
    parser.add_argument('--fps', type=float, default=15.)
    parser.add_argument('--image-size', type=int, default=224)
    parser.add_argument('--rotate-wrist', action='store_true', help='rotate wrist images 180 deg (match runner flag)')
    parser.add_argument('--include-failures', action='store_true', help='also convert outcome=failure/aborted')
    parser.add_argument('--no-trim-idle', dest='trim_idle', action='store_false')
    parser.add_argument('--max-ik-error-mm', type=float, default=1.)
    parser.add_argument('--max-ik-error-deg', type=float, default=1.)
    parser.add_argument('--max-frame-gap', type=float, default=.1, help='warn above this camera gap (s)')
    parser.add_argument('--lerobot-repo-id', help='also write a LeRobot dataset with this repo id')
    parser.add_argument('--review', type=Path, help='review.json with a "train" list of episode numbers '
                                                    '(default: <demos>/review.json if it exists)')
    parser.add_argument('--no-review', action='store_true', help='ignore review.json, convert every success')
    args = parser.parse_args()
    review = args.review or (args.demos / 'review.json')
    train = None
    if not args.no_review and review.exists():
        train = {int(n) for n in json.loads(review.read_text(encoding='utf-8'))['train']}
        print(f'Review list {review}: {len(train)} episodes marked for training')

    reference = json.loads(args.reference.read_text(encoding='utf-8'))
    kin = MujocoPanda(args.panda_xml) if args.fk == 'mujoco' else DHPanda()
    mapper = Mapper(kin, reference)
    print(f'Kinematics: {kin.name}')
    print(f'Reference: {args.reference.name}  yaw {reference["frame_yaw_deg"]} deg  '
          f'Panda ref TCP {np.round(mapper.panda_ref_xyz, 4)}')
    if 'franka_ik_target_xyz_m' in reference and args.fk == 'mujoco':
        err = np.linalg.norm(mapper.panda_ref_xyz - np.asarray(reference['franka_ik_target_xyz_m'])) * 1000
        print(f'Reference FK check vs stored target: {err:.3f} mm')

    args.out.mkdir(parents=True, exist_ok=True)
    summary, converted, lerobot_eps = [], 0, []
    for folder in sorted(args.demos.glob('episode_*')):
        if not (folder / 'meta.json').exists():
            continue
        outcome = json.loads((folder / 'meta.json').read_text(encoding='utf-8')).get('outcome')
        if train is not None and int(folder.name.split('_')[1]) not in train:
            summary.append({'episode': folder.name, 'skipped': 'not in review train list'})
            continue
        if outcome != 'success' and not args.include_failures:
            summary.append({'episode': folder.name, 'skipped': f'outcome={outcome}'})
            continue
        try:
            data, info = convert_episode(folder, mapper, args)
        except Exception as error:
            summary.append({'episode': folder.name, 'error': str(error)})
            print(f'{folder.name}: FAILED - {error}')
            continue
        np.savez_compressed(args.out / f'{folder.name}.npz', **{k.replace('/', '.'): v for k, v in data.items()})
        if args.lerobot_repo_id:
            lerobot_eps.append(data)
        summary.append(info)
        converted += 1
        print(f'{folder.name}: {info["frames"]} steps, IK max {info["ik_max_error_mm"]} mm, '
              f'round trip {info["round_trip_max_mm"]} mm, r max {info["max_radius_m"]} m, '
              f'Franka limit margin {info["franka_limit_margin_deg"]} deg'
              + (' | ' + '; '.join(info['notes']) if info['notes'] else ''))

    if lerobot_eps:
        write_lerobot(args.lerobot_repo_id, args.out / 'lerobot', lerobot_eps, int(args.fps), args.image_size)
        print('LeRobot dataset written to', args.out / 'lerobot')
    (args.out / 'conversion_summary.json').write_text(json.dumps({
        'source': str(args.demos), 'review': None if train is None else str(review), 'reference': str(args.reference), 'kinematics': kin.name,
        'fps': args.fps, 'prompt': args.prompt, 'rotate_wrist': args.rotate_wrist,
        'npz_keys': 'observation.exterior_image_1_left, observation.wrist_image_left, observation.joint_position, '
                    'observation.gripper_position, actions, prompt, t_rel; UR5-native: ur5_tcp_pose, '
                    'ur5_joint_position, ur5_cmd_velocity, ur5_action_tcp_pose',
        'action_definition': 'actions[t,:7] = Franka joint position at step t+1 (absolute rad); '
                             'actions[t,7] = commanded gripper (1 closed, 0 open)',
        'episodes': summary,
    }, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'Converted {converted} episode(s) -> {args.out}')
    return 0 if converted else 1


if __name__ == '__main__':
    sys.exit(main())
