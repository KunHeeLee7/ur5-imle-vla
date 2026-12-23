"""Return from a known drawer-run endpoint to the live demo start."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation, Slerp

from ur5_drawer_follower import DEMO_START
from ur5_fullscale_blended import controller_ik, dashboard, exchange, execution_body, require_idle, snapshot
from ur5_go_drawer_start import JOINTS, pose_error


# Physical endpoint read from the controller after the first successful live run.
LEGACY_POSE = [0.302390, -0.286688, 0.191199, 2.347198, -2.046929, 0.118513]
LEGACY_JOINTS = [2.116651, -1.808704, 1.970795, -1.812626, -1.570377, 5.121931]


def near_pose(pose, expected, position_limit=.004, angle_limit=3.):
    distance, angle = pose_error(np.asarray(pose), np.asarray(expected))
    return distance <= position_limit and angle <= np.radians(angle_limit)


def known_endpoint(state, log_root):
    candidates = [(LEGACY_POSE, LEGACY_JOINTS)]
    for path in sorted(log_root.glob('*/live_status.json'), reverse=True):
        info = json.loads(path.read_text(encoding='utf-8'))
        if info.get('result') == 'completed' and info.get('ur5_final_state'):
            final = info['ur5_final_state']
            if np.allclose(final['TCP'], state['TCP'], rtol=0, atol=1e-5):
                candidates.append((final['POSE'], final['JOINTS']))
    return any(near_pose(state['POSE'], pose) and np.linalg.norm(state['JOINTS'] - joints) < .025
               for pose, joints in candidates)


def plan_return(start):
    # Lift in place first. Translate and orient near the established demo height.
    high = max(.410, start[2])
    lift = start.copy()
    lift[2] = high
    above = DEMO_START.copy()
    above[2] = high
    corners = np.array([start, lift, above, DEMO_START])
    dense, endpoints = [start], []
    for a, b in zip(corners[:-1], corners[1:]):
        distance, angle = pose_error(a, b)
        if distance < 1e-5 and angle < 1e-5:
            continue
        n = max(1, int(np.ceil(distance / .008)), int(np.ceil(angle / np.radians(2))))
        t = np.linspace(0., 1., n+1)[1:]
        rotations = Slerp([0., 1.], Rotation.from_rotvec(np.array([a[3:], b[3:]])))(t)
        dense.extend(np.c_[a[:3] + t[:, None] * (b[:3]-a[:3]), rotations.as_rotvec()])
        endpoints.append(len(dense)-1)
    return np.array(dense), endpoints


def restore_drawer_start(ip, log_root, execute=False, cancelled=lambda: False):
    require_idle(ip)
    state = snapshot(ip)
    if near_pose(state['POSE'], DEMO_START):
        print('READY: UR5 is already at the drawer start.', flush=True)
        return
    if not known_endpoint(state, log_root):
        raise RuntimeError('UR5 is outside the recognized drawer endpoint and start. No return sent.')

    poses, endpoints = plan_return(state['POSE'])
    xyz = poses[:, :3]
    if (np.any(xyz < [-.04, -.45, .15]) or np.any(xyz > [.35, -.12, .43])
            or np.min(np.linalg.norm(xyz[:, :2], axis=1)) < .15):
        raise RuntimeError('Return path exceeds the air-demo envelope.')
    joints = controller_ik(ip, poses)
    if (np.max(np.abs(joints[0]-state['JOINTS'])) > .035
            or np.max(np.abs(np.diff(joints, axis=0))) > .12
            or np.min(np.abs(np.sin(joints[:, 4]))) < .15):
        raise RuntimeError('Return IK failed the joint continuity or wrist check.')
    print(f'Drawer return IK checked: {len(poses)} poses.', flush=True)
    if not execute:
        return

    deadline = time.monotonic() + 3.
    while time.monotonic() < deadline and not cancelled():
        if dashboard(ip, 'running').endswith('false'):
            break
        time.sleep(.15)
    if cancelled():
        raise InterruptedError('Drawer return cancelled before motion.')
    require_idle(ip)
    checked = pd.DataFrame(joints, columns=JOINTS)
    sparse = checked.iloc[[0, *endpoints]].assign(blend_m=0.)
    meta = {'start_joints': state['JOINTS'], 'tcp': state['TCP'], 'approach_q': None}
    print('REAL MOTION: returning UR5 to the drawer start.', flush=True)
    exchange(ip, lambda host, port: execution_body(meta, sparse, checked, host, port),
             timeout=90, motion=True, cancelled=cancelled)
    if not near_pose(snapshot(ip)['POSE'], DEMO_START):
        raise RuntimeError('Return ended outside the drawer start tolerance.')
    print('READY: drawer start verified.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ip', default='192.0.2.10')
    parser.add_argument('--log-root', type=Path, default=Path('eval'))
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    restore_drawer_start(args.ip, args.log_root, args.execute)
