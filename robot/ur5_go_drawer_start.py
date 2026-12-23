"""Return from the demonstrated plate endpoint to the drawer start on UR5 CB3."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

from ur5_drawer_follower import DEMO_START
from ur5_fullscale_blended import (
    controller_ik, dashboard, digest, exchange, execution_body, require_idle, snapshot,
)


POSE = ['x_m', 'y_m', 'z_m', 'rx_rad', 'ry_rad', 'rz_rad']
JOINTS = [f'q{i}_rad' for i in range(1, 7)]


def pose_error(actual, expected):
    translation = np.linalg.norm(actual[:3] - expected[:3])
    rotation = Rotation.from_rotvec(actual[3:]).inv() * Rotation.from_rotvec(expected[3:])
    return translation, rotation.magnitude()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ip', default='192.0.2.10')
    parser.add_argument('--plan', type=Path, default=Path('eval/plate_fullscale_blended_v1'))
    parser.add_argument('--execute', action='store_true', help='Move the real arm after preflight')
    args = parser.parse_args()
    info = json.loads((args.plan / 'plan.json').read_text())
    if info['ip'] != args.ip:
        raise ValueError('Plate plan belongs to a different controller.')
    routes = []
    for name, key in [('dense_checked.csv', 'dense_sha256'), ('waypoints.csv', 'waypoints_sha256')]:
        path = args.plan / name
        if digest(path) != info[key]:
            raise ValueError(f'Saved plate path changed: {path}')
        routes.append(pd.read_csv(path).iloc[::-1].reset_index(drop=True))
    dense, sparse = routes
    require_idle(args.ip)
    state = snapshot(args.ip)
    distance, angle = pose_error(state['POSE'], DEMO_START)
    if distance <= .003 and angle <= np.radians(2):
        print('READY: already at drawer start.')
        return

    endpoint = sparse.loc[0, POSE].to_numpy(dtype=float)
    position_error, angle_error = pose_error(state['POSE'], endpoint)
    joint_error = np.linalg.norm(state['JOINTS'] - sparse.loc[0, JOINTS].to_numpy(dtype=float))
    if position_error > .003 or angle_error > np.radians(2) or joint_error > .015:
        raise RuntimeError('Current posture is outside the recorded plate endpoint. No move sent.')

    # Recheck the complete return path using the current IK branch.
    poses = dense[POSE].to_numpy(dtype=float)
    if np.linalg.norm(poses[-1, :3] - DEMO_START[:3]) > .015:
        raise RuntimeError('The final transition to the drawer start exceeds 15 mm.')
    joints = controller_ik(args.ip, np.vstack([poses, DEMO_START]))
    if np.max(np.abs(np.diff(np.vstack([state['JOINTS'], joints]), axis=0))) > .12:
        raise RuntimeError('IK joint jump exceeds the return limit.')
    if np.min(np.abs(np.sin(joints[:, 4]))) < .15:
        raise RuntimeError('Return path approaches the wrist singularity.')
    if np.max(np.abs(joints[:-1] - dense[JOINTS].to_numpy(dtype=float))) > .025:
        raise RuntimeError('Revalidated IK differs from the previously used joint path.')

    final = pd.DataFrame([np.r_[DEMO_START, joints[-1]]], columns=POSE + JOINTS)
    checked = pd.DataFrame(joints, columns=JOINTS)
    sparse = pd.concat([sparse, final.assign(blend_m=0.)], ignore_index=True)
    print(f'Return checked: {len(joints)} poses, {len(sparse)-1} motion waypoints.', flush=True)
    # The IK script acknowledges DONE just before the controller marks it idle.
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline:
        if dashboard(args.ip, 'running').strip().lower() == 'program running: false':
            break
        time.sleep(.15)
    require_idle(args.ip)
    if not args.execute:
        print('CHECK ONLY. NO MOTION SENT.')
        return
    meta = {'start_joints': state['JOINTS'], 'tcp': state['TCP'], 'approach_q': None}
    print('REAL MOTION: reversing the plate path to the drawer start.', flush=True)
    exchange(args.ip, lambda host, port: execution_body(meta, sparse, checked, host, port),
             timeout=180, motion=True)
    arrived = snapshot(args.ip)
    distance, angle = pose_error(arrived['POSE'], DEMO_START)
    if distance > .003 or angle > np.radians(2):
        raise RuntimeError('Motion ended outside the drawer start tolerance.')
    print(f'READY: drawer start verified ({distance*1000:.2f} mm, {np.degrees(angle):.2f} deg).')


if __name__ == '__main__':
    main()
