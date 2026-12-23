"""UR5 CB3: prepare a full-scale air-replay path, then explicitly execute it.

No credentials are stored. Default mode performs state reads and controller IK
queries only. This is trajectory replay, not closed-loop real-world manipulation.
Default frame mapping preserves the earlier assumption of parallel world axes.
Nominal TCP and pointwise safety checks do not provide collision checking.
"""
import argparse
import ast
import hashlib
import json
import math
import socket
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation, Slerp

EXPECTED_TCP = np.array([0, 0, .174, 0, 0, 0.])


def vector(text):
    result = np.asarray(ast.literal_eval(text.removeprefix('p')), dtype=float)
    if result.shape != (6,) or not np.isfinite(result).all():
        raise ValueError('Invalid robot state: ' + text)
    return result


def literal(values, pose=False):
    return ('p' if pose else '') + '[' + ','.join(f'{v:.10f}' for v in values) + ']'


def dashboard(ip, command):
    with socket.create_connection((ip, 29999), timeout=5) as conn:
        conn.settimeout(5)
        with conn.makefile('r') as reader:
            reader.readline()
            conn.sendall((command + '\n').encode('ascii'))
            return reader.readline().strip()


def require_idle(ip):
    states = {cmd: dashboard(ip, cmd) for cmd in ['robotmode', 'safetymode', 'running']}
    print(states, flush=True)
    if not states['robotmode'].endswith('RUNNING'):
        raise RuntimeError('Robot is not ready. No automatic power/brake operation.')
    if not states['safetymode'].endswith('NORMAL'):
        raise RuntimeError('Safety mode is not NORMAL.')
    if not states['running'].lower().endswith('false'):
        raise RuntimeError('Another program is running. No program was sent.')


def cancellable_feedback(conn, cancelled, timeout):
    conn.settimeout(.2)
    pending = bytearray()
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if cancelled():
            raise InterruptedError('Robot motion cancelled from the viewer.')
        try:
            chunk = conn.recv(4096)
        except socket.timeout:
            continue
        if not chunk:
            return
        pending.extend(chunk)
        while b'\n' in pending:
            line, _, pending = pending.partition(b'\n')
            yield line.decode('ascii').strip()
    raise TimeoutError('Controller motion feedback timed out.')


def exchange(ip, body_builder, timeout=30, motion=False, cancelled=None, on_feedback=None):
    """Send one primary program; require a callback and explicit DONE response."""
    sent = False
    try:
        with socket.create_connection((ip, 30002), timeout=5) as sender:
            with socket.socket() as server:
                server.bind((sender.getsockname()[0], 0))
                server.listen(1)
                server.settimeout(15)
                host, port = server.getsockname()
                script = body_builder(host, port)
                if cancelled is not None and cancelled():
                    raise InterruptedError('Robot motion cancelled before transmission.')
                sender.sendall(script.encode('ascii'))
                sent = True
                conn, _ = server.accept()
                rows = []
                with conn:
                    conn.settimeout(timeout)
                    with conn.makefile('r') as reader:
                        feedback = reader if cancelled is None else cancellable_feedback(conn, cancelled, timeout)
                        for raw in feedback:
                            line = raw.strip()
                            if line == 'DONE':
                                return rows
                            if line.startswith(('FAIL:', 'SKIPPED')):
                                raise RuntimeError(line)
                            if on_feedback is not None:
                                on_feedback(line, conn)
                            rows.append(line)
                            if not line.startswith('Q:'):
                                print(line, flush=True)
                raise RuntimeError('Feedback closed without DONE.')
    except (Exception, KeyboardInterrupt):
        if motion and sent:
            try:
                print('Requesting Dashboard stop:', dashboard(ip, 'stop'), flush=True)
            except Exception as error:
                print('STOP REQUEST FAILED:', error, flush=True)
            print('Verify standstill on the pendant; software stop is not an emergency stop.', flush=True)
        raise


def snapshot(ip):
    def build(host, port):
        return f'''def read_replay_state():
  if socket_open("{host}", {port}, "fb"):
    socket_send_line(str_cat("TCP:", to_str(get_tcp_offset())), "fb")
    socket_send_line(str_cat("POSE:", to_str(get_actual_tcp_pose())), "fb")
    socket_send_line(str_cat("JOINTS:", to_str(get_actual_joint_positions())), "fb")
    socket_send_line("DONE", "fb")
    socket_close("fb")
  end
end
'''
    lines = exchange(ip, build)
    result = dict(line.split(':', 1) for line in lines)
    result = {key: vector(result[key]) for key in ['TCP', 'POSE', 'JOINTS']}
    if not np.allclose(result['TCP'], EXPECTED_TCP, atol=1e-5, rtol=0):
        raise RuntimeError('Active TCP differs from the verified 174 mm TCP.')
    return result


def simplify(xyz, rotations, times, pos_tol=.0015, angle_tol_deg=1., max_segment=.04):
    """RDP using BOTH linear-position and SLERP-orientation approximation errors."""
    keep = {0, len(xyz)-1}
    stack = [(0, len(xyz)-1)]
    while stack:
        a, b = stack.pop()
        if b-a <= 1:
            continue
        weights = (times[a:b+1]-times[a])/(times[b]-times[a])
        linear = xyz[a] + weights[:, None]*(xyz[b]-xyz[a])
        interpolated = Slerp([0., 1.], rotations[[a, b]])(weights)
        pe = np.linalg.norm(xyz[a:b+1]-linear, axis=1)/pos_tol
        ae = (interpolated.inv()*rotations[a:b+1]).magnitude()/math.radians(angle_tol_deg)
        error = np.maximum(pe, ae)
        idx = a+1+int(np.argmax(error[1:-1]))
        if error[idx-a] > 1.000001:
            split = idx
        elif np.linalg.norm(xyz[b]-xyz[a]) > max_segment:
            split = (a+b)//2
        else:
            continue
        keep.add(split)
        stack.extend([(a, split), (split, b)])
    return np.array(sorted(keep), dtype=int)


def blend_radii(xyz, cap=.004, fraction=.2):
    radii = np.zeros(len(xyz))
    for i in range(1, len(xyz)-1):
        u, v = xyz[i]-xyz[i-1], xyz[i+1]-xyz[i]
        a, b = np.linalg.norm(u), np.linalg.norm(v)
        if min(a, b) < 1e-4:
            continue
        cosine = np.dot(u, v)/(a*b)
        if cosine < math.cos(math.radians(140)):
            continue  # Preserve a stop at near-reversals.
        radii[i] = min(cap, fraction*a, fraction*b)
    return radii


def make_targets(df, start_pose, min_z=.15, yaw_deg=0.):
    xyz = df[['x_m', 'y_m', 'z_m']].to_numpy(dtype=float)
    quats = df[['qx', 'qy', 'qz', 'qw']].to_numpy(dtype=float)
    times = df.sim_time_s.to_numpy(dtype=float)
    if len(df) < 2 or not np.isfinite(np.c_[xyz, quats, times]).all():
        raise ValueError('Source CSV is invalid.')
    if np.any(np.diff(times) <= 0) or np.max(np.abs(np.linalg.norm(quats, axis=1)-1)) > .01:
        raise ValueError('Source timestamps or quaternion norms are invalid.')
    source_rot = Rotation.from_quat(quats)
    frame = Rotation.from_euler('z', yaw_deg, degrees=True)
    displacement = frame.apply(xyz-xyz[0])  # Full scale: no 0.2 multiplier.
    lift = max(0., min_z-(start_pose[2]+displacement[:, 2].min()))
    if lift > .25:
        raise ValueError('Required clearance lift exceeds 250 mm; reposition manually.')
    anchor = start_pose[:3] + [0, 0, lift]
    target_xyz = anchor+displacement
    target_rot = frame*source_rot*source_rot[0].inv()*frame.inv()*Rotation.from_rotvec(start_pose[3:])
    if np.linalg.norm(target_xyz[:, :2], axis=1).min() < .15:
        raise ValueError('Path enters a 150 mm base-axis exclusion cylinder.')
    targets = np.c_[target_xyz, target_rot.as_rotvec()]
    ids = simplify(target_xyz, target_rot, times)
    radii = blend_radii(target_xyz[ids])
    # All intermediate lift points are checked, although execution uses one straight approach.
    n = int(math.ceil(lift/.01))
    approach = np.array([np.r_[start_pose[:3]+[0, 0, lift*(i+1)/n], start_pose[3:]]
                         for i in range(n)], dtype=float).reshape(-1, 6)
    return targets, ids, radii, approach, lift


def controller_ik(ip, poses):
    targets = '['+','.join(literal(p, pose=True) for p in poses)+']'
    def build(host, port):
        return f'''def check_full_path():
  if socket_open("{host}", {port}, "fb"):
    targets = {targets}
    q_near = get_actual_joint_positions()
    i = 0
    valid = True
    while i < length(targets) and valid:
      if get_inverse_kin_has_solution(targets[i], qnear=q_near):
        candidate = get_inverse_kin(targets[i], qnear=q_near)
        if is_within_safety_limits(candidate):
          socket_send_line(str_cat("Q:", to_str(candidate)), "fb")
          q_near = candidate
          i = i + 1
        else:
          valid = False
        end
      else:
        valid = False
      end
      sync()
    end
    if not valid:
      socket_send_line(str_cat("FAIL:", to_str(i)), "fb")
    end
    socket_send_line("DONE", "fb")
    socket_close("fb")
  end
end
'''
    rows = exchange(ip, build)
    q = np.array([vector(line[2:]) for line in rows if line.startswith('Q:')])
    if q.shape != (len(poses), 6):
        raise RuntimeError('Incomplete IK feedback.')
    return q


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(args):
    require_idle(args.ip)
    state = snapshot(args.ip)
    source = Path(args.source).resolve()
    df = pd.read_csv(source)
    targets, ids, radii, approach, lift = make_targets(df, state['POSE'], yaw_deg=args.yaw)
    print(f'Full scale, {len(df)} -> {len(ids)} waypoints; approach lift={lift*1000:.1f} mm', flush=True)
    print('TCP bounds mm:', np.round(targets[:, :3].min(axis=0)*1000, 1),
          np.round(targets[:, :3].max(axis=0)*1000, 1), flush=True)
    all_poses = np.vstack([approach, targets])
    all_q = controller_ik(args.ip, all_poses)
    max_jump = np.degrees(np.abs(np.diff(np.vstack([state['JOINTS'], all_q]), axis=0))).max()
    if max_jump > 12:
        raise RuntimeError(f'Dense-path IK jump too large: {max_jump:.2f} deg')
    if np.min(np.abs(np.sin(all_q[:, 4]))) < .15:
        raise RuntimeError('Path is too close to a wrist singular configuration.')
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    dense = pd.DataFrame(targets, columns=['x_m','y_m','z_m','rx_rad','ry_rad','rz_rad'])
    for i in range(6):
        dense[f'q{i+1}_rad'] = all_q[len(approach):, i]
    dense.to_csv(out/'dense_checked.csv', index=False)
    sparse = dense.iloc[ids].copy()
    sparse['source_index'] = ids
    sparse['blend_m'] = radii
    sparse.to_csv(out/'waypoints.csv', index=False)
    meta = {
        'created': datetime.now().isoformat(), 'ip': args.ip,
        'source': str(source), 'source_sha256': digest(source), 'scale': 1.0,
        'axis_assumption': 'parallel world axes, plus configured yaw', 'yaw_deg': args.yaw,
        'start_pose': state['POSE'].tolist(), 'start_joints': state['JOINTS'].tolist(),
        'tcp': state['TCP'].tolist(), 'approach_lift_m': lift,
        'approach_q': all_q[len(approach)-1].tolist() if len(approach) else None,
        'max_dense_joint_jump_deg': float(max_jump),
        'speed_m_s': .04, 'acceleration_m_s2': .10,
        'dense_sha256': digest(out/'dense_checked.csv'),
        'waypoints_sha256': digest(out/'waypoints.csv'),
    }
    (out/'plan.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection='3d')
    ax.plot(*targets[:, :3].T, label='Full-scale TCP path')
    ax.scatter(*targets[ids, :3].T, s=12, label='Reduced waypoints')
    ax.scatter(*state['POSE'][:3], marker='x', s=70, label='Current TCP')
    ax.plot([state['POSE'][0], targets[0,0]], [state['POSE'][1], targets[0,1]],
            [state['POSE'][2], targets[0,2]], '--', label='Clearance approach')
    ax.set(xlabel='UR base X (m)', ylabel='UR base Y (m)', zlabel='UR base Z (m)')
    ax.legend(); fig.tight_layout(); fig.savefig(out/'preview.png', dpi=160); plt.close(fig)
    print(f'IK OK: {len(all_poses)} poses, max adjacent joint change={max_jump:.3f} deg')
    print(f'Blend radii: {radii.max()*1000:.2f} mm max; {np.count_nonzero(radii)} blended points')
    print('PLAN:', out)
    print('PREPARED ONLY. NO MOTION COMMAND WAS SENT.')


def execution_body(meta, sparse, dense, host, port):
    flat = '['+','.join(f'{v:.10f}' for v in dense[[f'q{i}_rad' for i in range(1,7)]].to_numpy().ravel())+']'
    prelude = f'''def replay_fullscale_blended():
  if socket_open("{host}", {port}, "fb"):
    socket_send_line("CONNECTED", "fb")
    expected_q = {literal(meta['start_joints'])}
    expected_tcp = {literal(meta['tcp'])}
    current_q = get_actual_joint_positions()
    current_tcp = get_tcp_offset()
    valid = True
    i = 0
    difference_sq = 0.0
    while i < 6:
      difference = current_q[i] - expected_q[i]
      difference_sq = difference_sq + difference * difference
      if norm(current_tcp[i] - expected_tcp[i]) > 0.00001:
        valid = False
      end
      i = i + 1
    end
    if difference_sq > 0.0004:
      valid = False
    end
    values = {flat}
    i = 0
    while i < {len(dense)} and valid:
      j = 6 * i
      q = [values[j], values[j+1], values[j+2], values[j+3], values[j+4], values[j+5]]
      if not is_within_safety_limits(q):
        valid = False
      end
      i = i + 1
      sync()
    end
    if valid:
      socket_send_line("START", "fb")
'''
    moves = []
    if meta['approach_q'] is not None:
        moves.append(f"      movel({literal(meta['approach_q'])}, a=0.08, v=0.025, r=0)")
    # No feedback waits, sync calls or stop-at-every-point commands between blends.
    for _, row in sparse.iloc[1:].iterrows():
        q = row[[f'q{i}_rad' for i in range(1,7)]].to_numpy(dtype=float)
        moves.append(f"      movel({literal(q)}, a=0.10, v=0.04, r={row.blend_m:.8f})")
    return prelude+'\n'.join(moves)+'''
      socket_send_line("DONE", "fb")
    else:
      socket_send_line("SKIPPED: start pose, TCP or safety limits changed", "fb")
    end
    socket_close("fb")
  end
end
'''


def execute(args):
    out = Path(args.out).resolve()
    meta = json.loads((out/'plan.json').read_text(encoding='utf-8'))
    if meta['ip'] != args.ip:
        raise RuntimeError('Robot IP differs from prepared plan.')
    for name, key in [('dense_checked.csv','dense_sha256'), ('waypoints.csv','waypoints_sha256')]:
        if digest(out/name) != meta[key]:
            raise RuntimeError('Prepared file changed: '+name)
    if digest(Path(meta['source'])) != meta['source_sha256']:
        raise RuntimeError('Source trajectory changed.')
    require_idle(args.ip)
    state = snapshot(args.ip)
    if np.linalg.norm(state['JOINTS']-meta['start_joints']) > .02:
        raise RuntimeError('Start posture changed. Re-run preparation; no return move was sent.')
    if np.linalg.norm(state['POSE'][:3]-np.array(meta['start_pose'])[:3]) > .003:
        raise RuntimeError('Start TCP position changed. Re-run preparation.')
    dense, sparse = pd.read_csv(out/'dense_checked.csv'), pd.read_csv(out/'waypoints.csv')
    if not np.isfinite(dense.to_numpy()).all() or not np.isfinite(sparse.to_numpy()).all():
        raise ValueError('Prepared file contains invalid numbers.')
    print('REAL MOTION: full scale, 0.04 m/s, up to 4 mm blends; gripper unchanged.', flush=True)
    print('Clearance lift m:', meta['approach_lift_m'], flush=True)
    exchange(args.ip, lambda host, port: execution_body(meta, sparse, dense, host, port),
             timeout=180, motion=True)
    print('DONE received. Final waypoint has r=0.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ip', default='192.0.2.10')
    parser.add_argument('--source', default='eval/plate_tcp_01/tcp.csv')
    parser.add_argument('--out', default='eval/plate_fullscale_blended')
    parser.add_argument('--yaw', type=float, default=0., help='Franka-world to UR-base yaw assumption')
    parser.add_argument('--execute', action='store_true', help='Explicitly send REAL motion')
    args = parser.parse_args()
    if args.execute:
        execute(args)
    else:
        prepare(args)


if __name__ == '__main__':
    main()
