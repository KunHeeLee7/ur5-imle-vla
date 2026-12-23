"""Preview DROID targets or execute one reviewed target per Enter on UR5 CB3."""
import argparse
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import select
import sys
import time

import cv2
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares

from robotiq_drawer_gripper import RobotiqDrawerGripper
from ur5_fullscale_blended import EXPECTED_TCP, blend_radii, dashboard, exchange, literal, require_idle, snapshot, vector


AUTO_ACTIONS_PER_INFERENCE = 12
# Measured table contact (40.2 mm) plus 5 mm clearance at the grasp orientation.
DEFAULT_PRE_GRIP_MIN_TCP_Z = 0.0452
# Floor for every policy waypoint (base-frame TCP Z). Set 2026-12-17 after runs reached 23-25 mm on the padded cloth; raised to 25 mm after the cloth was removed.
DEFAULT_MIN_TCP_Z = 0.025
GRIP_CLOSE_THRESHOLD = .65
# Auto-mode Cartesian motion between policy waypoints (set from --move-* options).
MOVE_SPEED = .04
MOVE_ACCEL = .10
BLEND_CAP = .004
BLEND_FRACTION = .2
# A policy CLOSE above this TCP Z (m) is ignored; set from --close-max-z.
CLOSE_MAX_Z = None
# Console shows only lines starting with these; everything goes to the detail log.
CONSOLE_PREFIXES = ('CHUNK ', 'GRIP_STATE', 'GRIP_RISING', 'GRIP_GATED', 'Robotiq step', 'TCP_FLOOR', 'Requesting Dashboard stop', 'Verify standstill',
                    'STOP', 'Ended', 'Camera interrupted', 'Both camera', 'FAIL', 'SKIPPED', 'Motion:', 'TCP Z floor',
                    'Detail log:', 'Wrist-flipped start', 'Loading DROID policy', 'Automatic loop active', 'Start reference error',
                    'Returning UR5', 'Preview mode', 'Physical mode', 'UR5 did not', 'Stopped', 'Startup movej')


class ConsoleFilter:
    """Write every line to the detail log; pass only key lines to the console."""
    def __init__(self, console, detail):
        self.console, self.detail, self.pending = console, detail, ''

    def write(self, text):
        self.detail.write(text)
        self.pending += text
        while '\n' in self.pending:
            line, self.pending = self.pending.split('\n', 1)
            if line.lstrip().startswith(CONSOLE_PREFIXES):
                self.console.write(line + '\n')
        return len(text)

    def flush(self):
        self.detail.flush()
        self.console.flush()

    def isatty(self):
        return self.console.isatty()

    def fileno(self):
        return self.console.fileno()


def chunk_summary(chunk, cycle_s, targets, kept, grips, events, close_threshold):
    shown = kept if len(kept) <= 4 else [i for i in (3, 7, 11) if i < len(targets)]
    tcp = ' '.join(f'{i+1}:[{targets[i][0]*1000:.0f} {targets[i][1]*1000:.0f} {targets[i][2]*1000:.0f}]' for i in shown)
    if len(kept) > len(shown):
        tcp += f' (+{len(kept)-len(shown)} pts)'
    peak = int(np.argmax(grips))
    grip = f'grip max {grips[peak]:.2f}@{peak+1}'
    acts = ' '.join(f'{"CLOSE" if g == 255 else "OPEN"}@{i}' for i, g in sorted(events.items()))
    return f'CHUNK {chunk:3d} | {cycle_s:4.1f}s | TCP mm {tcp} | {grip} (close>={close_threshold})' + (f' | {acts}' if acts else '')
GRIP_OPEN_THRESHOLD = .35
START_Q = np.array([0., -.4, 0., -2., 0., 1.6, .8], dtype=np.float32)
STEP_M = .005
TOTAL_M = .020
STEP_ANGLE = np.radians(2.)
TOTAL_ANGLE = np.radians(5.)
# Both cameras report serial SN0001, so by-path is the only stable name. Verified 2026-12-17 by snapshot.
WRIST_CAMERA = '/dev/v4l/by-path/pci-0000:05:00.3-usb-0:1:1.0-video-index0'
EXTERIOR_CAMERA = '/dev/v4l/by-path/pci-0000:0a:00.4-usb-0:1:1.0-video-index0'


class CameraInputError(RuntimeError):
    pass


class PandaKinematics:
    def __init__(self, xml_path):
        self.model = mujoco.MjModel.from_xml_path(str(xml_path))
        self.data = mujoco.MjData(self.model)
        ids = [self.model.joint(f'robot0_joint{i}').id for i in range(1, 8)]
        self.addresses = self.model.jnt_qposadr[ids]
        self.limits = self.model.jnt_range[ids]
        if self.limits[0, 1] < 2 or self.limits[3, 1] >= 0:
            raise ValueError('Unexpected Panda joint limits. Check XML radians.')
        self.site = self.model.site('gripper0_grip_site').id
        self.base = self.model.body('robot0_base').id

    def pose(self, q):
        self.data.qpos[self.addresses] = q
        mujoco.mj_kinematics(self.model, self.data)
        base = self.data.xmat[self.base].reshape(3, 3)
        xyz = base.T @ (self.data.site_xpos[self.site] - self.data.xpos[self.base])
        rotation = Rotation.from_matrix(base.T @ self.data.site_xmat[self.site].reshape(3, 3))
        return xyz, rotation

    def bounded_target(self, before, after, auto=False):
        if np.any(after < self.limits[:, 0]) or np.any(after > self.limits[:, 1]):
            raise ValueError('DROID joint goal is outside Panda joint limits.')
        xyz0, rot0 = self.pose(before)
        if auto:
            xyz, rot = self.pose(after)
            return after, xyz - xyz0, rot * rot0.inv(), 1.
        for fraction in (1., .5, .25, .125, .0625):
            q = before + fraction * (after - before)
            xyz, rot = self.pose(q)
            displacement = xyz - xyz0
            rotation = rot * rot0.inv()
            if np.linalg.norm(displacement) <= STEP_M and rotation.magnitude() <= STEP_ANGLE:
                return q, displacement, rotation, fraction
        raise ValueError('DROID step could not be reduced to the demo movement bounds.')

    def initial_joints_from_ur5(self, tcp, reference_tcp, reference_q, frame):
        """Map measured UR5 TCP to Panda space and solve for seven joint angles."""
        tcp = np.asarray(tcp, dtype=float)
        if tcp.shape != (6,) or not np.isfinite(tcp).all():
            raise ValueError('Measured UR5 TCP must contain six finite values.')
        if reference_tcp is None:
            print('Initial IK mapping assumption: coincident base origins/heights and TCP frames; '
                  'only --frame-yaw-deg is applied. This is an approximate correspondence.', flush=True)
            target_xyz = frame.inv().apply(tcp[:3])
            target_rotation = frame.inv() * Rotation.from_rotvec(tcp[3:])
        else:
            xyz_reference, rotation_reference = self.pose(reference_q)
            target_xyz = xyz_reference + frame.inv().apply(tcp[:3] - reference_tcp[:3])
            ur5_delta = Rotation.from_rotvec(tcp[3:]) * Rotation.from_rotvec(reference_tcp[3:]).inv()
            target_rotation = frame.inv() * ur5_delta * frame * rotation_reference

        def residual(q):
            xyz, rotation = self.pose(q)
            return np.r_[xyz - target_xyz, (target_rotation * rotation.inv()).as_rotvec()]

        solution = least_squares(residual, reference_q, bounds=self.limits.T,
                                 max_nfev=400, ftol=1e-10, xtol=1e-10, gtol=1e-10)
        error = residual(solution.x)
        if np.linalg.norm(error[:3]) > .001 or np.linalg.norm(error[3:]) > np.radians(1):
            raise RuntimeError('Initial Panda IK failed to match measured UR5 TCP within 1 mm / 1 degree.')
        print('Measured UR5 initial TCP:', np.round(tcp, 6), flush=True)
        print('Mapped Panda initial TCP:', np.round(np.r_[target_xyz, target_rotation.as_rotvec()], 6), flush=True)
        print('Panda initial joints from IK:', np.round(solution.x, 6), flush=True)
        return solution.x.astype(np.float32)


@contextmanager
def camera_pair(wrist_device, exterior_device):
    sources = (('observation/wrist_image_left', wrist_device),
               ('observation/exterior_image_1_left', exterior_device))
    with ExitStack() as stack:
        cameras = {}
        for key, device in sources:
            cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
            stack.callback(cap.release)
            if not cap.isOpened():
                raise CameraInputError(f'Cannot open camera {device}')
            for option, value in ((cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG')),
                                  (cv2.CAP_PROP_FRAME_WIDTH, 640), (cv2.CAP_PROP_FRAME_HEIGHT, 480),
                                  (cv2.CAP_PROP_FPS, 15), (cv2.CAP_PROP_BUFFERSIZE, 1)):
                cap.set(option, value)
            cameras[key] = cap
        yield cameras


def capture_views(cameras, rotate_wrist, cancelled, frame_count):
    for _ in range(frame_count):
        if cancelled():
            raise InterruptedError('Stopped by Q.')
        frames = {}
        for key, cap in cameras.items():
            ok, frame = cap.read()
            if not ok or frame is None:
                raise CameraInputError(f'No frame from {key}')
            frames[key] = frame
    frames = {key: cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) for key, frame in frames.items()}
    if rotate_wrist:
        frames['observation/wrist_image_left'] = cv2.rotate(
            frames['observation/wrist_image_left'], cv2.ROTATE_180)
    return frames


@contextmanager
def retrying_camera_capture(wrist, exterior, rotate_wrist, cancelled):
    retry_delays = (.5, 1., 2.)
    cameras = None
    with ExitStack() as resources:
        def read_pair():
            nonlocal cameras
            for attempt in range(len(retry_delays) + 1):
                if cancelled():
                    raise InterruptedError('Stopped by Q.')
                try:
                    fresh = cameras is None
                    if fresh:
                        cameras = resources.enter_context(camera_pair(wrist, exterior))
                    frames = capture_views(cameras, rotate_wrist, cancelled, 24 if fresh else 4)
                except (CameraInputError, cv2.error) as error:
                    resources.close()
                    cameras = None
                    if attempt == len(retry_delays):
                        raise CameraInputError(f'Camera capture failed after {len(retry_delays)} retries: {error}') from error
                    print(f'Camera interrupted: {error}. Reconnecting {attempt+1}/{len(retry_delays)}. '
                          'Waiting for two new views before sending a target.', flush=True)
                    deadline = time.monotonic() + retry_delays[attempt]
                    while time.monotonic() < deadline:
                        if cancelled():
                            raise InterruptedError('Stopped by Q during camera reconnection.')
                        time.sleep(.05)
                else:
                    if attempt:
                        print('Both camera streams recovered. Resuming with fresh images.', flush=True)
                    return frames
        yield read_pair


@contextmanager
def quit_key(enabled):
    if not enabled:
        yield lambda: False
        return
    import termios
    import tty

    fd = sys.stdin.fileno()
    original = termios.tcgetattr(fd)
    stopped = False

    def cancelled():
        nonlocal stopped
        while not stopped and select.select([fd], [], [], 0)[0]:
            key = os.read(fd, 1)
            stopped = key.lower() == b'q' or not key
        return stopped

    tty.setcbreak(fd)
    try:
        yield cancelled
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, original)


def grip_goal(value):
    if value >= GRIP_CLOSE_THRESHOLD:
        return 255
    if value <= GRIP_OPEN_THRESHOLD:
        return 0
    return None


def apply_tcp_floor(targets, min_z, step):
    """Raise any waypoint below min_z to min_z; the virtual Panda state is left as the policy planned it."""
    targets = np.array(targets, dtype=float, copy=True)
    low = targets[:, 2] < min_z
    if low.any():
        print(f'TCP_FLOOR clamped={int(low.sum())}/{len(targets)} min_planned_z_mm={targets[:, 2].min()*1000:.1f} '
              f'floor_mm={min_z*1000:.1f} first_step={step+int(np.argmax(low))+1}', flush=True)
        targets[low, 2] = min_z
    return targets


def send_grip(gripper, target, step, cancelled=lambda: False):
    if target is None:
        return
    gripper.check_ready()
    previous = gripper.read_register('POS')
    expected_contact = 2 if target == 255 else 1
    if (gripper.read_register('PRE') == target
            and (abs(previous - target) <= 3 or gripper.read_register('OBJ') in (expected_contact, 3))):
        return
    if cancelled():
        raise InterruptedError('Stopped before gripper command.')
    gripper.send_target(target, step)
    deadline = time.monotonic() + 5.
    started = False
    while time.monotonic() < deadline:
        if cancelled():
            if gripper.request('SET GTO 0').lower() != 'ack':
                raise RuntimeError('Robotiq did not acknowledge stop.')
            raise InterruptedError('Stopped during gripper motion.')
        if gripper.read_register('FLT') != 0:
            raise RuntimeError('Robotiq reported a fault.')
        goal = gripper.read_register('PRE')
        pos = gripper.read_register('POS')
        status = gripper.read_register('OBJ')
        started |= status == 0 or abs(pos - previous) > 1
        if goal == target and (abs(pos-target) <= 3 or (started and status in (expected_contact, 3))):
            print(f'Robotiq completed: POS={pos}, OBJ={status}', flush=True)
            return
        time.sleep(.08)
    raise TimeoutError('Robotiq did not finish the approved command.')


def wait_until_idle(ip):
    deadline = time.monotonic() + 3.
    idle_on_previous_poll = False
    while time.monotonic() < deadline:
        idle = dashboard(ip, 'running').lower().endswith('false')
        if idle and idle_on_previous_poll:
            return
        idle_on_previous_poll = idle
        time.sleep(.12)
    raise RuntimeError('UR5 controller did not become idle.')


def move_program(host, port, state, target, auto=False):
    distance_check = 'True' if auto else f'point_dist(get_actual_tcp_pose(), goal) <= {STEP_M + .001:.6f}'
    joint_check = '' if auto else '''      i = 0
      while i < 6:
        if norm(q[i] - actual[i]) > 0.06:
          valid = False
        end
        i = i + 1
      end
'''
    wrist_check = '' if auto else ' and norm(sin(q[4])) >= 0.15'
    rotation_check = '' if auto else f'''    turn = pose_sub(goal, get_actual_tcp_pose())
    if norm([turn[3], turn[4], turn[5]]) > {STEP_ANGLE:.10f}:
      valid = False
    end
'''
    acceleration, speed = (.10, .04) if auto else (.04, .01)
    return f'''def droid_single_step():
  if socket_open("{host}", {port}, "fb"):
    socket_send_line("CONNECTED", "fb")
    expected = {literal(state['JOINTS'])}
    expected_tcp = {literal(state['TCP'])}
    actual = get_actual_joint_positions()
    actual_tcp = get_tcp_offset()
    goal = {literal(target, pose=True)}
    valid = {distance_check}
{rotation_check}    i = 0
    while i < 6:
      if norm(actual[i] - expected[i]) > 0.003 or norm(actual_tcp[i] - expected_tcp[i]) > 0.00001:
        valid = False
      end
      i = i + 1
    end
    if valid and get_inverse_kin_has_solution(goal, qnear=actual):
      q = get_inverse_kin(goal, qnear=actual)
{joint_check}      if valid and is_within_safety_limits(q){wrist_check}:
        movel(q, a={acceleration:.2f}, v={speed:.2f}, r=0)
        socket_send_line("DONE", "fb")
      else:
        socket_send_line("SKIPPED: joint or controller safety limit", "fb")
      end
    else:
      socket_send_line("SKIPPED: robot posture, TCP or IK changed", "fb")
    end
    socket_close("fb")
  end
end
'''


def rotation_error(a, b):
    return (Rotation.from_rotvec(a) * Rotation.from_rotvec(b).inv()).magnitude()


def save_start_reference(path, state, reference_q, yaw):
    """Record a manually positioned UR5 as the fixed Panda start correspondence."""
    document = {
        'version': 1,
        'recorded_at_utc': datetime.now(timezone.utc).isoformat(),
        'units': 'metres/radians',
        'ur5_pose': np.asarray(state['POSE']).tolist(),
        'ur5_joints': np.asarray(state['JOINTS']).tolist(),
        'ur5_tcp_offset': np.asarray(state['TCP']).tolist(),
        'franka_reference_q': np.asarray(reference_q).tolist(),
        'frame_yaw_deg': float(yaw),
        'note': 'Manual UR5 start paired with fixed Panda joints; not a measured cross-robot calibration.',
    }
    path = Path(path)
    if path.exists():
        backup = path.with_name(path.name + '.' + datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f') + '.bak')
        backup.write_bytes(path.read_bytes())
        print('Previous start reference backed up:', backup, flush=True)
    stage = path.with_name(path.name + '.tmp')
    stage.write_text(json.dumps(document, indent=2) + '\n', encoding='utf-8')
    os.replace(stage, path)
    print('Saved manually positioned UR5 start reference:', path.resolve(), flush=True)
    print('UR5 start TCP:', np.round(state['POSE'], 6), flush=True)
    print('Fixed Panda start joints:', np.round(reference_q, 6), flush=True)


def load_start_reference(path, reference_q, yaw):
    document = json.loads(Path(path).read_text(encoding='utf-8'))
    if document.get('version') != 1:
        raise ValueError('Unsupported start-reference version.')
    for key, shape in (('ur5_pose', (6,)), ('ur5_joints', (6,)), ('ur5_tcp_offset', (6,)), ('franka_reference_q', (7,))):
        values = np.asarray(document[key], dtype=float)
        if values.shape != shape or not np.isfinite(values).all():
            raise ValueError('Invalid start-reference field: ' + key)
    if not np.allclose(document['franka_reference_q'], reference_q, atol=1e-6, rtol=0):
        raise ValueError('Saved Panda reference joints differ from --franka-reference-q.')
    recorded_yaw = float(document['frame_yaw_deg'])
    if not np.isfinite(recorded_yaw) or not np.isclose((recorded_yaw - yaw + 180.) % 360. - 180., 0., atol=1e-6):
        raise ValueError('Saved frame yaw differs from --frame-yaw-deg.')
    return document


def startup_reference_q(args):
    """Load a fixed recorded/solved start, without deriving joints from live UR5."""
    source = '--franka-reference-q'
    values = args.franka_reference_q
    if values is None:
        if args.ur5_reference_tcp is None and args.start_reference.is_file():
            document = json.loads(args.start_reference.read_text(encoding='utf-8'))
            values = document['franka_reference_q']
            source = str(args.start_reference)
        else:
            values = START_Q
            source = 'built-in default'
    q = np.asarray(values, dtype=float)
    if q.shape != (7,) or not np.isfinite(q).all():
        raise ValueError('Franka start joints must contain seven finite radians.')
    return q, source


def flip_wrist_reference(saved, current_joints):
    """Same TCP position, tool rotated 180 deg about its Z axis (wrist 3 +/- pi).
    The sign is the one nearer the current wrist 3 angle, so the start movej never spins a full turn."""
    flipped = dict(saved)
    joints = np.asarray(saved['ur5_joints'], dtype=float).copy()
    options = [joints[5] + np.pi, joints[5] - np.pi]
    options = [w for w in options if abs(w) <= 2 * np.pi - .05]
    joints[5] = min(options, key=lambda w: abs(w - current_joints[5]))
    pose = np.asarray(saved['ur5_pose'], dtype=float).copy()
    pose[3:] = (Rotation.from_rotvec(pose[3:]) * Rotation.from_euler('z', np.pi)).as_rotvec()
    flipped['ur5_joints'], flipped['ur5_pose'] = joints.tolist(), pose.tolist()
    print(f'Wrist-flipped start: wrist3 {np.degrees(saved["ur5_joints"][5]):.1f} -> {np.degrees(joints[5]):.1f} deg '
          f'(current {np.degrees(current_joints[5]):.1f} deg)', flush=True)
    return flipped


def require_start_pose(state, reference_tcp, expected_offset=None):
    """Verify the saved start correspondence without commanding a move."""
    actual = np.asarray(state['POSE'])
    reference_tcp = np.asarray(reference_tcp)
    distance = np.linalg.norm(actual[:3] - reference_tcp[:3])
    angle = rotation_error(actual[3:], reference_tcp[3:])
    if expected_offset is not None and not np.allclose(state['TCP'], expected_offset, atol=1e-5, rtol=0):
        raise ValueError('Active TCP offset differs from the saved start reference.')
    print(f'Start reference error: {distance*1000:.2f} mm / {np.degrees(angle):.2f} deg', flush=True)
    if distance > .005 or angle > np.radians(3.):
        raise ValueError('UR5 did not match the saved start pose. Camera/policy execution cancelled.')


def start_alignment_program(host, port, state, reference):
    """Return to recorded UR5 joint posture, with controller preflight."""
    return f'''def droid_return_to_start():
  if socket_open("{host}", {port}, "fb"):
    socket_send_line("CONNECTED", "fb")
    expected = {literal(state['JOINTS'])}
    expected_tcp = {literal(reference['ur5_tcp_offset'])}
    actual = get_actual_joint_positions()
    actual_tcp = get_tcp_offset()
    target_q = {literal(reference['ur5_joints'])}
    target_pose = {literal(reference['ur5_pose'], pose=True)}
    i = 0
    while i < 6:
      if norm(actual[i] - expected[i]) > 0.003 or norm(actual_tcp[i] - expected_tcp[i]) > 0.00001:
        socket_send_line("SKIPPED: start posture or TCP changed", "fb")
        socket_close("fb")
        return False
      end
      i = i + 1
    end
    if not is_within_safety_limits(target_q):
      socket_send_line("SKIPPED: controller start joint limit", "fb")
      socket_close("fb")
      return False
    end
    calculated_pose = get_forward_kin(target_q)
    turn = pose_sub(calculated_pose, target_pose)
    if point_dist(calculated_pose, target_pose) > 0.002 or norm([turn[3], turn[4], turn[5]]) > 0.0174532925:
      socket_send_line("SKIPPED: saved start joints and TCP disagree", "fb")
      socket_close("fb")
      return False
    end
    movej(target_q, a=0.5, v=0.25, r=0)
    socket_send_line("DONE", "fb")
    socket_close("fb")
  end
end
'''


def align_saved_start(ip, reference, cancelled):
    if cancelled():
        raise InterruptedError('Stopped before start alignment.')
    require_idle(ip)
    state = snapshot(ip)
    wait_until_idle(ip)
    if not np.allclose(state['TCP'], reference['ur5_tcp_offset'], atol=1e-5, rtol=0):
        raise ValueError('Active TCP offset differs from the saved start reference.')
    pose = np.asarray(reference['ur5_pose'])
    joints = np.asarray(reference['ur5_joints'])

    def reached(actual):
        return (np.max(np.abs(actual['JOINTS'] - joints)) <= .003
                and np.linalg.norm(actual['POSE'][:3] - pose[:3]) <= .001
                and rotation_error(actual['POSE'][3:], pose[3:]) <= np.radians(1.))

    if reached(state):
        print('UR5 is already at the saved start TCP and joint posture. No alignment move needed.', flush=True)
        return state
    print('Returning UR5 to saved start joints:', np.round(joints, 6), flush=True)
    print('Startup movej: v=0.25 rad/s, a=0.5 rad/s^2. Press Q to stop in automatic mode.', flush=True)
    exchange(ip, lambda host, port: start_alignment_program(host, port, state, reference),
             timeout=120, motion=True, cancelled=cancelled)
    if cancelled():
        raise InterruptedError('Stopped after start alignment.')
    wait_until_idle(ip)
    state = snapshot(ip)
    wait_until_idle(ip)
    if not reached(state):
        raise RuntimeError('UR5 did not reach both saved start joints and TCP. Camera/policy execution cancelled.')
    require_start_pose(state, pose, reference['ur5_tcp_offset'])
    print('Saved start TCP and joints reached. Camera/policy initialization may proceed.', flush=True)
    return state


def validate_targets(pose, targets, origin=None):
    """Check finite targets; apply custom bounds only for the manual demo."""
    previous = np.asarray(pose, dtype=float)
    if origin is not None:
        origin = np.asarray(origin, dtype=float)
    for index, target in enumerate(targets, start=1):
        target = np.asarray(target, dtype=float)
        if target.shape != (6,) or not np.isfinite(target).all():
            raise ValueError(f'Invalid TCP target at waypoint {index}.')
        checks = []
        if origin is not None:
            checks.extend((
                ('step distance', np.linalg.norm(target[:3] - previous[:3]), STEP_M),
                ('step rotation', rotation_error(target[3:], previous[3:]), STEP_ANGLE),
                ('distance from start', np.linalg.norm(target[:3] - origin[:3]), TOTAL_M),
                ('rotation from start', rotation_error(target[3:], origin[3:]), TOTAL_ANGLE),
            ))
        for name, value, limit in checks:
            if value > limit + 1e-9:
                raise ValueError(f'STOP before motion: waypoint {index} {name} {value:.6f} exceeds {limit:.6f}.')
        previous = target


def chunk_program(host, port, state, targets, grip_events, precision_moves=()):
    # Preflight the complete chunk, then blend consecutive waypoints.
    # Gripper events and the last waypoint remain full stops.
    radii = blend_radii(np.vstack((state['POSE'], targets))[:, :3], BLEND_CAP, BLEND_FRACTION)[1:]
    commands = []
    for index, (target, radius) in enumerate(zip(targets, radii), start=1):
        if index in grip_events or index in precision_moves:
            radius = 0.
        acceleration, speed = (.04, .01) if index in precision_moves else (MOVE_ACCEL, MOVE_SPEED)
        commands.append(f'    movel(q{index}, a={acceleration:.2f}, v={speed:.2f}, r={radius:.8f})')
        if index in grip_events:
            commands.extend((
                f'    if point_dist(get_actual_tcp_pose(), {literal(target, pose=True)}) > 0.001:',
                f'      socket_send_line("FAIL: grip waypoint {index} not reached", "fb")',
                '      socket_close("fb")',
                '      return False',
                '    end',
                f'    socket_send_line("GRIP:{index}", "fb")',
                '    ack = socket_read_byte_list(1, "fb", 12.0)',
                '    if ack[0] != 1 or ack[1] != 1:',
                '      socket_send_line("FAIL: gripper acknowledgement missing", "fb")',
                '      socket_close("fb")',
                '      return False',
                '    end',
            ))

    checks = []
    for index, target in enumerate(targets, start=1):
        checks.extend((
            f'    goal = {literal(target, pose=True)}',
            '    if not get_inverse_kin_has_solution(goal, qnear=q_near):',
            f'      socket_send_line("SKIPPED: no IK for waypoint {index}", "fb")',
            '      socket_close("fb")',
            '      return False',
            '    end',
            f'    q{index} = get_inverse_kin(goal, qnear=q_near)',
            f'    if not is_within_safety_limits(q{index}):',
            f'      socket_send_line("SKIPPED: controller limit at waypoint {index}", "fb")',
            '      socket_close("fb")',
            '      return False',
            '    end',
            f'    q_near = q{index}',
        ))

    commands.extend((
        '    socket_send_line(str_cat("TCP:", to_str(get_tcp_offset())), "fb")',
        '    socket_send_line(str_cat("POSE:", to_str(get_actual_tcp_pose())), "fb")',
        '    socket_send_line(str_cat("JOINTS:", to_str(get_actual_joint_positions())), "fb")',
    ))
    body = '\n'.join(checks + commands)
    return f'''def droid_chunk():
  if socket_open("{host}", {port}, "fb"):
    socket_send_line("CONNECTED", "fb")
    expected = {literal(state['JOINTS'])}
    expected_tcp = {literal(state['TCP'])}
    actual = get_actual_joint_positions()
    actual_tcp = get_tcp_offset()
    i = 0
    while i < 6:
      if norm(actual[i] - expected[i]) > 0.003 or norm(actual_tcp[i] - expected_tcp[i]) > 0.00001:
        socket_send_line(str_cat("STATE_MISMATCH_INDEX:", i), "fb")
        socket_send_line(str_cat("STATE_JOINT_DELTA_RAD:", norm(actual[i] - expected[i])), "fb")
        socket_send_line(str_cat("STATE_TCP_OFFSET_DELTA:", norm(actual_tcp[i] - expected_tcp[i])), "fb")
        socket_send_line(str_cat("STATE_EXPECTED_JOINTS:", to_str(expected)), "fb")
        socket_send_line(str_cat("STATE_ACTUAL_JOINTS:", to_str(actual)), "fb")
        socket_send_line(str_cat("STATE_EXPECTED_TCP_OFFSET:", to_str(expected_tcp)), "fb")
        socket_send_line(str_cat("STATE_ACTUAL_TCP_OFFSET:", to_str(actual_tcp)), "fb")
        socket_send_line("SKIPPED: robot posture or TCP changed", "fb")
        socket_close("fb")
        return False
      end
      i = i + 1
    end
    q_near = actual
{body}
    socket_send_line("DONE", "fb")
    socket_close("fb")
  end
end
'''


def plan_chunk(kin, q, frame, actions, pose, grip_target, step):
    position = pose[:3].copy()
    rotation = Rotation.from_rotvec(pose[3:])
    targets = []
    grip_events = {}
    gated = []
    for index, action in enumerate(actions, start=1):
        q, delta, turn, _ = kin.bounded_target(q, action[:7], auto=True)
        position += frame.apply(delta)
        rotation = frame * turn * frame.inv() * rotation
        target = np.r_[position, rotation.as_rotvec()]
        targets.append(target)
        grip_command = grip_goal(action[7])
        if grip_command == 255 and grip_target != 255 and CLOSE_MAX_Z is not None and target[2] > CLOSE_MAX_Z:
            gated.append((index, action[7], target[2]))
            grip_command = None
        if grip_command is not None and grip_command != grip_target:
            grip_events[index] = grip_command
            grip_target = grip_command
        print(f'Planned step {step+index} ({index}/{len(actions)}): '
              f'TCP {np.round(target, 5)} | gripper {action[7]:.3f}', flush=True)
    if gated:
        print(f'GRIP_GATED close ignored at {len(gated)} actions ({gated[0][0]}-{gated[-1][0]}), '
              f'gripper max {max(g for _, g, _ in gated):.2f}, TCP z {min(z for *_, z in gated)*1000:.0f}-'
              f'{max(z for *_, z in gated)*1000:.0f} mm > {CLOSE_MAX_Z*1000:.0f} mm', flush=True)
    return q, np.asarray(targets), grip_events, grip_target


def refresh_chunk_state(ip, previous, cancelled):
    """Use fresh UR5 measurements as the next program's consistency baseline."""
    if cancelled():
        raise InterruptedError('Stopped before refreshing UR5 state.')
    require_idle(ip)
    current = snapshot(ip)
    wait_until_idle(ip)
    if cancelled():
        raise InterruptedError('Stopped after refreshing UR5 state.')
    if not np.allclose(current['TCP'], previous['TCP'], atol=1e-5, rtol=0):
        raise RuntimeError('UR5 TCP offset changed between chunks. No motion was sent.')
    distance = np.linalg.norm(current['POSE'][:3] - previous['POSE'][:3])
    angle = rotation_error(current['POSE'][3:], previous['POSE'][3:])
    joint_drift = np.max(np.abs(current['JOINTS'] - previous['JOINTS']))
    print(f'UR5_STATE_REFRESH joint_delta_rad={joint_drift:.6f} '
          f'position_delta_mm={distance*1000:.3f} rotation_delta_deg={np.degrees(angle):.3f}', flush=True)
    return current


def prepare_auto_waypoints(targets, grip_events, sparse=False, descent_mm=0., min_tcp_z=None, start_pose=None):
    """Simplify straight travel and insert a bounded close motion at the grasp."""
    count = len(targets)
    keep = set(range(count))
    if sparse:
        # Policy actions 4, 8 and 12 (action 1 is dropped; the path starts at the current pose).
        keep = {count - 1, *(i for i in (3, 7) if i < count)}
        for index in grip_events:
            keep.update(range(max(0, index - 4), min(count, index + 1)))
        # Fixed 4/8/12 selection: dropped points are not restored; report how far they were from the chord.
        anchors = ([-1] if start_pose is not None else []) + sorted(keep)
        worst = 0.
        for first, last in zip(anchors, anchors[1:]):
            start = np.asarray(start_pose, dtype=float) if first < 0 else targets[first]
            segment = targets[last][:3] - start[:3]
            length_sq = np.dot(segment, segment)
            for index in range(first + 1, last):
                if index in keep:
                    continue
                fraction = np.clip(np.dot(targets[index][:3] - start[:3], segment) / length_sq, 0., 1.) if length_sq > 0 else 0.
                worst = max(worst, np.linalg.norm(targets[index][:3] - (start[:3] + fraction * segment)))
        print(f'SPARSE kept={[i+1 for i in sorted(keep)]} max_dropped_deviation_mm={worst*1000:.1f}', flush=True)

    waypoints, events, precision, source_indices = [], {}, set(), []
    for index in sorted(keep):
        target = targets[index]
        event = grip_events.get(index + 1)
        waypoints.append(target)
        source_indices.append(index)
        if event is None:
            continue
        if event == 255 and descent_mm:
            depth = min(descent_mm / 1000., max(0., target[2] - min_tcp_z))
            if depth > 1e-6:
                print(f'PRE_GRIP_DESCENT policy_waypoint={index+1} depth_mm={depth*1000:.3f}', flush=True)
                lowered = target.copy()
                lowered[2] -= depth
                precision.update((len(waypoints), len(waypoints) + 1, len(waypoints) + 2))
                waypoints.extend((lowered, target))
                source_indices.extend((index, index))
                events[len(waypoints) - 1] = event
                continue
            print('Pre-grip descent skipped at the configured TCP height floor.', flush=True)
        events[len(waypoints)] = event
    return np.asarray(waypoints), events, precision, source_indices


def execute_chunk(ip, state, targets, gripper, grip_events, step, cancelled, origin,
                  precision_moves=(), source_indices=None):
    validate_targets(state['POSE'], targets, origin)
    remaining = iter(grip_events.items())
    next_event = next(remaining, None)

    def handle_grip(line, conn):
        nonlocal next_event
        if not line.startswith('GRIP:'):
            return
        index = int(line.removeprefix('GRIP:'))
        if next_event is None or next_event[0] != index:
            raise RuntimeError(f'Unexpected gripper request at waypoint {index}.')
        source_index = index - 1 if source_indices is None else source_indices[index - 1]
        send_grip(gripper, next_event[1], step + source_index, cancelled)
        if cancelled():
            raise InterruptedError('Stopped at gripper waypoint.')
        conn.sendall(bytes([1]))
        next_event = next(remaining, None)

    rows = exchange(ip, lambda host, port: chunk_program(host, port, state, targets, grip_events, precision_moves),
                    timeout=90, motion=True, cancelled=cancelled, on_feedback=handle_grip)
    if next_event is not None:
        raise RuntimeError('Controller ended before all gripper requests.')
    # The chunk program reports TCP/POSE/JOINTS after its last move; the next chunk still re-reads state.
    reported = dict(line.split(':', 1) for line in rows if line.startswith(('TCP:', 'POSE:', 'JOINTS:')))
    state = {key: vector(reported[key]) for key in ('TCP', 'POSE', 'JOINTS')}
    if not np.allclose(state['TCP'], EXPECTED_TCP, atol=1e-5, rtol=0):
        raise RuntimeError('Active TCP differs from the verified 174 mm TCP.')
    wait_until_idle(ip)
    actual = state['POSE']
    target = targets[-1]
    if np.linalg.norm(actual[:3]-target[:3]) > .001 or rotation_error(actual[3:], target[3:]) > np.radians(1):
        raise RuntimeError('UR5 did not reach the final chunk target. Next chunk cancelled.')
    return state


def main():
    global GRIP_CLOSE_THRESHOLD, GRIP_OPEN_THRESHOLD
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=Path('ckpt/droid/jax/57000'))
    parser.add_argument('--panda-xml', type=Path, default=Path('droid_panda_fk.xml'))
    parser.add_argument('--wrist', default=WRIST_CAMERA)
    parser.add_argument('--exterior', default=EXTERIOR_CAMERA)
    parser.add_argument('--rotate-wrist', action='store_true', help='Rotate the wrist image 180 deg before the policy')
    parser.add_argument('--flip-wrist-start', action='store_true',
                        help='Start with the tool turned 180 deg about its axis (wrist 3 +/- pi, nearest the current angle)')
    parser.add_argument('--prompt', default='Pick up the object.')
    parser.add_argument('--ip', default='192.0.2.10')
    parser.add_argument('--frame-yaw-deg', type=float, help='Measured Panda-to-UR5 yaw, with parallel Z axes')
    parser.add_argument('--ur5-reference-tcp', nargs=6, type=float,
                        help='Explicit UR5 start pose paired with fixed --franka-reference-q; overrides the saved reference')
    parser.add_argument('--franka-reference-q', nargs=7, type=float,
                        help='Override fixed Panda start joints; otherwise load the saved reference or use the built-in default. No live initial IK.')
    parser.add_argument('--start-reference', type=Path,
                        help='Saved manually aligned UR5 start pose')
    parser.add_argument('--save-start-reference', action='store_true',
                        help='Read the manually positioned UR5 and save the reference, without loading the policy or moving hardware')
    parser.add_argument('--execute', action='store_true', help='Enable arm and gripper commands after each Enter')
    parser.add_argument('--auto', action='store_true', help=f'Execute {AUTO_ACTIONS_PER_INFERENCE} actions per inference; press Q to stop')
    parser.add_argument('--sparse-waypoints', action='store_true', help='Auto mode: execute only policy actions 4, 8 and 12 (plus points at gripper events), blended')
    parser.add_argument('--min-tcp-z', type=float, default=DEFAULT_MIN_TCP_Z,
                        help='Base-frame TCP Z floor in metres for every policy waypoint (default 0.025)')
    parser.add_argument('--move-speed', type=float, default=.10, help='Auto-mode TCP speed between waypoints, m/s (was 0.04)')
    parser.add_argument('--move-accel', type=float, default=.20, help='Auto-mode TCP acceleration, m/s^2 (was 0.10)')
    parser.add_argument('--close-max-z', type=float, default=.10,
                        help='Ignore a policy CLOSE when the waypoint TCP Z is above this height in metres (0 disables)')
    parser.add_argument('--extend-on-grip-rise', type=float, default=.3,
                        help='If the gripper output at action 12 is at least this and rising, execute all 16 actions (0 disables)')
    parser.add_argument('--held-state-min', type=float, default=.3,
                        help='While a close is commanded, feed gripper state 1.0 to the policy if the actual position is at least this (0 disables)')
    parser.add_argument('--verbose', action='store_true', help='Print every detail line to the console as well')
    parser.add_argument('--detail-log', type=Path, help='Detail log path (default droid_detail_<time>.log)')
    parser.add_argument('--blend-cap', type=float, default=.010, help='Max blend radius between waypoints, m (was 0.004)')
    parser.add_argument('--grip-close-threshold', type=float, default=GRIP_CLOSE_THRESHOLD,
                        help='Policy gripper value at or above which the Robotiq closes (openpi DROID example uses 0.5)')
    parser.add_argument('--grip-open-threshold', type=float, default=GRIP_OPEN_THRESHOLD,
                        help='Policy gripper value at or below which the Robotiq opens')
    parser.add_argument('--pre-grip-descent-mm', type=float, default=0., help='Extra downward travel at a close event in auto mode (0 to 10 mm)')
    parser.add_argument('--pre-grip-min-tcp-z', type=float, default=DEFAULT_PRE_GRIP_MIN_TCP_Z,
                        help='Minimum TCP Z in base metres for extra grasp descent (default: %(default)s)')
    args = parser.parse_args()
    if args.frame_yaw_deg is None:
        args.frame_yaw_deg = -90.
    if args.start_reference is None:
        name = 'droid_ur5_start_reference.json' if args.frame_yaw_deg == 0. else 'droid_ur5_start_reference_yaw_m90.json'
        args.start_reference = Path(__file__).resolve().with_name(name)
    if not (np.isfinite(args.min_tcp_z) and 0. <= args.min_tcp_z < .25):
        parser.error('--min-tcp-z must be a base-frame height in metres between 0 and 0.25.')
    if not 0. < args.grip_open_threshold < args.grip_close_threshold <= 1.:
        parser.error('Gripper thresholds need 0 < open < close <= 1.')
    GRIP_CLOSE_THRESHOLD, GRIP_OPEN_THRESHOLD = args.grip_close_threshold, args.grip_open_threshold
    global MOVE_SPEED, MOVE_ACCEL, BLEND_CAP, BLEND_FRACTION
    if not (0 < args.move_speed <= .25 and 0 < args.move_accel <= 1.2 and 0 <= args.blend_cap <= .03):
        parser.error('Motion limits: 0 < move-speed <= 0.25 m/s, 0 < move-accel <= 1.2 m/s^2, 0 <= blend-cap <= 0.03 m.')
    MOVE_SPEED, MOVE_ACCEL, BLEND_CAP = args.move_speed, args.move_accel, args.blend_cap
    global CLOSE_MAX_Z
    if not 0 <= args.close_max_z < .3:
        parser.error('--close-max-z must be between 0 and 0.3 m.')
    CLOSE_MAX_Z = args.close_max_z or None
    if not args.verbose:
        detail_path = args.detail_log or Path(f'droid_detail_{datetime.now():%Y%m%d_%H%M%S}.log')
        sys.stdout = ConsoleFilter(sys.stdout, open(detail_path, 'a', buffering=1))
        print(f'Detail log: {detail_path.resolve()}', flush=True)

    BLEND_FRACTION = .45 if BLEND_CAP > .004 else .2
    print(f'Motion: v={MOVE_SPEED} m/s, a={MOVE_ACCEL} m/s^2, blend cap {BLEND_CAP*1000:.0f} mm x{BLEND_FRACTION}; '
          f'sparse={args.sparse_waypoints} (policy actions 4/8/12)', flush=True)
    print(f'TCP Z floor {args.min_tcp_z*1000:.1f} mm; gripper close >= {GRIP_CLOSE_THRESHOLD}, open <= {GRIP_OPEN_THRESHOLD}; '
          f'close only below {args.close_max_z*1000:.0f} mm', flush=True)
    if not 0. <= args.pre_grip_descent_mm <= 10.:
        parser.error('--pre-grip-descent-mm must be between 0 and 10.')
    if (args.sparse_waypoints or args.pre_grip_descent_mm) and not args.auto:
        parser.error('Waypoint thinning and extra grasp descent require --auto.')
    if args.pre_grip_descent_mm and (args.pre_grip_min_tcp_z is None or not np.isfinite(args.pre_grip_min_tcp_z)):
        parser.error('Extra grasp descent requires a measured --pre-grip-min-tcp-z in base metres.')
    try:
        reference_q, reference_q_source = startup_reference_q(args)
    except (ValueError, KeyError, TypeError, OSError) as error:
        parser.error(str(error))
    print('Panda startup joints source:', reference_q_source, flush=True)
    if args.ur5_reference_tcp is not None and not np.isfinite(args.ur5_reference_tcp).all():
        parser.error('UR5 reference TCP must be finite.')
    if (args.execute or args.save_start_reference) and (args.frame_yaw_deg is None or not np.isfinite(args.frame_yaw_deg)):
        parser.error('Physical execution/reference recording requires an explicit --frame-yaw-deg.')
    if args.save_start_reference and (args.execute or args.auto or args.ur5_reference_tcp is not None):
        parser.error('Reference recording is a separate read-only mode; omit --execute, --auto, and --ur5-reference-tcp.')
    if args.auto and not sys.stdin.isatty():
        parser.error('Automatic mode needs an interactive SSH terminal for Q.')

    kin = PandaKinematics(args.panda_xml)
    if np.any(reference_q < kin.limits[:, 0]) or np.any(reference_q > kin.limits[:, 1]):
        parser.error('Franka reference joints are outside Panda joint limits.')
    q = reference_q.astype(np.float32)
    frame = Rotation.from_euler('z', args.frame_yaw_deg or 0., degrees=True)
    if args.save_start_reference:
        require_idle(args.ip)
        recorded_state = snapshot(args.ip)
        wait_until_idle(args.ip)
        save_start_reference(args.start_reference, recorded_state, reference_q, args.frame_yaw_deg)
        return

    reference_tcp = None
    reference_offset = None
    saved = None
    if args.execute:
        if args.ur5_reference_tcp is not None:
            reference_tcp = np.asarray(args.ur5_reference_tcp, dtype=float)
        else:
            if not args.start_reference.is_file():
                parser.error('No saved start reference. Position UR5 manually and run --save-start-reference first.')
            saved = load_start_reference(args.start_reference, reference_q, args.frame_yaw_deg)
            if args.flip_wrist_start:
                require_idle(args.ip)
                current = snapshot(args.ip)
                wait_until_idle(args.ip)
                saved = flip_wrist_reference(saved, current['JOINTS'])
            reference_tcp = np.asarray(saved['ur5_pose'])
            reference_offset = np.asarray(saved['ur5_tcp_offset'])

    with quit_key(args.auto) as cancelled:
        start_and_run(args, kin, q, frame, saved, reference_tcp, reference_offset, cancelled)


def start_and_run(args, kin, q, frame, saved, reference_tcp, reference_offset, cancelled):
    gripper = RobotiqDrawerGripper(args.ip) if args.execute else None
    initial_state = None
    if gripper is not None:
        gripper.check_ready()
        if saved is not None:
            initial_state = align_saved_start(args.ip, saved, cancelled)
        else:
            require_idle(args.ip)
            initial_state = snapshot(args.ip)
            wait_until_idle(args.ip)
            require_start_pose(initial_state, reference_tcp, reference_offset)
    if cancelled():
        return

    from openpi.policies import policy_config
    from openpi.training import config
    from openpi_client.image_tools import resize_with_pad

    cfg = config.get_config('16_horrizon_05_lr_2_factor_96_batch')
    print('Loading DROID policy...', flush=True)
    policy = policy_config.create_trained_policy(cfg, args.checkpoint.resolve(), sample_kwargs={'num_steps': 1})
    if cancelled():
        return
    if gripper is not None:
        require_idle(args.ip)
        initial_state = snapshot(args.ip)
        wait_until_idle(args.ip)
        require_start_pose(initial_state, reference_tcp, reference_offset)
        if saved is not None and np.max(np.abs(initial_state['JOINTS'] - np.asarray(saved['ur5_joints']))) > .003:
            raise RuntimeError('UR5 joint posture changed while loading the policy. No actions will be sent.')
        print('Fixed Panda initial joints (no initial IK):', np.round(q, 6), flush=True)
        gripper.check_ready()
        if not args.auto:
            print('Physical mode. Each Enter approves the displayed arm and gripper goal.', flush=True)
    else:
        print('Preview mode. The robot and gripper are not connected.', flush=True)

    with ExitStack() as resources:
        read_pair = None
        if args.auto:
            read_pair = resources.enter_context(
                retrying_camera_capture(args.wrist, args.exterior, args.rotate_wrist, cancelled))
            print(f'Automatic loop active: {AUTO_ACTIONS_PER_INFERENCE} actions per inference. Press Q to stop.', flush=True)
            print('Auto mode: generate 16 actions, execute the first 12, then capture fresh images. '
                  'No Enter approval or custom step/total/joint-delta/wrist limits. '
                  'IK and controller safety-limit checks remain active.', flush=True)
        run_loop(args, kin, q, frame, policy, gripper, initial_state if gripper is not None else None,
                 resize_with_pad, cancelled, read_pair)


def run_loop(args, kin, q, frame, policy, gripper, state, resize_with_pad, cancelled, read_pair):
    step = 0
    chunk_number = 0
    preview_gripper = 0.
    preview_pose = np.zeros(6)
    origin = state['POSE'] if state is not None else None
    previous_chunk_generated_at = None
    while not cancelled():
        cycle_started_at = time.monotonic()
        if read_pair is None:
            with camera_pair(args.wrist, args.exterior) as pair:
                frames = capture_views(pair, args.rotate_wrist, cancelled, 24)
        else:
            frames = read_pair()
        captured_at = time.monotonic()
        grip_pos = gripper.read_register('POS') / 255. if gripper is not None else preview_gripper
        if (gripper is not None and args.held_state_min and grip_pos >= args.held_state_min
                and gripper.read_register('PRE') == 255):
            # Closed on a wide object: fingers stop part-way, which the policy reads as "mostly open".
            print(f'GRIP_STATE holding: actual {grip_pos:.2f} -> policy input 1.00', flush=True)
            grip_pos = 1.
        obs = {key: resize_with_pad(image, 224, 224) for key, image in frames.items()}
        obs.update({'observation/joint_position': q.astype(np.float32),
                    'observation/gripper_position': np.array([grip_pos], dtype=np.float32),
                    'prompt': args.prompt})
        inference_started_at = time.monotonic()
        output = np.asarray(policy.infer(obs)['actions'], dtype=float)
        chunk_generated_at = time.monotonic()
        if cancelled():
            break
        if output.shape != (16, 8) or not np.isfinite(output).all():
            raise ValueError('Invalid DROID output.')
        if args.auto:
            generation_interval = 'n/a'
            if previous_chunk_generated_at is not None:
                generation_interval = f'{chunk_generated_at - previous_chunk_generated_at:.3f}'
            previous_chunk_generated_at = chunk_generated_at
            print(f'CHUNK_GENERATED actions={len(output)} '
                  f'inference_s={chunk_generated_at - inference_started_at:.3f} '
                  f'generation_interval_s={generation_interval}', flush=True)
        if state is not None and args.auto and time.monotonic() - captured_at > 3.:
            print('Camera observation expired. Retaking before motion.', flush=True)
            continue

        if args.auto:
            grip_target = grip_goal(grip_pos)
            if gripper is not None:
                requested = gripper.read_register('PRE')
                contact = gripper.read_register('OBJ')
                if requested in (0, 255):
                    # OBJ 0 means the fingers are still moving; otherwise the last command has settled
                    # (a soft object can stop the fingers short with OBJ=3).
                    position = gripper.read_register('POS')
                    settled = contact != 0 or abs(position - requested) <= 8
                    grip_target = requested if settled else None
            if state is not None:
                state = refresh_chunk_state(args.ip, state, cancelled)
                if time.monotonic() - captured_at > 3.:
                    print('Camera observation expired after state refresh. Retaking before motion.', flush=True)
                    continue
            pose = state['POSE'] if state is not None else preview_pose
            action_count = AUTO_ACTIONS_PER_INFERENCE
            grips = output[:, 7]
            last = AUTO_ACTIONS_PER_INFERENCE - 1
            if (args.extend_on_grip_rise and len(output) > AUTO_ACTIONS_PER_INFERENCE and grip_target != 255
                    and grips[last] >= args.extend_on_grip_rise and grips[last] > grips[last - 3]):
                action_count = len(output)
                print(f'GRIP_RISING action {last+1} gripper {grips[last]:.2f} (from {grips[last-3]:.2f}); '
                      f'executing all {action_count} actions, peak {grips[:action_count].max():.2f}', flush=True)
            chunk_number += 1
            next_q, targets, grip_events, grip_target = plan_chunk(
                kin, q, frame, output[:action_count], pose, grip_target, step)
            targets = apply_tcp_floor(targets, args.min_tcp_z, step)
            validate_targets(pose, targets)
            if cancelled():
                return
            if state is not None:
                require_idle(args.ip)
                if time.monotonic() - captured_at > 3.:
                    print('Camera observation expired. Retaking before motion.', flush=True)
                    continue
                if args.sparse_waypoints or args.pre_grip_descent_mm:
                    moves, events, precision, indices = prepare_auto_waypoints(
                        targets, grip_events, args.sparse_waypoints, args.pre_grip_descent_mm, args.pre_grip_min_tcp_z,
                        start_pose=state['POSE'])
                    print(f'Sending one UR5 program with {len(moves)} waypoints (from {len(targets)} policy actions).', flush=True)
                    state = execute_chunk(args.ip, state, moves, gripper, events, step, cancelled, None, precision, indices)
                    kept = sorted(set(indices))
                else:
                    print(f'Sending one UR5 program with {len(targets)} waypoints.', flush=True)
                    state = execute_chunk(args.ip, state, targets, gripper, grip_events, step, cancelled, None)
                    kept = list(range(len(targets)))
                cycle_elapsed = time.monotonic() - cycle_started_at
                print(chunk_summary(chunk_number, cycle_elapsed, targets, kept,
                                    output[:action_count, 7], grip_events, GRIP_CLOSE_THRESHOLD), flush=True)
                completed_actions = len(targets)
                print(f'CHUNK_EXECUTED actions={completed_actions} cycle_s={cycle_elapsed:.3f} '
                      f'actions_per_s={completed_actions / cycle_elapsed:.2f}', flush=True)
            else:
                preview_pose = targets[-1]
                if grip_target is not None:
                    preview_gripper = grip_target / 255.
            q = next_q
            step += len(targets)
            print(f'Chunk complete at step {step}. Capturing new images.', flush=True)
            continue

        action_count = 1
        for action_index, action in enumerate(output[:action_count], start=1):
            if cancelled():
                return
            virtual_q, xyz_delta, turn, fraction = kin.bounded_target(q, action[:7], auto=args.auto)
            xyz_delta = frame.apply(xyz_delta)
            turn = frame * turn * frame.inv()
            target_grip = grip_goal(action[7])
            action_name = {None: 'HOLD', 0: 'OPEN', 255: 'CLOSE'}[target_grip]
            print(f'Step {step+1} (action {action_index}/{action_count}) TCP delta mm {np.round(xyz_delta*1000, 2)} | '
                  f'rotation {np.degrees(turn.magnitude()):.2f} deg | '
                  f'gripper {action_name} ({action[7]:.3f}) | applied joint-step fraction {fraction:g}', flush=True)
            if state is not None:
                pose = state['POSE']
                target = np.r_[pose[:3]+xyz_delta, (turn*Rotation.from_rotvec(pose[3:])).as_rotvec()]
                target = apply_tcp_floor(target[None], args.min_tcp_z, step)[0]
                if not args.auto:
                    limits = (
                        ('distance from start', np.linalg.norm(target[:3]-origin[:3])*1000, TOTAL_M*1000, 'mm'),
                        ('rotation from start', np.degrees(rotation_error(target[3:], origin[3:])), np.degrees(TOTAL_ANGLE), 'deg'),
                        ('step distance', np.linalg.norm(xyz_delta)*1000, TOTAL_M*1000, 'mm'),
                        ('step rotation', np.degrees(turn.magnitude()), np.degrees(STEP_ANGLE), 'deg'),
                    )
                    exceeded = [f'{name} {value:.2f} > {limit:g} {unit}'
                                for name, value, limit, unit in limits if value > limit]
                    if exceeded:
                        print(f'STOP before step {step+1}: '+', '.join(exceeded), flush=True)
                        return
                print('Absolute UR5 TCP target in metres/radians:', np.round(target, 5), flush=True)

            shown_at = time.monotonic()
            if not args.auto:
                choice = input('Enter: accept one step | r: retake | q: quit > ').strip().lower()
                if choice == 'q':
                    return
                if choice:
                    continue
            if state is not None:
                if time.monotonic() - shown_at > 30.:
                    print('Preview expired. Capturing fresh camera images.', flush=True)
                    continue
                require_idle(args.ip)
                exchange(args.ip, lambda host, port: move_program(host, port, state, target, auto=args.auto),
                         timeout=90 if args.auto else 12, motion=True, cancelled=cancelled if args.auto else None)
                wait_until_idle(args.ip)
                state = snapshot(args.ip)
                # The readback script also runs on the controller and replies before exiting.
                wait_until_idle(args.ip)
                actual = state['POSE']
                if np.linalg.norm(actual[:3]-target[:3]) > .001 or rotation_error(actual[3:],target[3:]) > np.radians(1):
                    raise RuntimeError('UR5 did not reach the reviewed target. Gripper and next step cancelled.')
                send_grip(gripper, target_grip, step, cancelled)
            elif target_grip is not None:
                preview_gripper = target_grip / 255.
            q = virtual_q
            step += 1


if __name__ == '__main__':
    try:
        main()
    except (KeyboardInterrupt, EOFError, InterruptedError):
        print('\nEnded. No further steps will be sent.', flush=True)
    except CameraInputError as error:
        print(f'Stopped: {error}. No further steps will be sent.', file=sys.stderr, flush=True)
        sys.exit(1)
