"""Push-T demonstrations: drive the UR5 from a phone browser and record them.

The phone page has a touch joystick for X/Y, hold-to-move up/down buttons for Z and
open/close buttons for the Robotiq. Orientation stays fixed at the pose the robot had when
the server started;
Z is bounded by --z-min/--z-max. Motion happens only while a finger is down; lifting it,
a stale phone (>0.25 s) or a lost link stops the arm.

Modes
  --mock      simulated robot and (optionally) synthetic cameras; no hardware needed
  --execute   real UR5 CB3 over the primary interface (port 30002), the same way the
              DROID runner does; Robotiq open/close buttons use the URCap socket (63352)

Each episode is written to <out>/episode_XXXX/:
  robot.csv          one row per control cycle (~45 Hz): time, measured TCP pose and joints,
                     phone input and the commanded base-frame velocity (separate fields)
  exterior.mp4 / wrist.mp4 and *_timestamps.csv  (15 fps, same monotonic clock)
  meta.json          layout id, note, outcome, end reason, home pose, limits, camera devices

Software stops are not an emergency stop. Keep a person at the pendant E-stop.
"""
import argparse
import csv
import json
import math
import re
import secrets
import shutil
import socket
import sys
import threading
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent


def load_layouts(path):
    """Rows of a layouts.md table: | C01 | dir | right cm | up cm | rot deg | (scene-camera view)."""
    rows = []
    if path and Path(path).exists():
        for line in Path(path).read_text(encoding='utf-8').splitlines():
            if re.match(r'\| [A-Z]\d\d ', line):
                c = [x.strip() for x in line.strip().strip('|').split('|')]
                rows.append({'id': c[0], 'x': int(c[2]), 'y': int(c[3]), 'rot': int(c[4])})
    return rows


def layouts_done(out):
    """Layout ids that already have a successful episode in the output folder."""
    done = set()
    for meta in Path(out).glob('episode_*/meta.json'):
        try:
            m = json.loads(meta.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            continue
        if m.get('success') and m.get('layout'):
            done.add(str(m['layout']).strip().upper())
    return sorted(done)
EXPECTED_TCP_Z = .174           # verified 174 mm tool TCP, same as the DROID runner
PHONE_STALE_S = .4               # phone silent this long -> command ramps to zero
MIN_HOLD_S = .5                 # a new stick/button input moves for at least this long
SPEEDL_STEP_S = .008            # one CB3 controller cycle per speedl call in the mover thread
CONTROL_PERIOD_S = .02          # mock robot integration step
ROBOT_READ_TIMEOUT_S = .3       # robot stops if the PC does not answer in time
MAX_SPEED_LIMIT = .5            # hard ceiling for --max-speed (m/s)
Z_SPEED_LIMIT = .15            # hard ceiling for --z-speed (m/s)
MIN_SCALE = .2                  # slider floor: slowest setting is 20 % of --max-speed
STOP_DECEL = 1.5                # m/s^2 used by stopl when the loop ends
DEADZONE = .08
# Measured table contact (40.2 mm TCP Z, vertical gripper) + 5 mm, as in the DROID runner.
DEFAULT_Z_MIN = .0452
CAMERA_FPS = 15
# USB paths as of 2026-12-18 (they change when cameras are re-plugged; check /dev/v4l/by-path/)
DEFAULT_EXTERIOR = '/dev/v4l/by-path/pci-0000:0a:00.4-usb-0:1:1.0-video-index0'
DEFAULT_WRIST = '/dev/v4l/by-path/pci-0000:05:00.3-usb-0:1:1.0-video-index0'


# ----------------------------------------------------------------------------- helpers

def parse_vec(text):
    text = text.strip()
    if text.startswith('p'):
        text = text[1:]
    values = [float(v) for v in text.strip('[]').split(',')]
    if not all(math.isfinite(v) for v in values):
        raise ValueError('non-finite robot value: ' + text)
    return np.array(values)


def rotation_angle_between(rv_a, rv_b):
    ra, _ = cv2.Rodrigues(np.asarray(rv_a, dtype=float).reshape(3, 1))
    rb, _ = cv2.Rodrigues(np.asarray(rv_b, dtype=float).reshape(3, 1))
    cos = (np.trace(ra.T @ rb) - 1) / 2
    return math.degrees(math.acos(max(-1., min(1., cos))))


def dashboard(ip, command):
    with socket.create_connection((ip, 29999), timeout=5) as conn:
        conn.settimeout(5)
        with conn.makefile('r') as reader:
            reader.readline()
            conn.sendall((command + '\n').encode('ascii'))
            return reader.readline().strip()


def require_idle(ip):
    states = {cmd: dashboard(ip, cmd) for cmd in ('robotmode', 'safetymode', 'running')}
    if not states['robotmode'].endswith('RUNNING'):
        raise RuntimeError(f'Robot is not ready: {states["robotmode"]}')
    if not states['safetymode'].endswith('NORMAL'):
        raise RuntimeError(f'Safety mode is not NORMAL: {states["safetymode"]}')
    if not states['running'].lower().endswith('false'):
        raise RuntimeError('Another program is running on the controller.')


def fmt(values):
    return '[' + ','.join(f'{v:.8f}' for v in values) + ']'


# ----------------------------------------------------------------------------- workspace
# Table-side half disc around the base axis. Outer radius follows the UR5 reach with the tool held
# straight down: r_reach(z) = REACH_C + sqrt(REACH_L^2 - (z + REACH_H)^2) is where the elbow opens to
# 40 deg (fitted to UR5 DH inverse kinematics, max error 0.2 mm, z = 0.04-0.38 m).
REACH_L, REACH_H, REACH_C = .7692, .1650, .1000
# Franka wall: demos are converted to Franka joints (convert_demos_to_droid.py) and the DROID runner maps
# Franka poses back onto the UR5 through the yaw -90 start reference. Only UR5 TCP positions whose mapped
# Panda target is reachable can be converted - or commanded by the policy. In the UR5 base frame that set
# is a sphere around the mapped Franka base: horizontal distance from (FRANKA_CX, FRANKA_CY) at most
# sqrt(FRANKA_L^2 - (z - FRANKA_H)^2) (fitted to the converter's IK, 4 directions x 7 heights, +-5 mm).
# Valid only for droid_ur5_start_reference_yaw_m90.json; refit if that reference changes.
FRANKA_CX, FRANKA_CY, FRANKA_L, FRANKA_H = .1095, .0370, .8144, -.1570


def franka_radius(z, margin):
    return math.sqrt(max(FRANKA_L ** 2 - (z - FRANKA_H) ** 2, 0.)) - margin


def franka_height(d, margin):
    """Highest z at which horizontal distance d from the mapped Franka base is still inside the wall."""
    return math.sqrt(max(FRANKA_L ** 2 - (d + margin) ** 2, 0.)) + FRANKA_H


BRAKE_SHARE = .5   # plan braking with half of --decel: the rest is left for turning along a boundary


def reach_radius(z, margin):
    inside = REACH_L ** 2 - (z + REACH_H) ** 2
    return REACH_C + math.sqrt(max(inside, 0.)) - margin


def reach_height(r, margin):
    """Highest z at which radius r is still inside reach_radius(z, margin)."""
    inside = REACH_L ** 2 - (r + margin - REACH_C) ** 2
    return math.sqrt(max(inside, 0.)) - REACH_H


PULL_BACK = 5.     # 1/s: past a wall, the allowed outward speed becomes -PULL_BACK * overshoot (drifts back in)


def limit_velocity(pose, v, ws, decel):
    """Python twin of the URScript mover: brake ahead of every workspace wall.
    Each wall limits the velocity component pointing out of it to what can still stop in the room
    left (half of `decel`, the rest is for turning); past a wall that component must point back in.
    The XY walls are applied twice so a later wall cannot undo an earlier one at a corner.
    Returns (limited [vx, vy, vz], inside) where inside=False means the abort margin was crossed."""
    x, y, z = pose[:3]
    vx, vy, vz = v
    cap = lambda room: math.sqrt(2 * BRAKE_SHARE * decel * room) if room >= 0 else PULL_BACK * room

    def wall(vx, vy, ux, uy, room):
        vd = vx * ux + vy * uy
        c = cap(room)
        return (vx - (vd - c) * ux, vy - (vd - c) * uy) if vd > c else (vx, vy)

    r = math.hypot(x, y)
    r_out = min(ws['r_max'], reach_radius(z, ws['margin']))
    fm = ws.get('franka_margin')
    fx, fy = x - FRANKA_CX, y - FRANKA_CY
    d = math.hypot(fx, fy)
    f_out = franka_radius(z, fm) if fm is not None else 9.
    inside = (ws['r_min'] - .02 <= r <= r_out + .02 and y <= ws['y_max'] + .02 and d <= f_out + .02
              and ws['z_min'] - .005 <= z <= ws['z_max'] + .02)
    for _ in range(2):
        if r > 1e-6:
            vx, vy = wall(vx, vy, x / r, y / r, r_out - r)
            vx, vy = wall(vx, vy, -x / r, -y / r, r - ws['r_min'])
        vx, vy = wall(vx, vy, 0., 1., ws['y_max'] - y)
        if fm is not None and d > 1e-6:
            vx, vy = wall(vx, vy, fx / d, fy / d, f_out - d)
    vz = max(vz, -cap(z - ws['z_min']))
    z_top = min(ws['z_max'], reach_height(r, ws['margin']),
                franka_height(d, fm) if fm is not None else 9.)
    z_top = max(z_top, ws['z_min'])   # outside a wall sideways: the XY pull-back fixes it, never push down
    vz = min(vz, cap(z_top - z))
    return np.array([vx, vy, vz]) if inside else np.zeros(3), inside


# ----------------------------------------------------------------------------- URScript

def teleop_script(host, port, home, ws, max_speed, decel, z_speed):
    """Robot side, two parts:
    - mover thread: every controller cycle (8 ms) reads the latest commanded velocity, limits it at
      the workspace walls (UR5 reach disc, inner radius, y <= y_max, Franka-convertible wall, floor,
      ceiling) using the *current* pose, and calls speedl - continuous motion whatever the network does;
    - main loop: reports state to the PC and stores each (vx, vy, vz, flag) reply.
    Same math as limit_velocity(). Silence (> ROBOT_READ_TIMEOUT_S), flag < 0 or crossing a wall by
    2 cm (0.5 cm below the floor) ends the program with stopl."""
    m = ws['margin']
    fm = ws.get('franka_margin')
    a = BRAKE_SHARE * decel
    xy_walls = f'''      if r > 0.000001:
        w = wall(vx, vy, cur[0] / r, cur[1] / r, rout - r)
        vx = w[0]
        vy = w[1]
        w = wall(vx, vy, -cur[0] / r, -cur[1] / r, r - {ws['r_min']:.4f})
        vx = w[0]
        vy = w[1]
      end
      w = wall(vx, vy, 0, 1, {ws['y_max']:.4f} - cur[1])
      vx = w[0]
      vy = w[1]
'''
    if fm is not None:
        xy_walls += '''      if fd > 0.000001:
        w = wall(vx, vy, fx / fd, fy / fd, fout - fd)
        vx = w[0]
        vy = w[1]
      end
'''
        franka_geometry = f'''      inner = {FRANKA_L ** 2:.6f} - (cur[2] - {FRANKA_H:.4f}) * (cur[2] - {FRANKA_H:.4f})
      if inner < 0:
        inner = 0
      end
      fout = sqrt(inner) - {fm:.4f}
      inner = {FRANKA_L ** 2:.6f} - (fd + {fm:.4f}) * (fd + {fm:.4f})
      if inner < 0:
        inner = 0
      end
      ftop = sqrt(inner) + {FRANKA_H:.4f}
      if ztop > ftop:
        ztop = ftop
      end
'''
    else:
        franka_geometry = '      fout = 9\n'
    return f'''def pusht_teleop():
  global cmd = [0, 0, 0]
  global alive = True
  def capr(room):
    if room < 0:
      return {PULL_BACK:.2f} * room
    end
    return sqrt(2 * {a:.3f} * room)
  end
  def wall(wx, wy, ux, uy, room):
    vd = wx * ux + wy * uy
    c = capr(room)
    if vd > c:
      wx = wx - (vd - c) * ux
      wy = wy - (vd - c) * uy
    end
    return [wx, wy]
  end
  thread mover():
    while alive:
      cur = get_actual_tcp_pose()
      vx = cmd[0]
      vy = cmd[1]
      vz = cmd[2]
      r = sqrt(cur[0] * cur[0] + cur[1] * cur[1])
      inner = {REACH_L ** 2:.6f} - (cur[2] + {REACH_H:.4f}) * (cur[2] + {REACH_H:.4f})
      if inner < 0:
        inner = 0
      end
      rout = {REACH_C - m:.4f} + sqrt(inner)
      if rout > {ws['r_max']:.4f}:
        rout = {ws['r_max']:.4f}
      end
      inner = {REACH_L ** 2:.6f} - (r + {m - REACH_C:.4f}) * (r + {m - REACH_C:.4f})
      if inner < 0:
        inner = 0
      end
      ztop = sqrt(inner) - {REACH_H:.4f}
      if ztop > {ws['z_max']:.4f}:
        ztop = {ws['z_max']:.4f}
      end
      fx = cur[0] - {FRANKA_CX:.4f}
      fy = cur[1] - {FRANKA_CY:.4f}
      fd = sqrt(fx * fx + fy * fy)
{franka_geometry}      if r > rout + 0.02 or fd > fout + 0.02 or r < {ws['r_min'] - .02:.4f} or cur[1] > {ws['y_max'] + .02:.4f} or cur[2] < {ws['z_min'] - .005:.4f} or cur[2] > {ws['z_max'] + .02:.4f}:
        alive = False
        vx = 0
        vy = 0
        vz = 0
      end
{xy_walls}{xy_walls}      c = capr(cur[2] - {ws['z_min']:.4f})
      if vz < -c:
        vz = -c
      end
      if ztop < {ws['z_min']:.4f}:
        ztop = {ws['z_min']:.4f}
      end
      c = capr(ztop - cur[2])
      if vz > c:
        vz = c
      end
      speedl([vx, vy, vz, 0, 0, 0], {decel:.3f}, {SPEEDL_STEP_S})
    end
  end
  if socket_open("{host}", {port}, "tele"):
    socket_send_line(str_cat("T:", to_str(get_tcp_offset())), "tele")
    thrd = run mover()
    while alive:
      socket_send_line(str_cat("S:", str_cat(to_str(get_actual_tcp_pose()), str_cat("|", to_str(get_actual_joint_positions())))), "tele")
      c = socket_read_ascii_float(4, "tele", {ROBOT_READ_TIMEOUT_S})
      if c[0] != 4:
        alive = False
      elif c[4] < 0:
        alive = False
      else:
        vx = c[1]
        vy = c[2]
        vz = c[3]
        s = sqrt(vx * vx + vy * vy)
        if s > {max_speed:.4f}:
          vx = vx * {max_speed:.4f} / s
          vy = vy * {max_speed:.4f} / s
        end
        if vz > {z_speed:.4f}:
          vz = {z_speed:.4f}
        elif vz < -{z_speed:.4f}:
          vz = -{z_speed:.4f}
        end
        cmd = [vx, vy, vz]
      end
    end
    join thrd
    stopl({STOP_DECEL})
    socket_send_line("END", "tele")
    socket_close("tele")
  end
end
'''


def return_script(host, port, home, lift, margin=.03):
    """Lift (no higher than the reach allows), joint-move to above the start pose, then go straight down.
    movej keeps the elbow-up branch and swings around the base instead of cutting past it."""
    return f'''def pusht_return():
  if socket_open("{host}", {port}, "fb"):
    home = p{fmt(home)}
    cur = get_actual_tcp_pose()
    r = sqrt(cur[0] * cur[0] + cur[1] * cur[1])
    inner = {REACH_L ** 2:.6f} - (r + {margin - REACH_C:.4f}) * (r + {margin - REACH_C:.4f})
    if inner < 0:
      inner = 0
    end
    zup = cur[2] + {lift:.4f}
    if zup > sqrt(inner) - {REACH_H:.4f}:
      zup = sqrt(inner) - {REACH_H:.4f}
    end
    if zup < cur[2]:
      zup = cur[2]
    end
    up = p[cur[0], cur[1], zup, home[3], home[4], home[5]]
    above = p[home[0], home[1], home[2] + {lift:.4f}, home[3], home[4], home[5]]
    movel(up, a=0.2, v=0.05)
    movej(get_inverse_kin(above, get_actual_joint_positions()), a=0.6, v=0.35)
    movel(home, a=0.1, v=0.03)
    socket_send_line("DONE", "fb")
    socket_close("fb")
  end
end
'''


def snapshot_script(host, port):
    return f'''def pusht_snapshot():
  if socket_open("{host}", {port}, "fb"):
    socket_send_line(str_cat("T:", to_str(get_tcp_offset())), "fb")
    socket_send_line(str_cat("S:", str_cat(to_str(get_actual_tcp_pose()), str_cat("|", to_str(get_actual_joint_positions())))), "fb")
    socket_send_line("DONE", "fb")
    socket_close("fb")
  end
end
'''


# ----------------------------------------------------------------------------- robot links

class RealRobot:
    """Sends URScript to port 30002 and accepts its callback connection."""

    def __init__(self, ip):
        self.ip = ip
        self.mock = False

    def open_program(self, builder, timeout=10.):
        sender = socket.create_connection((self.ip, 30002), timeout=5)
        server = socket.socket()
        try:
            server.bind((sender.getsockname()[0], 0))
            server.listen(1)
            server.settimeout(timeout)
            host, port = server.getsockname()
            sender.sendall(builder(host, port).encode('ascii'))
            conn, _ = server.accept()
        finally:
            server.close()
            sender.close()
        return conn

    def run_to_done(self, builder, timeout=60.):
        conn = self.open_program(builder)
        lines = []
        with conn, conn.makefile('r') as reader:
            conn.settimeout(timeout)
            for raw in reader:
                line = raw.strip()
                if line == 'DONE':
                    return lines
                lines.append(line)
        raise RuntimeError('Robot program closed without DONE.')

    def require_idle(self):
        require_idle(self.ip)

    def stop(self):
        try:
            return dashboard(self.ip, 'stop')
        except Exception as error:  # report, never raise from a stop path
            return f'stop request failed: {error}'

    def snapshot(self):
        lines = self.run_to_done(snapshot_script, timeout=10.)
        values = dict(line.split(':', 1) for line in lines)
        pose, joints = values['S'].split('|')
        return parse_vec(values['T']), parse_vec(pose), parse_vec(joints)


class MockRobot:
    """Runs the same protocol as the URScript loop in a Python thread."""

    def __init__(self, home):
        self.mock = True
        self.pose = np.array(home, dtype=float)
        self.joints = np.array([1.5708, -1.5708, 1.5708, -1.5708, -1.5708, 0.])
        self.home = np.array(home, dtype=float)

    def require_idle(self):
        pass

    def stop(self):
        return 'mock stop'

    def snapshot(self):
        return np.array([0, 0, EXPECTED_TCP_Z, 0, 0, 0]), self.pose.copy(), self.joints.copy()

    def open_program(self, builder, timeout=10.):
        server = socket.socket()
        server.bind(('127.0.0.1', 0))
        server.listen(1)
        server.settimeout(timeout)
        host, port = server.getsockname()
        script = builder(host, port)
        threading.Thread(target=self._run, args=(script, host, port), daemon=True).start()
        conn, _ = server.accept()
        server.close()
        return conn

    def run_to_done(self, builder, timeout=60.):
        script = builder('127.0.0.1', 0)
        if 'pusht_return' in script:
            for _ in range(40):
                self.pose[:2] += (self.home[:2] - self.pose[:2]) * .15
                time.sleep(.025)
            self.pose = self.home.copy()
        return []

    def _run(self, script, host, port):
        limits = {}
        for key in ('ws', 'max_speed', 'z_speed'):
            limits[key] = getattr(self, key)
        vel, last = np.zeros(3), time.monotonic()
        with socket.create_connection((host, port)) as conn, conn.makefile('r') as reader:
            conn.sendall(f'T:[0,0,{EXPECTED_TCP_Z},0,0,0]\n'.encode())
            while True:
                state = f'S:p{fmt(self.pose)}|{fmt(self.joints)}\n'
                conn.sendall(state.encode())
                conn.settimeout(ROBOT_READ_TIMEOUT_S)
                try:
                    line = reader.readline()
                except socket.timeout:
                    break
                if not line:
                    break
                vx, vy, vz, flag = (float(v) for v in line.strip().strip('()').split(','))
                if flag < 0:
                    break
                v = np.array([vx, vy])
                speed = np.linalg.norm(v)
                if speed > limits['max_speed']:
                    v *= limits['max_speed'] / speed
                vz = max(-limits['z_speed'], min(limits['z_speed'], vz))
                # like the robot's mover thread: brake ahead of limits, then follow at most `decel`
                target, inside = limit_velocity(self.pose, (v[0], v[1], vz), limits['ws'], self.decel)
                if not inside:
                    break
                now = time.monotonic()
                dt = min(now - last, .1)
                last = now
                dv = target - vel
                n = np.linalg.norm(dv)
                if n > self.decel * dt:
                    dv *= self.decel * dt / n
                vel = vel + dv
                self.pose[:3] += vel * dt
                self.speed = float(np.linalg.norm(vel[:2]))
                time.sleep(CONTROL_PERIOD_S)
            conn.sendall(b'END\n')


# ----------------------------------------------------------------------------- cameras

class Camera:
    """Keeps the latest frame; writes frames to an MP4 at <=15 fps while recording."""

    def __init__(self, name, device, fake=False, robot_pose=None):
        self.name, self.device, self.fake, self.robot_pose = name, device, fake, robot_pose
        self.lock = threading.Lock()
        self.latest = None
        self.writer = None
        self.stamps = None
        self.next_due = 0.
        self.error = None
        self.alive = True
        threading.Thread(target=self._loop, daemon=True).start()

    def _open(self):
        device = int(self.device) if str(self.device).isdigit() else self.device
        backend = cv2.CAP_V4L2 if str(device).startswith('/dev/') else cv2.CAP_ANY
        cap = cv2.VideoCapture(device, backend)
        if not cap.isOpened():
            raise RuntimeError(f'cannot open camera {self.device}')
        for option, value in ((cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG')),
                              (cv2.CAP_PROP_FRAME_WIDTH, 640), (cv2.CAP_PROP_FRAME_HEIGHT, 480),
                              (cv2.CAP_PROP_FPS, CAMERA_FPS), (cv2.CAP_PROP_BUFFERSIZE, 1)):
            cap.set(option, value)
        return cap

    def _fake_frame(self):
        frame = np.full((480, 640, 3), 40, np.uint8)
        cv2.putText(frame, f'FAKE {self.name}', (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (200, 200, 200), 2)
        if self.robot_pose is not None:
            dx, dy = self.robot_pose()
            cv2.circle(frame, (int(320 + dx * 1000), int(240 - dy * 1000)), 12, (0, 0, 255), -1)
        time.sleep(1 / CAMERA_FPS)
        return frame

    def _loop(self):
        cap = None
        while self.alive:
            try:
                if self.fake:
                    frame = self._fake_frame()
                else:
                    if cap is None:
                        cap = self._open()
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        raise RuntimeError(f'no frame from {self.name}')
                now = time.monotonic()
                self.error = None
                with self.lock:
                    self.latest = frame
                    # fixed 15 fps slots: a 30 fps camera gives every other frame, a 15 fps one every frame
                    # (a quarter-slot of early jitter is accepted so a 15 fps camera does not lose frames)
                    if self.writer is not None and now >= self.next_due - .25 / CAMERA_FPS:
                        self.writer.write(frame)
                        self.stamps.append(now)
                        self.next_due = max(self.next_due + 1 / CAMERA_FPS, now + .5 / CAMERA_FPS)
            except Exception as error:
                self.error = str(error)
                if cap is not None:
                    cap.release()
                    cap = None
                time.sleep(.5)

    def start_recording(self, path):
        with self.lock:
            if self.latest is None:
                raise RuntimeError(f'camera {self.name} has no frame yet ({self.error})')
            h, w = self.latest.shape[:2]
            self.writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), CAMERA_FPS, (w, h))
            self.stamps = []
            self.next_due = 0.

    def stop_recording(self, stamp_path):
        with self.lock:
            writer, stamps = self.writer, self.stamps
            self.writer, self.stamps = None, None
        if writer is not None:
            writer.release()
            with open(stamp_path, 'w', newline='') as f:
                out = csv.writer(f)
                out.writerow(['frame', 't_mono'])
                out.writerows(enumerate(stamps))
        return len(stamps or [])

    def jpeg(self, width=480):
        with self.lock:
            frame = None if self.latest is None else self.latest.copy()
        if frame is None:
            return None
        h, w = frame.shape[:2]
        frame = cv2.resize(frame, (width, int(h * width / w)))
        return cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 70])[1].tobytes()


# ----------------------------------------------------------------------------- session

class Gripper:
    """Robotiq 2F via the URCap socket (port 63352), same protocol as robotiq_drawer_gripper.py.

    Commands run in a background thread; a poller keeps the latest POS/OBJ (~10 Hz) for logging.
    target: 0 = open, 255 = closed. OBJ: 0 moving, 1 contact while opening, 2 contact while closing, 3 at goal.
    """
    SPEED, FORCE = 50, 30

    def __init__(self, ip, mock=False):
        self.ip, self.mock = ip, mock
        self.lock = threading.Lock()
        self.target = None
        self.pos = None
        self.obj = None
        self.error = None
        self.events = []          # (t_mono, target) for every accepted command
        self.alive = True
        threading.Thread(target=self._poll, daemon=True).start()

    def _request(self, command):
        with socket.create_connection((self.ip, 63352), timeout=.3) as conn:
            conn.sendall((command + '\n').encode('ascii'))
            return conn.recv(1024).decode('ascii').strip()

    def _register(self, key):
        reply = self._request(f'GET {key}').split()
        if len(reply) != 2 or reply[0] != key:
            raise RuntimeError(f'bad Robotiq {key} reply: {reply!r}')
        return int(reply[1], 16 if key == 'FLT' else 10)

    def _poll(self):
        while self.alive:
            try:
                if self.mock:
                    with self.lock:
                        if self.target is not None:
                            self.pos = self.pos if self.pos is not None else 0
                            step = max(-25, min(25, self.target - self.pos))
                            self.pos += step
                            self.obj = 0 if step else 3
                else:
                    pos, obj = self._register('POS'), self._register('OBJ')
                    with self.lock:
                        self.pos, self.obj = pos, obj
                if self.error and self.error.startswith('poll'):
                    self.error = None
            except Exception as error:
                self.error = f'poll: {error}'
                time.sleep(.5)
            time.sleep(.1)

    def command(self, target):
        """Queue open (0) or close (255). Returns immediately; errors appear in .error."""
        def run():
            try:
                if not self.mock:
                    state, fault = self._register('STA'), self._register('FLT')
                    if state != 3 or fault != 0:
                        raise RuntimeError(f'Robotiq not ready: STA={state}, FLT={fault:#04x}')
                    reply = self._request(f'SET POS {target} SPE {self.SPEED} FOR {self.FORCE} GTO 1')
                    if reply.lower() != 'ack':
                        raise RuntimeError(f'Robotiq did not acknowledge: {reply!r}')
                with self.lock:
                    self.target = target
                    self.events.append((time.monotonic(), target))
                self.error = None
            except Exception as error:
                self.error = f'command: {error}'
        threading.Thread(target=run, daemon=True).start()

    def state(self):
        with self.lock:
            return self.target, self.pos, self.obj


class Session:
    def __init__(self, args, robot, cameras, home, joints, gripper=None):
        self.args, self.robot, self.cameras = args, robot, cameras
        self.home, self.home_joints = home, joints
        self.gripper = gripper
        self.lock = threading.Lock()
        self.phone = {'x': 0., 'y': 0., 'z': 0, 'active': False, 'scale': 1., 't': 0.}
        self.episode = None
        self.busy = None
        self.message = 'ready'
        self.last_pose = home.copy()
        self.loop_hz = 0.
        self.out = Path(args.out)
        self.layouts = []
        self.out.mkdir(parents=True, exist_ok=True)
        self.reset_shaper()
        yaw = math.radians(args.pad_yaw_deg)
        self.pad_rot = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])

    # -- phone input
    def update_phone(self, data):
        x, y = float(data.get('x', 0)), float(data.get('y', 0))
        if not (math.isfinite(x) and math.isfinite(y)):
            x = y = 0.
        n = math.hypot(x, y)
        if n > 1:
            x, y = x / n, y / n
        scale = min(1., max(MIN_SCALE, float(data.get('scale', 1))))
        z = data.get('z', 0)
        z = z if z in (-1, 0, 1) else 0
        with self.lock:
            self.phone = {'x': x, 'y': y, 'z': z, 'active': bool(data.get('active')), 'scale': scale,
                          't': time.monotonic()}

    def reset_shaper(self):
        self._v = np.zeros(3)            # velocity actually commanded (after ramping)
        self._hold_v = np.zeros(3)       # last non-zero operator command
        self._hold_until = 0.
        self._had_input = False
        self._last_t = time.monotonic()

    def command(self):
        """Return (phone input, commanded base-frame [vx, vy, vz], fresh, operator target).

        The operator target comes from the stick / buttons. A new input keeps its direction for at
        least MIN_HOLD_S (a quick tap still moves), releasing a long press stops right away, and the
        commanded velocity ramps toward the target at --accel (speeding up) or --decel (slowing,
        reversing, stopping) instead of jumping. A silent phone ramps to zero."""
        with self.lock:
            p = dict(self.phone)
        now = time.monotonic()
        fresh = now - p['t'] <= PHONE_STALE_S
        raw = np.zeros(3)
        if fresh:
            if p['active'] and math.hypot(p['x'], p['y']) >= DEADZONE:
                raw[:2] = self.pad_rot @ np.array([p['x'], p['y']]) * self.args.max_speed * p['scale']
            raw[2] = p['z'] * self.args.z_speed * p['scale']
        has_input = bool(np.any(np.abs(raw) > 1e-9))
        if has_input:
            if not self._had_input:
                self._hold_until = now + MIN_HOLD_S
            self._hold_v = raw.copy()
            target = raw
        elif fresh and now < self._hold_until:
            target = self._hold_v
        else:
            target = np.zeros(3)
        self._had_input = has_input
        dt = min(max(now - self._last_t, 0.), .1)
        self._last_t = now
        speeding_up = np.linalg.norm(target) > np.linalg.norm(self._v) and np.dot(target, self._v) >= 0
        step = (self.args.accel if speeding_up else self.args.decel) * dt
        dv = target - self._v
        n = np.linalg.norm(dv)
        if n > step:
            dv *= step / n
        self._v = self._v + dv
        return p, self._v.copy(), fresh, target

    # -- status
    def status(self):
        ep = self.episode
        d = self.last_pose[:2] - self.home[:2]
        return {
            'mode': 'MOCK' if self.robot.mock else 'LIVE',
            'recording': ep is not None,
            'episode': None if ep is None else ep['name'],
            'elapsed': 0 if ep is None else round(time.monotonic() - ep['t0'], 1),
            'saved': len(list(self.out.glob('episode_*/meta.json'))),
            'busy': self.busy,
            'message': self.message,
            'offset_mm': [round(d[0] * 1000), round(d[1] * 1000)],
            'z_mm': round(self.last_pose[2] * 1000),
            'z_min_mm': round(self.args.z_min * 1000),
            'loop_hz': round(self.loop_hz),
            'max_speed': self.args.max_speed, 'z_speed': self.args.z_speed, 'min_scale': MIN_SCALE,
            'cameras': {c.name: (c.error or 'ok') for c in self.cameras},
            'grip': self.grip_status(),
        }

    def grip_status(self):
        if self.gripper is None:
            return None
        target, pos, obj = self.gripper.state()
        return {'target': target, 'pos': pos, 'obj': obj, 'error': self.gripper.error}

    def grip(self, target):
        if self.gripper is None:
            raise RuntimeError('gripper control is off (--no-gripper)')
        if self.busy:
            raise RuntimeError(f'busy: {self.busy}')
        self.gripper.command(target)
        self.message = 'gripper ' + ('close' if target else 'open') + ' sent'

    # -- episode control
    def start(self, layout, note):
        with self.lock:
            if self.episode is not None or self.busy:
                raise RuntimeError('already recording or busy')
            self.busy = 'starting'
        folder = None
        try:
            index = 1 + max([int(p.name.split('_')[1]) for p in self.out.glob('episode_*')] or [0])
            folder = self.out / f'episode_{index:04d}'
            folder.mkdir()
            self.robot.require_idle()
            for cam in self.cameras:
                cam.start_recording(folder / f'{cam.name}.mp4')
            a = self.args
            self.reset_shaper()
            builder = lambda h, p: teleop_script(h, p, self.home, a.ws, a.max_speed, a.decel, a.z_speed)
            if self.robot.mock:
                for key in ('ws', 'max_speed', 'z_speed', 'decel'):
                    setattr(self.robot, key, getattr(a, key))
            conn = self.robot.open_program(builder)
            episode = {'name': folder.name, 'folder': folder, 'conn': conn, 't0': time.monotonic(),
                       'wall_start': datetime.now().isoformat(timespec='seconds'),
                       'layout': layout, 'note': note, 'stop': None, 'end_reason': None,
                       'rows': 0, 'thread': None}
            episode['thread'] = threading.Thread(target=self._control_loop, args=(episode,), daemon=True)
            self.episode = episode
            episode['thread'].start()
            self.message = f'recording {folder.name}'
        except Exception as error:
            if folder is not None and folder.exists():
                for cam in self.cameras:
                    cam.stop_recording(folder / 'unused.csv')
                shutil.rmtree(folder, ignore_errors=True)
            self.message = f'start failed: {error}'
            raise
        finally:
            self.busy = None

    def _control_loop(self, ep):
        conn = ep['conn']
        f = open(ep['folder'] / 'robot.csv', 'w', newline='')
        out = csv.writer(f)
        out.writerow(['t_mono', 't_rel',
                      'tcp_x', 'tcp_y', 'tcp_z', 'tcp_rx', 'tcp_ry', 'tcp_rz',
                      'q0', 'q1', 'q2', 'q3', 'q4', 'q5',
                      'phone_x', 'phone_y', 'phone_z', 'phone_active', 'phone_fresh', 'phone_scale',
                      'cmd_vx', 'cmd_vy', 'cmd_vz', 'target_vx', 'target_vy', 'target_vz',
                      'grip_target', 'grip_pos', 'grip_obj'])
        reason = 'robot program ended'
        ticks = []
        try:
            conn.settimeout(2.)
            with conn.makefile('r') as reader:
                for raw in reader:
                    line = raw.strip()
                    if line.startswith('T:'):
                        tcp = parse_vec(line[2:])
                        if abs(tcp[2] - EXPECTED_TCP_Z) > 1e-4 or np.abs(np.delete(tcp, 2)).max() > 1e-4:
                            ep['stop'] = 'tool TCP is not the verified 174 mm offset'
                        continue
                    if line == 'END':
                        break
                    if not line.startswith('S:'):
                        continue
                    pose_text, joint_text = line[2:].split('|')
                    pose, joints = parse_vec(pose_text), parse_vec(joint_text)
                    now = time.monotonic()
                    self.last_pose = pose
                    ticks.append(now)
                    ticks = ticks[-50:]
                    if len(ticks) > 1:
                        self.loop_hz = (len(ticks) - 1) / (ticks[-1] - ticks[0])
                    if ep['stop'] is None:
                        if rotation_angle_between(pose[3:], self.home[3:]) > 3.:
                            ep['stop'] = 'orientation drifted more than 3 deg'
                        elif pose[2] < self.args.z_min - .003:
                            ep['stop'] = 'TCP went below the height floor'
                    phone, v, fresh, target = self.command()
                    flag = 1.
                    if ep['stop'] is not None:
                        v, flag = np.zeros(3), -1.
                        self.reset_shaper()
                    conn.sendall(f'({v[0]:.5f},{v[1]:.5f},{v[2]:.5f},{flag:.0f})\n'.encode('ascii'))
                    grip = self.gripper.state() if self.gripper else (None, None, None)
                    grip = ['' if g is None else g for g in grip]
                    out.writerow([f'{now:.4f}', f'{now - ep["t0"]:.4f}', *[f'{x:.6f}' for x in pose],
                                  *[f'{x:.6f}' for x in joints],
                                  f'{phone["x"]:.4f}', f'{phone["y"]:.4f}', phone['z'], int(phone['active']),
                                  int(fresh), f'{phone["scale"]:.2f}', f'{v[0]:.5f}', f'{v[1]:.5f}', f'{v[2]:.5f}',
                                  f'{target[0]:.5f}', f'{target[1]:.5f}', f'{target[2]:.5f}', *grip])
                    ep['rows'] += 1
            if ep['stop'] and ep['stop'] not in ('success', 'failure', 'discard'):
                reason = ep['stop']
        except Exception as error:
            reason = f'link error: {error}'
            self.message = 'robot link lost - requesting controller stop: ' + self.robot.stop()
        finally:
            f.close()
            conn.close()
            ep['end_reason'] = ep['end_reason'] or reason
            self.loop_hz = 0.
            if ep['stop'] not in ('success', 'failure', 'discard'):
                self._finalize(ep, 'aborted')

    def finish(self, outcome):
        ep = self.episode
        if ep is None:
            raise RuntimeError('not recording')
        ep['end_reason'] = 'operator: ' + outcome
        ep['stop'] = outcome
        ep['thread'].join(timeout=3.)
        if ep['thread'].is_alive():
            self.message = 'robot did not confirm stop - controller stop: ' + self.robot.stop()
        self._finalize(ep, outcome)

    def _finalize(self, ep, outcome):
        with self.lock:
            if self.episode is not ep:
                return
            self.episode = None
        frames = {cam.name: cam.stop_recording(ep['folder'] / f'{cam.name}_timestamps.csv') for cam in self.cameras}
        if outcome == 'discard':
            target = self.out / '_discarded' / f'{ep["name"]}_{int(time.time())}'
            target.parent.mkdir(exist_ok=True)
            shutil.move(str(ep['folder']), str(target))
            self.message = f'{ep["name"]} discarded'
            return
        meta = {
            'episode': ep['name'], 'task': 'push_t', 'mode': 'mock' if self.robot.mock else 'live',
            'start_time': ep['wall_start'], 'duration_s': round(time.monotonic() - ep['t0'], 2),
            'layout': ep['layout'], 'note': ep['note'],
            'outcome': outcome, 'success': outcome == 'success', 'end_reason': ep['end_reason'],
            'robot_rows': ep['rows'], 'camera_frames': frames,
            'home_tcp_pose': self.home.tolist(), 'home_joints': self.home_joints.tolist(),
            'tool_tcp_offset_z_m': EXPECTED_TCP_Z,
            'limits': {'max_speed_mps': self.args.max_speed, 'accel': self.args.accel, 'decel': self.args.decel,
                       'min_hold_s': MIN_HOLD_S, 'phone_stale_s': PHONE_STALE_S,
                       'workspace': self.args.ws, 'reach_model': {'L': REACH_L, 'H': REACH_H, 'C': REACH_C}, 'franka_wall': {'cx': FRANKA_CX, 'cy': FRANKA_CY, 'L': FRANKA_L, 'H': FRANKA_H},
                       'z_speed_mps': self.args.z_speed, 'z_min_m': self.args.z_min, 'z_max_m': self.args.z_max},
            'pad_yaw_deg': self.args.pad_yaw_deg,
            'gripper': None if self.gripper is None else {
                'speed': Gripper.SPEED, 'force': Gripper.FORCE, 'open_target': 0, 'closed_target': 255,
                'commands': [{'t_rel': round(t - ep['t0'], 3), 'target': target}
                             for t, target in list(self.gripper.events) if t >= ep['t0']]},
            'cameras': {c.name: ('fake' if c.fake else str(c.device)) for c in self.cameras},
            'notes': 'robot.csv holds measured state (tcp_*, q*) and operator command (phone_*, cmd_*) separately; '
                     'cmd_v* is the base-frame XYZ velocity sent to speedl before controller-side clamping. '
                     'Orientation is held fixed. grip_target is the last accepted Robotiq command (0 open, 255 closed); '
                     'grip_pos/grip_obj are the latest ~10 Hz Robotiq readings.',
        }
        (ep['folder'] / 'meta.json').write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding='utf-8')
        self.message = f'{ep["name"]} saved as {outcome} ({ep["end_reason"]})'

    def return_home(self):
        with self.lock:
            if self.episode is not None or self.busy:
                raise RuntimeError('stop recording first')
            self.busy = 'returning'

        def run():
            try:
                self.robot.require_idle()
                self.robot.run_to_done(lambda h, p: return_script(h, p, self.home, self.args.lift))
                self.last_pose = self.home.copy()
                self.message = 'returned to start pose'
            except Exception as error:
                self.message = f'return failed: {error} / ' + self.robot.stop()
            finally:
                self.busy = None
        threading.Thread(target=run, daemon=True).start()

    def emergency(self):
        ep = self.episode
        if ep is not None:
            ep['end_reason'] = 'operator: STOP button'
            ep['stop'] = 'STOP button'
        self.message = 'STOP pressed - controller stop: ' + self.robot.stop()


# ----------------------------------------------------------------------------- HTTP

def make_handler(session, token):
    page = (HERE / 'phone.html').read_text(encoding='utf-8')

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body, ctype='application/json'):
            data = body if isinstance(body, bytes) else body.encode('utf-8')
            self.send_response(code)
            self.send_header('Content-Type', ctype)
            self.send_header('Cache-Control', 'no-store')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _authorized(self):
            query = parse_qs(urlparse(self.path).query)
            return secrets.compare_digest(self.headers.get('X-Key', '') or query.get('k', [''])[0], token)

        def do_GET(self):
            url = urlparse(self.path)
            if not self._authorized():
                return self._send(403, 'open the URL printed by the server (it contains ?k=...)', 'text/plain')
            if url.path == '/':
                return self._send(200, page, 'text/html; charset=utf-8')
            if url.path == '/preview.jpg':
                name = parse_qs(url.query).get('cam', ['exterior'])[0]
                cam = next((c for c in session.cameras if c.name == name), None)
                jpg = cam.jpeg() if cam else None
                return self._send(200, jpg, 'image/jpeg') if jpg else self._send(404, 'no frame', 'text/plain')
            if url.path == '/layouts':
                return self._send(200, json.dumps({'layouts': session.layouts, 'done': layouts_done(session.out)}))
            if url.path == '/status':
                return self._send(200, json.dumps(session.status()))
            self._send(404, 'not found', 'text/plain')

        def do_POST(self):
            if not self._authorized():
                return self._send(403, '{"error":"bad key"}')
            length = min(int(self.headers.get('Content-Length', 0)), 4096)
            try:
                data = json.loads(self.rfile.read(length) or b'{}')
            except json.JSONDecodeError:
                return self._send(400, '{"error":"bad json"}')
            path = urlparse(self.path).path
            try:
                if path == '/cmd':
                    session.update_phone(data)
                elif path == '/action':
                    name = data.get('name')
                    if name == 'start':
                        session.start(str(data.get('layout', ''))[:64], str(data.get('note', ''))[:300])
                    elif name in ('success', 'failure', 'discard'):
                        session.finish(name)
                    elif name in ('grip_open', 'grip_close'):
                        session.grip(255 if name == 'grip_close' else 0)
                    elif name == 'return':
                        session.return_home()
                    elif name == 'stop':
                        session.emergency()
                    else:
                        return self._send(400, '{"error":"unknown action"}')
                else:
                    return self._send(404, '{"error":"not found"}')
            except Exception as error:
                session.message = str(error)
                return self._send(409, json.dumps({'error': str(error), **session.status()}))
            self._send(200, json.dumps(session.status()))

    return Handler


def local_ip():
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(('10.255.255.255', 1))
            return s.getsockname()[0]
    except OSError:
        return '127.0.0.1'


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--mock', action='store_true', help='simulated robot, no hardware')
    mode.add_argument('--execute', action='store_true', help='drive the real UR5')
    parser.add_argument('--ip', default='192.0.2.10', help='UR5 controller IP')
    parser.add_argument('--out', default=str(HERE / 'demos'), help='episode output folder')
    parser.add_argument('--layouts', default=str(HERE / 'layouts.md'), help='layout table shown on the phone')
    parser.add_argument('--port', type=int, default=8765, help='HTTP port for the phone page')
    parser.add_argument('--max-speed', type=float, default=.5,
                        help=f'm/s at full stick and full slider (<= {MAX_SPEED_LIMIT}); the slider goes down to {MIN_SCALE:.0%}% of it')
    parser.add_argument('--accel', type=float, default=1., help='ramp-up rate of the commanded velocity (m/s^2)')
    parser.add_argument('--decel', type=float, default=2., help='ramp-down / stopping rate (m/s^2); also the robot-side speedl limit and braking before limits')
    parser.add_argument('--r-min', type=float, default=.32, help='closest TCP distance to the base axis (m); elbow folds to ~136 deg at the floor')
    parser.add_argument('--r-max', type=float, default=.80, help='farthest TCP distance to the base axis (m); also capped by the UR5 reach at each height')
    parser.add_argument('--reach-margin', type=float, default=.03, help='kept inside the 40-deg-elbow reach (m)')
    parser.add_argument('--franka-margin', type=float, default=.03,
                        help='keep the TCP this far inside the Franka-convertible wall (m)')
    parser.add_argument('--no-franka-wall', action='store_true',
                        help='allow UR5 poses the DROID converter/runner cannot represent')
    parser.add_argument('--y-max', type=float, default=0., help='table-side half plane: TCP base Y stays <= this (m)')
    parser.add_argument('--z-speed', type=float, default=.10, help=f'up/down button speed at full slider (m/s, <= {Z_SPEED_LIMIT})')
    parser.add_argument('--z-min', type=float, default=DEFAULT_Z_MIN,
                        help='lowest TCP Z in base frame (m); default = measured table contact 40.2 mm + 5 mm')
    parser.add_argument('--z-max', type=float, help='highest TCP Z (m); default = start Z + 0.10')
    parser.add_argument('--lift', type=float, default=.05, help='lift height for return-to-start (m)')
    parser.add_argument('--pad-yaw-deg', type=float, default=180.,
                        help='rotate phone axes onto robot base X/Y; 180 = pad up is away from the operator standing opposite the scene camera')
    parser.add_argument('--exterior', default=DEFAULT_EXTERIOR)
    parser.add_argument('--wrist', default=DEFAULT_WRIST)
    parser.add_argument('--fake-cameras', action='store_true', help='synthetic frames instead of devices')
    parser.add_argument('--no-cameras', action='store_true', help='record robot state only')
    parser.add_argument('--close-gripper', action='store_true', help='close the Robotiq once at startup')
    parser.add_argument('--no-gripper', action='store_true', help='hide gripper buttons and skip Robotiq polling')
    args = parser.parse_args()
    if not 0 < args.max_speed <= MAX_SPEED_LIMIT:
        parser.error(f'--max-speed must be in (0, {MAX_SPEED_LIMIT}]')
    if not (.25 <= args.r_min < args.r_max <= .82):
        parser.error('need 0.25 <= --r-min < --r-max <= 0.82 m')
    if not (args.reach_margin >= .02 and -.1 <= args.y_max <= .05):
        parser.error('--reach-margin must be >= 0.02 m and --y-max in [-0.1, 0.05] m')
    if not 0 < args.z_speed <= Z_SPEED_LIMIT:
        parser.error(f'--z-speed must be in (0, {Z_SPEED_LIMIT}]')
    if not .1 <= args.accel <= 2.:
        parser.error('--accel must be in [0.1, 2.0] m/s^2')
    if not args.accel <= args.decel <= 3.:
        parser.error('--decel must be in [--accel, 3.0] m/s^2')
    if args.z_min < .03:
        parser.error('--z-min below 30 mm is refused')

    if args.mock:
        # DROID start reference pose (droid_ur5_start_reference_yaw_m90.json)
        robot = MockRobot([0.109468, -0.487231, 0.258093, 0.000202, -3.140040, 0.000440])
    else:
        robot = RealRobot(args.ip)
        robot.require_idle()
    tcp, home, joints = robot.snapshot()
    if abs(tcp[2] - EXPECTED_TCP_Z) > 1e-4:
        sys.exit(f'Active tool TCP {tcp} is not the verified 174 mm offset. Nothing moved.')
    if args.z_max is None:
        args.z_max = home[2] + .10
    if not args.z_min < home[2] <= args.z_max:
        sys.exit(f'Start Z {home[2]:.4f} m must lie in (--z-min {args.z_min}, --z-max {args.z_max:.4f}]. Nothing moved.')
    args.ws = {'r_min': args.r_min, 'r_max': args.r_max, 'margin': args.reach_margin, 'y_max': args.y_max,
               'z_min': args.z_min, 'z_max': args.z_max,
               'franka_margin': None if args.no_franka_wall else args.franka_margin}
    _, inside = limit_velocity(home, (0., 0., 0.), args.ws, args.decel)
    r_home = math.hypot(home[0], home[1])
    if not (inside and args.r_min <= r_home <= min(args.r_max, reach_radius(home[2], args.reach_margin)) and home[1] <= args.y_max):
        sys.exit(f'Start pose {np.round(home[:3], 4)} is outside the workspace. Nothing moved.')
    print('Start pose (held orientation):', np.round(home, 4), flush=True)
    print(f'Workspace: half disc y <= {args.y_max * 1000:.0f} mm, radius {args.r_min * 1000:.0f} mm .. '
          f'{min(args.r_max, reach_radius(args.z_min, args.reach_margin)) * 1000:.0f} mm at the floor / '
          f'{min(args.r_max, reach_radius(args.z_max, args.reach_margin)) * 1000:.0f} mm at the top', flush=True)
    if not args.no_franka_wall:
        print(f'Franka wall: within {franka_radius(args.z_min, args.franka_margin) * 1000:.0f} mm (floor) / '
              f'{franka_radius(args.z_max, args.franka_margin) * 1000:.0f} mm (top) of '
              f'({FRANKA_CX * 1000:.0f}, {FRANKA_CY * 1000:.0f}) mm', flush=True)
    print(f'Z limits: {args.z_min * 1000:.1f} mm .. {args.z_max * 1000:.1f} mm | pad yaw {args.pad_yaw_deg:.0f} deg', flush=True)

    gripper = None if args.no_gripper else Gripper(args.ip, mock=args.mock)
    if gripper is not None and args.close_gripper:
        gripper.command(255)
        time.sleep(2.)
        if gripper.error:
            sys.exit(f'Robotiq close failed: {gripper.error}')

    cameras = []
    if not args.no_cameras:
        session_ref = {}
        pose_fn = (lambda: tuple(session_ref['s'].last_pose[:2] - home[:2])) if args.fake_cameras else None
        cameras = [Camera('exterior', args.exterior, args.fake_cameras, pose_fn),
                   Camera('wrist', args.wrist, args.fake_cameras, pose_fn)]
    session = Session(args, robot, cameras, home, joints, gripper)
    session.layouts = load_layouts(args.layouts)
    print(f'Layouts: {len(session.layouts)} from {args.layouts} ({len(layouts_done(session.out))} already done)')
    if cameras and args.fake_cameras:
        session_ref['s'] = session

    token = secrets.token_urlsafe(8)
    server = ThreadingHTTPServer(('0.0.0.0', args.port), make_handler(session, token))
    print(f'\nOpen on the phone (same Wi-Fi):  http://{local_ip()}:{args.port}/?k={token}', flush=True)
    print('Ctrl+C stops the server; an active episode is aborted and the controller is told to stop.\n', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if session.episode is not None:
            session.emergency()
            time.sleep(1.)
        server.server_close()


if __name__ == '__main__':
    main()
