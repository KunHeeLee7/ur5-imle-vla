"""MuJoCo Push-T scene that mirrors the lab UR5 setup, with a scripted expert.

Episodes are written in the SAME folder format as pusht_phone_teleop.py
(robot.csv, exterior.mp4, wrist.mp4, *_timestamps.csv, meta.json), so
convert_demos_to_droid.py turns them into DROID inputs/actions unchanged.

Scene (all coordinates in the UR5 controller base frame, metres):
  * UR5 (CB3) built from the published DH parameters. FK reproduces the saved real start
    pose (joints 90/-90/90/-90/-90/0 deg -> TCP 0.109/-0.487/0.258) within 0.4 mm.
  * Robotiq 2F-85 from MuJoCo Menagerie (assets/robotiq_2f85, Apache-2.0) with its 4-bar linkage;
    tool TCP 174 mm from the flange (same as the real tool; ~= closed fingertips).
  * Black table, red 3-D T block (free body), light-green T target, white back wall.
  * Exterior camera in front of the table looking at the robot, wrist camera on the gripper.
    Both are set in sim_config.json and should be tuned against a real camera frame
    (python pusht_sim.py --preview --compare <real scene jpg>).

Expert: sampling-based pushing. For each push it samples contact points on the T outline and
push directions, rolls each one out in a light planner model (T + pusher only), picks the
push that best reduces pose error, then executes it with the UR5: lift, move above the start,
descend to push height, push, retreat. It stops when the T covers >= success_coverage of the
target (or gives up after max_pushes).
"""
import argparse
import csv
import json
import math
import time
from copy import deepcopy
from pathlib import Path

import cv2
import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent

UR5_DH = {'d': [0.089159, 0, 0, 0.10915, 0.09465, 0.0823],
          'a': [0, -0.425, -0.39225, 0, 0, 0],
          'alpha': [math.pi / 2, 0, 0, math.pi / 2, -math.pi / 2, 0]}
TOOL_Z = .174                     # real tool TCP offset
# Robotiq 2F-85 on the flange: closed fingertips end 173.5 mm out (~= the 174 mm TCP), open ones 160.3 mm.
TIP_CLOSED_ABOVE_TCP = TOOL_Z - .1735
TIP_OPEN_ABOVE_TCP = TOOL_Z - .1603
TABLE_CONTACT_TCP_Z = .0402      # measured on the real robot, gripper assumed OPEN (DROID grasp setup)
TELEOP_Z_MIN = .0452             # pusht_phone_teleop.py default floor; sim demos respect it too
HOME_Q = np.radians([90, -90, 90, -90, -90, 0])
HOME_XY = np.array([0.10915, -0.48690])   # TCP xy of HOME_Q (FK; real robot 0.1095/-0.4872)
CONTROL_HZ = 45                   # same order as the real teleop loop
CAMERA_FPS = 15

DEFAULT_CONFIG = {
    'table': {'center': [0.10, -0.58], 'half_size': [0.50, 0.42], 'top_z': TABLE_CONTACT_TCP_Z - TIP_OPEN_ABOVE_TCP,
              'rgba': [0.06, 0.06, 0.07, 1]},
    't_block': {'bar_len': 0.20, 'bar_w': 0.05, 'stem_len': 0.15, 'stem_w': 0.05, 'height': 0.03,
                'mass': 0.15, 'friction': 0.5, 'rgba': [0.85, 0.08, 0.08, 1]},
    'goal': {'xy': [0.10, -0.52], 'theta_deg': 0.0, 'rgba': [0.55, 0.9, 0.55, 1]},
    'start': {'xy_range': [0.08, 0.07], 'theta_range_deg': 180.0, 'min_offset': 0.04},
    # TCP must stay within home +- half (same as the teleop's --x-range/--y-range); beyond ~0.2 m
    # from home the mapped Franka target leaves the Panda's reach and the DROID conversion fails.
    'workspace': {'half': [0.15, 0.15]},
    'exterior_camera': {'pos': [0.12, -1.02, 0.42], 'lookat': [0.10, -0.30, -0.05], 'fovy': 62},
    'wrist_camera': {'pos_tool': [0.0, 0.05, 0.09], 'tilt_deg': 15, 'fovy': 65},   # matched to the real wrist frame
    'image': {'width': 640, 'height': 480},
    'expert': {'push_height_above_table': 0.012, 'clear_height_above_t': 0.03, 'move_speed': 0.10,
               'push_speed': 0.04, 'candidates': 64, 'max_pushes': 45, 'success_coverage': 0.95,
               'gripper': 'closed'},
    'randomize': {'light': 0.3, 'camera_pos': 0.015, 'camera_deg': 1.5, 't_rgb': 0.08, 'table_rgb': 0.03,
                  'friction': 0.15, 'mass': 0.2},
}


# ----------------------------------------------------------------------------- small math

def rotvec(m):
    return cv2.Rodrigues(np.asarray(m, float))[0].ravel()


def rotz(a):
    return np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])


def quat_from_matrix(m):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(m, float).ravel())
    return q


def fmt(v):
    return ' '.join(f'{x:.6g}' for x in v)


def look_at_xyaxes(pos, target, up=(0, 0, 1)):
    forward = np.asarray(target, float) - np.asarray(pos, float)
    forward /= np.linalg.norm(forward)
    x = np.cross(forward, up)
    x /= np.linalg.norm(x)
    y = np.cross(x, forward)
    return np.r_[x, y]


def t_polygon(cfg):
    """T outline in the block frame (origin = bar centre, stem along -y)."""
    t = cfg['t_block']
    bl, bw, sl, sw = t['bar_len'] / 2, t['bar_w'] / 2, t['stem_len'], t['stem_w'] / 2
    return np.array([[-bl, bw], [bl, bw], [bl, -bw], [sw, -bw], [sw, -bw - sl], [-sw, -bw - sl],
                     [-sw, -bw], [-bl, -bw]])


def transform(poly, x, y, th):
    return poly @ rotz(th)[:2, :2].T + [x, y]


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


# ----------------------------------------------------------------------------- scene XML

def ur5_bodies(rgba_link, rgba_joint):
    """Nested UR5 bodies, one per DH frame; joint i rotates about z of frame i-1."""
    d, a, al = UR5_DH['d'], UR5_DH['a'], UR5_DH['alpha']
    xml, close = [], []
    for i in range(6):
        child_pos = [a[i], 0, d[i]]
        quat = [math.cos(al[i] / 2), math.sin(al[i] / 2), 0, 0]
        length = math.hypot(a[i], d[i])
        xml.append(f'<body name="link{i + 1}" gravcomp="1">')
        xml.append(f'<joint name="j{i + 1}" axis="0 0 1" range="-6.2832 6.2832" damping="5" armature="0.1"/>')
        xml.append(f'<geom type="cylinder" size="0.048 0.06" rgba="{fmt(rgba_joint)}" contype="0" conaffinity="0" mass="2"/>')
        if length > 1e-6:
            # link tube from this joint to the next frame origin; rotate DH z by theta about z
            xml.append(f'<geom type="capsule" fromto="0 0 0 {fmt(child_pos)}" size="0.042" rgba="{fmt(rgba_link)}" '
                       f'contype="0" conaffinity="0" mass="2"/>')
        xml.append(f'<body name="frame{i + 1}" pos="{fmt(child_pos)}" quat="{fmt(quat)}">')
        close.append('</body></body>')
    return xml, close


ROBOTIQ_DIR = HERE / 'assets' / 'robotiq_2f85'     # MuJoCo Menagerie robotiq_2f85 (Apache-2.0)


def robotiq_parts():
    """Pieces of the Menagerie 2F-85 model to splice into the scene, plus its mesh files.
    Meshes go in as an in-memory asset dict, so non-ASCII folder names do not matter."""
    import xml.etree.ElementTree as ET
    root = ET.parse(ROBOTIQ_DIR / '2f85.xml').getroot()
    inner = lambda tag: ''.join(ET.tostring(e, encoding='unicode') for e in root.find(tag))
    body = root.find('worldbody').find('body')
    body.set('pos', '0 0 0.007')
    for b in body.iter('body'):
        b.set('gravcomp', '1')
    # only the fingertip pads (boxes) touch the world: mesh-mesh collisions made the sim ~3x slower
    # and the pads are what push the T anyway
    for g in body.iter('geom'):
        if g.get('class') == 'collision':
            g.set('contype', '0')
            g.set('conaffinity', '0')
    assets = {p.name: p.read_bytes() for p in (ROBOTIQ_DIR / 'assets').glob('*.stl')}
    return {'asset': inner('asset'), 'default': inner('default'), 'body': ET.tostring(body, encoding='unicode'),
            'contact': inner('contact'), 'tendon': inner('tendon'), 'equality': inner('equality'),
            'actuator': inner('actuator')}, assets


def gripper_xml(cfg, robotiq_body):
    """Flange-side tool: Robotiq 2F-85, wrist camera on a clamp, and the 174 mm TCP site.
    Mount frame: fingers open along x; the camera sits on the +y side and looks down past the fingers."""
    wc = cfg['wrist_camera']
    pos = np.array(wc['pos_tool'], float)
    tilt = math.radians(wc['tilt_deg'])
    side = np.array([0., -math.copysign(1, pos[1] or 1), 0])          # toward the tool axis
    zc = -np.array([0, side[1] * math.sin(tilt), math.cos(tilt)])    # camera looks along -zc
    yc = side - np.dot(side, zc) * zc                                # image up: toward the tool axis
    yc /= np.linalg.norm(yc)
    xc = np.cross(yc, zc)
    view = np.array([0, side[1] * math.sin(tilt), math.cos(tilt)])   # viewing direction
    housing = pos - view * .019                                     # camera body sits behind the lens
    arm_z = housing[2] - .012                                       # clamp arm, also behind the lens
    return f'''
<body name="tool" pos="0 0 0" gravcomp="1">
  <geom type="box" pos="{fmt(housing)}" size="0.018 0.016 0.016" rgba="0.12 0.12 0.13 1" contype="0" conaffinity="0" mass="0.05"/>
  <geom type="box" pos="{fmt([0, pos[1] / 2, arm_z])}" size="0.012 {abs(pos[1]) / 2:.4f} 0.004" rgba="0.2 0.2 0.22 1" contype="0" conaffinity="0" mass="0.02"/>
  <camera name="wrist" pos="{fmt(pos)}" xyaxes="{fmt(np.r_[xc, yc])}" fovy="{wc['fovy']}"/>
  <site name="tcp" pos="0 0 {TOOL_Z}" size="0.004" rgba="1 1 0 0"/>
  {robotiq_body}
</body>'''


def t_geoms(cfg, contact=True, rgba=None, z_off=0.):
    t = cfg['t_block']
    h = t['height'] / 2
    rgba = rgba or t['rgba']
    flags = '' if contact else 'contype="0" conaffinity="0"'
    stem_y = -(t['bar_w'] / 2 + t['stem_len'] / 2)
    return (f'<geom type="box" pos="0 0 {h + z_off}" size="{t["bar_len"] / 2} {t["bar_w"] / 2} {h}" rgba="{fmt(rgba)}" {flags} friction="{t["friction"]} 0.005 0.0001"/>'
            f'<geom type="box" pos="0 {stem_y} {h + z_off}" size="{t["stem_w"] / 2} {t["stem_len"] / 2} {h}" rgba="{fmt(rgba)}" {flags} friction="{t["friction"]} 0.005 0.0001"/>')


def t_mass_density(cfg):
    t = cfg['t_block']
    volume = (t['bar_len'] * t['bar_w'] + t['stem_len'] * t['stem_w']) * t['height']
    return t['mass'] / volume


def scene_xml(cfg, robotiq):
    tb, g, cam = cfg['table'], cfg['goal'], cfg['exterior_camera']
    top = tb['top_z']
    links, close = ur5_bodies([.72, .73, .75, 1], [.55, .72, .82, 1])
    gx, gy = g['xy']
    goal_quat = quat_from_matrix(rotz(math.radians(g['theta_deg'])))
    goal_t = deepcopy(cfg)
    goal_t['t_block']['height'] = 0.001
    light = cfg.get('_light', [0.9, 0.9, 0.9])
    return f'''
<mujoco model="pusht_ur5">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" integrator="implicitfast" cone="elliptic" impratio="10"/>
  <visual><global offwidth="1280" offheight="960"/><quality shadowsize="2048"/>
    <!-- near clip ~2 mm (relative to the ~6.6 m scene extent): the default 1% = 66 mm clipped the
         gripper out of the wrist camera, which sits a few cm from the fingers -->
    <map znear="0.0003" zfar="1.5"/>
    <headlight ambient="{fmt(np.array(light) * .35)}" diffuse="{fmt(np.array(light) * .45)}" specular="0.05 0.05 0.05"/></visual>
  <default><geom solref="0.004 1" solimp="0.95 0.99 0.001"/>{robotiq['default']}</default>
  <asset>{robotiq['asset']}</asset>
  <worldbody>
    <light pos="0.3 -0.6 1.6" dir="0 0.2 -1" diffuse="{fmt(np.array(light) * .6)}" castshadow="{str(cfg.get('shadows', True)).lower()}"/>
    <geom name="floor" type="plane" pos="0 0 -0.75" size="3 3 0.1" rgba="0.55 0.45 0.35 1" contype="0" conaffinity="0"/>
    <geom name="wall" type="box" pos="0 1.2 0.4" size="3 0.02 1.4" rgba="0.92 0.92 0.9 1" contype="0" conaffinity="0"/>
    <geom name="stand" type="box" pos="0 0.05 -0.38" size="0.2 0.2 0.37" rgba="0.75 0.76 0.78 1" contype="0" conaffinity="0"/>
    <geom name="table" type="box" pos="{tb['center'][0]} {tb['center'][1]} {top - 0.02}" size="{tb['half_size'][0]} {tb['half_size'][1]} 0.02"
          rgba="{fmt(tb['rgba'])}" friction="0.5 0.005 0.0001"/>
    <body name="goal" pos="{gx} {gy} {top}" quat="{fmt(goal_quat)}">{t_geoms(goal_t, contact=False, rgba=g['rgba'], z_off=0.0002)}</body>
    <body name="tblock" pos="{gx} {gy} {top + 0.001}">
      <freejoint name="tblock"/>
      {t_geoms(cfg).replace('<geom ', f'<geom density="{t_mass_density(cfg):.3f}" ')}
    </body>
    <camera name="exterior" pos="{fmt(cam['pos'])}" xyaxes="{fmt(look_at_xyaxes(cam['pos'], cam['lookat']))}" fovy="{cam['fovy']}"/>
    <body name="ur5_base" pos="0 0 0">
      <geom type="cylinder" pos="0 0 0.03" size="0.075 0.03" rgba="0.55 0.72 0.82 1" contype="0" conaffinity="0"/>
      {''.join(links)}
      {gripper_xml(cfg, robotiq['body'])}
      {''.join(close)}
    </body>
  </worldbody>
  <actuator>
    {''.join(f'<position joint="j{i}" kp="8000" kv="150" ctrlrange="-6.3 6.3"/>' for i in range(1, 7))}
    {robotiq['actuator']}
  </actuator>
  <contact>{robotiq['contact']}</contact>
  <tendon>{robotiq['tendon']}</tendon>
  <equality>{robotiq['equality']}</equality>
</mujoco>'''


def load_scene(cfg):
    parts, assets = robotiq_parts()
    return mujoco.MjModel.from_xml_string(scene_xml(cfg, parts), assets)


def push_tcp_z(cfg):
    """TCP height while pushing: closed fingertips push_height_above_table over the table,
    but never below the teleop floor, so sim and phone demos share the same Z limits."""
    top = cfg['table']['top_z']
    return max(top + cfg['expert']['push_height_above_table'] - TIP_CLOSED_ABOVE_TCP, TELEOP_Z_MIN)


def planner_xml(cfg, pusher_half):
    """T block + table + kinematic box pusher (mocap). Used for fast candidate rollouts."""
    tb = cfg['table']
    return f'''
<mujoco>
  <option timestep="0.004" integrator="implicitfast" cone="elliptic" impratio="10"/>
  <default><geom solref="0.008 1" solimp="0.95 0.99 0.001"/></default>
  <worldbody>
    <geom type="plane" pos="0 0 {tb['top_z']}" size="2 2 0.1" friction="0.5 0.005 0.0001"/>
    <body name="tblock" pos="0 0 {tb['top_z'] + 0.001}"><freejoint/>
      {t_geoms(cfg).replace('<geom ', f'<geom density="{t_mass_density(cfg):.3f}" ')}</body>
    <body name="pusher" mocap="true" pos="0 0 1"><geom type="box" size="{pusher_half[0]} {pusher_half[1]} 0.02" friction="1 0.01 0.001"/></body>
  </worldbody>
</mujoco>'''


# ----------------------------------------------------------------------------- simulator

class PushTSim:
    def __init__(self, cfg):
        self.cfg = cfg
        self.model = load_scene(cfg)
        self.data = mujoco.MjData(self.model)
        self.ik_data = mujoco.MjData(self.model)
        self.tcp = self.model.site('tcp').id
        self.arm_qadr = [self.model.jnt_qposadr[self.model.joint(f'j{i}').id] for i in range(1, 7)]
        self.arm_dadr = [self.model.jnt_dofadr[self.model.joint(f'j{i}').id] for i in range(1, 7)]
        self.driver_qadr = self.model.jnt_qposadr[self.model.joint('right_driver_joint').id]
        self.t_qadr = self.model.jnt_qposadr[self.model.joint('tblock').id]
        im = cfg['image']
        self.renderer = mujoco.Renderer(self.model, im['height'], im['width'])
        self.steps_per_tick = int(round(1 / CONTROL_HZ / self.model.opt.timestep))
        self.grip_target = 0
        self.q_target = HOME_Q.copy()

    def reset(self, t_pose):
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[self.arm_qadr] = HOME_Q
        self.data.ctrl[:6] = HOME_Q
        self.q_target = HOME_Q.copy()
        x, y, th = t_pose
        self.data.qpos[self.t_qadr:self.t_qadr + 7] = [x, y, self.cfg['table']['top_z'] + .0005,
                                                       *quat_from_matrix(rotz(th))]
        mujoco.mj_forward(self.model, self.data)
        for _ in range(100):
            mujoco.mj_step(self.model, self.data)

    # -- state
    def tcp_pose(self, data=None):
        data = data or self.data
        return np.r_[data.site_xpos[self.tcp].copy(), rotvec(data.site_xmat[self.tcp].reshape(3, 3))]

    def t_pose(self):
        q = self.data.qpos[self.t_qadr:self.t_qadr + 7]
        m = np.zeros(9)
        mujoco.mju_quat2Mat(m, q[3:])
        m = m.reshape(3, 3)
        return np.array([q[0], q[1], math.atan2(m[1, 0], m[0, 0])])

    def joints(self):
        return self.data.qpos[self.arm_qadr].copy()

    def gripper_pos(self):
        return int(round(np.clip(self.data.qpos[self.driver_qadr] / .8, 0, 1) * 255))   # like Robotiq POS

    # -- control
    def ik(self, target_xyz, target_rot, q_seed):
        d = self.ik_data
        q = q_seed.copy()
        jacp, jacr = np.zeros((3, self.model.nv)), np.zeros((3, self.model.nv))
        for _ in range(60):
            d.qpos[self.arm_qadr] = q
            mujoco.mj_kinematics(self.model, d)
            mujoco.mj_comPos(self.model, d)
            err = np.r_[target_xyz - d.site_xpos[self.tcp],
                        rotvec(target_rot @ d.site_xmat[self.tcp].reshape(3, 3).T)]
            if np.linalg.norm(err) < 1e-6:
                break
            mujoco.mj_jacSite(self.model, d, jacp, jacr, self.tcp)
            j = np.vstack([jacp, jacr])[:, self.arm_dadr]
            q = q + j.T @ np.linalg.solve(j @ j.T + 1e-6 * np.eye(6), err)
        return q, np.linalg.norm(err[:3])

    def tick(self, target_pose_m):
        """Advance one control tick toward an absolute TCP target (xyz, rotation matrix)."""
        xyz, rot = target_pose_m
        q, err = self.ik(xyz, rot, self.q_target)
        if err > 1e-3:
            raise RuntimeError(f'UR5 IK failed ({err * 1000:.1f} mm)')
        self.q_target = q
        self.data.ctrl[:6] = q
        self.data.ctrl[6] = self.grip_target          # Menagerie actuator takes Robotiq POS 0..255
        for _ in range(self.steps_per_tick):
            mujoco.mj_step(self.model, self.data)

    def render(self, camera):
        self.renderer.update_scene(self.data, camera)
        return self.renderer.render()


class Planner:
    """Rolls out candidate pushes in a tiny T + pusher model."""

    def __init__(self, cfg, rng):
        self.cfg, self.rng = cfg, rng
        self.pusher_half = (.009, .012)            # closed 2F-85 fingertip footprint (world x, world y; wrist yaw fixed)
        self.model = mujoco.MjModel.from_xml_string(planner_xml(cfg, self.pusher_half))
        self.data = mujoco.MjData(self.model)
        self.poly = t_polygon(cfg)
        self.edges = [(self.poly[i], self.poly[(i + 1) % len(self.poly)]) for i in range(len(self.poly))]
        self.lengths = np.array([np.linalg.norm(b - a) for a, b in self.edges])
        gx, gy = cfg['goal']['xy']
        self.goal = np.array([gx, gy, math.radians(cfg['goal']['theta_deg'])])

    def cost(self, pose):
        return np.linalg.norm(pose[:2] - self.goal[:2]) / .02 + abs(wrap(pose[2] - self.goal[2])) / math.radians(15)

    def rollout(self, t_pose, start, direction, length):
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)
        x, y, th = t_pose
        d.qpos[:7] = [x, y, self.cfg['table']['top_z'] + .0005, *quat_from_matrix(rotz(th))]
        z = push_tcp_z(self.cfg) + TIP_CLOSED_ABOVE_TCP + .02   # box bottom = closed fingertips
        speed = self.cfg['expert']['push_speed']
        n = int(length / speed / m.opt.timestep)
        for k in range(n + 40):
            s = min(k, n) / max(n, 1)
            d.mocap_pos[0] = [*(start + direction * length * s), z]
            mujoco.mj_step(m, d)
        mat = np.zeros(9)
        mujoco.mju_quat2Mat(mat, d.qpos[3:7])
        return np.array([d.qpos[0], d.qpos[1], math.atan2(mat[3], mat[0])])

    def sample(self, t_pose, max_len=.08):
        x, y, th = t_pose
        e = self.rng.choice(len(self.edges), p=self.lengths / self.lengths.sum())
        a, b = self.edges[e]
        p = a + (b - a) * self.rng.uniform(.1, .9)
        tangent = (b - a) / np.linalg.norm(b - a)
        normal = np.array([-tangent[1], tangent[0]])      # outward: the polygon is clockwise
        r = rotz(th)[:2, :2]
        p_w, n_w = r @ p + [x, y], r @ normal
        ang = self.rng.uniform(-.35, .35)
        direction = rotz(ang)[:2, :2] @ -n_w
        start = p_w + n_w * (max(self.pusher_half) * 1.42 + .012)
        length = math.exp(self.rng.uniform(math.log(.006), math.log(max_len)))   # log-uniform: many short pushes
        return start, direction, length

    def best_push(self, t_pose, n):
        base = self.cost(t_pose)
        max_len = .08
        best = None
        for _ in range(n):
            start, direction, length = self.sample(t_pose, max_len)
            if self.outside_table(start) or self.outside_table(start + direction * length):
                continue
            result = self.rollout(t_pose, start, direction, length)
            c = self.cost(result)
            if best is None or c < best[0]:
                best = (c, start, direction, length, result)
        if best is None:
            best = (base, None, None, None, None)
        return best, base

    def outside_table(self, p):
        tb = self.cfg['table']
        p = np.asarray(p)
        off_table = (np.abs(p - tb['center']) > np.array(tb['half_size']) - .02).any()
        off_workspace = (np.abs(p - HOME_XY) > np.array(self.cfg['workspace']['half']) - .005).any()
        return off_table or off_workspace


def coverage(cfg, t_pose):
    """Fraction of the goal T area covered by the block (1 mm raster)."""
    poly = t_polygon(cfg)
    g = cfg['goal']
    goal = transform(poly, g['xy'][0], g['xy'][1], math.radians(g['theta_deg']))
    cur = transform(poly, *t_pose)
    origin = np.array(g['xy']) - .3
    to_px = lambda p: np.round((p - origin) * 1000).astype(np.int32)
    a = np.zeros((600, 600), np.uint8)
    b = np.zeros_like(a)
    cv2.fillPoly(a, [to_px(goal)], 1)
    cv2.fillPoly(b, [to_px(cur)], 1)
    return float((a & b).sum() / a.sum())


# ----------------------------------------------------------------------------- episode recording

class Recorder:
    """Writes the pusht_phone_teleop.py episode format."""
    COLUMNS = ['t_mono', 't_rel', 'tcp_x', 'tcp_y', 'tcp_z', 'tcp_rx', 'tcp_ry', 'tcp_rz',
               'q0', 'q1', 'q2', 'q3', 'q4', 'q5', 'phone_x', 'phone_y', 'phone_z', 'phone_active',
               'phone_fresh', 'phone_scale', 'cmd_vx', 'cmd_vy', 'cmd_vz', 'grip_target', 'grip_pos', 'grip_obj']

    def __init__(self, folder, sim, cfg):
        self.folder, self.sim = folder, sim
        folder.mkdir(parents=True)
        im = cfg['image']
        self.writers = {n: cv2.VideoWriter(str(folder / f'{n}.mp4'), cv2.VideoWriter_fourcc(*'mp4v'),
                                           CAMERA_FPS, (im['width'], im['height'])) for n in ('exterior', 'wrist')}
        self.stamps = {n: [] for n in self.writers}
        self.csv_file = open(folder / 'robot.csv', 'w', newline='')
        self.csv = csv.writer(self.csv_file)
        self.csv.writerow(self.COLUMNS)
        self.tick_count, self.last_xyz = 0, None
        self.grip_commanded = None

    def record(self):
        sim = self.sim
        t = sim.data.time
        pose = sim.tcp_pose()
        v = np.zeros(3) if self.last_xyz is None else (pose[:3] - self.last_xyz) * CONTROL_HZ
        self.last_xyz = pose[:3]
        pos = sim.gripper_pos()
        target = '' if self.grip_commanded is None else self.grip_commanded
        obj = '' if self.grip_commanded is None else (3 if abs(pos - self.grip_commanded) <= 3 else 0)
        self.csv.writerow([f'{t:.4f}', f'{t:.4f}', *[f'{x:.6f}' for x in pose], *[f'{x:.6f}' for x in sim.joints()],
                           0, 0, 0, 0, 1, '1.00', *[f'{x:.5f}' for x in v], target, pos, obj])
        if self.tick_count % round(CONTROL_HZ / CAMERA_FPS) == 0:
            for name in self.writers:
                self.writers[name].write(cv2.cvtColor(sim.render(name), cv2.COLOR_RGB2BGR))
                self.stamps[name].append(t)
        self.tick_count += 1

    def close(self, meta):
        self.csv_file.close()
        for name, w in self.writers.items():
            w.release()
            with open(self.folder / f'{name}_timestamps.csv', 'w', newline='') as f:
                out = csv.writer(f)
                out.writerow(['frame', 't_mono'])
                out.writerows(enumerate(self.stamps[name]))
        meta['camera_frames'] = {n: len(s) for n, s in self.stamps.items()}
        meta['robot_rows'] = self.tick_count
        (self.folder / 'meta.json').write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding='utf-8')


class Expert:
    """Moves the TCP in straight lines with the start orientation held fixed (like the teleop)."""

    def __init__(self, sim, planner, recorder, cfg, verbose=False):
        self.sim, self.planner, self.rec, self.cfg, self.verbose = sim, planner, recorder, cfg, verbose
        self.rot = rotvec_to_m(sim.tcp_pose()[3:])
        self.target = sim.tcp_pose()[:3]
        top = cfg['table']['top_z']
        e = cfg['expert']
        self.push_z = push_tcp_z(cfg)
        self.clear_z = top + cfg['t_block']['height'] - TIP_CLOSED_ABOVE_TCP + e['clear_height_above_t']

    def go(self, goal_xyz, speed):
        start = self.target.copy()
        goal_xyz = np.asarray(goal_xyz, float)
        n = int(math.ceil(max(np.linalg.norm(goal_xyz - start) / speed, 2 / CONTROL_HZ) * CONTROL_HZ))
        for k in range(1, n + 1):
            s = k / n
            s = s * s * (3 - 2 * s)                  # smooth start/stop
            self.sim.tick((start + (goal_xyz - start) * s, self.rot))
            self.rec.record()
        self.target = goal_xyz

    def hold(self, seconds):
        for _ in range(int(seconds * CONTROL_HZ)):
            self.sim.tick((self.target, self.rot))
            self.rec.record()

    def run(self):
        e = self.cfg['expert']
        self.hold(.3)
        if e['gripper'] == 'closed':
            self.sim.grip_target = 255
            self.rec.grip_commanded = 255
            self.hold(.8)
        pushes, stalls = 0, 0
        cov = coverage(self.cfg, self.sim.t_pose())
        while cov < e['success_coverage'] and pushes < e['max_pushes']:
            t_pose = self.sim.t_pose()
            (cost, start, direction, length, _), base = self.planner.best_push(t_pose, e['candidates'] * (1 + stalls))   # search wider after a miss
            if start is None or cost >= base * .97:
                stalls += 1
                if stalls >= 3:
                    break
                continue
            stalls = 0
            here = self.target
            pre = np.r_[start, self.push_z]
            at_push_height = here[2] < self.clear_z - .005
            if at_push_height and np.linalg.norm(here[:2] - start) < .02 and self._clear_path(here[:2], start, t_pose):
                self.go(pre, e['move_speed'] * .5)                 # slide over without touching the T
            else:
                if at_push_height:
                    self.go(np.r_[here[:2], self.clear_z], e['move_speed'])
                self.go(np.r_[start, self.clear_z], e['move_speed'])
                self.go(pre, e['move_speed'] * .5)
            self.go(np.r_[start + direction * length, self.push_z], e['push_speed'])
            self.go(np.r_[start + direction * (length - .01), self.push_z], e['push_speed'])
            pushes += 1
            cov = coverage(self.cfg, self.sim.t_pose())
            if self.verbose:
                print(f'  push {pushes:2d}: cost {base:5.2f} -> pred {cost:5.2f} -> real {self.planner.cost(self.sim.t_pose()):5.2f}  len {length*1000:4.0f}mm  cov {cov:.3f}')
        self.go(np.r_[self.target[:2], self.clear_z + .03], e['move_speed'])
        self.hold(.5)
        return cov, pushes

    def _clear_path(self, a, b, t_pose, margin=.03):
        poly = transform(t_polygon(self.cfg), *t_pose)
        for s in np.linspace(0, 1, 25):
            p = a + (b - a) * s
            if cv2.pointPolygonTest(poly.astype(np.float32), tuple(map(float, p)), True) > -margin:
                return False
        return True


def rotvec_to_m(rv):
    return cv2.Rodrigues(np.asarray(rv, float).reshape(3, 1))[0]


# ----------------------------------------------------------------------------- randomisation & main

def randomized(cfg, rng, enabled):
    c = deepcopy(cfg)
    if not enabled:
        return c
    r = c['randomize']
    brightness = 1 + rng.uniform(-r['light'], r['light'])
    c['_light'] = list(np.clip(brightness * (1 + rng.uniform(-.05, .05, 3)), .4, 1.3))   # slight tint
    cam = c['exterior_camera']
    cam['pos'] = list(np.add(cam['pos'], rng.uniform(-r['camera_pos'], r['camera_pos'], 3)))
    look = np.subtract(cam['lookat'], cam['pos'])
    look = rotz(math.radians(rng.uniform(-r['camera_deg'], r['camera_deg']))) @ look
    pitch = math.radians(rng.uniform(-r['camera_deg'], r['camera_deg'])) * np.linalg.norm(look)
    cam['lookat'] = list(np.add(cam['pos'], look) + [0, 0, pitch])
    c['t_block']['rgba'] = list(np.clip(np.add(c['t_block']['rgba'][:3], rng.uniform(-r['t_rgb'], r['t_rgb'], 3)), 0, 1)) + [1]
    c['table']['rgba'] = list(np.clip(np.add(c['table']['rgba'][:3], rng.uniform(0, r['table_rgb'], 3)), 0, 1)) + [1]
    c['t_block']['friction'] *= 1 + rng.uniform(-r['friction'], r['friction'])
    c['t_block']['mass'] *= 1 + rng.uniform(-r['mass'], r['mass'])
    return c


def sample_start(cfg, rng):
    s, g = cfg['start'], cfg['goal']
    for _ in range(200):
        x = g['xy'][0] + rng.uniform(-s['xy_range'][0], s['xy_range'][0])
        y = g['xy'][1] + rng.uniform(-s['xy_range'][1], s['xy_range'][1])
        th = math.radians(g['theta_deg'] + rng.uniform(-s['theta_range_deg'], s['theta_range_deg']))
        pose = np.array([x, y, th])
        poly = transform(t_polygon(cfg), *pose)
        tb = cfg['table']
        inside = (np.abs(poly - tb['center']) < np.array(tb['half_size']) - .03).all()
        if inside and coverage(cfg, pose) < .7 and np.hypot(x - g['xy'][0], y - g['xy'][1]) >= s['min_offset']:
            return pose
    raise RuntimeError('could not sample a start pose inside the table')


def load_config(path):
    cfg = deepcopy(DEFAULT_CONFIG)
    if path and Path(path).exists():
        for key, value in json.loads(Path(path).read_text(encoding='utf-8')).items():
            if isinstance(value, dict):
                cfg[key].update(value)
            else:
                cfg[key] = value
    return cfg


def preview(cfg, args):
    rng = np.random.default_rng(args.seed)
    sim = PushTSim(randomized(cfg, rng, args.randomize))
    sim.reset(sample_start(cfg, rng))
    ext, wrist = sim.render('exterior'), sim.render('wrist')
    tiles = [cv2.cvtColor(ext, cv2.COLOR_RGB2BGR), cv2.cvtColor(wrist, cv2.COLOR_RGB2BGR)]
    if args.compare:
        real = cv2.imread(str(args.compare))
        if real is None:
            raise SystemExit(f'cannot read {args.compare}')
        real = cv2.resize(real, (ext.shape[1], ext.shape[0]))
        blend = cv2.addWeighted(real, .5, tiles[0], .5, 0)
        tiles = [real, tiles[0], blend, tiles[1]]
    h = tiles[0].shape[0]
    row = [cv2.resize(t, (int(t.shape[1] * h / t.shape[0]), h)) for t in tiles]
    out = Path(args.out) / 'sim_preview.jpg'
    Path(args.out).mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), np.hstack(row))
    print('Preview written:', out, '(real | sim | overlay | wrist)' if args.compare else '(exterior | wrist)')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', default=str(HERE / 'sim_demos'))
    parser.add_argument('--episodes', type=int, default=1)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--config', type=Path, default=HERE / 'sim_config.json')
    parser.add_argument('--no-randomize', dest='randomize', action='store_false')
    parser.add_argument('--preview', action='store_true', help='render one frame and exit')
    parser.add_argument('--compare', type=Path, help='real scene image to overlay in --preview')
    parser.add_argument('--verbose', action='store_true', help='print every push')
    parser.add_argument('--no-shadows', action='store_true',
                        help='turn off shadows (~3x faster rendering on integrated GPUs; keep them on the server)')
    parser.add_argument('--keep-failures', action='store_true', help='keep episodes that missed the target')
    args = parser.parse_args()
    cfg = load_config(args.config)
    cfg['shadows'] = not args.no_shadows
    if args.preview:
        return preview(cfg, args)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    index = 1 + max([int(p.name.split('_')[1]) for p in out.glob('episode_*')] or [0])
    rng = np.random.default_rng(args.seed)
    results = []
    for k in range(args.episodes):
        ep_cfg = randomized(cfg, rng, args.randomize)
        start_pose = sample_start(ep_cfg, rng)
        sim = PushTSim(ep_cfg)
        sim.reset(start_pose)
        folder = out / f'episode_{index:04d}'
        rec = Recorder(folder, sim, ep_cfg)
        rec.record()
        t0 = time.time()
        expert = Expert(sim, Planner(ep_cfg, rng), rec, ep_cfg, args.verbose)
        try:
            cov, pushes = expert.run()
            reason = 'reached target' if cov >= ep_cfg['expert']['success_coverage'] else 'expert gave up'
        except RuntimeError as error:
            cov, pushes, reason = coverage(ep_cfg, sim.t_pose()), -1, f'error: {error}'
        success = cov >= ep_cfg['expert']['success_coverage']
        meta = {
            'episode': folder.name, 'task': 'push_t', 'mode': 'sim', 'start_time': time.strftime('%Y-%m-%dT%H:%M:%S'),
            'duration_s': round(float(sim.data.time), 2), 'layout': f'sim_seed{args.seed}_{k}', 'note': '',
            'outcome': 'success' if success else 'failure', 'success': success, 'end_reason': reason,
            'home_tcp_pose': _home_pose(ep_cfg).tolist(), 'home_joints': HOME_Q.tolist(),
            'tool_tcp_offset_z_m': TOOL_Z,
            'sim': {'t_start_pose': start_pose.tolist(), 't_final_pose': sim.t_pose().tolist(),
                    'goal': ep_cfg['goal'], 'coverage': round(cov, 4), 'pushes': pushes,
                    'friction': ep_cfg['t_block']['friction'], 'mass': ep_cfg['t_block']['mass'],
                    'exterior_camera': ep_cfg['exterior_camera'], 'expert': ep_cfg['expert']},
            'cameras': {'exterior': 'sim', 'wrist': 'sim'},
        }
        rec.close(meta)
        if not success and not args.keep_failures:
            import shutil
            shutil.rmtree(folder)
        else:
            index += 1
        results.append((folder.name, success, cov, pushes, time.time() - t0, sim.data.time))
        print(f'{folder.name}: {"OK  " if success else "MISS"} coverage {cov:.3f}  pushes {pushes}  '
              f'sim {sim.data.time:.1f}s  wall {time.time() - t0:.1f}s' + ('' if success or args.keep_failures else '  (discarded)'))
    ok = sum(r[1] for r in results)
    print(f'{ok}/{len(results)} episodes reached the target')


def _home_pose(cfg):
    model = load_scene(cfg)
    data = mujoco.MjData(model)
    adr = [model.jnt_qposadr[model.joint(f'j{i}').id] for i in range(1, 7)]
    data.qpos[adr] = HOME_Q
    mujoco.mj_kinematics(model, data)
    s = model.site('tcp').id
    return np.r_[data.site_xpos[s], rotvec(data.site_xmat[s].reshape(3, 3))]


if __name__ == '__main__':
    main()
