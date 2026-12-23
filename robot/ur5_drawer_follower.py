"""Stream live LIBERO drawer TCP observations to a UR5 CB3 on the lab LAN."""
import socket
from contextlib import ExitStack

import numpy as np
from scipy.spatial.transform import Rotation

from ur5_fullscale_blended import EXPECTED_TCP, literal, require_idle, vector
from ur5_live_target_preview import map_pose


# Reuse the plate start XY and tool orientation, with the drawer approach lift.
DEMO_START = np.array([-0.005363, -0.334841, 0.406, -3.0623, 0.268449, -0.025902])
MIN_XYZ = np.array([-0.035, -0.45, 0.15])
MAX_XYZ = np.array([0.26, -0.12, 0.43])


def robot_program(host, port):
    joint_checks = '\n'.join(
        f'''          joint_delta = norm(q[{j}] - q_last[{j}])
          joint_error = norm(actual[{j}] - q_last[{j}])
          if joint_delta > max_step:
            max_step = joint_delta
          end
          if joint_error > max_error:
            max_error = joint_error
          end'''
        for j in range(6)
    )
    return f'''def follow_drawer():
  if socket_open("{host}", {port}, "live"):
    q_last = get_actual_joint_positions()
    socket_send_line(str_cat("TCP:", to_str(get_tcp_offset())), "live")
    socket_send_line(str_cat("POSE:", to_str(get_actual_tcp_pose())), "live")
    moving = False
    running = True
    end_message = "STOP: stream timeout or disconnect"
    while running:
      packet = socket_read_ascii_float(7, "live", 0.55)
      if packet[0] != 7:
        running = False
      elif packet[1] == 0:
        running = False
        end_message = "DONE"
      else:
        target = p[packet[2],packet[3],packet[4],packet[5],packet[6],packet[7]]
        if not get_inverse_kin_has_solution(target, qnear=q_last):
          end_message = "STOP: IK unavailable"
          running = False
        else:
          q = get_inverse_kin(target, qnear=q_last)
          max_step = 0.0
          max_error = 0.0
          actual = get_actual_joint_positions()
{joint_checks}
          wrist = norm(sin(q[4]))
          inside_limits = is_within_safety_limits(q)
          if max_step > 0.10 or max_error > 0.10 or wrist < 0.15 or inside_limits == False:
            end_message = "STOP: joint step, tracking, wrist or controller safety limit"
            running = False
          else:
            n = 7
            while n * 0.0024 < max_step:
              n = n + 1
            end
            k = 1
            moving = True
            socket_send_line("OK", "live")
            while k <= n:
              w = k * 1.0 / n
              cmd = [q_last[0] + w * (q[0] - q_last[0]), q_last[1] + w * (q[1] - q_last[1]), q_last[2] + w * (q[2] - q_last[2]), q_last[3] + w * (q[3] - q_last[3]), q_last[4] + w * (q[4] - q_last[4]), q_last[5] + w * (q[5] - q_last[5])]
              servoj(cmd, t=0.008, lookahead_time=0.1, gain=300)
              k = k + 1
            end
            q_last = q
          end
        end
      end
    end
    if moving:
      stopj(0.8)
    end
    socket_send_line(end_message, "live")
    socket_close("live")
  end
end
'''


class DrawerFollower:
    def __init__(self, ip, yaw=0.):
        self.ip = ip
        self.frame = Rotation.from_euler('z', yaw, degrees=True)
        self.resources = ExitStack()
        self.count = 0
        self.connection = None
        self.closed_cleanly = False

    def connect(self):
        require_idle(self.ip)
        with socket.create_connection((self.ip, 30002), timeout=5) as sender:
            host = sender.getsockname()[0]
            with socket.socket() as listener:
                listener.bind((host, 0))
                listener.listen(1)
                listener.settimeout(5)
                sender.sendall(robot_program(host, listener.getsockname()[1]).encode('ascii'))
                connection, peer = listener.accept()
                self.resources.enter_context(connection)
                if peer[0] != self.ip:
                    raise RuntimeError(f'Unexpected controller address {peer[0]}')
        self.connection = connection
        connection.settimeout(2)
        self.reader = self.resources.enter_context(connection.makefile('r', encoding='ascii'))
        offset = self.read_state('TCP:')
        self.anchor = self.read_state('POSE:')
        self.anchor_rotation = Rotation.from_rotvec(self.anchor[3:])
        angle = (self.anchor_rotation.inv() * Rotation.from_rotvec(DEMO_START[3:])).magnitude()
        if not np.allclose(offset, EXPECTED_TCP, rtol=0, atol=1e-5):
            raise ValueError('Set the verified 174 mm TCP before starting.')
        if np.linalg.norm(self.anchor[:3] - DEMO_START[:3]) > .004 or angle > np.radians(3):
            raise ValueError(f'Position UR5 at the drawer start before pressing Start: {DEMO_START.tolist()}')
        print('UR5 connected. Following new drawer TCP samples.', flush=True)

    def read_state(self, prefix):
        line = self.reader.readline().strip()
        if not line.startswith(prefix):
            raise RuntimeError(f'Expected {prefix} from UR5, received {line!r}')
        return vector(line[len(prefix):])

    def update(self, position, quat):
        if not np.isfinite(np.r_[position, quat]).all() or abs(np.linalg.norm(quat) - 1) > .01:
            raise ValueError('Invalid simulator TCP sample.')
        rotation = Rotation.from_quat(quat)
        if self.count == 0:
            self.first_position, self.first_rotation = position.copy(), rotation
            self.connect()
            self.last_target = self.anchor
        target = map_pose(position, rotation, self.first_position, self.first_rotation,
                          self.anchor[:3], self.anchor_rotation, self.frame, 1.)
        xyz = target[:3]
        if (np.any(xyz < MIN_XYZ) or np.any(xyz > MAX_XYZ)
                or np.linalg.norm(xyz[:2]) < .15
                or np.linalg.norm(xyz - self.last_target[:3]) > .025):
            raise ValueError(f'Live target exceeds the drawer demonstration envelope: {xyz.tolist()}')
        payload = '(' + '1,' + literal(target)[1:-1] + ')\n'
        self.connection.sendall(payload.encode('ascii'))
        reply = self.reader.readline().strip()
        if reply != 'OK':
            raise RuntimeError(f'UR5 stopped accepting targets: {reply or "disconnected"}')
        self.last_target = target
        self.count += 1

    def close(self):
        try:
            if self.connection is not None:
                self.connection.sendall(b'(0,0,0,0,0,0,0)\n')
                reply = self.reader.readline().strip()
                self.closed_cleanly = reply == 'DONE'
                print(f'UR5 stream closed after {self.count} targets: {reply or "disconnected"}', flush=True)
        except (OSError, AttributeError) as error:
            print(f'UR5 stop acknowledgement unavailable: {error}', flush=True)
        finally:
            self.resources.close()
