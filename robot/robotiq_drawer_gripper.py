"""Map the live LIBERO action's gripper channel to Robotiq open/close."""
import math
import socket


def gripper_target(command):
    if not math.isfinite(command):
        raise ValueError('Invalid LIBERO gripper command.')
    if command <= -.5:
        return 0
    if command >= .5:
        return 255
    return None


class RobotiqDrawerGripper:
    def __init__(self, ip):
        self.ip = ip
        self.last_target = None
        self.count = 0

    def request(self, command):
        with socket.create_connection((self.ip, 63352), timeout=.15) as conn:
            conn.sendall((command + '\n').encode('ascii'))
            return conn.recv(1024).decode('ascii').strip()

    def read_register(self, key):
        reply = self.request(f'GET {key}').split()
        if len(reply) != 2 or reply[0] != key:
            raise RuntimeError(f'Invalid Robotiq {key} reply: {reply!r}')
        return int(reply[1], 16 if key == 'FLT' else 10)

    def check_ready(self):
        state, fault = self.read_register('STA'), self.read_register('FLT')
        if state != 3 or fault != 0:
            raise RuntimeError(f'Robotiq is not ready: STA={state}, FLT={fault:#04x}.')
        print('Robotiq ready for live open/close commands.', flush=True)

    def send_target(self, target, step):
        if target is None or target == self.last_target:
            return
        reply = self.request(f'SET POS {target} SPE 50 FOR 30 GTO 1')
        if reply.lower() != 'ack':
            raise RuntimeError(f'Robotiq did not acknowledge step {step}: {reply!r}')
        self.last_target = target
        self.count += 1
        print(f'Robotiq step {step}: {"OPEN" if target == 0 else "CLOSE"} acknowledged.', flush=True)
