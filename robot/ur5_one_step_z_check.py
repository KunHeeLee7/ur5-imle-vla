"""Check or approve one 2 mm upward translation in the UR5 base frame."""
import argparse

import numpy as np

from droid_ur5_confirm_each_step import move_program, wait_until_idle
from ur5_fullscale_blended import exchange, require_idle, snapshot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ip', default='192.0.2.10')
    parser.add_argument('--execute', action='store_true', help='Allow one movement after Enter')
    args = parser.parse_args()
    require_idle(args.ip)
    state = snapshot(args.ip)
    wait_until_idle(args.ip)
    target = state['POSE'].copy()
    target[2] += .002
    print(f"UR5 base Z: {state['POSE'][2]*1000:.2f} -> {target[2]*1000:.2f} mm", flush=True)
    if args.execute:
        choice = input('Check cable slack, clear the arm, and keep the pendant within reach. Enter: move up 2 mm | q: quit > ')
        if choice.strip():
            return
        require_idle(args.ip)
        exchange(args.ip, lambda host, port: move_program(host, port, state, target),
                 timeout=10, motion=True)
        wait_until_idle(args.ip)
        actual = snapshot(args.ip)['POSE']
        if np.linalg.norm(actual[:3] - target[:3]) > .0008:
            raise RuntimeError('Measured position is outside the 0.8 mm goal tolerance.')
        print(f"Measured Z movement: {(actual[2]-state['POSE'][2])*1000:.2f} mm")
        return

    def dry_program(host, port):
        return move_program(host, port, state, target).replace('movel(q, a=0.04, v=0.01, r=0)', 'sync()')

    exchange(args.ip, dry_program, timeout=8)
    print('2 mm target accepted by controller. No movement sent.')


if __name__ == '__main__':
    main()
