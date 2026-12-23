"""Quick quality table for recorded phone-teleop episodes.

    python check_demos.py demos_live            # every episode
    python check_demos.py demos_live --last 3   # newest three

Per episode: outcome, layout, length, robot rows / camera frames and their rates, lowest TCP z,
farthest radius, time spent moving, gripper target, and warnings that make an episode a poor
training sample (missing files, camera gaps, gripper not closed, aborted, very short or idle).
"""
import argparse
import csv
import json
import math
from pathlib import Path


def frames(path):
    if not path.exists():
        return None, None
    t = [float(r['t_mono']) for r in csv.DictReader(open(path))]
    if len(t) < 2:
        return len(t), 0.
    gaps = max(b - a for a, b in zip(t, t[1:]))
    return len(t), gaps


def check(folder):
    meta_path = folder / 'meta.json'
    if not meta_path.exists():
        return {'name': folder.name, 'warn': ['no meta.json (server stopped while recording)']}
    meta = json.loads(meta_path.read_text(encoding='utf-8'))
    rows = list(csv.DictReader(open(folder / 'robot.csv')))
    warn = []
    out = {'name': folder.name, 'outcome': meta.get('outcome'), 'layout': meta.get('layout') or '-',
           'dur': meta.get('duration_s', 0.)}
    if not rows:
        return {**out, 'warn': ['robot.csv empty']}
    t = [float(r['t_mono']) for r in rows]
    x = [float(r['tcp_x']) for r in rows]
    y = [float(r['tcp_y']) for r in rows]
    z = [float(r['tcp_z']) for r in rows]
    out['robot_hz'] = (len(t) - 1) / max(t[-1] - t[0], 1e-6)
    out['z_min_mm'] = min(z) * 1000
    out['r_max_mm'] = max(math.hypot(a, b) for a, b in zip(x, y)) * 1000
    moving = sum(t[i] - t[i - 1] for i in range(1, len(t))
                 if math.dist((x[i], y[i], z[i]), (x[i - 1], y[i - 1], z[i - 1])) / max(t[i] - t[i - 1], 1e-6) > .005)
    out['moving_s'] = moving
    grip = {r['grip_target'] for r in rows}
    out['grip'] = ','.join(sorted(g or '-' for g in grip))
    for cam in ('exterior', 'wrist'):
        n, gap = frames(folder / f'{cam}_timestamps.csv')
        out[cam] = n
        if n is None:
            warn.append(f'{cam} video missing')
        else:
            fps = n / max(out['dur'], 1e-6)
            if fps < 12:
                warn.append(f'{cam} {fps:.1f} fps')
            if gap and gap > .3:
                warn.append(f'{cam} gap {gap:.2f}s')
    if out['outcome'] != 'success':
        warn.append(f'outcome {out["outcome"]} ({meta.get("end_reason")})')
    if grip != {'255'}:
        warn.append('gripper not closed the whole time')
    if out['dur'] < 5:
        warn.append('very short')
    if moving < .3 * out['dur']:
        warn.append('mostly idle')
    out['warn'] = warn
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('folder')
    parser.add_argument('--last', type=int)
    args = parser.parse_args()
    eps = sorted(p for p in Path(args.folder).glob('episode_*') if p.is_dir())
    if args.last:
        eps = eps[-args.last:]
    print(f'{"episode":14s} {"result":8s} {"layout":7s} {"len s":>6s} {"move s":>6s} {"robot Hz":>8s} '
          f'{"ext":>5s} {"wrist":>5s} {"min z":>6s} {"max r":>6s}  warnings')
    good = 0
    for folder in eps:
        o = check(folder)
        if 'dur' not in o:
            print(f'{o["name"]:14s} {"":8s} {"":7s} {"":>6s} {"":>6s} {"":>8s} {"":>5s} {"":>5s} {"":>6s} {"":>6s}  '
                  + '; '.join(o['warn']))
            continue
        good += not o['warn']
        print(f'{o["name"]:14s} {str(o["outcome"]):8s} {o["layout"]:7s} {o["dur"]:6.1f} {o.get("moving_s", 0):6.1f} '
              f'{o.get("robot_hz", 0):8.0f} {str(o.get("exterior")):>5s} {str(o.get("wrist")):>5s} '
              f'{o.get("z_min_mm", 0):6.0f} {o.get("r_max_mm", 0):6.0f}  ' + ('; '.join(o['warn']) or 'ok'))
    print(f'\n{good} of {len(eps)} episodes have no warnings (usable successful demos).')


if __name__ == '__main__':
    main()
