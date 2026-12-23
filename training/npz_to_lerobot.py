"""Write converted Push-T demos (npz from convert_demos_to_droid.py) as a LeRobot dataset for train_pusht.py.

  python npz_to_lerobot.py ~/demos_pusht_droid --out ~/pusht_lerobot

Result: <out>/ur5_pusht (LeRobot v2.1, needs lerobot==0.3.3, the version pinned by IMLE-VLA/openpi).
Every episode is checked before anything is written; one bad episode stops the run.

actions[t] = [Franka joints at step t+1 (absolute rad), gripper command (1 closed, 0 open)].
Training turns the joints into offsets from the current joints (see pusht_config.py).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO_ID = 'ur5_pusht'
IMAGES = {'exterior_image_1_left': 'observation.exterior_image_1_left', 'wrist_image_left': 'observation.wrist_image_left'}
HORIZON = 16            # action chunk length of the DROID IMLE-VLA model
IDLE_RAD = .005         # a frame is idle if no joint moves more than this during the next chunk
MAX_STEP_RAD = .25      # 3.75 rad/s at 15 Hz: above every Franka joint speed limit, so a conversion glitch
PANDA_LIMITS = np.array([[-2.8973, 2.8973], [-1.7628, 1.7628], [-2.8973, 2.8973], [-3.0718, -0.0698],
                         [-2.8973, 2.8973], [-0.0175, 3.7525], [-2.8973, 2.8973]])


def load(path):
    with np.load(path) as z:
        return {k: z[k] for k in (*IMAGES.values(), 'observation.joint_position', 'observation.gripper_position',
                                  'actions', 'prompt', 't_rel')}


def problems(d, fps):
    """List of reasons this episode must not be used for training."""
    q, grip, act = d['observation.joint_position'], d['observation.gripper_position'], d['actions']
    n, out = len(act), []
    for key in IMAGES.values():
        img = d[key]
        if img.shape != (n, 224, 224, 3) or img.dtype != np.uint8:
            out.append(f'{key}: {img.shape} {img.dtype}, expected ({n}, 224, 224, 3) uint8')
        elif img.reshape(n, -1).std(axis=1).min() < 2:
            out.append(f'{key}: contains a blank frame')
    if q.shape != (n, 7) or grip.shape != (n, 1) or act.shape != (n, 8):
        return out + [f'shapes q{q.shape} gripper{grip.shape} actions{act.shape}']
    if n <= HORIZON:
        out.append(f'only {n} steps')
    if not (np.isfinite(q).all() and np.isfinite(grip).all() and np.isfinite(act).all()):
        return out + ['NaN or inf']
    if not np.allclose(act[:-1, :7], q[1:], atol=1e-5):
        out.append('actions are not the joint positions of the next step')
    if (q < PANDA_LIMITS[:, 0]).any() or (q > PANDA_LIMITS[:, 1]).any():
        out.append('outside Franka joint limits')
    if n > 1 and np.abs(np.diff(q, axis=0)).max() > MAX_STEP_RAD:
        out.append(f'joint jump of {np.abs(np.diff(q, axis=0)).max():.2f} rad in one step')
    if grip.min() < 0 or grip.max() > 1 or not np.isin(act[:, 7], (0, 1)).all():
        out.append('gripper values outside 0..1')
    if n > 1 and abs(np.median(np.diff(d['t_rel'])) * fps - 1) > .02:
        out.append(f'not sampled at {fps} Hz')
    return out


def moving_frames(act, q):
    """True where the next chunk moves the arm or changes the gripper (DROID training drops the rest)."""
    n = len(act)
    keep = np.zeros(n, bool)
    for t in range(n):
        chunk = act[t:t + HORIZON]
        keep[t] = np.abs(chunk[:, :7] - q[t]).max() > IDLE_RAD or np.ptp(act[max(t - 1, 0):t + HORIZON, 7]) > 0
    return keep


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('npz', type=Path, help='folder with episode_XXXX.npz')
    parser.add_argument('--out', type=Path, required=True, help=f'the dataset is written to <out>/{REPO_ID}')
    parser.add_argument('--fps', type=int, default=15)
    parser.add_argument('--check-only', action='store_true', help='check the npz files, write nothing')
    args = parser.parse_args()

    files = sorted(args.npz.glob('episode_*.npz'))
    if not files:
        parser.error(f'no episode_*.npz in {args.npz}')
    target = args.out / REPO_ID
    if target.exists() and not args.check_only:
        parser.error(f'{target} already exists. Move or delete it first.')

    bad, prompts, frames, idle = {}, set(), 0, 0
    for path in files:
        d = load(path)
        issues = problems(d, args.fps)
        if issues:
            bad[path.name] = issues
            print(f'{path.name}: BAD - ' + '; '.join(issues))
            continue
        keep = moving_frames(d['actions'], d['observation.joint_position'])
        prompts.add(str(d['prompt']))
        frames, idle = frames + len(keep), idle + int((~keep).sum())
        print(f'{path.name}: {len(keep)} steps, {int((~keep).sum())} idle')
    print(f'{len(files) - len(bad)}/{len(files)} episodes ok, {frames} steps, {idle} idle steps will not be sampled')
    print('prompt:', ' | '.join(sorted(prompts)))
    if bad:
        print('Nothing written. Fix or move the bad episodes.')
        return 1
    if args.check_only:
        return 0

    import datasets
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    datasets.disable_progress_bars()
    image = {'dtype': 'image', 'shape': (224, 224, 3), 'names': ['height', 'width', 'channel']}
    dataset = LeRobotDataset.create(
        repo_id=REPO_ID, root=target, fps=args.fps, robot_type='panda', image_writer_threads=8,
        features={**{name: image for name in IMAGES},
                  'joint_position': {'dtype': 'float32', 'shape': (7,), 'names': ['joint_position']},
                  'gripper_position': {'dtype': 'float32', 'shape': (1,), 'names': ['gripper_position']},
                  'actions': {'dtype': 'float32', 'shape': (8,), 'names': ['actions']}})
    keep_all = []
    for path in files:
        d = load(path)
        for t in range(len(d['actions'])):
            dataset.add_frame({**{name: d[key][t] for name, key in IMAGES.items()},
                               'joint_position': d['observation.joint_position'][t],
                               'gripper_position': d['observation.gripper_position'][t],
                               'actions': d['actions'][t]}, task=str(d['prompt']))
        dataset.save_episode()
        keep_all.append(moving_frames(d['actions'], d['observation.joint_position']))
        print(f'wrote {path.name}', flush=True)
    keep_all = np.concatenate(keep_all)
    # written last: train_pusht.py refuses a dataset without it, so a half-written one cannot be trained on
    (target / 'moving_frames.json').write_text(json.dumps(
        {'total_frames': len(keep_all), 'episodes': [p.stem for p in files],
         'indices': np.flatnonzero(keep_all).tolist()}))
    print(f'LeRobot dataset: {target}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
