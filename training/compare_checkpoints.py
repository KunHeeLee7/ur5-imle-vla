# Offline comparison on 200 recorded frames; loads the model like the robot runner.
#   python compare_checkpoints.py <checkpoint>                 200 frames from all demos
#   python compare_checkpoints.py <checkpoint> 28,29,35        200 frames of these held-out demos, then 200 of the others
import sys, pathlib, numpy as np
sys.path.insert(0, '/work/code/pusht_train')
import os; os.environ['HF_LEROBOT_HOME'] = '/work/data'; os.environ['HF_HUB_OFFLINE'] = '1'
from openpi.policies import policy_config
from openpi.training import config
from lerobot.datasets.lerobot_dataset import LeRobotDataset
ds = LeRobotDataset('ur5_pusht', delta_timestamps={'actions': [t / 15 for t in range(16)]})
pol = policy_config.create_trained_policy(config.get_config('16_horrizon_05_lr_2_factor_96_batch'), pathlib.Path(sys.argv[1]).resolve(), sample_kwargs={'num_steps': 1})
img = lambda x: (x.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
def act(d, v):   # joints from frame d, images from frame v
    return pol.infer({'observation/exterior_image_1_left': img(v['exterior_image_1_left']), 'observation/wrist_image_left': img(v['wrist_image_left']),
        'observation/joint_position': d['joint_position'].numpy(), 'observation/gripper_position': d['gripper_position'].numpy(), 'prompt': d['task']})['actions']
def evaluate(name, rows):
    rng = np.random.default_rng(7)
    frames = [ds[int(i)] for i in rng.choice(rows, 200, replace=False)]
    R = {k: [] for k in ('err', 'err_last', 'still', 'still_last', 'grip', 'spread', 'swap', 'cos')}
    for k, d in enumerate(frames):
        y, q = d['actions'].numpy(), d['joint_position'].numpy()
        other = next(frames[(k + j) % 200] for j in range(1, 200) if int(frames[(k + j) % 200]['episode_index']) != int(d['episode_index']))
        a, b, s = act(d, d), act(d, d), act(d, other)
        e = np.abs(a[:, :7] - y[:, :7]); st = np.abs(q - y[:, :7])
        R['err'].append(e.mean()); R['err_last'].append(e[-1].mean()); R['still'].append(st.mean()); R['still_last'].append(st[-1].mean())
        R['grip'].append(np.abs(a[:, 7] - y[:, 7]).mean()); R['spread'].append(np.abs(a[:, :7] - b[:, :7]).mean()); R['swap'].append(np.abs(s[:, :7] - y[:, :7]).mean())
        u, w = a[-1, :7] - q, y[-1, :7] - q
        if np.linalg.norm(w) > 0.03: R['cos'].append(u @ w / (np.linalg.norm(u) * np.linalg.norm(w) + 1e-9))
    print('RESULT', sys.argv[1], name, ' '.join(f'{k}={np.mean(v):.4f}' for k, v in R.items()), f"p95={np.percentile(R['err'], 95):.4f} ncos={len(R['cos'])}")

if len(sys.argv) > 2:
    from pusht_config import frames_of
    held = sorted(frames_of('/work/data/ur5_pusht', [int(n) for n in sys.argv[2].split(',')]))
    evaluate('held-out', held)
    evaluate('training', sorted(set(range(len(ds))) - set(held)))
else:
    evaluate('all', len(ds))
