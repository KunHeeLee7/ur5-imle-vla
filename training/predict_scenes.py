"""Predict the next 16 steps at every frame of the given demos. Runs inside the training docker image.

    python predict_scenes.py <checkpoint> 28,29,35 <out.npz>
"""
import os
import pathlib
import sys

import numpy as np

sys.path.insert(0, '/work/code/pusht_train')
os.environ['HF_LEROBOT_HOME'] = '/work/data'
os.environ['HF_HUB_OFFLINE'] = '1'
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from openpi.policies import policy_config
from openpi.training import config
from pusht_config import frames_of

checkpoint, demos, out = pathlib.Path(sys.argv[1]).resolve(), [int(n) for n in sys.argv[2].split(',')], sys.argv[3]
data = LeRobotDataset('ur5_pusht', delta_timestamps={'actions': [t / 15 for t in range(16)]})
policy = policy_config.create_trained_policy(config.get_config('16_horrizon_05_lr_2_factor_96_batch'), checkpoint, sample_kwargs={'num_steps': 1})
image = lambda x: (x.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
rows = {k: [] for k in ('demo', 'frame', 'pred', 'true', 'q')}
for demo in demos:
    for i in sorted(frames_of('/work/data/ur5_pusht', [demo])):
        d = data[i]
        pred = policy.infer({'observation/exterior_image_1_left': image(d['exterior_image_1_left']), 'observation/wrist_image_left': image(d['wrist_image_left']),
                             'observation/joint_position': d['joint_position'].numpy(), 'observation/gripper_position': d['gripper_position'].numpy(),
                             'prompt': d['task']})['actions']
        for k, v in zip(rows, (demo, int(d['frame_index']), pred[:, :8], d['actions'].numpy(), d['joint_position'].numpy())):
            rows[k].append(v)
np.savez(out, **rows)
print('saved', out, len(rows['demo']))
