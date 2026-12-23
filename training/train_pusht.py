"""Fine-tune the IMLE-VLA DROID checkpoint on the Push-T demos. The IMLE-VLA repository is not modified.

  P="python train_pusht.py --openpi ~/Documents/IMLE-VLA/openpi --ckpt .../droid/jax/57000 --data ~/pusht_lerobot"
  $P --check                              # data only, no GPU: look at what the network would be trained on
  $P pusht_imle_smoke                     # 30 steps, batch 2: does it run, how much memory
  $P pusht_imle --exp-name first          # real run; every TrainConfig field can be overridden, e.g. --batch-size 8
  $P pusht_imle --exp-name first --resume # continue after a stop

Checkpoints: <--checkpoint-base-dir, default ./checkpoints>/<config>/<exp-name>/<step>
"""
import argparse
import os
import sys
from pathlib import Path


def check(config):
    """Push demos through the real training pipeline and compare them with the checkpoint's scaling."""
    import numpy as np
    import openpi.training.data_loader as data_loader

    data = config.data.create(config.assets_dirs, config.model)
    if data.norm_stats is None:
        sys.exit('norm_stats.json of the checkpoint was not found')
    raw = data_loader.create_torch_dataset(data, config.model.action_horizon, config.model)
    dataset = data_loader.transform_dataset(raw, data)
    picks = np.random.default_rng(0).choice(len(dataset), min(200, len(dataset)), replace=False)
    states, actions = [], []
    for i in picks:
        item = dataset[int(i)]
        states.append(item['state'][:8])
        actions.append(item['actions'][:, :8])
    states, actions = np.stack(states), np.stack(actions)
    print(f'\n{len(raw)} trainable frames, checked {len(picks)}. Prompt: {raw[int(picks[0])]["prompt"]!r}')
    print('images', {k: (v.shape, str(v.dtype), int(v.min()), int(v.max())) for k, v in item['image'].items()})
    print('image used', {k: bool(v) for k, v in item['image_mask'].items()})
    np.set_printoptions(precision=2, suppress=True, linewidth=120)
    print('After scaling, DROID data lies mostly in -1..1 (7 joints, gripper):')
    for name, x in (('state', states), ('action offset', actions.reshape(-1, 8))):
        print(f'  {name:13} 1%  {np.percentile(x, 1, axis=0)}\n  {"":13} 99% {np.percentile(x, 99, axis=0)}')
        outside = (np.abs(x) > 1.5).mean()
        print(f'  {"":13} beyond 1.5: {outside:.1%}' + ('   <-- LOOK AT THIS before training' if outside > .05 else ''))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--openpi', type=Path, required=True, help='openpi folder of the IMLE-VLA repository')
    parser.add_argument('--ckpt', type=Path, required=True, help='released checkpoint folder (has params/ and assets/)')
    parser.add_argument('--data', type=Path, required=True, help='--out folder of npz_to_lerobot.py')
    parser.add_argument('--check', action='store_true', help='check the data and stop (no GPU needed)')
    parser.add_argument('--hold-out', type=lambda s: [int(n) for n in s.split(',')], default=[],
                        help='demo numbers to keep out of training, e.g. 8,35,51')
    args, rest = parser.parse_known_args()

    from npz_to_lerobot import REPO_ID
    dataset = args.data.resolve() / REPO_ID
    for path in (args.openpi / 'scripts' / 'train.py', args.ckpt / 'assets' / 'droid' / 'norm_stats.json',
                 dataset / 'moving_frames.json') + (() if args.check else (args.ckpt / 'params',)):
        if not path.exists():
            parser.error(f'missing: {path}')
    # read by lerobot at import time, also in data loader worker processes
    os.environ['HF_LEROBOT_HOME'] = str(args.data.resolve())
    os.environ['HF_HUB_OFFLINE'] = '1'      # the dataset is local: never look for it on the Hugging Face hub
    os.environ.setdefault('XLA_PYTHON_CLIENT_MEM_FRACTION', '0.9')
    if args.check:
        os.environ['JAX_PLATFORMS'] = 'cpu'
    sys.path[:0] = [str(args.openpi.resolve() / 'src'), str(args.openpi.resolve() / 'scripts')]

    import pusht_config
    import tyro
    configs = pusht_config.make_configs(args.ckpt)
    pusht_config.install_idle_filter(dataset, args.hold_out)
    if args.check:
        return check(configs['pusht_imle'])
    config = tyro.extras.overridable_config_cli({k: (k, v) for k, v in configs.items()}, args=rest)
    import train
    train.main(config)


if __name__ == '__main__':
    main()
