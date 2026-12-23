"""Training configs for fine-tuning the released IMLE-VLA DROID checkpoint on the UR5 Push-T demos.

Model settings copy the paper's DROID run (`16_horrizon_05_lr_2_factor_96_batch`), so a checkpoint trained
here loads in the UR5 runner with that same config name. What differs from the paper run:

- data: LeRobot dataset from npz_to_lerobot.py instead of the 1.8 TB DROID RLDS download
- start weights: the released IMLE-VLA DROID checkpoint instead of pi05_droid
- frozen: language model AND image encoder. The paper config only freezes the language model
  (its filter does not match PaliGemma/img); 47 demos are too few to retrain the image encoder.
- no EMA: it would keep a second copy of the whole model in GPU memory
- batch size and number of steps: starting guesses, not tuned

The stock `pi05_droid_finetune` config must not be used for this data: it expects joint velocities.
"""
import dataclasses
import json
import pathlib

import flax.nnx as nnx
import openpi.models.pi0_config as pi0_config
import openpi.policies.droid_policy as droid_policy
import openpi.shared.nnx_utils as nnx_utils
import openpi.training.config as _config
import openpi.training.data_loader as _data_loader
import openpi.training.optimizer as _optimizer
import openpi.training.weight_loaders as weight_loaders
import openpi.transforms as _transforms
from typing_extensions import override

from npz_to_lerobot import REPO_ID

PAPER_CONFIG = '16_horrizon_05_lr_2_factor_96_batch'


@dataclasses.dataclass(frozen=True)
class PushTDataConfig(_config.DataConfigFactory):
    """Same transforms as RLDSDroidDataConfig with JOINT_POSITION, reading our LeRobot keys."""

    @override
    def create(self, assets_dirs, model_config):
        joints_only = _transforms.make_bool_mask(7, -1)     # joints become offsets, the gripper stays absolute
        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            prompt_from_task=True,
            repack_transforms=_transforms.Group(inputs=[_transforms.RepackTransform({
                'observation/exterior_image_1_left': 'exterior_image_1_left',
                'observation/wrist_image_left': 'wrist_image_left',
                'observation/joint_position': 'joint_position',
                'observation/gripper_position': 'gripper_position',
                'actions': 'actions',
                'prompt': 'prompt',
            })]),
            data_transforms=_transforms.Group(
                inputs=[droid_policy.DroidInputs(model_type=model_config.model_type),
                        _transforms.DeltaActions(joints_only)],
                outputs=[_transforms.AbsoluteActions(joints_only), droid_policy.DroidOutputs()]),
            model_transforms=_config.ModelTransformFactory()(model_config),
        )


def freeze_filter():
    """Everything in PaliGemma except the action expert (llm parameters ending in _1)."""
    return nnx.Any(nnx_utils.PathRegex('.*PaliGemma/img.*'),
                   pi0_config.Pi0Config(frozen=['paligemma']).get_freeze_filter())


def make_configs(ckpt):
    """ckpt: folder of the released checkpoint (.../ckpt/droid/jax/57000) with params/ and assets/."""
    ckpt = pathlib.Path(ckpt).resolve()
    train = _config.TrainConfig(
        name='pusht_imle',
        exp_name='pusht_imle',
        model=_config.get_config(PAPER_CONFIG).model,
        data=PushTDataConfig(
            repo_id=REPO_ID,
            # the network's inputs and outputs are scaled with these numbers: never recompute them on our demos
            assets=_config.AssetsConfig(assets_dir=str(ckpt / 'assets'), asset_id='droid')),
        weight_loader=weight_loaders.CheckpointWeightLoader(str(ckpt / 'params')),
        freeze_filter=freeze_filter(),
        ema_decay=None,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=200, peak_lr=1.75e-5, decay_steps=5_000, decay_lr=1.75e-6),
        batch_size=16,
        num_train_steps=5_000,
        num_workers=4,
        log_interval=50,
        save_interval=1_000,
        keep_period=1_000,
        log_imle_metrics=True,
        wandb_enabled=False,
    )
    smoke = dataclasses.replace(
        train, name='pusht_imle_smoke', exp_name='smoke', batch_size=2, num_train_steps=30, num_workers=2,
        log_interval=5, save_interval=1_000, overwrite=True)
    return {c.name: c for c in (train, smoke)}


class MovingFrames:
    """Sample only frames whose next chunk moves; the chunks themselves still read consecutive frames."""

    def __init__(self, dataset, indices):
        self.dataset, self.indices = dataset, indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        return self.dataset[self.indices[int(i)]]


def install_idle_filter(dataset_dir):
    info = json.loads((pathlib.Path(dataset_dir) / 'moving_frames.json').read_text())
    original = _data_loader.create_torch_dataset

    def create(*args, **kwargs):
        dataset = original(*args, **kwargs)
        if len(dataset) != info['total_frames']:
            raise ValueError(f'dataset has {len(dataset)} frames, moving_frames.json expects {info["total_frames"]}')
        return MovingFrames(dataset, info['indices'])

    _data_loader.create_torch_dataset = create
