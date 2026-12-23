import csv
import time
from pathlib import Path

import numpy as np
from libero.libero.envs import OffScreenRenderEnv
from lerobot.scripts import lerobot_eval as evaluation

OUT = Path("eval/plate_tcp_01")
OUT.mkdir(parents=True, exist_ok=True)

original_make_env = evaluation.make_env
original_raw_step = OffScreenRenderEnv.step
capture = False
recorded = False
count = 0
start = None

csv_file = (OUT / "tcp.csv").open("w", newline="")
writer = csv.writer(csv_file)
writer.writerow([
    "step", "wall_elapsed_s", "sim_time_s",
    "x_m", "y_m", "z_m",
    "qx", "qy", "qz", "qw",
    "finger0_qpos", "finger1_qpos",
    "gripper_command",
])

def record_step(self, action, *args, **kwargs):
    global recorded, count, start
    result = original_raw_step(self, action, *args, **kwargs)
    if capture and not recorded:
        obs = result[0]
        pos = np.asarray(obs["robot0_eef_pos"]).reshape(-1)
        quat = np.asarray(obs["robot0_eef_quat"]).reshape(-1)
        fingers = np.asarray(obs["robot0_gripper_qpos"]).reshape(-1)
        now = time.monotonic()
        if start is None:
            start = now
        sim_time = self.env.sim.data.time
        writer.writerow([
            count, now - start, sim_time,
            *pos, *quat, *fingers,
            np.asarray(action).reshape(-1)[-1],
        ])
        csv_file.flush()
        count += 1
        recorded = True
    return result

def make_selected_env(*args, **kwargs):
    envs = original_make_env(*args, **kwargs)
    selected = envs["libero_goal"][5]
    for suite, tasks in envs.items():
        for task_id, vec in tasks.items():
            if vec is not selected:
                vec.close()

    original_vec_step = selected.step

    def step(action):
        global capture, recorded
        capture, recorded = True, False
        try:
            return original_vec_step(action)
        finally:
            capture = False

    selected.step = step
    print("Selected: libero_goal / task 5 / push the plate")
    return {"libero_goal": {5: selected}}

OffScreenRenderEnv.step = record_step
evaluation.make_env = make_selected_env

try:
    evaluation.main()
finally:
    csv_file.close()
    print(f"TCP samples: {count}")
    print(f"CSV: {(OUT / 'tcp.csv').resolve()}")
