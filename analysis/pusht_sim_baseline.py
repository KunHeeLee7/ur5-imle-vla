"""Generate aligned Push-T simulation demonstrations and fit an XY policy."""
import json
from pathlib import Path

import gymnasium as gym
import gym_pusht  # Registers the official environment.
import numpy as np


def reset_trial(env, rng):
    env.reset(seed=int(rng.integers(2**31)))
    sim = env.unwrapped
    goal = sim.goal_pose
    axis = np.array([-np.sin(goal[2]), np.cos(goal[2])])
    side = np.array([axis[1], -axis[0]])
    block = goal[:2] + rng.uniform(30, 100) * axis
    pusher = block + rng.uniform(140, 170) * axis + rng.uniform(-3, 3) * side
    sim.block.angle = float(goal[2])
    sim.block.position = tuple(block)
    sim.block.velocity = (0, 0)
    sim.block.angular_velocity = 0
    sim.agent.position = tuple(pusher)
    sim.agent.velocity = (0, 0)
    for body in (sim.block, sim.agent):
        sim.space.reindex_shapes_for_body(body)
    return sim.get_obs(), axis, sim._get_coverage()


def rollout(env, rng, choose, random_pose=False):
    if random_pose:
        state, _ = env.reset(seed=int(rng.integers(2**31)))
        axis = None
        initial = env.unwrapped._get_coverage()
    else:
        state, axis, initial = reset_trial(env, rng)
    states, actions = [], []
    peak = initial
    for _ in range(110):
        action = np.clip(choose(state, axis), 0, 512).astype(np.float32)
        states.append(state)
        actions.append(action)
        state, _, terminated, truncated, info = env.step(action)
        peak = max(peak, info['coverage'])
        if terminated or truncated:
            break
    return np.array(states), np.array(actions), bool(info['is_success']), float(initial), float(peak)


def features(state, center, scale, weight, bias):
    normalized = (state - center) / scale
    return np.concatenate((normalized, np.tanh(normalized @ weight + bias),
                           np.ones((*normalized.shape[:-1], 1))), axis=-1)


def main():
    out = Path(__file__).resolve().parent / 'pusht_sim_baseline'
    out.mkdir(exist_ok=True)
    env = gym.make('gym_pusht/PushT-v0', obs_type='state')
    goal = np.array([256., 256.])

    def teacher(state, axis):
        destination = goal + 136 * axis
        delta = destination - state[:2]
        return state[:2] + delta * min(1., 21. / max(np.linalg.norm(delta), 1e-6))

    demos = [rollout(env, np.random.default_rng(seed), teacher) for seed in range(80)]
    successful = [demo for demo in demos if demo[2]]
    if not successful:
        raise RuntimeError('No successful simulated teacher episodes.')
    states = np.concatenate([demo[0] for demo in successful])
    actions = np.concatenate([demo[1] for demo in successful])
    ends = np.cumsum([len(demo[0]) for demo in successful])
    np.savez_compressed(out / 'demonstrations.npz', states=states, actions=actions, episode_ends=ends)

    center, scale = states.mean(axis=0), np.maximum(states.std(axis=0), 1.)
    rng = np.random.default_rng(42)
    weight = rng.normal(size=(states.shape[1], 128)) * .6
    bias = rng.uniform(-1, 1, size=128)
    design = features(states, center, scale, weight, bias)
    delta_actions = actions - states[:, :2]
    coefficients = np.linalg.solve(design.T @ design + .05 * np.eye(design.shape[1]), design.T @ delta_actions)
    np.savez_compressed(out / 'policy.npz', center=center, scale=scale, weight=weight,
                        bias=bias, coefficients=coefficients)

    def policy(state, _):
        return state[:2] + features(state, center, scale, weight, bias) @ coefficients

    def evaluate(choose, random_pose=False):
        trials = [rollout(env, np.random.default_rng(seed), choose, random_pose) for seed in range(1000, 1030)]
        return {'successes': sum(trial[2] for trial in trials), 'episodes': len(trials),
                'mean_initial_coverage': float(np.mean([trial[3] for trial in trials])),
                'mean_peak_coverage': float(np.mean([trial[4] for trial in trials]))}

    report = {
        'scope': 'Official 2D gym-pusht, aligned T blocks only, privileged simulation state, no robot I/O.',
        'training_seed_start': 0, 'evaluation_seed_start': 1000,
        'teacher_training_successes': len(successful), 'teacher_training_attempts': len(demos),
        'training_frames': len(states), 'sim_success_threshold': env.unwrapped.success_threshold,
        'teacher': evaluate(teacher), 'learned': evaluate(policy), 'no_motion': evaluate(lambda state, _: state[:2]),
        'learned_random_pose_stress_test': evaluate(policy, random_pose=True),
    }
    env.close()
    (out / 'metrics.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
