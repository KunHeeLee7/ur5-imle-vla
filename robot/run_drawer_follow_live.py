"""Live LIBERO inference viewer. NO connection to a physical robot.

Run from the Ubuntu desktop terminal inside the imle-vla-lerobot environment.
The default task is LIBERO-10 task 3: put the bowl in the bottom drawer and close it.
"""
import argparse
import csv
import json
import multiprocessing as mp
import os
from pathlib import Path
import queue
import sys
import time
from datetime import datetime


def viewer_worker(frames, closed, paused, ready, errors, title, instruction, follow_ur5=False):
    """Separate GUI process stays responsive while the parent loads/runs the VLA."""
    try:
        import tkinter as tk
        from PIL import Image, ImageTk
        root = tk.Tk()
        root.title(title)
        root.geometry('780x860')
        root.minsize(540, 640)
        tk.Label(root, text=instruction, wraplength=740,
                 font=('Sans', 13), pady=12).pack()
        canvas = tk.Label(root, text='Loading model and simulation...\nFirst startup can take a minute.',
                          bg='#17212b', fg='white', font=('Sans', 16))
        canvas.pack(fill='both', expand=True, padx=12)
        status = tk.StringVar(value='Loading. Start enables real UR5 motion.' if follow_ur5 else 'Loading simulation.')
        tk.Label(root, textvariable=status, wraplength=740, pady=8).pack()
        controls = tk.Frame(root)
        controls.pack(pady=8)
        started = False

        def toggle_pause():
            nonlocal started
            if str(pause_button['state']) == 'disabled':
                return
            if paused.is_set():
                paused.clear()
                started = True
                pause_button.configure(text='Pause')
                status.set('Running live inference...')
            else:
                paused.set()
                pause_button.configure(text='Resume')
                status.set('Paused. Press Resume to continue simulation.')

        def close():
            closed.set()
            root.destroy()

        pause_button = tk.Button(controls, text='Start', command=toggle_pause,
                                 width=16, state='disabled')
        pause_button.pack(side='left', padx=8)
        tk.Button(controls, text='Close / Stop simulation', command=close).pack(side='left', padx=8)
        root.protocol('WM_DELETE_WINDOW', close)
        root.bind('<Escape>', lambda event: close())
        root.bind('<space>', lambda event: toggle_pause())
        ready.set()

        def tick():
            if closed.is_set():
                root.destroy()
                return
            latest = None
            while True:
                try:
                    latest = frames.get_nowait()
                except queue.Empty:
                    break
            if latest is not None:
                if latest['type'] == 'frame':
                    image = Image.fromarray(latest['image'])
                    side = max(400, min(root.winfo_width()-28, root.winfo_height()-180))
                    image = image.resize((side, side), Image.Resampling.BILINEAR)
                    photo = ImageTk.PhotoImage(image)
                    canvas.configure(image=photo, text='')
                    canvas.image = photo
                    if not started:
                        pause_button.configure(state='normal')
                        status.set('Initial scene ready. Start enables real UR5 motion.' if follow_ur5 else
                                   'Initial scene ready. Click Start or press Space to run the policy live.')
                    elif not paused.is_set():
                        status.set(latest['text'])
                else:
                    status.set(latest['text'])
                    if latest['type'] == 'done':
                        pause_button.configure(state='disabled')
            if not closed.is_set():
                root.after(30, tick)
        root.after(30, tick)
        root.mainloop()
    except Exception as error:
        errors.put(str(error))
        ready.set()
        closed.set()


def send_latest(channel, message):
    if channel is None:
        return
    try:
        channel.put_nowait(message)
    except queue.Full:
        try:
            channel.get_nowait()
        except queue.Empty:
            pass
        try:
            channel.put_nowait(message)
        except queue.Full:
            pass


class ViewerClosed(Exception):
    pass


class SmokeFinished(Exception):
    pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite', default='libero_10')
    parser.add_argument('--task', type=int, default=3)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--episodes', type=int, default=1)
    parser.add_argument('--headless', action='store_true', help='Validation without a desktop window')
    parser.add_argument('--max-steps', type=int, default=0, help='Smoke test: stop after this many simulation actions')
    parser.add_argument('--out', default=None)
    parser.add_argument('--checkpoint', default='ckpt/libero/imle_vla_libero_h10_overall/pretrained_model')
    parser.add_argument('--follow-ur5', metavar='IP', help='Enable real UR5 CB3 motion for this drawer run')
    parser.add_argument('--follow-gripper', action='store_true', help='Send live open/close commands to the UR5 Robotiq gripper')
    parser.add_argument('--ur5-yaw', type=float, default=0., help='LIBERO world to UR5 base yaw in degrees')
    args = parser.parse_args()
    follower = None
    gripper = None
    if args.follow_gripper and not args.follow_ur5:
        parser.error('--follow-gripper requires --follow-ur5.')
    if args.follow_ur5:
        import ipaddress
        import math

        from ur5_drawer_follower import DEMO_START, DrawerFollower
        from ur5_drawer_auto_return import restore_drawer_start
        from ur5_fullscale_blended import snapshot

        if (args.suite, args.task, args.episodes, args.seed) != ('libero_10', 3, 1, 1):
            parser.error('UR5 following is limited to the seed-1 drawer demonstration (LIBERO-10 task 3).')
        if args.headless or not math.isfinite(args.ur5_yaw):
            parser.error('UR5 following requires the desktop Start button and finite yaw.')
        follower = DrawerFollower(str(ipaddress.IPv4Address(args.follow_ur5)), args.ur5_yaw)
        print('REAL UR5 MOTION after Start. Required starting TCP:', DEMO_START.tolist(), flush=True)
        if args.follow_gripper:
            from robotiq_drawer_gripper import RobotiqDrawerGripper, gripper_target

            gripper = RobotiqDrawerGripper(follower.ip)
            print('REAL ROBOTIQ OPEN/CLOSE after Start.', flush=True)
    if args.episodes < 1 or args.max_steps < 0:
        parser.error('Invalid episode/step count')
    if not args.headless and not os.environ.get('DISPLAY'):
        parser.error('No DISPLAY. Open a terminal on the Ubuntu desktop, or use --headless for validation.')

    os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0')
    os.environ['MUJOCO_GL'] = 'egl'
    os.environ['MUJOCO_EGL_DEVICE_ID'] = '0'
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    root_dir = Path(__file__).resolve().parent
    os.chdir(root_dir)
    checkpoint = Path(args.checkpoint).resolve()
    if not (checkpoint/'config.json').is_file():
        raise FileNotFoundError(checkpoint)
    out = Path(args.out or f'eval/drawer_live_{datetime.now():%Y%m%d_%H%M%S}').resolve()
    out.mkdir(parents=True, exist_ok=False)

    context = mp.get_context('spawn')
    frames = None
    closed, paused, ready = context.Event(), context.Event(), context.Event()
    errors = context.Queue()
    viewer = None
    # Loading LIBERO definitions does not initialize any physical hardware.
    from libero.libero import benchmark
    suite = benchmark.get_benchmark_dict()[args.suite]()
    task = suite.get_task(args.task)
    instruction = task.language
    print('TASK:', args.suite, args.task, instruction, flush=True)
    print('OUTPUT:', out, flush=True)
    if not args.headless:
        paused.set()
        frames = context.Queue(maxsize=2)
        viewer = context.Process(target=viewer_worker,
            args=(frames, closed, paused, ready, errors,
                  'IMLE-VLA / LIBERO live + real UR5' if follower else 'IMLE-VLA / LIBERO live',
                  instruction, follower is not None))
        viewer.start()
        if not ready.wait(timeout=15):
            viewer.terminate()
            raise RuntimeError('GUI startup timed out')
        if closed.is_set():
            raise RuntimeError('GUI failed: '+errors.get(timeout=2))

    import numpy as np
    import imageio.v2 as imageio
    import lerobot.envs.libero as libero_module
    from libero.libero.envs import OffScreenRenderEnv
    from lerobot.scripts import lerobot_eval as evaluation

    original_creator = libero_module.create_libero_envs
    original_make = evaluation.make_env
    original_rollout = evaluation.rollout
    original_step = OffScreenRenderEnv.step
    created = []
    samples = 0
    capture = False
    recorded = False
    wall_start = None
    last_frame = None
    result = 'error'
    return_checked = False
    csv_file = (out/'tcp.csv').open('w', newline='')
    writer = csv.writer(csv_file)
    writer.writerow(['step', 'wall_elapsed_s', 'sim_time_s', 'x_m', 'y_m', 'z_m',
                     'qx', 'qy', 'qz', 'qw', 'finger0_qpos', 'finger1_qpos', 'gripper_command'])

    def create_one(*pos, **kwargs):
        kwargs['gym_kwargs'] = {**dict(kwargs.get('gym_kwargs') or {}), 'task_ids': [args.task]}
        return original_creator(*pos, **kwargs)

    def record_step(self, action, *pos, **kwargs):
        nonlocal samples, recorded, wall_start
        data = original_step(self, action, *pos, **kwargs)
        if capture and not recorded:
            obs = data[0]
            position = np.asarray(obs['robot0_eef_pos']).reshape(-1)
            quaternion = np.asarray(obs['robot0_eef_quat']).reshape(-1)
            command = float(np.asarray(action).reshape(-1)[-1])
            now = time.monotonic()
            if wall_start is None:
                wall_start = now
            writer.writerow([samples, now-wall_start, self.env.sim.data.time,
                *position, *quaternion,
                *np.asarray(obs['robot0_gripper_qpos']).reshape(-1),
                command])
            csv_file.flush()
            samples += 1
            recorded = True
            if gripper is not None:
                grip_target = gripper_target(command)
                if samples == 1:
                    gripper.check_ready()
            if follower is not None:
                follower.update(position, quaternion)
            if gripper is not None:
                gripper.send_target(grip_target, samples - 1)
        return data

    def wait_until_resumed():
        while paused.is_set():
            if follower is not None and follower.count:
                raise ViewerClosed()
            if closed.is_set() or (viewer is not None and not viewer.is_alive()):
                raise ViewerClosed()
            time.sleep(.03)
        if closed.is_set():
            raise ViewerClosed()

    def make_one(*pos, **kwargs):
        send_latest(frames, {'type': 'status', 'text': 'Setting up the LIBERO scene...'})
        envs = original_make(*pos, **kwargs)
        selected = envs[args.suite][args.task]
        created.append(selected)
        original_vec_step = selected.step

        def step(action):
            nonlocal capture, recorded
            wait_until_resumed()
            capture, recorded = True, False
            try:
                return original_vec_step(action)
            finally:
                capture = False
        selected.step = step
        send_latest(frames, {'type': 'status', 'text': 'Scene created. Loading IMLE-VLA weights...'})
        return {args.suite: {args.task: selected}}

    def rollout_live(*pos, **kwargs):
        original_callback = kwargs.get('render_callback')

        def callback(env):
            nonlocal last_frame, return_checked
            if closed.is_set() or (viewer is not None and not viewer.is_alive()):
                raise ViewerClosed()
            if original_callback is not None:
                original_callback(env)
            last_frame = np.asarray(env.envs[0].render(), dtype=np.uint8).copy()
            send_latest(frames, {'type': 'frame', 'image': last_frame,
                'text': f'LIVE inference | simulation actions: {samples} | Space: pause/resume | Esc: stop'})
            if samples == 0:
                wait_until_resumed()
                if follower is not None and not return_checked:
                    send_latest(frames, {'type': 'status', 'text': 'Checking UR5 return to drawer start...'})
                    restore_drawer_start(follower.ip, Path('eval'), execute=True,
                                         cancelled=lambda: closed.is_set() or paused.is_set() or not viewer.is_alive())
                    return_checked = True
            if args.max_steps and samples >= args.max_steps:
                raise SmokeFinished()
        kwargs['render_callback'] = callback
        return original_rollout(*pos, **kwargs)

    libero_module.create_libero_envs = create_one
    evaluation.make_env = make_one
    evaluation.rollout = rollout_live
    OffScreenRenderEnv.step = record_step
    sys.argv = ['lerobot_eval.py',
        f'--policy.path={checkpoint}', '--policy.device=cuda', '--policy.dtype=float32',
        '--policy.use_ema=false', '--policy.compile_model=false', '--policy.n_action_steps=10',
        '--env.type=libero', f'--env.task={args.suite}', '--env.max_parallel_tasks=1',
        f'--eval.n_episodes={args.episodes}', '--eval.batch_size=1',
        f'--seed={args.seed}', f'--output_dir={out}']
    try:
        evaluation.main()
        result = 'completed'
    except SmokeFinished:
        result = 'smoke_test_only'
        print(f'SMOKE TEST: {samples} simulation actions generated successfully. Not a completed task.')
    except (ViewerClosed, KeyboardInterrupt):
        result = 'stopped_by_user'
        closed.set()
        print('Simulation stopped by user.')
    finally:
        final_state = None
        if follower is not None:
            follower.close()
            if result == 'completed' and follower.closed_cleanly and follower.count:
                try:
                    final_state = {key: value.tolist() for key, value in snapshot(follower.ip).items()}
                except (OSError, RuntimeError, ValueError) as error:
                    print('UR5 terminal pose was not saved:', error, flush=True)
        csv_file.close()
        for env in created:
            try:
                env.close()
            except Exception:
                pass
        libero_module.create_libero_envs = original_creator
        evaluation.make_env = original_make
        evaluation.rollout = original_rollout
        OffScreenRenderEnv.step = original_step
        if last_frame is not None:
            imageio.imwrite(out/'live_last_frame.png', last_frame)
        (out/'live_status.json').write_text(json.dumps({
            'result': result, 'suite': args.suite, 'task_id': args.task,
            'instruction': instruction, 'samples': samples,
            'real_robot_connected': follower is not None and follower.connection is not None,
            'ur5_tcp_targets_acknowledged': follower.count if follower is not None else 0,
            'ur5_final_state': final_state,
            'ur5_gripper_commands_acknowledged': gripper.count if gripper is not None else 0,
            'tcp_frame': 'MuJoCo end-effector observation frame; not calibrated to UR5',
        }, indent=2), encoding='utf-8')
        print('RESULT:', result, '| TCP samples:', samples, '| files:', out, flush=True)
        if viewer is not None and viewer.is_alive():
            send_latest(frames, {'type': 'done', 'text': f'{result} | {samples} actions | Files: {out}. Close window to exit.'})
            if result == 'error':
                closed.set()
            try:
                while viewer.is_alive() and not closed.is_set():
                    time.sleep(.1)
            except KeyboardInterrupt:
                closed.set()
            finally:
                viewer.join(timeout=2)
                if viewer.is_alive():
                    viewer.terminate()
                    viewer.join(timeout=2)
    if result == 'error':
        raise RuntimeError('Simulation did not complete')


if __name__ == '__main__':
    main()
