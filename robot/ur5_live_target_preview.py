"""Convert incoming LIBERO TCP samples to UR5 base-frame targets for inspection."""
import argparse
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from watch_libero_tcp import follow


def map_pose(sample_position, sample_rotation, first_position, first_rotation,
             ur_position, ur_rotation, frame_rotation, scale):
    displacement = frame_rotation.apply(sample_position - first_position)
    relative_rotation = sample_rotation * first_rotation.inv()
    target_rotation = frame_rotation * relative_rotation * frame_rotation.inv() * ur_rotation
    return np.r_[ur_position + scale * displacement, target_rotation.as_rotvec()]


def interpolate_targets(previous, current, duration, rate_hz):
    """Divide one observed segment into position and shortest-arc rotation targets."""
    segments = max(1, math.ceil(duration * rate_hz - 1e-9))
    start = Rotation.from_rotvec(previous[3:])
    delta = (start.inv() * Rotation.from_rotvec(current[3:])).as_rotvec()
    for index in range(1, segments + 1):
        weight = index / segments
        position = previous[:3] + weight * (current[:3] - previous[:3])
        orientation = start * Rotation.from_rotvec(weight * delta)
        yield weight, np.r_[position, orientation.as_rotvec()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--anchor", type=float, nargs=6, required=True,
                        help="UR5 start TCP position in metres and rotation vector in radians")
    parser.add_argument("--yaw", type=float, required=True,
                        help="LIBERO to UR5 base yaw in degrees, for a preview with parallel vertical axes")
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--preview-hz", type=float, default=0.,
                        help="Sample continuous segments for inspection; zero shows original targets")
    args = parser.parse_args()
    if not all(map(math.isfinite, [*args.anchor, args.yaw, args.scale])) or args.scale <= 0:
        parser.error("Anchor, yaw and positive scale must be finite.")
    if not math.isfinite(args.preview_hz) or not 0 <= args.preview_hz <= 250:
        parser.error("Preview frequency must be between 0 and 250 Hz.")

    anchor = np.array(args.anchor)
    ur_rotation = Rotation.from_rotvec(anchor[3:])
    frame_rotation = Rotation.from_euler("z", args.yaw, degrees=True)
    rows = iter(follow(args.run / "tcp.csv", args.run / "live_status.json"))
    fields = ["step", "sim_time_s", "x_m", "y_m", "z_m", "qx", "qy", "qz", "qw"]
    header = next(rows, [])
    if not all(field in header for field in fields):
        raise ValueError("TCP log is missing required fields.")
    last_time = -math.inf
    count = 0
    previous_target = None
    print("UR5 base targets, preview only. XYZ in metres, rotation vector in radians.", flush=True)
    for record in rows:
        row = dict(zip(header, record, strict=True))
        step = int(row["step"])
        sim_time = float(row["sim_time_s"])
        position = np.array([float(row[key]) for key in fields[2:5]])
        quaternion = np.array([float(row[key]) for key in fields[5:]])
        if not np.isfinite(np.r_[position, quaternion, sim_time]).all():
            raise ValueError(f"Invalid numeric input at step {step}.")
        if step != count or sim_time <= last_time or abs(np.linalg.norm(quaternion) - 1) > 0.01:
            raise ValueError(f"Invalid sequence or rotation at step {step}.")
        rotation = Rotation.from_quat(quaternion)
        if step == 0:
            first_position, first_rotation = position, rotation
        target = map_pose(position, rotation, first_position, first_rotation,
                          anchor[:3], ur_rotation, frame_rotation, args.scale)
        duration = sim_time - last_time
        if args.preview_hz and previous_target is not None:
            for weight, pose in interpolate_targets(previous_target, target, duration, args.preview_hz):
                stamp = last_time + weight * duration
                print(f"{step:04d}  sim={stamp:.3f}s  p[{', '.join(f'{v:.6f}' for v in pose)}]", flush=True)
        else:
            print(f"{step:04d}  sim={sim_time:.3f}s  p[{', '.join(f'{v:.6f}' for v in target)}]", flush=True)
        previous_target = target
        count += 1
        last_time = sim_time
    print(f"Received and converted {count} samples.", flush=True)


if __name__ == "__main__":
    main()
