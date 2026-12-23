"""Show new LIBERO TCP samples as they arrive, without sending robot commands."""
import argparse
import csv
import json
import math
from pathlib import Path
import time


def follow(path, status_path):
    while not path.exists():
        if status_path.exists():
            raise RuntimeError("The run ended before creating a TCP log.")
        time.sleep(0.05)
    with path.open(newline="") as source:
        pending = ""
        while True:
            chunk = source.readline()
            if chunk:
                pending += chunk
                if pending.endswith("\n"):
                    yield next(csv.reader([pending]))
                    pending = ""
            elif status_path.exists():
                if pending:
                    raise ValueError("The TCP log ended with an incomplete row.")
                return
            else:
                time.sleep(0.02)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="LIBERO run directory")
    args = parser.parse_args()
    status_path = args.run / "live_status.json"
    fields = ["x_m", "y_m", "z_m", "qx", "qy", "qz", "qw"]
    print("Waiting for TCP samples:", args.run, flush=True)
    rows = iter(follow(args.run / "tcp.csv", status_path))
    header = next(rows, [])
    required = ["step", "sim_time_s", *fields]
    if not all(key in header for key in required):
        raise ValueError("TCP header missing required fields.")
    previous_time = -math.inf
    count = 0
    for row in rows:
        values = dict(zip(header, row, strict=True))
        pose = [float(values[key]) for key in fields]
        stamp = float(values["sim_time_s"])
        if not all(math.isfinite(x) for x in [stamp, *pose]):
            raise ValueError("Non-finite TCP data.")
        if int(values["step"]) != count or stamp <= previous_time:
            raise ValueError("Discontinuous TCP sequence. Use a one-episode run.")
        if abs(math.hypot(*pose[3:]) - 1.0) > 0.01:
            raise ValueError("Invalid TCP quaternion.")
        print(f"{count:04d}  sim={stamp:6.2f}s  "
              f"xyz(m)={tuple(round(x, 4) for x in pose[:3])}  "
              f"quat(xyzw)={tuple(round(x, 4) for x in pose[3:])}", flush=True)
        count += 1
        previous_time = stamp
    status = json.loads(status_path.read_text(encoding="utf-8"))
    print(f"Run ended: {status['result']}, received {count} samples", flush=True)


if __name__ == "__main__":
    main()
