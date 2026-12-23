"""Summarize recorded DROID timing fields; never connect to hardware."""
from pathlib import Path
import csv
import json
import math
import re
import statistics

root = Path(__file__).resolve().parent
log_dir = root / 'droid_logs_20261216'
generated = re.compile(r'CHUNK_GENERATED actions=(\d+) inference_s=([\d.]+) generation_interval_s=([\d.]+|n/a)')
executed = re.compile(r'CHUNK_EXECUTED actions=(\d+) cycle_s=([\d.]+) actions_per_s=([\d.]+)')


def describe(values):
    if not values:
        return None
    ordered = sorted(values)
    p = .95 * (len(ordered) - 1)
    low, high = math.floor(p), math.ceil(p)
    p95 = ordered[low] + (ordered[high] - ordered[low]) * (p - low)
    return dict(n=len(values), mean=statistics.mean(values), median=statistics.median(values),
                min=min(values), max=max(values), p95=p95)


def endpoint_errors(text):
    """Compare last planned waypoint with measured TCP at chunk completion."""
    pattern = re.compile(r'Planned step \d+[^\n]*?TCP \[([\s\S]*?)\] \| gripper|POSE:p\[([^\]]+)\]|CHUNK_EXECUTED actions=\d+')
    target = actual = None
    errors = []
    for match in pattern.finditer(text):
        if match[1] is not None:
            target = [float(x) for x in match[1].split()]
        elif match[2] is not None:
            actual = [float(x) for x in match[2].split(',')]
        elif target is not None and actual is not None:
            errors.append(math.dist(target[:3], actual[:3]) * 1000.)
    return describe(errors)


all_rows = []
summaries = []
for path in sorted(log_dir.glob('*.log')):
    text = path.read_text(encoding='utf-8', errors='replace')
    rows = []
    current = None
    generation_elapsed = 0.
    for line_no, line in enumerate(text.splitlines(), start=1):
        match = generated.search(line)
        if match:
            interval = None if match[3] == 'n/a' else float(match[3])
            generation_elapsed += interval or 0.
            current = dict(log=path.name, generation_index=len(rows) + 1, source_line=line_no,
                           generated_actions=int(match[1]), inference_s=float(match[2]),
                           interval_from_previous_generation_s=interval, generation_elapsed_s=generation_elapsed,
                           expired=False, sent=False, executed=False, executed_actions=0,
                           cycle_s=None, logged_actions_per_s=None, interval_from_previous_executed_generation_s=None)
            rows.append(current)
        if current is not None:
            if 'Camera observation expired' in line:
                current['expired'] = True
            if 'Sending one UR5 program' in line:
                current['sent'] = True
            match = executed.search(line)
            if match:
                current.update(executed=True, executed_actions=int(match[1]), cycle_s=float(match[2]),
                               logged_actions_per_s=float(match[3]))
    successful = [r for r in rows if r['executed']]
    previous = None
    for row in successful:
        if previous is not None:
            row['interval_from_previous_executed_generation_s'] = row['generation_elapsed_s'] - previous['generation_elapsed_s']
        previous = row
    errors = re.findall(r'(?m)^(?:RuntimeError|ValueError|CameraInputError|TimeoutError):.*$', text)
    poses = [(m.start(), [float(x.strip()) for x in m[1].split(',')])
             for m in re.finditer(r'(?m)^POSE:p\[([^\]]+)\]', text)]
    first_generation = text.find('CHUNK_GENERATED')
    initial = [pose for pos, pose in poses if first_generation < 0 or pos < first_generation]
    positions = [p for _, p in poses]
    grip = [float(x) for x in re.findall(r'\| gripper (-?[\d.]+)', text)]
    summary = dict(log=path.name, bytes=path.stat().st_size,
                   generated_chunks=len(rows), expired_chunks=sum(r['expired'] for r in rows),
                   executed_chunks=len(successful), completed_actions=sum(r['executed_actions'] for r in successful),
                   sent_but_not_completed=sum(r['sent'] and not r['executed'] for r in rows),
                   executed_generation_interval_s=describe([r['interval_from_previous_executed_generation_s'] for r in successful if r['interval_from_previous_executed_generation_s'] is not None]),
                   executed_inference_s=describe([r['inference_s'] for r in successful]),
                   completed_cycle_s=describe([r['cycle_s'] for r in successful]),
                   all_generation_inference_s=describe([r['inference_s'] for r in rows]),
                   first_generation_inference_s=rows[0]['inference_s'] if rows else None,
                   completed_cycles_total_s=sum(r['cycle_s'] for r in successful),
                   effective_completed_actions_per_cycle_second=(sum(r['executed_actions'] for r in successful) / sum(r['cycle_s'] for r in successful)) if successful else None,
                   errors=errors, explicit_end_marker='Ended. No further steps will be sent.' in text,
                   initial_policy_pose=initial[-1] if initial else None, last_measured_pose=positions[-1] if positions else None,
                   planned_gripper_min=min(grip) if grip else None, planned_gripper_max=max(grip) if grip else None,
                   acknowledged_gripper_closes=len(re.findall(r'Robotiq step \d+: CLOSE acknowledged', text)),
                   state_refresh_count=text.count('UR5_STATE_REFRESH'),
                   completed_endpoint_position_error_mm=endpoint_errors(text),
                   startup_return_confirmed='Saved start TCP and joints reached.' in text)
    summaries.append(summary)
    all_rows.extend(rows)

definitions = {
    'executed_generation_interval_s': 'Difference between generation-completion times of consecutive successfully executed chunks. Sum logged generation intervals across intervening discarded generations. First executed generation has no such interval.',
    'executed_inference_s': 'Model inference duration for successfully executed generations. Discarded initial warm-up inference is excluded.',
    'completed_cycle_s': 'Logged cycle duration from beginning camera acquisition through inference, state reads, planning, execution, and final readback. Not pure robot motion time.',
    'completed_cycles_total_s': 'Sum of successfully completed cycle_s values; excludes discarded cycles, model loading, startup return, and any interrupted final cycle.',
    'precision': 'Times originate from log fields rounded to 0.001 seconds. P95 uses linear interpolation.',
    'no_timing_fields': 'Zero recorded chunks in a file means no timing records were found; it does not prove no physical movement occurred.',
    'task_outcome': 'Completion of action chunks is not evidence of grasp success. No success annotation is present in these logs.'
}
(root / 'droid_timing_summary_20261216.json').write_text(json.dumps(dict(definitions=definitions, runs=summaries), indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
with (root / 'droid_chunk_timings_20261216.csv').open('w', encoding='utf-8-sig', newline='') as stream:
    writer = csv.DictWriter(stream, fieldnames=list(all_rows[0]))
    writer.writeheader()
    writer.writerows(all_rows)

latest = max(summaries, key=lambda s: re.search(r'(\d{8}_\d{6})', s['log'])[1])
print(json.dumps(latest, indent=2, ensure_ascii=False))
print('ALL_RUNS')
for run in summaries:
    cadence = run['executed_generation_interval_s']
    print(run['log'], 'generated', run['generated_chunks'], 'executed', run['executed_chunks'],
          'mean_interval_s', round(cadence['mean'], 3) if cadence else None,
          'error', run['errors'][-1] if run['errors'] else None)
