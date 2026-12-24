"""Compare model predictions with held-out demos moment by moment, and draw them on the scene video.

    python scene_analysis.py --demos <raw demos> --droid <converted npz> --new new.npz --old old.npz --csv ../results/scene_analysis.csv
    ... --video <folder>                       one mp4 per demo
    ... --gif 29:144:223 out.gif               table area only, frames 144-223 of demo 29

--demos: folders from pusht_phone_teleop.py, --droid: output of convert_demos_to_droid.py, --new / --old: training/predict_scenes.py.
The robot in the video is the human recording. Predictions restart from the human pose every 16 frames (about 1 s).
Needs numpy, opencv-python, pillow, imageio-ffmpeg.
"""
import argparse
import csv
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'robot' / 'pusht_teleop'))
import convert_demos_to_droid as conv

PHASES = ('approach', 'push', 'reposition')
PHASE_KO = ('다가가는 중', 'T를 미는 중', '자리를 옮기는 중')
WINDOW = 16
# Scene camera of 2026-12-18, fitted to 15 hand-marked gripper tips (leave-one-out error 2.7 px, about 0.6 cm).
CAMERA = dict(rvec=np.array([2.43023, -.04046, .03053]), tvec=np.array([-.09565, -.35178, 1.06114]),
              cameraMatrix=np.array([[340., 0, 320], [0, 340., 240], [0, 0, 1]]), distCoeffs=np.array([-.2, 0, 0, 0]))
SPARE_T_X = {35: 125, 49: 125, 55: 125, 58: 125}   # a second red T lies left of this pixel column; 45 for the other demos


def pixels(xyz):
    return cv2.projectPoints(np.asarray(xyz, float).reshape(-1, 3), **CAMERA)[0][:, 0]


def read_video(path):
    cap, frames = cv2.VideoCapture(str(path)), []
    while True:
        ok, frame = cap.read()
        if not ok:
            return frames
        frames.append(frame)


def t_motion(frames, left):
    """For each frame, the share of the red T that has left its place 15 frames (1 s) later."""
    masks = []
    for frame in frames:
        h, s, v = np.moveaxis(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV), 2, 0)
        red = ((h < 8) | (h > 168)) & (s > 130) & (v > 90)
        red[:160] = red[:, :left] = False
        _, labels, info, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(red.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3))))
        masks.append(np.isin(labels, [i for i in range(1, len(info)) if info[i, 4] > 150]))
    later = [masks[min(i + 15, len(masks) - 1)] for i in range(len(masks))]
    return np.array([1 - (a & b).sum() / max(min(a.sum(), b.sum()), 1) for a, b in zip(masks, later)])


def load_demo(n, args, mapper, preds):
    folder = args.demos / f'episode_{n:04d}'
    meta, t, pose, *_, cams = conv.load_episode(folder)
    tcp = np.load(args.droid / f'episode_{n:04d}.npz')['ur5_tcp_pose'][:, :3]
    # find the converted frames in the raw 15 Hz grid, then the nearest video frame
    start, stop = max(t[0], cams['exterior'][1][0], cams['wrist'][1][0]), min(t[-1], cams['exterior'][1][-1], cams['wrist'][1][-1])
    grid = np.arange(start, stop, 1 / 15)
    xyz = np.stack([np.interp(grid, t, pose[:, i]) for i in range(3)], 1)
    gap = [np.abs(xyz[k:k + len(tcp)] - tcp).max() for k in range(len(grid) - len(tcp) + 1)]
    assert min(gap) < 1e-4, f'demo {n}: converted poses not found in the recording'
    grid = grid[int(np.argmin(gap)):][:len(tcp)]
    video = read_video(cams['exterior'][0])
    frames = [video[i] for i in np.abs(cams['exterior'][1][None] - grid[:, None]).argmin(1)]

    to_ur5 = lambda q: np.array([[mapper.ur5_from_panda(*mapper.kin.pose(j))[0] for j in chunk] for chunk in q[..., :7].astype(float)])
    demo = dict(layout=meta.get('layout') or '초기 시연', tcp=tcp, frames=frames)
    for name, p in preds.items():
        rows = np.flatnonzero(p['demo'] == n)
        rows = rows[np.argsort(p['frame'][rows])]
        assert (p['frame'][rows] == np.arange(len(tcp))).all(), f'demo {n}: predictions do not cover every frame'
        demo[name], demo['human'] = to_ur5(p['pred'][rows]), to_ur5(p['true'][rows])
    low = tcp[:, 2] < .075
    moving = t_motion(frames, SPARE_T_X.get(n, 45)) > .07
    demo['phase'] = np.where(moving, 1, np.where(np.arange(len(tcp)) < np.argmax(low), 0, 2))
    return demo


def statistics(demos):
    rows = []

    def add(demo_name, layout, phase, picked):
        for model in ('old', 'new'):
            human = np.concatenate([(d['human'][:, -1] - d['tcp'])[m] for d, m in picked])
            pred = np.concatenate([(d[model][:, -1] - d['tcp'])[m] for d, m in picked])
            size, pred_size = np.linalg.norm(human, axis=1), np.linalg.norm(pred, axis=1)
            cos = ((human * pred).sum(1) / (size * pred_size + 1e-9))[size > .01]     # direction only where the human moves over 1 cm
            rows.append([demo_name, layout, phase, {'old': 'released', 'new': 'finetuned'}[model], len(human), f'{size.mean() * 100:.2f}',
                         f'{np.linalg.norm(human - pred, axis=1).mean() * 100:.2f}', f'{(cos > .5 ** .5).mean():.3f}', f'{(cos < 0).mean():.3f}'])
    for i, phase in ((None, 'all'), *enumerate(PHASES)):
        add('all', '', phase, [(d, slice(None) if i is None else d['phase'] == i) for d in demos.values()])
    for n, d in demos.items():
        for i, phase in ((None, 'all'), *enumerate(PHASES)):
            add(n, d['layout'] if d['layout'][0] == 'C' else 'early', phase, [(d, slice(None) if i is None else d['phase'] == i)])
    return rows


class Drawer:
    WHITE, NEW, OLD, INK, MUTED = (255, 255, 255), (255, 212, 59), (200, 130, 255), (240, 240, 240), (165, 165, 165)
    COLORS = ((90, 160, 255), (255, 120, 90), (150, 150, 150))

    def __init__(self, n, demo):
        from PIL import ImageFont
        def font(size, bold=True):
            for name in (('malgunbd.ttf', 'NanumGothicBold.ttf') if bold else ('malgun.ttf', 'NanumGothic.ttf')):
                try:
                    return ImageFont.truetype(name, size)
                except OSError:
                    pass
            raise SystemExit('Korean font not found (Malgun Gothic or NanumGothic)')
        self.f13, self.f15, self.f16, self.f20, self.f32 = font(13, False), font(15, False), font(16), font(20), font(32)
        self.n, self.d, self.total = n, demo, len(demo['tcp'])
        self.starts = list(range(0, self.total - 1, WINDOW))
        self.gap = {k: [np.linalg.norm(demo[k][s][self.length(s) - 1] - demo['tcp'][s + self.length(s)]) * 100 for s in self.starts] for k in ('new', 'old')}

    def length(self, s):
        return min(WINDOW - 1, self.total - 1 - s)

    def scene(self, t, scale=1.5):
        """Scene image with the three paths of the current second. Returns (image, window number, last frame of the window?)."""
        from PIL import Image, ImageDraw
        d = self.d
        w = min(t // WINDOW, len(self.starts) - 1)
        s = self.starts[w]
        n, j = self.length(s), t - s
        last = j >= n
        size = (int(640 * scale), int(480 * scale))
        image = Image.fromarray(cv2.cvtColor(cv2.resize(d['frames'][t], size, interpolation=cv2.INTER_CUBIC), cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(image)
        paths = [(pixels(np.vstack([d['tcp'][s], d[k][s][:n]])) * scale, c) for k, c in (('old', self.OLD), ('new', self.NEW))]
        paths.append((pixels(d['tcp'][s:s + n + 1]) * scale, self.WHITE))
        for p, color in paths:
            points = [tuple(q) for q in p]
            draw.line(points, fill=(0, 0, 0), width=7, joint='curve')
            draw.line(points, fill=color, width=3, joint='curve')
            if j:
                draw.line(points[:j + 1], fill=color, width=7, joint='curve')
        x, y = paths[2][0][0]
        draw.ellipse([x - 5, y - 5, x + 5, y + 5], fill=(0, 0, 0), outline=self.WHITE, width=2)
        a, b = paths[1][0][n], paths[2][0][n]
        if last:
            draw.line([tuple(a), tuple(b)], fill=self.WHITE, width=2)
        for p, color in paths:
            x, y = p[min(j, n)]
            draw.ellipse([x - 11, y - 11, x + 11, y + 11], fill=color, outline=(0, 0, 0), width=3)
        if last:
            x, y = a + (a - b) / (np.linalg.norm(a - b) + 1e-6) * np.array([54, 30])
            draw.text((x, y), f"{self.gap['new'][w]:.1f} cm", font=self.f20, fill=self.NEW, stroke_width=3, stroke_fill=(0, 0, 0), anchor='mm')
        return image, w, last

    def full(self, t):
        from PIL import Image, ImageDraw
        scene, w, last = self.scene(t)
        image = Image.new('RGB', (1280, 720), (24, 26, 28))
        image.paste(scene, (0, 0))
        draw, x, phase = ImageDraw.Draw(image), 984, self.d['phase']
        draw.rectangle([0, 672, 960, 720], fill=(0, 0, 0))
        draw.text((16, 684), '화면 속 로봇은 사람이 조종한 녹화예요. 점은 모델이 가려던 위치이고, 1초마다 사람의 위치에서 다시 시작해요.', font=self.f16, fill=self.INK)
        draw.text((x, 20), f'시연 {self.n}', font=self.f32, fill=self.INK)
        draw.text((x, 64), self.d['layout'] if self.d['layout'][0] != 'C' else f"시작 배치: {self.d['layout']}", font=self.f15, fill=self.MUTED)
        draw.text((x, 86), f'{t / 15:.1f}초 / {self.total / 15:.1f}초 · 0.67배속', font=self.f15, fill=self.MUTED)
        draw.rounded_rectangle([x, 122, x + 272, 158], 8, fill=self.COLORS[phase[t]])
        draw.text((x + 136, 140), PHASE_KO[phase[t]], font=self.f20, fill=(0, 0, 0), anchor='mm')
        for y, color, name, value in ((182, self.WHITE, '사람 (실제 UR5)', None), (212, self.NEW, '추가학습한 모델', self.gap['new'][w]),
                                      (242, self.OLD, '기존 모델', self.gap['old'][w])):
            draw.ellipse([x, y, x + 16, y + 16], fill=color)
            draw.text((x + 26, y - 3), name, font=self.f16, fill=self.INK)
            if value is not None:
                draw.text((x + 272, y - 3), f'{value:.1f} cm', font=self.f16, fill=color, anchor='ra')
        draw.text((x, 270), '숫자: 1초 뒤 사람 위치와의 거리', font=self.f13, fill=self.MUTED)
        draw.text((x, 302), '1초마다 벌어진 거리 (추가학습한 모델)', font=self.f13, fill=self.MUTED)
        base, height, width = 560, 220, 272 / len(self.starts)
        for v in (0, 5, 10, 15):
            y = base - height * v / 15
            draw.line([x, y, x + 272, y], fill=(60, 62, 65))
            draw.text((x + 272, y - 16), f'{v} cm' if v else '', font=self.f13, fill=self.MUTED, anchor='ra')
        for i, (s, g) in enumerate(zip(self.starts, self.gap['new'])):
            color = self.COLORS[np.bincount(phase[s:s + WINDOW]).argmax()]
            draw.rectangle([x + i * width + 1, base - height * min(g, 15) / 15, x + (i + 1) * width - 1, base],
                           fill=color if i <= w else tuple(int(c * .35) for c in color))
        middle = x + (w + .5) * width
        draw.polygon([(middle - 5, base + 12), (middle + 5, base + 12), (middle, base + 4)], fill=self.INK)
        for i, name in enumerate(PHASE_KO):
            draw.rectangle([x, 588 + i * 24, x + 14, 602 + i * 24], fill=self.COLORS[i])
            draw.text((x + 22, 584 + i * 24), name, font=self.f15, fill=self.INK)
        return np.asarray(image), last

    def table(self, t):
        """Table area only (no people in the room), with a one-line legend. 640 x 392."""
        from PIL import Image, ImageDraw
        scene, _, last = self.scene(t)
        image = Image.new('RGB', (960, 588), (24, 26, 28))
        image.paste(scene.crop((0, 180, 960, 720)), (0, 48))
        draw, x = ImageDraw.Draw(image), 16
        for color, name in ((self.WHITE, '사람 (실제 UR5)'), (self.NEW, '추가학습한 모델'), (self.OLD, '기존 모델')):
            draw.ellipse([x, 15, x + 18, 33], fill=color)
            draw.text((x + 26, 11), name, font=self.f20, fill=self.INK)
            x += 60 + draw.textlength(name, font=self.f20)
        draw.text((944, 11), PHASE_KO[self.d['phase'][t]], font=self.f20, fill=self.COLORS[self.d['phase'][t]], anchor='ra')
        return np.asarray(image.resize((640, 392), Image.LANCZOS)), last


def write(path, frames, size, options):
    import imageio_ffmpeg
    command = [imageio_ffmpeg.get_ffmpeg_exe(), '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', size, '-r', '10', '-i', '-', *options, str(path)]
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    for frame, last in frames:
        for _ in range(7 if last else 1):      # hold the end of each second
            process.stdin.write(frame.tobytes())
    process.stdin.close()
    if process.wait():
        raise SystemExit(f'ffmpeg failed for {path}')
    print('wrote', path)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ('demos', 'droid', 'new', 'old'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--reference', type=Path, default=conv.DEFAULT_REFERENCE)
    parser.add_argument('--csv', type=Path)
    parser.add_argument('--video', type=Path)
    parser.add_argument('--gif', nargs=2, action='append', default=[], metavar=('DEMO:FIRST:LAST', 'OUT'))
    args = parser.parse_args()
    mapper = conv.Mapper(conv.DHPanda(), json.loads(args.reference.read_text(encoding='utf-8')))
    preds = {k: dict(np.load(getattr(args, k))) for k in ('new', 'old')}
    numbers = sorted(set(preds['new']['demo'].tolist()))
    with ThreadPoolExecutor(4) as pool:
        demos = dict(zip(numbers, pool.map(lambda n: load_demo(n, args, mapper, preds), numbers)))
    if args.csv:
        with open(args.csv, 'w', encoding='utf-8', newline='') as f:
            out = csv.writer(f, lineterminator='\n')
            out.writerow('demo,layout,phase,model,frames,human_move_cm,distance_after_1s_cm,direction_within_45deg,direction_opposite'.split(','))
            out.writerows(statistics(demos))
    if args.video:
        args.video.mkdir(parents=True, exist_ok=True)
        for n, d in demos.items():
            drawer = Drawer(n, d)
            write(args.video / f'demo{n}.mp4', map(drawer.full, range(len(d['tcp']))), '1280x720', ['-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '22'])
    for spec, path in args.gif:
        n, first, last = map(int, spec.split(':'))
        write(path, map(Drawer(n, demos[n]).table, range(first, last + 1)), '640x392',
              ['-vf', 'split[a][b];[a]palettegen=max_colors=96[p];[b][p]paletteuse=dither=none:diff_mode=rectangle'])


if __name__ == '__main__':
    main()
