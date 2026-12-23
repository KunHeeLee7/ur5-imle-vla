"""Draw a layout table (layouts.md style) as an SVG + phone-friendly HTML.

    python draw_layouts.py layouts.md layouts_C      -> layouts_C.svg, layouts_C.html

Every tile is the scene-camera view: green = target T (stem toward the robot base, bar toward the
camera), red = where to place the block before recording, grey grid = 10 cm. Shape proportions follow
the sim T (bar 20 x 5 cm, stem 15 x 5 cm); the offset is measured at the T's area centroid.
"""
import math
import re
import sys
from pathlib import Path

BAR = [(-10, 0), (10, 0), (10, 5), (2.5, 5), (2.5, 20), (-2.5, 20), (-2.5, 5), (-10, 5)]
CY = (20 * 5 * 2.5 + 5 * 15 * 12.5) / (100 + 75)
T = [(x, y - CY) for x, y in BAR]
S, W, H = 3.2, 215, 222        # px per cm, tile size
OX, OY = W / 2, 134            # target centre inside a tile


def read_layouts(path):
    rows = []
    for line in Path(path).read_text(encoding='utf-8').splitlines():
        if re.match(r'\| [A-Z]\d\d ', line):
            c = [x.strip() for x in line.strip().strip('|').split('|')]
            rows.append((c[0], int(c[2]), int(c[3]), int(c[4])))
    return rows


def pts(dx=0, dy=0, rot=0):
    a = math.radians(rot)
    return ' '.join(f'{OX + (x * math.cos(a) - y * math.sin(a) + dx) * S:.1f},'
                    f'{OY - (x * math.sin(a) + y * math.cos(a) + dy) * S:.1f}' for x, y in T)


def rot_text(rot):
    return '회전 없음' if rot == 0 else ('180°' if abs(rot) == 180 else f'{"반시계" if rot > 0 else "시계"} {abs(rot)}°')


def tile(name, x, y, rot, gx, gy):
    t = [f'<g transform="translate({gx},{gy})">',
         f'<rect x="2" y="2" width="{W - 8}" height="{H - 4}" rx="8" fill="#f7f7f5" stroke="#ccc"/>']
    for k in range(-3, 4):
        X = OX + k * 10 * S
        if 4 < X < W - 8:
            t.append(f'<line x1="{X:.1f}" y1="52" x2="{X:.1f}" y2="{H - 4}" stroke="#e3e3e3"/>')
    for k in range(-2, 4):
        Y = OY - k * 10 * S
        if 52 < Y < H - 4:
            t.append(f'<line x1="4" y1="{Y:.1f}" x2="{W - 8}" y2="{Y:.1f}" stroke="#e3e3e3"/>')
    t.append(f'<polygon points="{pts()}" fill="#2fb84a" fill-opacity=".85"/>')
    t.append(f'<polygon points="{pts(x, y, rot)}" fill="#e03131" fill-opacity=".75" stroke="#8a1010" stroke-width="1.2"/>')
    t.append(f'<line x1="{OX:.1f}" y1="{OY:.1f}" x2="{OX + x * S:.1f}" y2="{OY - y * S:.1f}" '
             'stroke="#111" stroke-width="1.4" stroke-dasharray="3 2"/>')
    t.append(f'<circle cx="{OX + x * S:.1f}" cy="{OY - y * S:.1f}" r="3" fill="#111"/>')
    side = f'오른쪽 {x}' if x > 0 else (f'왼쪽 {-x}' if x < 0 else '좌우 0')
    upd = f'위 {y}' if y > 0 else (f'아래 {-y}' if y < 0 else '위아래 0')
    t.append(f'<text x="12" y="26" font-size="19" font-weight="700" fill="#111">{name}</text>')
    t.append(f'<text x="70" y="26" font-size="14" fill="#8a1010" font-weight="700">{rot_text(rot)}</text>')
    t.append(f'<text x="12" y="45" font-size="13.5" fill="#333">{side}cm · {upd}cm</text>')
    t.append('</g>')
    return t


def page(rows, title, lines, cols):
    rws = math.ceil(len(rows) / cols)
    top = 40 + 26 * len(lines)
    w, h = cols * W + 30, top + rws * (H + 10) + 20
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="100%" '
         'font-family="Malgun Gothic, Apple SD Gothic Neo, Noto Sans KR, sans-serif">',
         f'<rect width="{w}" height="{h}" fill="#fff"/>',
         f'<text x="15" y="34" font-size="24" font-weight="700" fill="#111">{title}</text>']
    s += [f'<text x="15" y="{62 + 24 * i}" font-size="15" fill="#333">{line}</text>' for i, line in enumerate(lines)]
    for i, (name, x, y, rot) in enumerate(rows):
        r, c = divmod(i, cols)
        s += tile(name, x, y, rot, 15 + c * W, top + r * (H + 10))
    s.append('</svg>')
    return '\n'.join(s)


def main():
    src, prefix = sys.argv[1], sys.argv[2]
    rows = read_layouts(src)
    title = f'Push-T 배치 목록 {rows[0][0]}–{rows[-1][0]}'
    wide = page(rows, title, ['씬 카메라 화면 기준 · 초록 = 목표 T · 빨강 = 놓을 T · 회색 칸 10cm',
                              f'화면 위 = 로봇 베이스 쪽 · 대략(±1cm) 맞추고 "배치 번호"에 {rows[0][0]}처럼 입력'], 8)
    narrow = page(rows, title, ['초록 = 목표 T · 빨강 = 놓을 T · 칸 10cm', '씬 카메라 화면 기준 · 위 = 로봇 쪽'], 2)
    Path(prefix + '.svg').write_text(wide, encoding='utf-8')
    Path(prefix + '.html').write_text(
        '<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f'<title>{title}</title><style>body{{margin:0;background:#fff}} .wide{{display:block}} .narrow{{display:none}}'
        '@media (max-width: 900px){ .wide{display:none} .narrow{display:block} }</style></head><body>'
        f'<div class="wide">{wide}</div><div class="narrow">{narrow}</div></body></html>', encoding='utf-8')
    print(f'{len(rows)} layouts -> {prefix}.svg, {prefix}.html')


if __name__ == '__main__':
    main()
