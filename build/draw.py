"""Runs the rendered chess set through our own Canny detector and writes the edges as animated SVG line drawings.

    python draw.py <path to inf605-canny-edge-detector>
"""
import sys
from pathlib import Path

import cv2
import numpy as np

import scene

sys.path.insert(0, sys.argv[1])
from src.gaussian import gaussian_smooth
from src.gradient import compute_gradient
from src.hysteresis import hysteresis_threshold
from src.non_maximum_suppression import non_maximum_suppression

ASSETS = Path(__file__).parent.parent / "assets"

# One ink per gradient direction, the same four bins that non-maximum suppression uses.
INKS = {
    "light": ["#d1391f", "#b07a00", "#1c5bb8", "#0b7a5b"],
    "dark": ["#ff7a5c", "#f2bd3d", "#7ab2ff", "#4fd1a5"],
}


def detect(img, sigma, low, high):
    magnitude, direction = compute_gradient(gaussian_smooth(img, sigma))
    edges = hysteresis_threshold(non_maximum_suppression(magnitude, direction), low, high)
    angle = np.rad2deg(direction) % 180
    return edges, (np.floor((angle + 22.5) / 45).astype(int)) % 4


def follow(edges):
    """Split the edge map into pixel chains."""
    # thin the few spots where the edge is still two pixels wide
    img = np.pad(edges > 0, 1)
    changed = True
    while changed:
        changed = False
        for step in (0, 1):
            n = [np.roll(img, s, (0, 1)) for s in ((1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1))]
            count = sum(x.astype(int) for x in n)
            turns = sum((~a & b).astype(int) for a, b in zip(n, n[1:] + n[:1]))
            up, right, down, left = n[0], n[2], n[4], n[6]
            if step == 0:
                free = ~(up & right & down) & ~(right & down & left)
            else:
                free = ~(up & right & left) & ~(up & down & left)
            kill = img & (count >= 2) & (count <= 6) & (turns == 1) & free
            if kill.any():
                img = img & ~kill
                changed = True
    img = img[1:-1, 1:-1]
    left = set(map(tuple, np.argwhere(img)))
    near = [(-1, 0), (0, 1), (1, 0), (0, -1), (-1, -1), (-1, 1), (1, 1), (1, -1)]
    degree = {p: sum((p[0] + a, p[1] + b) in left for a, b in near) for p in left}

    def walk(p):
        chain, heading = [p], None
        left.discard(p)
        while True:
            options = [(a, b) for a, b in near if (p[0] + a, p[1] + b) in left]
            if not options:
                return chain
            if heading is not None:
                options.sort(key=lambda o: -(o[0] * heading[0] + o[1] * heading[1]) / np.hypot(*o))
            p = (p[0] + options[0][0], p[1] + options[0][1])
            left.discard(p)
            chain.append(p)
            back = chain[max(0, len(chain) - 8)]
            heading = (p[0] - back[0], p[1] - back[1])

    chains = []
    for start in sorted(left, key=lambda p: (degree[p] != 1, p)):
        if start in left:
            a = walk(start)
            b = walk(start)
            chains.append(b[:0:-1] + a)
    return chains


def split_by_ink(chain, ink, window=9):
    """Cut a chain where its gradient direction moves to another bin."""
    votes = np.eye(4)[[ink[p] for p in chain]]
    votes = np.apply_along_axis(lambda v: np.convolve(v, np.ones(2 * window + 1), "same"), 0, votes) \
        if len(chain) > 2 * window + 1 else np.tile(votes.sum(0), (len(chain), 1))
    best = votes.argmax(1)
    cuts = [0, *(np.flatnonzero(np.diff(best)) + 1), len(chain)]
    for a, b in zip(cuts, cuts[1:]):
        yield int(best[a]), chain[a:min(b + 1, len(chain))]


def path(chain, tolerance, dx=0, dy=0):
    xy = np.array([(c, r) for r, c in chain], float)
    if len(xy) > 4:  # take the pixel staircase out before simplifying
        soft = xy.copy()
        for _ in range(3):
            soft[1:-1] = (soft[:-2] + 2 * soft[1:-1] + soft[2:]) / 4
        xy = soft
    xy = cv2.approxPolyDP(xy.astype(np.float32)[:, None], tolerance, False)[:, 0]
    xy = (np.round(xy * 2) / 2) - (dx, dy)
    d, prev = [], None
    for x, y in xy:
        if prev is None:
            d.append(f"M{x:g} {y:g}")
        else:
            d.append(f"{'l' if len(d) == 1 else ' '}{x - prev[0]:g} {y - prev[1]:g}")
        prev = (x, y)
    return "".join(d)


def drawing(img, sigma, low, high, shortest, tolerance, mask=None):
    """Return [(ink, is_name, order, path)] for every edge chain."""
    edges, ink = detect(img, sigma, low, high)
    if mask is not None:
        mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((7, 7), np.uint8))
    out = []
    for chain in follow(edges):
        if len(chain) < shortest:
            continue
        for k, part in split_by_ink(chain, ink):
            if len(part) > 2:
                name = mask is not None and np.mean([mask[p] for p in part]) > .6
                out.append((k, name, np.mean([p[1] for p in part]) / img.shape[1], path(part, tolerance)))
    return edges, out


def svg(parts, size, theme, title, thin, thick, steps=14, seconds=2.2):
    """Edges appear left to right; without animation support or with reduced motion they are simply there."""
    groups = {}
    for ink, name, order, d in parts:
        groups.setdefault((min(int(order * steps), steps - 1), name, ink), []).append(d)
    css = "".join(f".k{i}{{stroke:{c}}}" for i, c in enumerate(INKS[theme]))
    css += f"path{{fill:none;stroke-width:{thin};stroke-linecap:round;stroke-linejoin:round}}.n{{stroke-width:{thick}}}"
    css += "@media (prefers-reduced-motion:no-preference){path{stroke-dasharray:1 1;animation:d 1.5s cubic-bezier(.16,1,.3,1) backwards}" \
           "@keyframes d{from{stroke-dashoffset:1}to{stroke-dashoffset:0}}"
    css += "".join(f".s{i}{{animation-delay:{i / steps * seconds:.2f}s}}" for i in range(steps)) + "}"
    body = "".join(f'<path class="k{i}{" n" if n else ""} s{s}" pathLength="1" d="{d}"/>'
                   for (s, n, i), ds in sorted(groups.items()) for d in ds)
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {size[0]} {size[1]}" role="img" aria-label="{title}">'
            f"<style>{css}</style>{body}</svg>")


def save(name, parts, size, title, **kw):
    for theme in INKS:
        f = ASSETS / f"{name}-{theme}.svg"
        f.write_text(svg(parts, size, theme, title, **kw), encoding="utf-8")
        print(f.name, f.stat().st_size // 1024, "KB", len(parts), "paths")


if __name__ == "__main__":
    ASSETS.mkdir(exist_ok=True)
    size = (2400, 1180)
    render = scene.name_on_the_first_rank(size)
    edges, parts = drawing(render, 1.4, 14, 40, 14, .9, scene.name_mask(size))
    cv2.imwrite("scene.png", render)
    cv2.imwrite("edges.png", 255 - edges)
    save("board", parts, size, "Line drawing of a chessboard. The eight letters AHMETEFE stand on the first rank, facing a full set of chess pieces.", thin=2.6, thick=6.5)

    for piece in ("rook", "king", "bishop", "knight", "pawn"):
        size = (300, 600)
        _, parts = drawing(scene.single_piece(piece, size), 1.4, 10, 30, 10, .6)
        save(piece, parts, size, piece, thin=5, thick=5, steps=4, seconds=.5)
