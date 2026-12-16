"""Compose view.png and texture.png from render_compare.py output and the human crops.
Run with an interpreter that has cv2: python figures.py <renders.npz> <human_crops.npz>"""
import sys
from pathlib import Path
import numpy as np, cv2

HERE = Path(__file__).resolve().parent
r = np.load(sys.argv[1]); crops = np.load(sys.argv[2])['crops']
K = [0, 120, 240]
human = [crops[k, 0] for k in K]                   # clean crop, RGB


def label(im, text):
    im = cv2.copyMakeBorder(np.ascontiguousarray(im[:, :, ::-1]), 26, 0, 0, 0, cv2.BORDER_CONSTANT, value=(250, 250, 250))
    cv2.putText(im, text, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, .45, (20, 20, 20), 1, cv2.LINE_AA)
    return im


def sheet(cols, names, path):
    rows = []
    for i, k in enumerate(K):
        cells = [label(c[i], f'k={k}  {n}') for c, n in zip(cols, names)]
        rows.append(np.hstack([np.pad(c, ((0, 4), (0, 4), (0, 0)), constant_values=255) for c in cells]))
    cv2.imwrite(str(path), np.vstack(rows))


sheet([human, r['t0_plain'], r['t0_tex'], r['rgb_tex']],
      ['human cam cc4365b8', 'sim T0 now (no tex)', 'sim T0 + texture', 'robot D435 RGB + tex'], HERE/'view.png')
sheet([human, r['human_tex'], r['human_plain']],
      ['human crop (real)', 'render @ human cam + tex', 'render @ human cam, old'], HERE/'texture.png')
sym = [np.vstack([r[f'sym_robot_rgb_{t}_{n}'][0] for n in ['id', 'x180', 'y180', 'z180']]) for t in (0, 1)]
im = np.hstack([label(sym[0], 'no texture'), label(sym[1], 'texture')])
cv2.putText(im, 'rows: pose, +180x, +180y, +180z (robot RGB cam, k=120)', (6, im.shape[0]-8), cv2.FONT_HERSHEY_SIMPLEX, .4, (255, 255, 255), 1)
cv2.imwrite(str(HERE/'symmetry.png'), im)
print('written')
