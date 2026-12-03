"""Wide visual domain randomization on top of the real-cell look (shared by the real-cell tasks).

About half of the DR episodes (group 'wide', draw wide.on) get, in addition to the realistic draws:
  * stronger lighting / camera-image variation: deviations of the realistic draws from their nominal are amplified;
  * far-field clutter beyond the window (boxes, cylinders, person-like capsules, random colours), visual only;
  * clutter at the cell edges (desk plate on the left, right of the mat), visual only;
  * optional small distractors on the mat corners, away from the task path, visual only (low probability);
  * mat stains / marks and a tint + brightness change of the far-field photo;
  * a random coloured label on a task object (body names given by the task);
  * camera motion blur (in visual_dr.augment).
Everything added is visual only (contype/conaffinity 0, group 1, no mass): physics and the privileged code are unchanged.
All choices are deterministic per seed and logged in log['wide'].
"""
import os
import colorsys
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
import cv2

AMPLIFY = 1.7


def _fmt(a):
    return ' '.join(format(float(x), '.6g') for x in np.asarray(a).ravel())


def _rgb(r, sat=(0.0, 0.9), val=(0.15, 0.95)):
    return np.array(colorsys.hsv_to_rgb(r.uniform(0, 1), r.uniform(*sat), r.uniform(*val)))


def widen(values, nominal, keys, factor=AMPLIFY):
    """Amplify the deviation of each drawn value from its nominal (numbers only)."""
    out = dict(values)
    for k in keys:
        if k in values and k in nominal and isinstance(values[k], (int, float)) and not isinstance(values[k], bool):
            out[k] = nominal[k] + (values[k] - nominal[k]) * factor
    return out


def widen_image(v, factor=AMPLIFY):
    """Camera image effects: amplify the deviation from identity of exposure, white balance, contrast, saturation,
    gamma, hue and vignette."""
    o = dict(v)
    for k, ident in (('exposure', 1.), ('contrast', 1.), ('saturation', 1.), ('gamma', 1.), ('hue_deg', 0.), ('vignette', 0.)):
        if k in o:
            o[k] = ident + (o[k] - ident) * factor
    if 'white_balance_rgb' in o:
        o['white_balance_rgb'] = list(1 + (np.asarray(o['white_balance_rgb']) - 1) * factor)
    o['vignette'] = float(np.clip(o.get('vignette', 0.), 0, .6))
    o['gamma'] = float(np.clip(o.get('gamma', 1.), .6, 1.6))
    return o


def apply(xml, assets, folder, seed, label_bodies=(), mat_texture='kbs_tex_mat', backdrop_texture='backdrop_tex'):
    r = np.random.default_rng([int(seed), 0x51DE])
    log = {'far_clutter': 0, 'edge_clutter': 0, 'mat_distractors': 0, 'stains': 0, 'label': None}
    table = xml.find('.//body[@name="table"]')
    world = xml.find('worldbody')
    parent = table if table is not None else world

    def vis(name, kind, pos, size, rgba, quat=None, where=None):
        el = ET.SubElement(where if where is not None else parent, 'geom', name=name, type=kind, pos=_fmt(pos),
                           size=_fmt(size), rgba=_fmt(np.r_[rgba, 1]), contype='0', conaffinity='0', group='1', mass='0')
        if quat is not None:
            el.set('quat', _fmt(quat))
        return el

    # far-field clutter (beyond the glass, table frame x 1.0-2.8 m)
    n = int(r.integers(2, 11))
    for i in range(n):
        x, y = r.uniform(1.0, 2.8), r.uniform(-2.2, 1.4)
        kind = r.choice(['box', 'cylinder', 'person'])
        if kind == 'box':
            s = r.uniform(.08, .45, 3)
            vis(f'wide_far_{i}', 'box', [x, y, -.6 + s[2]], s, _rgb(r))
        elif kind == 'cylinder':
            rad, h = r.uniform(.05, .25), r.uniform(.2, .8)
            vis(f'wide_far_{i}', 'cylinder', [x, y, -.6 + h], [rad, h], _rgb(r))
        else:
            vis(f'wide_far_{i}', 'capsule', [x, y, .1], [.18, .6], _rgb(r, (0, .6), (.1, .7)))
            vis(f'wide_far_{i}_head', 'sphere', [x, y, .95], [.11], _rgb(r, (.1, .5), (.3, .8)))
    log['far_clutter'] = n

    # clutter at the cell edges: desk plate on the left (y .25-.8) and right of the mat (y -1.25 .. -1.1)
    n = int(r.integers(0, 5))
    for i in range(n):
        if r.uniform() < .6:
            x, y, z0 = r.uniform(-.25, .6), r.uniform(.25, .8), -.07
        else:
            x, y, z0 = r.uniform(.1, .6), r.uniform(-1.25, -1.12), 0.
        if r.uniform() < .5:
            s = r.uniform(.02, .09, 3)
            vis(f'wide_edge_{i}', 'box', [x, y, z0 + s[2]], s, _rgb(r))
        else:
            rad, h = r.uniform(.015, .04), r.uniform(.04, .12)
            vis(f'wide_edge_{i}', 'cylinder', [x, y, z0 + h], [rad, h], _rgb(r))
    log['edge_clutter'] = n

    # small distractors on the mat corners (low probability), away from the task path
    if r.uniform() < .3:
        n = int(r.integers(1, 3))
        for i in range(n):
            x, y = (r.uniform(.45, .6), r.uniform(-.02, .07)) if r.uniform() < .5 else (r.uniform(.08, .2), r.uniform(-1.0, -.9))
            if r.uniform() < .5:
                s = r.uniform(.012, .03, 3)
                vis(f'wide_mat_{i}', 'box', [x, y, s[2]], s, _rgb(r))
            else:
                rad, h = r.uniform(.01, .025), r.uniform(.01, .04)
                vis(f'wide_mat_{i}', 'cylinder', [x, y, h], [rad, h], _rgb(r))
        log['mat_distractors'] = n

    # textures: mat stains, far-field photo tint/brightness
    for tex in assets.findall('texture'):
        name, f = tex.get('name'), tex.get('file')
        if not f or name not in (mat_texture, backdrop_texture):
            continue
        path = (Path(folder) / f).resolve()
        im = cv2.imread(str(path))
        if im is None:
            continue
        im = im.astype(np.float32)
        if name == mat_texture:
            k = int(r.integers(0, 7))
            h, w = im.shape[:2]
            for _ in range(k):
                c = (int(r.uniform(0, w)), int(r.uniform(0, h)))
                ax = (int(r.uniform(.003, .02) * w), int(r.uniform(.003, .03) * h))
                col = _rgb(r, (0, .6), (.2, .8))[::-1] * 255
                over = im.copy()
                cv2.ellipse(over, c, ax, float(r.uniform(0, 180)), 0, 360, col.tolist(), -1)
                a = r.uniform(.15, .5)
                im = im * (1 - a) + over * a
            log['stains'] = k
        else:
            temp = r.uniform(-.25, .25)
            gain = np.array([1 - temp, 1., 1 + temp]) * r.uniform(.6, 1.35)   # BGR
            im = im * gain
            log['backdrop_tint'] = [float(temp), float(gain.mean())]
        out = Path(folder) / f'{name}_wide.png'
        cv2.imwrite(str(out), np.uint8(np.clip(im, 0, 255)))
        tex.set('file', out.name)

    # a coloured label/print on one task object
    if label_bodies and r.uniform() < .6:
        b = xml.find(f'.//body[@name="{label_bodies[int(r.integers(0, len(label_bodies)))]}"]')
        if b is not None:
            geoms = [g for g in b.iter('geom') if g.get('type') == 'box' and g.get('size')]
            if geoms:
                g = geoms[int(np.argmax([np.prod(np.array(x.get('size').split(), float)) for x in geoms]))]
                p = np.array(g.get('pos', '0 0 0').split(), float)
                s = np.array(g.get('size').split(), float)
                ax = int(np.argmin(s))
                off = np.zeros(3)
                off[ax] = s[ax] + .0004
                ls = s * r.uniform(.25, .6, 3)
                ls[ax] = .0003
                vis('wide_label', 'box', p - off, ls, _rgb(r, (.3, .9), (.3, .9)), where=b)
                log['label'] = b.get('name')
    log['motion_blur_px'] = float(r.uniform(0, 4)) if r.uniform() < .4 else 0.
    log['motion_blur_deg'] = float(r.uniform(0, 180))
    return log
