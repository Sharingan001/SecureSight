"""Make a fake from ONE real face: change a copy slightly, paste its face area back over the original.
The network then learns the traces of pasting, which every face swap has. Written from the published idea, no third-party code."""
import cv2
import numpy as np

# Face outline in the crop made by app/pipeline/align.py: brow line, temples, cheeks, jaw, chin.
HULL = (np.array([[.22, .30], [.36, .22], [.5, .20], [.64, .22], [.78, .30], [.85, .48], [.83, .68], [.74, .86], [.60, .97], [.5, .99], [.40, .97], [.26, .86], [.17, .68], [.15, .48]], np.float32) + .15) / 1.3


def _jpeg(x, q): return cv2.imdecode(cv2.imencode(".jpg", x, [cv2.IMWRITE_JPEG_QUALITY, int(q)])[1], 1)


def _down(x, f):
    h, w = x.shape[:2]
    return cv2.resize(cv2.resize(x, (max(8, int(w * f)), max(8, int(h * f))), interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_CUBIC)


def _change(x, r):
    """The small differences between two photos of a face: colour, light, sharpness."""
    y = x.astype(np.float32)
    if r.random() < .7: y += r.uniform(-18, 18, 3)
    if r.random() < .7: y = (y - y.mean()) * r.uniform(.85, 1.15) + y.mean() + r.uniform(-15, 15)
    y = np.clip(y, 0, 255).astype(np.uint8)
    if r.random() < .4:
        h = cv2.cvtColor(y, cv2.COLOR_BGR2HSV).astype(np.float32); h[..., 0] = (h[..., 0] + r.uniform(-6, 6)) % 180; h[..., 1] *= r.uniform(.75, 1.25)
        y = cv2.cvtColor(np.clip(h, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)
    k = r.random()
    if k < .5: y = _down(y, r.uniform(.3, .9))  # swap tools often paste a low-resolution face
    elif k < .7: b = cv2.GaussianBlur(y, (0, 0), 1.5); y = cv2.addWeighted(y, 1.6, b, -.6, 0)
    return y


def _mask(n, r):
    pts = HULL + r.normal(0, .012, HULL.shape)
    c = pts.mean(0); pts = (pts - c) * r.uniform(.82, 1.08, 2) + c + r.normal(0, .012, 2)
    if r.random() < .25: pts[:, 1] = np.maximum(pts[:, 1], (r.uniform(.42, .6) + .15) / 1.3)  # only the lower face
    elif r.random() < .12: pts[:, 1] = np.minimum(pts[:, 1], (r.uniform(.55, .75) + .15) / 1.3)  # only the upper face
    m = np.zeros((n, n), np.float32); cv2.fillPoly(m, [(pts * n).astype(np.int32)], 1.)
    g = cv2.resize(r.normal(0, 1, (5, 5, 2)).astype(np.float32), (n, n), interpolation=cv2.INTER_CUBIC) * n * .012  # uneven edge
    yy, xx = np.mgrid[:n, :n].astype(np.float32); m = cv2.remap(m, xx + g[..., 0], yy + g[..., 1], cv2.INTER_LINEAR)
    m = cv2.GaussianBlur(m, (0, 0), n * r.uniform(.004, .05))
    if r.random() < .5: m = np.clip(cv2.GaussianBlur((m > .9).astype(np.float32), (0, 0), n * r.uniform(.004, .03)), 0, 1)
    return (m * r.choice([.4, .6, .8, 1, 1, 1]))[..., None]


def fake(x, r):
    n = x.shape[0]; a, b = (_change(x, r), x) if r.random() < .5 else (x, _change(x, r))
    s = r.uniform(.96, 1.04, 2); t = r.uniform(-.025, .025, 2) * n
    a = cv2.warpAffine(a, np.float32([[s[0], 0, t[0] + n * (1 - s[0]) / 2], [0, s[1], t[1] + n * (1 - s[1]) / 2]]), (n, n), borderMode=cv2.BORDER_REFLECT)
    m = _mask(n, r)
    y = np.clip(a * m + b * (1 - m), 0, 255).astype(np.uint8)
    return np.where(x.max(-1, keepdims=True) <= 6, x, y)  # corners outside the photo stay black, or they would give the fake away


def common(imgs, r):
    """What happens to any photo afterwards. The same treatment for the real and the fake one, so it gives nothing away."""
    ops = []
    if r.random() < .5: ops.append(lambda x: x[:, ::-1].copy())
    if r.random() < .3: c, l = r.uniform(.8, 1.2), r.uniform(-25, 25); ops.append(lambda x: np.clip(x * c + l, 0, 255).astype(np.uint8))
    if r.random() < .5: tint = r.uniform(-18, 18, 3); ops.append(lambda x: np.where(x.max(-1, keepdims=True) <= 6, x, np.clip(x + tint, 0, 255).astype(np.uint8)))  # else "tinted" would mean "fake"
    if r.random() < .1: ops.append(lambda x: cv2.cvtColor(cv2.cvtColor(x, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR))
    if r.random() < .4: f = r.uniform(.35, .95); ops.append(lambda x: _down(x, f))
    if r.random() < .15: s = r.uniform(.4, 1.4); ops.append(lambda x: cv2.GaussianBlur(x, (0, 0), s))
    if r.random() < .15: seed, s2 = int(r.integers(1 << 30)), r.uniform(2, 8); ops.append(lambda x: np.clip(x + np.random.default_rng(seed).normal(0, s2, x.shape), 0, 255).astype(np.uint8))
    if r.random() < .6: q = r.integers(45, 100); ops.append(lambda x: _jpeg(x, q))
    if r.random() < .3: j = r.uniform(0, .05, 4); ops.append(lambda x: x[int(j[0] * len(x)):len(x) - int(j[1] * len(x)), int(j[2] * len(x)):len(x) - int(j[3] * len(x))])
    for o in ops: imgs = [o(x) for x in imgs]
    return imgs
