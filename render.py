"""Procedural renderer of fruit-tree flower images at five phenological stages for six crops.

Each image shows one focal flower near the centre, possibly with neighbouring flowers of other
stages, leaves, branches and sky, under random scale, viewpoint, lighting, blur and occlusion.
The stage label is floor(t) of a continuous phenological clock t in [0, 5), and appearance
parameters vary continuously with t, so images near stage boundaries are genuinely ambiguous.
"""
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageEnhance

STAGES = ['bud', 'balloon', 'open', 'ageing', 'petal fall']

# crop morphology (colours as RGB 0-255)
CROPS = {
    'apple':     dict(n_pet=5, petal=(250, 246, 244), tint=(226, 120, 150), anther=(236, 200, 60), old_anther=(150, 110, 50),
                      size=1.0, notch=0.0, round=0.85, stamens=20, bg='leaf', sepal=(90, 120, 50), center=(200, 210, 90)),
    'pear':      dict(n_pet=5, petal=(252, 252, 250), tint=(245, 240, 230), anther=(150, 30, 60), old_anther=(60, 30, 30),
                      size=0.9, notch=0.0, round=1.0, stamens=22, bg='leaf', sepal=(80, 110, 50), center=(170, 190, 90)),
    'cherry':    dict(n_pet=5, petal=(252, 250, 250), tint=(250, 240, 240), anther=(240, 210, 70), old_anther=(140, 110, 60),
                      size=0.75, notch=0.35, round=0.9, stamens=30, bg='branch', sepal=(120, 90, 60), center=(210, 200, 100)),
    'almond':    dict(n_pet=5, petal=(250, 225, 232), tint=(235, 150, 175), anther=(236, 190, 70), old_anther=(130, 90, 60),
                      size=0.95, notch=0.25, round=0.8, stamens=26, bg='sky', sepal=(140, 80, 70), center=(190, 70, 90)),
    'peach':     dict(n_pet=5, petal=(238, 140, 170), tint=(200, 60, 100), anther=(230, 170, 70), old_anther=(120, 70, 50),
                      size=0.9, notch=0.0, round=0.7, stamens=28, bg='branch', sepal=(120, 60, 60), center=(170, 50, 80)),
    'kiwifruit': dict(n_pet=6, petal=(246, 240, 214), tint=(236, 226, 190), anther=(60, 40, 30), old_anther=(40, 30, 25),
                      size=1.25, notch=0.0, round=1.0, stamens=60, bg='leaf', sepal=(120, 90, 50), center=(245, 245, 235)),
}


def _mix(a, b, w):
    return tuple(int(round((1 - w) * x + w * y)) for x, y in zip(a, b))


def _jit(c, rng, s=10):
    return tuple(int(np.clip(x + rng.normal(0, s), 0, 255)) for x in c)


def background(d, W, kind, rng):
    if kind == 'sky' or (kind == 'branch' and rng.random() < 0.5):
        top = _jit((150, 190, 235), rng, 15); bot = _jit((215, 230, 245), rng, 10)
        for y in range(W):
            d.line([(0, y), (W, y)], fill=_mix(top, bot, y / W))
    else:
        d.rectangle([0, 0, W, W], fill=_jit((60, 95, 45), rng, 15))
    n_leaf = {'leaf': 28, 'branch': 8, 'sky': 3}[kind]
    for _ in range(int(rng.integers(n_leaf // 2, n_leaf + 1))):
        cx, cy = rng.uniform(0, W, 2); L = rng.uniform(0.08, 0.25) * W; ang = rng.uniform(0, np.pi)
        col = _jit((70 + rng.integers(0, 40), 120 + rng.integers(0, 50), 50), rng, 12)
        _leaf(d, cx, cy, L, ang, col)
    for _ in range(int(rng.integers(1, 4))):
        x0, y0 = rng.uniform(0, W, 2); ang = rng.uniform(0, np.pi); L = rng.uniform(0.4, 1.2) * W
        d.line([(x0, y0), (x0 + L * np.cos(ang), y0 + L * np.sin(ang))], fill=_jit((95, 70, 50), rng, 10), width=int(rng.uniform(0.012, 0.04) * W))


def _leaf(d, cx, cy, L, ang, col):
    t = np.linspace(0, np.pi, 14)
    pts = [(cx + L * np.cos(ang) * np.cos(u) - 0.35 * L * np.sin(u) * np.sin(ang) * s,
            cy + L * np.sin(ang) * np.cos(u) + 0.35 * L * np.sin(u) * np.cos(ang) * s) for s in (1, -1) for u in (t if s == 1 else t[::-1])]
    d.polygon(pts, fill=col)


def flower(d, cx, cy, R, t, crop, rng, squash=1.0, rot=0.0, focal=True):
    """Draw one flower of radius R at phenological time t (0..5)."""
    c = CROPS[crop]; n = c['n_pet']; R = R * c['size']
    rot0 = rot
    def P(x, y):   # rotate and squash (viewing angle)
        xr = x * np.cos(rot0) - y * np.sin(rot0); yr = x * np.sin(rot0) + y * np.cos(rot0)
        return (cx + xr, cy + yr * squash)
    sep = _jit(c['sepal'], rng, 8)
    if t < 2.0:                                        # bud and balloon: closed petals
        u = t / 2.0                                    # 0 tight bud -> 1 full balloon
        rb = R * (0.3 + 0.32 * u ** 1.2)
        petal_col = _mix(_mix(c['tint'], c['petal'], 0.25 + 0.5 * u), sep, max(0.0, 0.7 - 1.2 * u))
        for k in range(5):                             # sepals
            a = 2 * np.pi * k / 5
            tip = P(rb * 1.15 * np.cos(a), rb * 1.15 * np.sin(a))
            l = P(rb * 0.5 * np.cos(a + 0.5), rb * 0.5 * np.sin(a + 0.5)); r_ = P(rb * 0.5 * np.cos(a - 0.5), rb * 0.5 * np.sin(a - 0.5))
            d.polygon([P(0, 0), l, tip, r_], fill=sep)
        pts = [P(rb * np.cos(a) * (1 + 0.06 * np.cos(n * a)), rb * 0.95 * np.sin(a)) for a in np.linspace(0, 2 * np.pi, 40)]
        d.polygon(pts, fill=_jit(petal_col, rng, 6))
        for k in range(n):                             # petal seams
            a = 2 * np.pi * k / n + 0.3
            d.line([P(0, 0), P(rb * np.cos(a), rb * np.sin(a))], fill=_mix(petal_col, (120, 100, 90), 0.25), width=max(1, int(R * 0.02)))
        return
    # open, ageing and petal fall
    u = min(t - 2.0, 3.0)                              # 0 just open -> 3 end
    open_frac = min(1.0, 0.55 + 0.9 * u)               # petals unfold quickly
    fade = np.clip((u - 1.0) / 1.0, 0, 1)              # ageing: browning
    drop = np.clip((u - 1.6) / 1.0, 0, 1)              # fraction of petals shed
    pet_col = _mix(c['petal'], (196, 170, 140), 0.55 * fade)
    plen = R * (0.55 + 0.45 * open_frac)
    pw = R * 0.42 * c['round']
    keep = rng.random(n) > drop
    if t >= 4.0: keep &= rng.random(n) < 0.15
    for k in range(n):
        if not keep[k]: continue
        a = 2 * np.pi * k / n + rng.normal(0, 0.05)
        pts = []
        for v in np.linspace(0, np.pi, 18):
            rr = plen * np.sin(v) ** 0.6
            ww = pw * np.sin(v) * (1 - c['notch'] * np.exp(-((v - np.pi / 2) / 0.15) ** 2))
            x = plen * (1 - np.cos(v)) / 2 * open_frac + R * 0.08
            pts.append((x, ww))
        pts = pts + [(x, -y) for x, y in pts[::-1]]
        pts = [P(x * np.cos(a) - y * np.sin(a), x * np.sin(a) + y * np.cos(a)) for x, y in pts]
        d.polygon(pts, fill=_jit(pet_col, rng, 5), outline=_mix(pet_col, (150, 130, 120), 0.3 + 0.4 * fade))
        if fade > 0.3:                                   # brown edges
            d.line(pts[len(pts) // 2 - 3: len(pts) // 2 + 3], fill=_mix(pet_col, (140, 100, 60), fade), width=max(1, int(R * 0.03)))
    # centre (receptacle / hypanthium)
    rc = R * (0.16 + 0.04 * (t >= 4))
    cen = _mix(c['center'], (120, 130, 60), 0.6 * fade)
    d.ellipse([cx - rc, cy - rc * squash, cx + rc, cy + rc * squash], fill=_jit(cen, rng, 6))
    # stamens: fresh -> shed
    ant = _mix(c['anther'], c['old_anther'], np.clip((u - 0.7) / 1.0, 0, 1))
    n_st = int(c['stamens'] * (1 - 0.6 * np.clip((u - 1.8) / 1.2, 0, 1)))
    rs = R * 0.36 * (1.0 - 0.3 * fade)
    for k in range(n_st):
        a = 2 * np.pi * k / max(n_st, 1) + rng.normal(0, 0.08); rr = rs * rng.uniform(0.6, 1.0)
        p0 = P(rc * 0.6 * np.cos(a), rc * 0.6 * np.sin(a)); p1 = P(rr * np.cos(a), rr * np.sin(a))
        d.line([p0, p1], fill=_mix((235, 235, 200), (150, 140, 90), fade), width=max(1, int(R * 0.012)))
        e = R * 0.035
        d.ellipse([p1[0] - e, p1[1] - e, p1[0] + e, p1[1] + e], fill=_jit(ant, rng, 8))
    # stigma: fresh green-yellow, browns when ageing
    sg = _mix((200, 220, 110), (110, 80, 50), np.clip((u - 0.9) / 1.0, 0, 1))
    e = R * 0.06
    d.ellipse([cx - e, cy - e * squash, cx + e, cy + e * squash], fill=sg)
    if t >= 4.0:                                       # reflexed sepals and swelling ovary
        sep2 = _mix(sep, (110, 140, 60), 0.5)
        for k in range(5):
            a = 2 * np.pi * k / 5 + 0.4
            tip = P(R * 0.42 * np.cos(a), R * 0.42 * np.sin(a))
            l = P(R * 0.15 * np.cos(a + 0.45), R * 0.15 * np.sin(a + 0.45)); r_ = P(R * 0.15 * np.cos(a - 0.45), R * 0.15 * np.sin(a - 0.45))
            d.polygon([l, tip, r_], fill=_jit(sep2, rng, 8))
        e = R * 0.15 * (1 + 0.5 * (t - 4.0))
        d.ellipse([cx - e, cy - e * squash, cx + e, cy + e * squash], fill=_jit((110, 150, 60), rng, 8), outline=(80, 100, 50))
        for k in range(8):
            a = 2 * np.pi * k / 8 + rng.normal(0, 0.2)
            d.line([(cx, cy), (cx + e * 1.3 * np.cos(a), cy + e * 1.3 * np.sin(a) * squash)], fill=(110, 80, 50), width=max(1, int(R * 0.015)))


def render(crop, t, seed, W=224, shift=None):
    """Render one image of `crop` whose focal flower is at phenological time t."""
    rng = np.random.default_rng(seed)
    S = 2 * W
    img = Image.new('RGB', (S, S)); d = ImageDraw.Draw(img)
    background(d, S, CROPS[crop]['bg'], rng)
    # neighbouring flowers of the same cluster at nearby times
    for _ in range(int(rng.integers(0, 4))):
        ang = rng.uniform(0, 2 * np.pi); dist = rng.uniform(0.32, 0.5) * S
        tn = float(np.clip(t + rng.normal(0, 0.9), 0, 4.99))
        flower(d, S / 2 + dist * np.cos(ang), S / 2 + dist * np.sin(ang), rng.uniform(0.12, 0.2) * S, tn, crop, rng,
               squash=rng.uniform(0.6, 1.0), rot=rng.uniform(0, 2 * np.pi), focal=False)
    scale = rng.uniform(0.75, 1.2) if shift != 'scale' else rng.uniform(0.45, 0.65)
    flower(d, S / 2 + rng.normal(0, 0.03 * S), S / 2 + rng.normal(0, 0.03 * S), 0.34 * S * scale, t, crop, rng,
           squash=rng.uniform(0.55, 1.0), rot=rng.uniform(0, 2 * np.pi))
    # occluding leaves in front
    for _ in range(int(rng.poisson(0.5 if shift != 'occlusion' else 2.0))):
        cx, cy = rng.uniform(0.15, 0.85, 2) * S
        _leaf(d, cx, cy, rng.uniform(0.1, 0.2) * S, rng.uniform(0, np.pi), _jit((70, 120, 50), rng, 15))
    img = img.resize((W, W), Image.LANCZOS)
    # photometric nuisance
    br = rng.uniform(0.75, 1.2) if shift != 'dark' else rng.uniform(0.35, 0.55)
    img = ImageEnhance.Brightness(img).enhance(br)
    img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.8, 1.15))
    img = ImageEnhance.Color(img).enhance(rng.uniform(0.8, 1.2))
    a = np.asarray(img).astype(float)
    a *= np.array([rng.uniform(0.92, 1.08), 1.0, rng.uniform(0.92, 1.08)])     # white balance
    img = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    blur = rng.uniform(0, 1.2) if shift != 'blur' else rng.uniform(2.0, 3.0)
    if blur > 0.2: img = img.filter(ImageFilter.GaussianBlur(blur))
    a = np.asarray(img).astype(float) + rng.normal(0, 3, (W, W, 3))
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


# realistic stage frequencies during a bloom survey and continuous time sampling
STAGE_P = np.array([0.15, 0.17, 0.33, 0.20, 0.15])


def sample_times(n, rng):
    s = rng.choice(5, n, p=STAGE_P)
    return s + rng.uniform(0, 1, n)


if __name__ == '__main__':
    rows = []
    for c in CROPS:
        row = [render(c, s + 0.5, 100 + i) for i, s in enumerate(range(5))]
        rows.append(row)
    W = 224; G = Image.new('RGB', (5 * W, 6 * W), 'white')
    for i, r in enumerate(rows):
        for j, im in enumerate(r): G.paste(im, (j * W, i * W))
    G.save('grid.png')
