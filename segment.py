"""Hairline-preserving binarization, connected-component grouping, structural primitives, and DP splitting."""
from dataclasses import dataclass, field
import cv2
import numpy as np
from glyph import feature


@dataclass
class Atom:
    x: int
    y: int
    w: int
    h: int
    mask: np.ndarray
    kind: str = "SYM"  # SYM, FRAC_BAR, SQRT, OVERLINE, UNDERLINE, COMPOUND, ACCENTED
    token: str = ""
    score: float = 0.0
    n_cc: int = 1
    scores_vec: np.ndarray = field(default=None, repr=False)
    children: list = field(default_factory=list, repr=False)
    extra: list = field(default_factory=list, repr=False)
    axis_y: float = None

    @property
    def x1(self): return self.x + self.w
    @property
    def y1(self): return self.y + self.h
    @property
    def cx(self): return self.x + 0.5 * self.w
    @property
    def cy(self): return self.y + 0.5 * self.h


def preprocess(gray):
    """Convert grayscale formula crop into a hairline-preserving binary foreground mask."""
    if gray is None or gray.size == 0:
        return np.zeros((1, 1), dtype=np.uint8), 1.0
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    border = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
    src = 255 - gray if np.median(border) < 115 else gray.copy()
    if int(np.ptp(src)) < 12:
        return np.zeros_like(src, dtype=np.uint8), 1.0

    bg_val, fg_val = float(np.percentile(src, 88)), float(np.percentile(src, 3))
    contrast = max(12.0, bg_val - fg_val)
    rx, ry, rw, rh = cv2.boundingRect((src < bg_val - 0.16 * contrast).astype(np.uint8))
    if rw > 0 and rh > 0:
        src = src[max(0, ry - 4):min(src.shape[0], ry + rh + 4), max(0, rx - 4):min(src.shape[1], rx + rw + 4)]
    else:
        rh = src.shape[0]

    scale = min(2.2, max(1.3, 54.0 / max(8, rh))) if rh < 48 else 1.0
    if scale != 1.0:
        src = cv2.resize(src, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    bg_px = src[src >= bg_val - 0.10 * contrast]
    bg_std = float(np.std(bg_px)) if bg_px.size > 10 else 0.0
    H, W = src.shape
    if bg_std > 7.5 and min(H, W) > 20:
        k = max(31, min(95, (min(H, W) // 2) | 1))
        diff = cv2.subtract(cv2.GaussianBlur(src, (k, k), 0), src)
        return (diff >= max(14.0, 0.20 * float(np.percentile(diff, 99)))).astype(np.uint8), scale
    return (src < bg_val - 0.20 * contrast).astype(np.uint8), scale


def _merge_boxes(atoms):
    x0, y0 = min(a.x for a in atoms), min(a.y for a in atoms)
    x1, y1 = max(a.x1 for a in atoms), max(a.y1 for a in atoms)
    canvas = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
    for a in atoms:
        canvas[a.y - y0:a.y1 - y0, a.x - x0:a.x1 - x0] |= a.mask
    return Atom(x0, y0, x1 - x0, y1 - y0, canvas, n_cc=sum(a.n_cc for a in atoms))


def _reattach_broken_serifs(raw, em):
    if len(raw) < 2:
        return raw
    lim = max(4, round(0.24 * em))
    raw = sorted(raw, key=lambda a: a.w * a.h, reverse=True)
    absorbed = [False] * len(raw)
    for j in range(len(raw) - 1, 0, -1):
        f = raw[j]
        if f.w > lim or f.h > lim or f.w * f.h > max(12, 0.045 * em * em):
            continue
        for i in range(j):
            h = raw[i]
            if absorbed[i] or h.w * h.h < 4 * f.w * f.h or h.h < 0.32 * em:
                continue
            if (f.y1 > h.y + 1 and f.y < h.y1 + 1 and f.x < h.x1
                    and f.x1 >= h.x - 1 and f.x <= h.x1 - 1 and f.y1 >= h.y + 2 and f.y <= h.y1):
                m = _merge_boxes([h, f])
                m.n_cc = h.n_cc
                raw[i], absorbed[j] = m, True
                break
    return [raw[i] for i in range(len(raw)) if not absorbed[i]]


def _is_sqrt_mask(a, all_ccs, em):
    if a.w < max(8, 0.52 * em) or a.h < max(9, 0.50 * em) or float(a.mask.mean()) > 0.40:
        return False, [], []
    x_min = a.x + max(3, round(0.18 * min(a.w, 1.4 * em)))
    x_max = a.x1 + max(3, round(0.10 * em))
    cands = [c for c in all_ccs if c is not a and x_min <= c.x and c.x1 <= x_max
             and c.y >= a.y + 1 and c.cy <= a.y1 + 0.06 * a.h and c.y1 <= a.y1 + max(4, round(0.24 * a.h))]
    if not cands:
        return False, [], []
    rx0, rx1 = max(0, min(c.x for c in cands) - a.x), min(a.w, max(c.x1 for c in cands) - a.x)
    if rx1 - rx0 < 3:
        return False, [], []
    top_h = max(3, min(a.h, round(0.22 * a.h)))
    roof = a.mask[:top_h, rx0:rx1]
    r_thick = float(roof.sum(axis=0).mean())
    if roof.any(axis=0).mean() < 0.82 or r_thick > max(4.5, 0.20 * a.h):
        return False, [], []
    cav = a.mask[top_h + 2:, min(a.w - 1, rx0 + 2):rx1]
    if cav.size > 0 and cav.mean() > 0.045:
        return False, [], []
    tl = a.mask[:max(2, round(0.32 * a.h)), :max(2, round(0.32 * max(6, rx0)))]
    if a.mask[int(0.45 * a.h):, :max(3, rx0 + 2)].sum() < 5 or tl.mean() > 0.10:
        return False, [], []
    roof_y = a.y + int(np.argmax(roof.mean(axis=1))) + max(1, int(round(r_thick)))
    inside = [c for c in cands if c.cy >= roof_y - 1]
    if not inside or min(c.y for c in inside) - a.y > max(7, round(0.42 * a.h)):
        return False, [], []
    deg = [c for c in all_ccs if c is not a and c not in inside and a.x - 0.12 * em <= c.x
           and c.x1 <= a.x + rx0 + 2 and c.y1 <= a.y + 0.62 * a.h and c.h < 0.62 * a.h]
    return True, inside, deg


def _split_touching(atom, bank, em):
    m = atom.mask
    h, w = m.shape
    if atom.scores_vec is None:
        s0, _ = bank.score_intrinsic(feature(m)[None, :], np.array([w / max(1, h)], dtype=np.float32), n_ccs=[atom.n_cc])
        atom.scores_vec = s0[0]
    bid = int(atom.scores_vec.argmax())
    btok, best0 = bank.tokens[bid], float(atom.scores_vec[bid])
    atom.token, atom.score = btok, best0
    wide_syms = ("m", "w", "M", "W", "\\infty", "\\omega", "\\Omega", "\\Psi", "\\Phi", "\\mathrm{m}", "\\mathrm{w}")
    if (h < 8 or w < max(11, round(0.95 * h), round(0.80 * em)) or w > 7.5 * h or best0 >= 0.905
            or (best0 >= 0.82 and ("arrow" in btok or btok in wide_syms))):
        return [atom]

    p = m.sum(axis=0, dtype=np.int32)
    br = (m[:, :-1] & m[:, 1:]).sum(axis=0)
    val = br + 0.16 * (p[:-1] + p[1:])
    step = max(4, round(0.28 * min(h, em)))
    good = (br <= max(3, round(0.16 * h))) & (val <= 0.30 * h) & (val <= np.r_[1e6, val[:-1]]) & (val < np.r_[val[1:], 1e6])
    cand_x = []
    for idx in np.flatnonzero(good)[np.argsort(val[good])]:
        xc = int(idx) + 1
        if xc >= step and w - xc >= step and all(abs(xc - z) >= step for z in cand_x):
            cand_x.append(xc)
            if len(cand_x) >= 5:
                break
    if not cand_x:
        return [atom]

    pts = sorted([0, w] + cand_x)
    n = len(pts) - 1
    edges, feats, ratios = [], [], []
    for i in range(n):
        for j in range(i + 1, min(n + 1, i + 4)):
            l, r = pts[i], pts[j]
            sx, sy, sw, sh = cv2.boundingRect(m[:, l:r])
            if sw >= 3 and sh >= max(4, round(0.40 * h)):
                crop = m[sy:sy + sh, l + sx:l + sx + sw]
                edges.append((i, j, l + sx, sy, sw, sh, crop, 0.0 if i == 0 else 0.035 + 0.24 * float(br[l - 1]) / h))
                feats.append(feature(crop))
                ratios.append(sw / sh)
    if not edges:
        return [atom]

    sc_mat, _ = bank.score_intrinsic(np.stack(feats), np.array(ratios, dtype=np.float32), n_ccs=[1] * len(edges))
    tau, dp, prev = max(0.925, best0 + 0.030), [-1e9] * (n + 1), [None] * (n + 1)
    dp[0] = 0.0
    for k, (i, j, *_, pen) in enumerate(edges):
        v = dp[i] + float(sc_mat[k].max()) - tau - pen
        if v > dp[j]:
            dp[j], prev[j] = v, k
    if prev[n] is None or dp[n] <= 0.0:
        return [atom]
    seq, cur = [], n
    while cur > 0:
        seq.append(prev[cur])
        cur = edges[prev[cur]][0]
    if len(seq) <= 1:
        return [atom]
    out = []
    for k in reversed(seq):
        _, _, dx, dy, sw, sh, crop, _ = edges[k]
        a = Atom(atom.x + dx, atom.y + dy, sw, sh, crop, n_cc=1, scores_vec=sc_mat[k])
        b = int(sc_mat[k].argmax())
        a.token, a.score = bank.tokens[b], float(sc_mat[k, b])
        out.append(a)
    return out


def extract_atoms(mask, bank):
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    H, W = mask.shape
    raw = [Atom(int(x), int(y), int(w), int(h), (labels[y:y + h, x:x + w] == i).astype(np.uint8))
           for i, (x, y, w, h, area) in enumerate(stats[1:], 1) if not (area < 2 and H > 25 and W > 25)]
    if not raw:
        return [], 20.0
    if len(raw) > 260:
        raw = sorted(raw, key=lambda a: a.w * a.h, reverse=True)[:260]
    chs = [a.h for a in raw if 0.25 <= a.w / max(1, a.h) <= 1.65 and a.h >= 6]
    em = max(12.0, float(np.percentile(chs, 72)) / 0.66 if chs else float(np.median([a.h for a in raw])))
    return _process_atom_pool(_reattach_broken_serifs(raw, em), bank, em), em


def _peel_radicals_only(pool, bank, em):
    for cand in sorted(pool, key=lambda a: a.w * a.h, reverse=True):
        if cand.kind == "SYM":
            ok, inside, deg = _is_sqrt_mask(cand, pool, em)
            if ok:
                taken = {id(cand)} | {id(c) for c in inside} | {id(c) for c in deg}
                rest = [c for c in pool if id(c) not in taken]
                sq = Atom(cand.x, cand.y, cand.w, cand.h, cand.mask, kind="SQRT",
                          children=_process_atom_pool(inside, bank, em * 0.92),
                          extra=_process_atom_pool(deg, bank, em * 0.68) if deg else [])
                return [sq] + _peel_radicals_only(rest, bank, em)
    return pool


def _process_atom_pool(pool, bank, em):
    if not pool:
        return []
    pool = sorted(_peel_radicals_only(pool, bank, em), key=lambda a: (a.x, a.y))
    is_hbar = lambda a: a.kind == "SYM" and a.w >= max(5, 2.05 * a.h) and a.h <= max(6, 0.26 * em) and a.mask.mean() >= 0.44
    is_vbar = lambda a: a.kind == "SYM" and a.n_cc == 1 and a.h >= max(12, 4.2 * a.w, 0.72 * em) and a.w <= max(4, 0.14 * em) and a.mask.mean() >= 0.68
    ov_max = lambda a, b: (min(a.x1, b.x1) - max(a.x, b.x)) / max(1.0, max(a.w, b.w))
    used, merged = [a.kind == "SQRT" for a in pool], [a for a in pool if a.kind == "SQRT"]

    vbars = [i for i, a in enumerate(pool) if not used[i] and is_vbar(a)]
    for pv, i in enumerate(vbars):
        if used[i]: continue
        ai = pool[i]
        for j in vbars[pv + 1:]:
            aj = pool[j]
            if not used[j] and 1 <= aj.x - ai.x1 <= max(5, 0.24 * em) and abs(ai.h - aj.h) <= max(3, 0.16 * ai.h) and abs(ai.cy - aj.cy) <= max(3, 0.12 * ai.h):
                if not any(k not in (i, j) and ai.x1 <= pool[k].cx <= aj.x and min(ai.y, aj.y) <= pool[k].cy <= max(ai.y1, aj.y1) for k in range(len(pool))):
                    used[i] = used[j] = True
                    m = _merge_boxes([ai, aj]); m.token, m.score = "\\|", 0.98
                    merged.append(m); break

    hbars = [i for i, a in enumerate(pool) if not used[i] and is_hbar(a)]
    for i in hbars:
        if used[i]: continue
        ai, sibs = pool[i], [i]
        for j in hbars:
            aj = pool[j]
            if j != i and not used[j] and ov_max(ai, aj) >= 0.68 and 0 <= max(ai.y, aj.y) - min(ai.y1, aj.y1) <= max(4, 0.40 * em):
                ylo, yhi = min(ai.y1, aj.y1), max(ai.y, aj.y)
                if not any(k not in (i, j) and min(ai.x, aj.x) <= pool[k].cx <= max(ai.x1, aj.x1) and ylo - 1 <= pool[k].cy <= yhi + 1 for k in range(len(pool))):
                    sibs.append(j)
        if len(sibs) in (2, 3):
            sibs.sort(key=lambda k: pool[k].y)
            if pool[sibs[-1]].y1 - pool[sibs[0]].y <= 0.72 * em:
                for k in sibs: used[k] = True
                m = _merge_boxes([pool[k] for k in sibs]); m.token, m.score = ("\\equiv" if len(sibs) == 3 else "="), 0.99
                merged.append(m); continue
        if ai.w <= 1.15 * em:
            da = [k for k, c in enumerate(pool) if not used[k] and k != i and c.w <= 0.30 * em and c.h <= 0.30 * em and abs(c.cx - ai.cx) <= 0.25 * ai.w and 0 <= ai.y - c.y1 <= 0.36 * em]
            db = [k for k, c in enumerate(pool) if not used[k] and k != i and c.w <= 0.30 * em and c.h <= 0.30 * em and abs(c.cx - ai.cx) <= 0.25 * ai.w and 0 <= c.y - ai.y1 <= 0.36 * em]
            if len(da) == 1 and len(db) == 1 and not any(k not in (i, da[0], db[0]) and ai.x - 2 <= c.cx <= ai.x1 + 2 and c.y1 >= pool[da[0]].y - 2 and c.y <= pool[db[0]].y1 + 2 for k, c in enumerate(pool)):
                used[i] = used[da[0]] = used[db[0]] = True
                m = _merge_boxes([ai, pool[da[0]], pool[db[0]]]); m.token, m.score = "\\div", 0.98
                merged.append(m); continue
        if ai.w <= 1.18 * em:
            for k, c in enumerate(pool):
                if not used[k] and k != i and not is_hbar(c) and ov_max(ai, c) >= 0.62 and min(abs(ai.y - c.y1), abs(c.y - ai.y1)) <= max(3.5, 0.26 * em) and c.h <= 0.92 * em:
                    ab = c.cy < ai.cy
                    if not any(m_i not in (i, k) and ai.x - 1 <= pool[m_i].cx <= ai.x1 + 1 and ((0 <= pool[m_i].y - ai.y1 <= 0.95 * em) if ab else (0 <= ai.y - pool[m_i].y1 <= 0.95 * em)) for m_i in range(len(pool))):
                        cm = _merge_boxes([ai, c])
                        sc, _ = bank.score_intrinsic(feature(cm.mask)[None, :], np.array([cm.w / cm.h], dtype=np.float32), n_ccs=[2])
                        tids = [bank.tok_to_id[t] for t in ("\\leq", "\\geq", "\\simeq", "\\pm", "\\mp", "\\cong", "\\doteq", "\\subseteq", "\\supseteq", "\\preceq", "\\succeq") if t in bank.tok_to_id]
                        bt = max(tids, key=lambda tid: sc[0, tid])
                        if sc[0, bt] >= 0.89:
                            used[i] = used[k] = True
                            cm.token, cm.score, cm.scores_vec = bank.tokens[bt], float(sc[0, bt]), sc[0]
                            merged.append(cm); break

    dots = sorted([i for i, a in enumerate(pool) if not used[i] and a.w <= max(5, 0.28 * em) and a.h <= max(5, 0.28 * em) and 0.45 <= a.w / max(1, a.h) <= 2.1], key=lambda i: pool[i].x)
    kp = 0
    while kp + 2 < len(dots):
        i1, i2, i3 = dots[kp], dots[kp + 1], dots[kp + 2]
        d1, d2, d3 = pool[i1], pool[i2], pool[i3]
        g1, g2 = d2.x - d1.x1, d3.x - d2.x1
        if (not (used[i1] or used[i2] or used[i3]) and max(abs(d1.cy - d2.cy), abs(d2.cy - d3.cy)) <= max(3.0, 0.14 * em)
                and 0 < g1 <= 0.75 * em and 0 < g2 <= 0.75 * em and abs(g1 - g2) <= max(3.0, 0.24 * em)
                and not any(m_i not in (i1, i2, i3) and d1.x - 2 <= pool[m_i].cx <= d3.x1 + 2 and 0 <= pool[m_i].y - max(d1.y1, d3.y1) <= 0.42 * em for m_i in range(len(pool)))):
            used[i1] = used[i2] = used[i3] = True
            m = _merge_boxes([d1, d2, d3]); m.token, m.score = "\\ldots", 0.96
            merged.append(m); kp += 3; continue
        kp += 1

    for i, ai in enumerate(pool):
        if used[i]: continue
        if 1.4 <= ai.w / max(1, ai.h) <= 5.0 and ai.w <= 1.20 * em and not is_hbar(ai):
            for j in range(i + 1, len(pool)):
                aj = pool[j]
                if not used[j] and ov_max(ai, aj) >= 0.70 and 0 <= max(ai.y, aj.y) - min(ai.y1, aj.y1) <= max(4, 0.32 * em) and abs(ai.h - aj.h) <= max(3, 0.20 * em):
                    cm = _merge_boxes([ai, aj])
                    sc, _ = bank.score_intrinsic(feature(cm.mask)[None, :], np.array([cm.w / cm.h], dtype=np.float32), n_ccs=[2])
                    ap = bank.tok_to_id.get("\\approx", -1)
                    if ap >= 0 and sc[0, ap] >= 0.87:
                        used[i] = used[j] = True
                        cm.token, cm.score, cm.scores_vec = "\\approx", float(sc[0, ap]), sc[0]
                        merged.append(cm); break
            if used[i]: continue

        if ai.w <= max(5, 0.32 * em) and ai.h <= max(5, 0.32 * em):
            cb = [j for j, aj in enumerate(pool) if not used[j] and j != i and aj.y >= ai.y1 - 2 and aj.y - ai.y1 <= max(5, 0.45 * em) and aj.x - 0.14 * em <= ai.cx <= aj.x1 + 0.30 * em and aj.w <= 0.56 * em]
            if cb:
                j = min(cb, key=lambda idx: max(0, pool[idx].y - ai.y1) + abs(pool[idx].cx - ai.cx))
                aj = pool[j]
                ddot = any(not used[k] and k not in (i, j) and pool[k].w <= max(5, 0.32 * em) and pool[k].h <= max(5, 0.32 * em) and abs(pool[k].cy - ai.cy) <= max(2.5, 0.12 * em) and aj.x - 0.10 * em <= pool[k].cx <= aj.x1 + 0.15 * em and aj.w >= 0.38 * em for k in range(len(pool)))
                if not ddot:
                    cm = _merge_boxes([ai, aj])
                    sc_cm, _ = bank.score_intrinsic(feature(cm.mask)[None, :], np.array([cm.w / cm.h], dtype=np.float32), n_ccs=[2])
                    sc_aj, _ = bank.score_intrinsic(feature(aj.mask)[None, :], np.array([aj.w / aj.h], dtype=np.float32), n_ccs=[1])
                    if aj.w <= max(5, 0.30 * em) and aj.h <= max(6, 0.38 * em):
                        used[i] = used[j] = True
                        cm.scores_vec, cm.token, cm.score = sc_cm[0], (":" if aj.h <= 1.35 * aj.w else ";"), 0.94
                        merged.append(cm); continue
                    bij = max([bank.tok_to_id[t] for t in ("i", "j", "\\mathrm{i}", "\\mathrm{j}") if t in bank.tok_to_id], key=lambda tid: sc_cm[0, tid])
                    bb = int(sc_aj[0].argmax())
                    if aj.w <= 0.48 * em and ((bank.tokens[bb] in ("\\imath", "\\jmath", "1", "l", "I", "|", ")", "(", "\\iota", "\\tau", "r", "t") and sc_cm[0, bij] >= 0.84) or (sc_cm[0, bij] >= 0.895 and sc_cm[0, bij] > sc_aj[0, bb] + 0.025)):
                        used[i] = used[j] = True
                        cm.scores_vec, cm.token, cm.score = sc_cm[0], bank.tokens[bij], float(sc_cm[0, bij])
                        merged.append(cm); continue
            ca = [j for j, aj in enumerate(pool) if not used[j] and j != i and 0 <= ai.y - aj.y1 + 1 <= max(4, 0.36 * em) + 1 and abs(ai.cx - aj.cx) <= max(3, 0.16 * em) and aj.w <= 0.28 * em and aj.h >= 0.34 * em]
            if ca:
                j = min(ca, key=lambda idx: ai.y - pool[idx].y1)
                cm = _merge_boxes([ai, pool[j]])
                sc, _ = bank.score_intrinsic(feature(cm.mask)[None, :], np.array([cm.w / cm.h], dtype=np.float32), n_ccs=[2])
                ex = bank.tok_to_id.get("!", -1)
                if ex >= 0 and sc[0, ex] >= 0.86:
                    used[i] = used[j] = True
                    cm.token, cm.score, cm.scores_vec = "!", float(sc[0, ex]), sc[0]
                    merged.append(cm); continue

    curr = merged + [pool[i] for i in range(len(pool)) if not used[i]]
    for a in curr:
        if a.token or a.kind != "SYM" or not is_hbar(a) or a.w < 0.32 * em:
            continue
        tx = max(3.0, 0.22 * em)
        ab = [c for c in curr if c is not a and a.x - tx <= c.x and c.x1 <= a.x1 + tx and c.y1 <= a.y + max(3, 0.30 * a.h) and a.y - c.y1 <= 1.8 * em]
        bl = [c for c in curr if c is not a and a.x - tx <= c.x and c.x1 <= a.x1 + tx and c.y >= a.y1 - max(3, 0.30 * a.h) and c.y - a.y1 <= 1.8 * em]
        if ab and bl:
            gu, gd = max(0.0, a.y - max(c.y1 for c in ab)), max(0.0, min(c.y for c in bl) - a.y1)
            su, sd = max(c.x1 for c in ab) - min(c.x for c in ab), max(c.x1 for c in bl) - min(c.x for c in bl)
            if a.w >= 0.88 * max(su, sd) and gu <= max(6.0, 0.65 * em) and gd <= max(6.0, 0.65 * em) and gu <= 3.2 * gd + max(4.0, 0.18 * em):
                a.kind, a.axis_y = "FRAC_BAR", a.cy
                continue
        if bl and not ab and a.w >= 0.85 * em and max(0.0, min(c.y for c in bl) - a.y1) <= 0.45 * em and (len(bl) >= 2 or max(c.x1 for c in bl) - min(c.x for c in bl) >= 0.58 * a.w):
            a.kind = "OVERLINE"
        elif ab and not bl and a.w >= 0.95 * em and max(0.0, a.y - max(c.y1 for c in ab)) <= 0.45 * em and (len(ab) >= 2 or max(c.x1 for c in ab) - min(c.x for c in ab) >= 0.62 * a.w):
            a.kind = "UNDERLINE"

    pre = [a for a in curr if a.kind == "SYM" and a.scores_vec is None]
    if pre:
        sc_mat, _ = bank.score_intrinsic(np.stack([feature(a.mask) for a in pre]), np.array([a.w / max(1, a.h) for a in pre], dtype=np.float32), n_ccs=[a.n_cc for a in pre])
        for a, sv in zip(pre, sc_mat):
            a.scores_vec = sv
            if not a.token:
                b = int(sv.argmax())
                a.token, a.score = bank.tokens[b], float(sv[b])

    final = []
    for a in curr:
        final.extend([a] if (a.kind != "SYM" or a.n_cc > 1) else _split_touching(a, bank, em))
    for a in final:
        if a.kind == "SYM" and a.token in ("\\imath", "\\jmath"):
            a.token = "i" if a.token == "\\imath" else "j"
    return sorted(final, key=lambda a: (a.x, a.y))
