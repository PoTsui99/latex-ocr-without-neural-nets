"""Recursive 2D spatial parser using TeX implied-baseline typography (Knuth Appendix G)."""
import numpy as np
from segment import Atom

BIG_LIMIT_OPS = {"\\sum", "\\prod", "\\coprod", "\\bigcup", "\\bigcap", "\\bigoplus", "\\bigotimes"}
INT_OPS = {"\\int", "\\oint"}
LEFT_DELIMS = {"(": "\\left(", "[": "\\left[", "\\{": "\\left\\{", "|": "\\left|", "\\|": "\\left\\|", "\\langle": "\\left\\langle"}
RIGHT_DELIMS = {")": "\\right)", "]": "\\right]", "\\}": "\\right\\}", "|": "\\right|", "\\|": "\\right\\|", "\\rangle": "\\right\\rangle"}
LEFT_VALUES, RIGHT_VALUES = set(LEFT_DELIMS.values()) | {"\\left."}, set(RIGHT_DELIMS.values()) | {"\\right."}
NO_SCRIPT_BASES = {
    "=", "+", "-", ",", ".", ";", ":", "\\pm", "\\mp", "\\times", "\\div", "\\cdot", "<", ">",
    "\\leq", "\\geq", "\\neq", "\\equiv", "\\sim", "\\simeq", "\\approx", "\\cong", "\\propto",
    "\\in", "\\notin", "\\subset", "\\subseteq", "\\supset", "\\supseteq", "\\rightarrow", "\\to",
    "\\leftarrow", "\\leftrightarrow", "\\Rightarrow", "\\Leftrightarrow", "\\longrightarrow", "\\mapsto",
    "(", "[", "\\{", "\\langle",
}
MATH_FUNCS = {w: "\\" + w for w in (
    "arccos arcsin arctan arg cos cosh cot coth csc deg det dim exp gcd hom inf ker lg "
    "lim liminf limsup ln log max min Pr sec sin sinh sup tan tanh"
).split()}
COMMON_RM_WORDS = set((
    "Tr tr Im Re diag const Const eff rk rank span sgn sign Vol vol Var Cov Pf ad id "
    "and or for if in with where mod mm cm km kg Hz eV GeV MeV TeV tot BRS QCD SQCD GSO"
).split())


def _wrap_compound(parts, token, axis_y, score=0.97):
    x0, y0 = min(p.x for p in parts), min(p.y for p in parts)
    x1, y1 = max(p.x1 for p in parts), max(p.y1 for p in parts)
    return Atom(x0, y0, x1 - x0, y1 - y0, np.zeros((1, 1), np.uint8), kind="COMPOUND", token=token, score=score, axis_y=axis_y)


def _classify_accent(acc_atoms, base_w, em):
    if len(acc_atoms) == 2 and all(x.w <= 0.34 * em for x in acc_atoms) and abs(acc_atoms[0].cy - acc_atoms[1].cy) <= max(3, 0.14 * em):
        return "\\ddot"
    a = acc_atoms[0]
    m, (h, w) = a.mask, a.mask.shape
    ratio, fill, wide = w / max(1.0, h), float(m.mean()), (w >= 1.18 * max(base_w, 0.78 * em))
    if w <= max(5, 0.22 * em) and h <= max(5, 0.22 * em) and ratio <= 1.65 and fill >= 0.50:
        return "\\dot"
    if a.token in ("\\rightarrow", "\\to", "\\rightharpoonup", "\\longrightarrow"):
        return "\\vec"
    if a.token in ("\\wedge", "\\Lambda", "\\triangle"):
        return "\\widehat" if wide else "\\hat"
    cols = np.flatnonzero(m.any(axis=0))
    if len(cols) < 4:
        return "\\dot" if ratio < 1.65 else "\\bar"
    top_y = np.array([int(np.flatnonzero(m[:, c])[0]) for c in cols], dtype=np.float32)
    bot_y = np.array([int(np.flatnonzero(m[:, c])[-1]) for c in cols], dtype=np.float32)
    thick, n = bot_y - top_y + 1, len(cols)
    if ratio >= 1.65 and n >= 6 and float(np.max(thick[int(0.62 * n):])) >= float(np.median(thick[:max(2, int(0.55 * n))])) + max(1.6, 0.28 * h):
        return "\\vec"
    mid_t, l_e, r_e = float(np.mean(top_y[n // 3:2 * n // 3 + 1])), float(np.mean(top_y[:max(1, n // 4)])), float(np.mean(top_y[-max(1, n // 4):]))
    mid_b, end_b = float(np.mean(bot_y[n // 3:2 * n // 3 + 1])), 0.5 * float(np.mean(bot_y[:max(1, n // 4)]) + np.mean(bot_y[-max(1, n // 4):]))
    if l_e - mid_t >= max(0.75, 0.18 * h) and r_e - mid_t >= max(0.75, 0.18 * h) and end_b - mid_b >= 0.45 and fill < 0.72:
        return "\\widehat" if wide else "\\hat"
    if a.token in ("\\sim", "\\simeq", "\\approx", "~"):
        return "\\widetilde" if wide else "\\tilde"
    if fill >= 0.78 or (h <= 2 and np.ptp(top_y) == 0):
        return "\\overline" if w >= 1.35 * max(base_w, 0.78 * em) else "\\bar"
    return ("\\widetilde" if wide else "\\tilde") if (h >= 3 and fill <= 0.72) else "\\bar"


def _plain_letter(tok):
    if len(tok) == 1 and tok.isalpha():
        return tok, False
    if tok.startswith("\\mathrm{") and tok.endswith("}") and len(tok) == 10 and tok[8].isalpha():
        return tok[8], True
    return None, False


def _emit_sym_token(a):
    t = a.token
    ch, is_rm = _plain_letter(t)
    if ch is not None and is_rm:
        return ch
    if t.startswith("\\mathcal{") and t.endswith("}") and len(t) == 11:
        return f"\\mathcal {{ {t[9]} }}"
    if t.startswith("\\mathbb{") and t.endswith("}") and len(t) == 10:
        return f"\\mathbb {{ {t[8]} }}"
    return "\\prime" if t == "'" else t


def _implied_typography(a, bank, fallback_em):
    if a.kind == "COMPOUND":
        return (a.axis_y if a.axis_y is not None else a.cy) + 0.25 * fallback_em, fallback_em
    tid = bank.tok_to_id.get(a.token, -1)
    if tid < 0 or bank.cats[tid] in (9, 10):
        return a.cy + 0.25 * fallback_em, fallback_em
    gh, gbot = max(0.10, float(bank.geom[tid, 1])), float(bank.geom[tid, 3])
    if gh < 0.30:
        return a.y1 - gbot * fallback_em, fallback_em
    est_em = a.h / gh
    return a.y1 - gbot * est_em, est_em


def parse_formula(atoms, bank, em):
    return _parse_region(atoms, bank, em, depth=0, role="MAIN").strip() if atoms else ""


def _collapse_radicals(atoms, bank, em, depth):
    out = []
    for a in atoms:
        if a.kind == "SQRT":
            rad = _parse_region(a.children, bank, em * 0.96, depth + 1, role="RAD")
            deg = _parse_region(a.extra, bank, em * 0.70, depth + 1, role="SUP") if a.extra else ""
            tex = f"\\sqrt [ {deg} ] {{ {rad} }}" if deg else f"\\sqrt {{ {rad} }}"
            out.append(Atom(a.x, a.y, a.w, a.h, a.mask, kind="COMPOUND", token=tex, score=0.98, axis_y=a.y + 0.54 * a.h))
        else:
            out.append(a)
    return out


def _format_array_rows(rows, bank, em, depth, default_align="l"):
    x0, x1 = min(a.x for r in rows for a in r), max(a.x1 for r in rows for a in r)
    W, col_cuts = x1 - x0, []
    if W > 1.6 * em and len(rows) >= 2:
        occ = np.zeros(W + 2, dtype=np.int32)
        for r in rows:
            for a in r:
                occ[max(0, a.x - x0):min(W + 1, a.x1 - x0)] += 1
        ze = np.flatnonzero(np.diff(np.r_[False, occ == 0, False]))
        for ga, gb in [(int(a), int(b)) for a, b in zip(ze[::2], ze[1::2]) if (b - a) >= max(7, round(0.50 * em)) and a > 4 and b < W - 4][:5]:
            cx = x0 + 0.5 * (ga + gb)
            if sum(any(a.cx < cx for a in r) and any(a.cx > cx for a in r) for r in rows) >= min(2, len(rows)):
                col_cuts.append(cx)

    n_cols, bounds = len(col_cuts) + 1, [-1e9] + col_cuts + [1e9]
    grid = [[[a for a in r if bounds[c] <= a.cx < bounds[c + 1]] for c in range(n_cols)] for r in rows]
    aligns = []
    for c in range(n_cols):
        ne = [grid[r][c] for r in range(len(rows)) if grid[r][c]]
        al = default_align
        if len(ne) >= 2:
            ls = np.array([min(a.x for a in cell) for cell in ne], dtype=np.float32)
            rs = np.array([max(a.x1 for a in cell) for cell in ne], dtype=np.float32)
            if np.ptp(rs - ls) >= 0.35 * em:
                sl, sc, sr = float(np.std(ls)), float(np.std(0.5 * (ls + rs))), float(np.std(rs))
                al = "c" if sc <= min(sl, sr) - 1.5 else ("l" if sl <= min(sc, sr) - 1.5 else ("r" if sr <= min(sl, sc) - 1.5 else default_align))
        aligns.append(al)

    row_texs = []
    for r in range(len(rows)):
        cells = [_parse_region(grid[r][c], bank, em, depth + 1, role="MAIN") if grid[r][c] else "" for c in range(n_cols)]
        row_texs.append(" & ".join(f"{{ {s} }}" if s else "{ }" for s in cells))
    return f"\\begin{{array}} {{ {' '.join(aligns)} }} {' \\\\ '.join(row_texs)} \\\\ \\end{{array}}"


def _split_multiline_array(atoms, em, inside_delim=False):
    if len(atoms) < (2 if inside_delim else 6) or any(a.kind in ("FRAC_BAR", "OVERLINE", "UNDERLINE") for a in atoms):
        return None
    y0, y1 = min(a.y for a in atoms), max(a.y1 for a in atoms)
    H = y1 - y0
    if H < (1.25 if inside_delim else 1.75) * em:
        return None
    occ = np.zeros(H + 2, dtype=np.int32)
    for a in atoms:
        occ[max(0, a.y - y0):min(H + 1, a.y1 - y0)] += 1
    ri = np.flatnonzero(np.diff(np.r_[False, occ > 0, False]))
    merged, min_gap = [], max(2, round((0.10 if inside_delim else 0.09) * em))
    for b0, b1 in zip(ri[::2], ri[1::2]):
        if merged and b0 - merged[-1][1] < min_gap:
            merged[-1] = (merged[-1][0], b1)
        else:
            merged.append((b0, b1))
    rows = [[a for a in atoms if b0 <= a.cy - y0 <= b1] for b0, b1 in merged]
    rows = [r for r in rows if r]
    if len(rows) < 2 or any(max(a.h for a in r) < (0.42 if inside_delim else 0.34) * em for r in rows):
        return None
    if not inside_delim:
        tw = max(a.x1 for a in atoms) - min(a.x for a in atoms)
        if tw < 2.4 * em or any(len(r) < 4 or (max(a.x1 for a in r) - min(a.x for a in r)) < 0.38 * tw for r in rows):
            return None
        if any(any(a.token in BIG_LIMIT_OPS for a in r) for r in rows) and any(len(r) <= 4 for r in rows):
            return None
    return rows


def _group_frac_boxes_only(atoms, em):
    bars = sorted([a for a in atoms if a.kind in ("FRAC_BAR", "OVERLINE", "UNDERLINE")], key=lambda b: b.w)
    pool, tx = list(atoms), max(3.0, 0.22 * em)
    for bar in bars:
        if bar in pool:
            assoc = [c for c in pool if c is not bar and bar.x - tx <= c.x and c.x1 <= bar.x1 + tx
                     and (0 <= bar.y - c.y1 <= 1.2 * em or 0 <= c.y - bar.y1 <= 1.2 * em)]
            if assoc:
                parts = [bar] + assoc
                uids = {id(p) for p in parts}
                pool = [p for p in pool if id(p) not in uids] + [_wrap_compound(parts, "", bar.cy)]
    return [a for a in pool if a.h >= 0.28 * em or a.kind != "SYM"]


def _collapse_tall_delim_arrays(atoms, bank, em, depth):
    if len(atoms) < 4:
        return atoms
    pool, i, out = list(atoms), 0, []
    while i < len(pool):
        a = pool[i]
        if a.kind == "SYM" and a.h >= 1.35 * em and a.token in LEFT_DELIMS:
            mj, dd = None, 1
            for j in range(i + 3, len(pool)):
                b = pool[j]
                if b.kind == "SYM" and b.h >= 1.25 * em and abs(b.cy - a.cy) <= 0.35 * a.h:
                    if b.token == a.token and a.token not in ("|", "\\|"):
                        dd += 1
                    elif b.token in RIGHT_DELIMS:
                        dd -= 1
                        if dd == 0:
                            mj = j; break
            if mj is not None:
                inner = pool[i + 1:mj]
                rows = _split_multiline_array(_group_frac_boxes_only(inner, em), em, inside_delim=True)
                if rows is not None:
                    mids = [0.5 * (min(x.y for x in r) + max(x.y1 for x in r)) for r in rows]
                    frows = [[] for _ in rows]
                    for c in inner:
                        frows[min(range(len(rows)), key=lambda ri: abs(c.cy - mids[ri]))].append(c)
                    arr = _format_array_rows(frows, bank, em * 0.92, depth + 1, default_align="c" if a.token in ("(", "[", "|", "\\|") else "l")
                    b = pool[mj]
                    out.append(_wrap_compound([a, b], f"{LEFT_DELIMS[a.token]} {arr} {RIGHT_DELIMS[b.token]}", 0.5 * (min(a.y, b.y) + max(a.y1, b.y1))))
                    i = mj + 1; continue
            elif a.token == "\\{" and a.h >= 1.55 * em and i + 3 < len(pool):
                ej = len(pool) - (1 if pool[-1].token in (".", ",") and pool[-1].x - pool[-2].x1 > 0.30 * em and abs(pool[-1].cy - a.cy) <= 0.30 * a.h else 0)
                inner = pool[i + 1:ej]
                rows = _split_multiline_array(_group_frac_boxes_only(inner, em), em, inside_delim=True)
                if rows is not None:
                    mids = [0.5 * (min(x.y for x in r) + max(x.y1 for x in r)) for r in rows]
                    frows = [[] for _ in rows]
                    for c in inner:
                        frows[min(range(len(rows)), key=lambda ri: abs(c.cy - mids[ri]))].append(c)
                    arr = _format_array_rows(frows, bank, em * 0.92, depth + 1, default_align="l")
                    out.append(_wrap_compound([a] + inner, f"\\left\\{{ {arr} \\right.", a.cy))
                    i = ej; continue
        out.append(a); i += 1
    return out


def _collapse_bars_bottom_up(atoms, bank, em, depth):
    bars = sorted([a for a in atoms if a.kind in ("FRAC_BAR", "OVERLINE", "UNDERLINE")], key=lambda b: b.w)
    if not bars:
        return atoms
    pool, tx = list(atoms), max(3.0, 0.22 * em)
    for bar in bars:
        if bar not in pool: continue
        obars = [b for b in pool if b is not bar and b.kind in ("FRAC_BAR", "OVERLINE", "UNDERLINE")]
        blocked = lambda c: any(min(c.cy, bar.cy) < ob.cy < max(c.cy, bar.cy) and min(c.x1, ob.x1) - max(c.x, ob.x) > 0.25 * min(c.w, ob.w) for ob in obars)
        if bar.kind == "FRAC_BAR":
            num = [c for c in pool if c is not bar and bar.x - tx <= c.x and c.x1 <= bar.x1 + tx and c.y1 <= bar.y + max(3, 0.35 * bar.h + 2) and not blocked(c)]
            den = [c for c in pool if c is not bar and bar.x - tx <= c.x and c.x1 <= bar.x1 + tx and c.y >= bar.y1 - max(3, 0.35 * bar.h + 2) and not blocked(c)]
            if not (num and den):
                bar.kind, bar.token, bar.score = "SYM", "-", 0.90; continue
            cem = em * (0.96 if depth == 0 else 0.85)
            tex = f"\\frac {{ {_parse_region(num, bank, cem, depth + 1, 'FRAC')} }} {{ {_parse_region(den, bank, cem, depth + 1, 'FRAC')} }}"
            parts = [bar] + num + den
            uids = {id(p) for p in parts}
            pool = [p for p in pool if id(p) not in uids] + [_wrap_compound(parts, tex, bar.cy, 0.98)]
        else:
            is_ov = (bar.kind == "OVERLINE")
            grp = [c for c in pool if c is not bar and bar.x - tx <= c.cx <= bar.x1 + tx
                   and (0 <= c.y - bar.y1 <= 1.15 * em if is_ov else 0 <= bar.y - c.y1 <= 1.15 * em) and not blocked(c)]
            if not grp:
                bar.kind, bar.token = "SYM", "-"; continue
            cmd = ("\\bar" if len(grp) == 1 and bar.w <= 1.15 * em else "\\overline") if is_ov else "\\underline"
            parts = [bar] + grp
            uids = {id(p) for p in parts}
            ax = 0.5 * (min(c.y for c in grp) + max(c.y1 for c in grp))
            pool = [p for p in pool if id(p) not in uids] + [_wrap_compound(parts, f"{cmd} {{ {_parse_region(grp, bank, em, depth + 1, 'MAIN')} }}", ax, 0.96)]
    return sorted(pool, key=lambda a: (a.x, a.y))


def _attach_accents_safe(atoms, bank, em, depth):
    if len(atoms) < 2:
        return atoms
    used, spawned = [False] * len(atoms), []
    for i, a in enumerate(atoms):
        if used[i] or a.kind != "SYM" or a.token not in BIG_LIMIT_OPS:
            continue
        over = [j for j, c in enumerate(atoms) if not used[j] and j != i and a.x - 0.55 * a.w <= c.cx <= a.x1 + 0.55 * a.w and c.y1 <= a.y + 0.18 * a.h and a.y - c.y1 <= 1.25 * em]
        under = [j for j, c in enumerate(atoms) if not used[j] and j != i and a.x - 0.65 * a.w <= c.cx <= a.x1 + 0.65 * a.w and c.y >= a.y1 - 0.18 * a.h and c.y - a.y1 <= 1.25 * em]
        if over or under:
            def expand(seeds, is_u):
                if not seeds: return []
                grp, chg = set(seeds), True
                while chg:
                    chg = False
                    gx0, gx1 = min(atoms[k].x for k in grp), max(atoms[k].x1 for k in grp)
                    gy_mid = 0.5 * (min(atoms[k].y for k in grp) + max(atoms[k].y1 for k in grp))
                    for k, ck in enumerate(atoms):
                        if not (used[k] or k == i or k in grp or ck.h > 0.85 * a.h or (is_u and ck.y < a.y1 - 0.22 * a.h) or (not is_u and ck.y1 > a.y + 0.22 * a.h)):
                            if max(gx0 - ck.x1, ck.x - gx1) <= 0.42 * em and abs(ck.cy - gy_mid) <= 0.45 * em:
                                grp.add(k); chg = True
                return sorted(grp, key=lambda k: atoms[k].x)
            over, under = expand(over, False), expand(under, True)
            for k in [i] + over + under: used[k] = True
            tex = a.token
            if under: tex += f" _ {{ {_parse_region([atoms[k] for k in under], bank, em * 0.72, depth + 1, 'SUB')} }}"
            if over: tex += f" ^ {{ {_parse_region([atoms[k] for k in over], bank, em * 0.72, depth + 1, 'SUP')} }}"
            spawned.append(Atom(a.x, a.y, a.w, a.h, a.mask, kind="COMPOUND", token=tex, score=a.score, axis_y=a.cy))

    rem = sorted([atoms[i] for i in range(len(atoms)) if not used[i]] + spawned, key=lambda a: (a.x, a.y))
    acc_toks = {"-", "\\sim", "~", "\\simeq", "\\approx", "\\wedge", "\\Lambda", "\\triangle", "\\rightarrow", "\\to", "\\rightharpoonup", "\\longrightarrow", ".", "\\cdot", "\\prime", "'"}
    acc_map, claimed = {}, set()
    for bi in sorted(range(len(rem)), key=lambda i: rem[i].h, reverse=True):
        base = rem[bi]
        if bi in claimed or base.kind != "SYM" or base.h < 0.28 * em or base.token in ("-", "=", "+", ",", ".", "(", ")", "[", "]"):
            continue
        bw = max(base.w, 0.7 * em)
        cands = []
        for aj, c in enumerate(rem):
            if aj == bi or aj in claimed or aj in acc_map or c.kind != "SYM": continue
            if not (base.x - 0.18 * bw <= c.cx <= base.x1 + 0.22 * bw and -max(2.0, 0.15 * base.h) <= base.y - c.y1 <= 0.30 * em): continue
            ok_shape = ((c.w <= max(5, 0.24 * em) and c.h <= max(5, 0.24 * em)) or (c.w >= 1.55 * c.h and c.h <= 0.34 * em)
                        or (c.token in ("\\wedge", "\\Lambda", "\\triangle") and c.h <= 0.45 * em) or (c.token in acc_toks and c.h <= 0.32 * em))
            if not ok_shape or c.w > max(1.45 * base.w, 0.88 * em): continue
            if c.token == "-" and base.h < 0.56 * em:
                if (any(rk not in (bi, aj) and 0 <= rem[rk].x - c.x1 <= 0.32 * em and abs(rem[rk].cy - c.cy) <= 0.24 * em and rem[rk].h >= 0.28 * em for rk in range(len(rem)))
                        and any(lk not in (bi, aj) and -0.20 * em <= base.x - rem[lk].x1 <= 0.45 * em and rem[lk].y < base.y - 0.10 * em and rem[lk].y1 >= base.y - 0.05 * em and rem[lk].h >= 0.42 * em for lk in range(len(rem)))):
                    continue
            cands.append(aj)
        if 1 <= len(cands) <= 2 and all(abs(rem[aj].cx - base.cx) <= 0.44 * max(base.w, 0.55 * em) for aj in cands):
            acc_map[bi] = sorted(cands, key=lambda j: rem[j].x)
            claimed.update(cands)

    out = []
    for i, a in enumerate(rem):
        if i in claimed: continue
        if i in acc_map:
            out.append(Atom(a.x, a.y, a.w, a.h, a.mask, kind="ACCENTED", token=_classify_accent([rem[j] for j in acc_map[i]], a.w, em), score=a.score, extra=[a], axis_y=a.cy))
        else:
            out.append(a)
    return sorted(out, key=lambda a: (a.x, a.y))


def _rescore_on_baseline(base_atoms, bank, main_axis_y, y_base, local_em, role="MAIN"):
    syms = [a if a.kind == "SYM" else a.extra[0] for a in base_atoms
            if (a.kind == "SYM" and a.scores_vec is not None) or (a.kind == "ACCENTED" and a.extra and a.extra[0].scores_vec is not None)]
    if not syms:
        return
    if role == "SUP" and all(a.token in ("'", "\\prime", ",") and a.w <= 0.45 * local_em for a in syms):
        for a in syms: a.token = "\\prime"
        return
    rel_h = np.array([a.h / local_em for a in syms], dtype=np.float32)
    rel_top = np.array([(y_base - a.y) / local_em for a in syms], dtype=np.float32)
    rel_bot = np.array([(a.y1 - y_base) / local_em for a in syms], dtype=np.float32)
    refined = bank.apply_baseline_geometry(np.stack([a.scores_vec for a in syms]), rel_h, rel_top, rel_bot)
    dot_id, cdot_id = bank.tok_to_id.get(".", -1), bank.tok_to_id.get("\\cdot", -1)
    cp_ids = {bank.tok_to_id.get(t, -2) for t in (",", "\\prime", "'")}
    for idx_s, (a, rv, rh) in enumerate(zip(syms, refined, rel_h)):
        if a.token in ("\\ldots", "\\cdots"):
            a.token = "\\cdots" if abs(a.cy - main_axis_y) < abs(a.y1 - y_base) - 0.04 * local_em else "\\ldots"; continue
        if rh <= 0.22 and a.w / local_em <= 0.22 and a.n_cc == 1:
            if abs(a.y1 - y_base) <= 0.16 * local_em and dot_id >= 0: a.token = "."; continue
            if abs(a.cy - main_axis_y) <= 0.16 * local_em and cdot_id >= 0: a.token = "\\cdot"; continue
        if len(syms) >= 2 and int(rv.argmax()) in cp_ids:
            if role == "SUP" and idx_s == 0: a.token = "\\prime"; continue
            if a.y1 >= y_base - 0.08 * local_em and a.y >= y_base - 0.36 * local_em: a.token = ","; continue
        b = int(rv.argmax())
        a.token, a.score = bank.tokens[b], float(rv[b])


def _is_punct_on_baseline(cand, y_base, local_em):
    if cand.kind != "SYM": return False
    if cand.token in (",", ".", ";", ":") and (abs(cand.y - y_base) <= 0.22 * local_em or abs(cand.y1 - y_base) <= 0.28 * local_em):
        return True
    return cand.n_cc == 1 and cand.w <= 0.24 * local_em and cand.h <= 0.34 * local_em and y_base - 0.22 * local_em <= cand.y <= y_base + 0.10 * local_em


def _classify_script_rel(base, cand, bank, local_em, main_axis_y, y_base, right_sub_x1=None, right_sup_x1=None):
    if _is_punct_on_baseline(cand, y_base, local_em):
        return None
    axis_ops = ("=", "+", "-", "\\pm", "\\mp", "\\times", "\\cdot", "\\sim", "\\simeq", "\\approx", "\\equiv", "\\rightarrow", "\\to", "\\leftarrow", "<", ">", "\\leq", "\\geq", "\\in", "\\notin", "\\neq")
    if cand.token in axis_ops and abs(cand.cy - main_axis_y) <= 0.18 * local_em and cand.w >= 0.32 * local_em:
        return None
    rx_sup = max(base.x1, right_sub_x1) if right_sub_x1 is not None else base.x1
    rx_sub = max(base.x1, right_sup_x1) if right_sup_x1 is not None else base.x1
    min_ov = -0.45 * base.w if base.token in INT_OPS else -0.32 * min(base.w, local_em)

    if cand.kind == "SYM" and min_ov <= cand.x - rx_sup <= 0.62 * local_em:
        if cand.token in ("'", "\\prime", ",") and cand.cy < y_base - 0.32 * local_em and cand.h <= 0.48 * local_em:
            return "SUP"
        if cand.token in ("*", "\\star", "\\dagger") and cand.cy < main_axis_y - 0.12 * local_em:
            return "SUP"
    if base.token in INT_OPS:
        if min_ov <= cand.x - base.x1 <= 0.62 * local_em and cand.h < 0.72 * base.h:
            if cand.cy < base.y + 0.40 * base.h: return "SUP"
            if cand.cy > base.y + 0.60 * base.h: return "SUB"
        return None
    is_frac = cand.kind == "COMPOUND" and cand.token.startswith("\\frac")
    if (cand.h > 0.85 * local_em and not is_frac) or (is_frac and cand.h > 0.98 * local_em):
        return None
    y_bl_c, em_c = _implied_typography(cand.extra[0] if (cand.kind == "ACCENTED" and cand.extra) else cand, bank, local_em * 0.72)
    if em_c > 0.92 * local_em and cand.h > 0.56 * local_em and cand.token not in ("-", "+", "*", "\\prime", "'"):
        return None
    y_bl_b, _ = _implied_typography(base.extra[0] if (base.kind == "ACCENTED" and base.extra) else base, bank, local_em)
    ref_bl = 0.5 * (y_base + y_bl_b) if abs(y_bl_b - y_base) <= 0.22 * local_em else y_base

    if min_ov <= cand.x - rx_sup <= 0.62 * local_em:
        if (y_bl_c <= ref_bl - 0.20 * local_em and cand.cy <= main_axis_y - 0.07 * local_em) or (base.kind == "COMPOUND" and cand.cy <= base.y + 0.26 * base.h and cand.y1 <= main_axis_y - 0.09 * local_em):
            return "SUP"
    if min_ov <= cand.x - rx_sub <= 0.62 * local_em:
        if (y_bl_c >= ref_bl + 0.088 * local_em and cand.y >= min(base.y + 0.12 * local_em, ref_bl - 0.46 * local_em) and cand.cy >= main_axis_y + 0.04 * local_em) or (base.kind == "COMPOUND" and cand.cy >= base.y1 - 0.26 * base.h and cand.y >= main_axis_y + 0.07 * local_em):
            return "SUB"
    return None


def _parse_region(atoms, bank, em, depth=0, role="MAIN"):
    if not atoms: return ""
    if depth > 12: return " ".join(_emit_sym_token(a) for a in atoms)
    atoms = _collapse_bars_bottom_up(_collapse_tall_delim_arrays(_collapse_radicals(atoms, bank, em, depth), bank, em, depth), bank, em, depth)
    rows = _split_multiline_array(atoms, em, inside_delim=False)
    if rows is not None:
        return _format_array_rows(rows, bank, em, depth, default_align="l")
    atoms = _attach_accents_safe(atoms, bank, em, depth)
    if not atoms: return ""

    em_ests = []
    for a in atoms:
        sa = a.extra[0] if (a.kind == "ACCENTED" and a.extra) else a
        tid = bank.tok_to_id.get(sa.token, -1) if sa.kind == "SYM" else -1
        if tid >= 0 and bank.cats[tid] in range(1, 9) and bank.geom[tid, 1] >= 0.36 and sa.h >= 5:
            em_ests.append(sa.h / float(bank.geom[tid, 1]))
    local_em = max(8.5, min(em * 1.18, max(em * 0.86, float(np.percentile(em_ests, 78))))) if em_ests else max(8.5, em)

    s_ax = []
    for ia, a in enumerate(atoms):
        if a.axis_y is not None and a.kind == "COMPOUND" and a.token.startswith("\\frac"): s_ax.extend([a.axis_y] * 6)
        elif a.token in ("=", "\\equiv", "\\simeq", "\\approx", "\\rightarrow", "\\longrightarrow", "\\leftrightarrow"): s_ax.extend([a.cy] * 5)
        elif ia > 0 and a.token == "+" and a.w >= 0.42 * local_em: s_ax.extend([a.cy] * 3)
    y_bl0, _ = _implied_typography(atoms[0].extra[0] if (atoms[0].kind == "ACCENTED" and atoms[0].extra) else atoms[0], bank, local_em)
    main_axis_y = float(np.median(s_ax + [y_bl0 - 0.25 * local_em] * 4))

    bl_v = [y_bl for y_bl, ema in (_implied_typography(a.extra[0] if (a.kind == "ACCENTED" and a.extra) else a, bank, local_em) for a in atoms)
            if abs((y_bl - 0.25 * local_em) - main_axis_y) <= 0.24 * local_em and ema >= 0.68 * local_em]
    y_base = float(np.median(bl_v)) if bl_v else (main_axis_y + 0.25 * local_em)
    main_axis_y = y_base - 0.25 * local_em

    nodes, i, n = [], 0, len(atoms)
    while i < n:
        base, subs, sups, j = atoms[i], [], [], i + 1
        can = (base.token not in NO_SCRIPT_BASES) and not (base.kind == "COMPOUND" and base.token in LEFT_VALUES)
        if can and j + 1 < n:
            c1, c2 = atoms[j], atoms[j + 1]
            if (-0.28 * local_em <= min(c1.x, c2.x) - base.x1 <= 0.55 * local_em and min(c1.x1, c2.x1) - max(c1.x, c2.x) >= 0.28 * min(c1.w, c2.w) and max(c1.h, c2.h) <= 0.84 * local_em):
                hi, lo = (c1, c2) if c1.cy < c2.cy else (c2, c1)
                if hi.y1 <= lo.y + 0.20 * local_em and hi.cy < base.cy < lo.cy:
                    sups.append(hi); subs.append(lo); j += 2
        while can and j < n:
            cand = atoms[j]
            rel = _classify_script_rel(base, cand, bank, local_em, main_axis_y, y_base, subs[-1].x1 if subs else None, sups[-1].x1 if sups else None)
            if rel is None and sups:
                ls, scy = sups[-1], float(np.median([s.axis_y if s.axis_y is not None else s.cy for s in sups]))
                cax = cand.axis_y if cand.axis_y is not None else cand.cy
                if ((cand.token in (",", ";", "'", "\\prime") and cand.h <= 0.42 * local_em and j + 1 < n and atoms[j + 1].y1 <= y_base - 0.14 * local_em and atoms[j + 1].x - cand.x1 <= 0.52 * local_em)
                        or (-0.20 * local_em <= cand.x - ls.x1 <= 0.52 * local_em and cax <= main_axis_y - 0.24 * local_em and abs(cax - scy) <= 0.30 * local_em and cand.y1 <= y_base - 0.05 * local_em)
                        or (not _is_punct_on_baseline(cand, y_base, local_em) and -0.25 * local_em <= cand.x - ls.x1 <= 0.58 * local_em and cand.y1 <= y_base - 0.08 * local_em and cand.cy <= main_axis_y - 0.05 * local_em and cand.h <= 0.88 * local_em)):
                    rel = "SUP"
            if rel is None and subs:
                ls = subs[-1]
                y_bl_c, _ = _implied_typography(cand.extra[0] if (cand.kind == "ACCENTED" and cand.extra) else cand, bank, local_em * 0.72)
                if ((cand.token in (",", ";", "'", "\\prime") and cand.h <= 0.42 * local_em and j + 1 < n and atoms[j + 1].cy >= main_axis_y + 0.06 * local_em and atoms[j + 1].y >= y_base - 0.38 * local_em and atoms[j + 1].x - cand.x1 <= 0.52 * local_em)
                        or (not _is_punct_on_baseline(cand, y_base, local_em) and -0.25 * local_em <= cand.x - ls.x1 <= 0.58 * local_em and y_bl_c >= y_base + 0.08 * local_em and cand.cy >= main_axis_y + 0.04 * local_em and cand.h <= 0.78 * local_em)):
                    rel = "SUB"
            if rel == "SUP": sups.append(cand); j += 1
            elif rel == "SUB": subs.append(cand); j += 1
            else: break
        nodes.append([base, subs, sups]); i = j

    _rescore_on_baseline([nd[0] for nd in nodes], bank, main_axis_y, y_base, local_em, role=role)
    for nd in nodes:
        b = nd[0]
        if b.kind == "ACCENTED" and b.extra:
            b.kind, b.token = "COMPOUND", f"{b.token} {{ {_emit_sym_token(b.extra[0])} }}"

    tall = any(nd[0].token.startswith("\\frac") or nd[0].token.startswith("\\begin{array}") or nd[0].h >= 1.20 * local_em or bool(nd[2])
               for nd in nodes if nd[0].token not in LEFT_DELIMS and nd[0].token not in RIGHT_DELIMS)
    toks_out, idx = [], 0
    while idx < len(nodes):
        base, subs, sups = nodes[idx]
        if base.kind == "SYM" and not subs and not sups:
            ch0, rm0 = _plain_letter(base.token)
            if ch0 is not None:
                rchars, rvotes, k = [ch0], [1 if rm0 else 0], idx + 1
                while k < len(nodes) and k - idx < 9:
                    nb, nsub, nsup = nodes[k]
                    nch, nrm = _plain_letter(nb.token) if nb.kind == "SYM" else (None, False)
                    if nch is None or nb.x - nodes[k - 1][0].x1 > 0.30 * local_em: break
                    rchars.append(nch); rvotes.append(1 if nrm else 0); k += 1
                    if nsub or nsup: break
                mlen, mtex = 0, None
                for L in range(min(len(rchars), 6), 1, -1):
                    w = "".join(rchars[:L])
                    if w in MATH_FUNCS and (sum(rvotes[:L]) / L >= 0.34 or L >= 3):
                        mlen, mtex = L, MATH_FUNCS[w]; break
                if mlen == 0:
                    for L in range(len(rchars), 1, -1):
                        w, rr = "".join(rchars[:L]), sum(rvotes[:L]) / L
                        if (w in COMMON_RM_WORDS and rr >= 0.50) or (L >= 4 and rr >= 0.75):
                            mlen, mtex = L, "\\mathrm { " + " ".join(w) + " }"; break
                if mlen > 0:
                    ln = nodes[idx + mlen - 1]
                    if ln[1]: mtex += f" _ {{ {_parse_region(ln[1], bank, local_em * 0.72, depth + 1, 'SUB')} }}"
                    if ln[2]: mtex += f" ^ {{ {_parse_region(ln[2], bank, local_em * 0.72, depth + 1, 'SUP')} }}"
                    toks_out.append(mtex); idx += mlen; continue

        btok = base.token if base.kind == "COMPOUND" else _emit_sym_token(base)
        if base.kind != "COMPOUND" and tall and base.h >= 1.18 * local_em:
            btok = LEFT_DELIMS.get(btok, RIGHT_DELIMS.get(btok, btok))
        parts = [btok]
        if subs:
            st = _parse_region(subs, bank, local_em * 0.72, depth + 1, role="SUB")
            if st: parts.append(f"_ {{ {st} }}")
        if sups:
            pt = _parse_region(sups, bank, local_em * 0.72, depth + 1, role="SUP")
            if pt: parts.append(f"^ {{ {pt} }}")
        toks_out.append(" ".join(parts)); idx += 1

    ot = " ".join(toks_out).split()
    lp, rp = [p for p, t in enumerate(ot) if t in LEFT_VALUES], [p for p, t in enumerate(ot) if t in RIGHT_VALUES]
    if len(lp) > len(rp):
        for p in lp[len(rp):]:
            if ot[p] != "\\left.": ot[p] = ot[p][5:]
    elif len(rp) > len(lp):
        for p in rp[:len(rp) - len(lp)]:
            if ot[p] != "\\right.": ot[p] = ot[p][6:]
    return " ".join(ot)
