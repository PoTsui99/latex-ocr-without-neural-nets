"""Render synthetic math glyphs from TeX fonts and fit closed-form ridge classifiers.
Zero neural networks, zero gradient descent, and zero real training images."""
import argparse
import os
import shutil
import string
import subprocess
import tempfile
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
GREEK_LOW = (
    "\\alpha \\beta \\gamma \\delta \\epsilon \\varepsilon \\zeta \\eta \\theta \\vartheta "
    "\\iota \\kappa \\lambda \\mu \\nu \\xi \\pi \\varpi \\rho \\varrho \\sigma \\varsigma "
    "\\tau \\upsilon \\phi \\varphi \\chi \\psi \\omega"
).split()
GREEK_UP = "\\Gamma \\Delta \\Theta \\Lambda \\Xi \\Pi \\Sigma \\Upsilon \\Phi \\Psi \\Omega".split()
BIG_OPS = "\\sum \\prod \\coprod \\int \\oint \\bigcup \\bigcap \\bigoplus \\bigotimes".split()
DELIMS = [
    ("(", ["(", "\\big(", "\\Big(", "\\bigg("]), (")", [")", "\\big)", "\\Big)", "\\bigg)"]),
    ("[", ["[", "\\big[", "\\Big[", "\\bigg["]), ("]", ["]", "\\big]", "\\Big]", "\\bigg]"]),
    ("\\{", ["\\{", "\\big\\{", "\\Big\\{", "\\bigg\\{"]), ("\\}", ["\\}", "\\big\\}", "\\Big\\}", "\\bigg\\}"]),
    ("|", ["|", "\\big|", "\\Big|"]), ("\\|", ["\\|", "\\big\\|", "\\Big\\|"]),
    ("\\langle", ["\\langle", "\\big\\langle", "\\Big\\langle"]),
    ("\\rangle", ["\\rangle", "\\big\\rangle", "\\Big\\rangle"]),
    ("\\lfloor", ["\\lfloor", "\\Big\\lfloor"]), ("\\rfloor", ["\\rfloor", "\\Big\\rfloor"]),
    ("\\lceil", ["\\lceil", "\\Big\\lceil"]), ("\\rceil", ["\\rceil", "\\Big\\rceil"]),
    ("/", ["/", "\\big/", "\\Big/"]), ("\\backslash", ["\\backslash"]),
]
SYMS = (
    "+ - = < > , . : ; ! ? * ' \\pm \\mp \\times \\div \\cdot \\star \\circ \\bullet "
    "\\oplus \\otimes \\odot \\ominus \\wedge \\vee \\cap \\cup \\setminus \\nabla \\partial "
    "\\triangle \\Box \\neq \\leq \\geq \\ll \\gg \\equiv \\sim \\simeq \\approx \\cong "
    "\\propto \\perp \\parallel \\in \\notin \\ni \\subset \\supset \\subseteq \\supseteq "
    "\\prec \\succ \\preceq \\succeq \\vdash \\models \\doteq \\asymp \\rightarrow \\leftarrow "
    "\\leftrightarrow \\Rightarrow \\Leftarrow \\Leftrightarrow \\longrightarrow \\longleftarrow "
    "\\Longrightarrow \\Longleftrightarrow \\mapsto \\uparrow \\downarrow \\rightharpoonup "
    "\\infty \\forall \\exists \\neg \\ell \\hbar \\imath \\jmath \\wp \\Re \\Im \\aleph "
    "\\emptyset \\varnothing \\angle \\prime \\dagger \\ddagger \\% \\& \\$ \\# \\cdots \\ldots \\vdots"
).split()
FONT_PACKAGES = [
    ("cm", r"\usepackage{amsmath,amssymb,amsfonts}", [140, 200, 260]),
    ("lmodern", r"\usepackage{lmodern,amsmath,amssymb,amsfonts}", [180]),
    ("newtx", r"\usepackage{newtxtext,newtxmath}\providecommand{\Box}{\square}", [150, 210]),
    ("mathpazo", r"\usepackage{mathpazo,amsmath,amssymb}", [160, 210]),
    ("stix2", r"\usepackage{stix2,amsmath}\providecommand{\Box}{\square}", [160, 210]),
    ("fourier", r"\usepackage{fourier,amsmath,amssymb}\providecommand{\Box}{\square}", [180]),
    ("cmbright", r"\usepackage{cmbright,amsmath,amssymb}", [180]),
    ("txfonts", r"\usepackage{txfonts,amsmath}\providecommand{\Box}{\square}", [180]),
]


def build_catalog():
    items = [(d, [d], 1) for d in string.digits]
    items += [(c, [c], 2) for c in string.ascii_lowercase] + [(c, [c], 3) for c in string.ascii_uppercase]
    items += [(f"\\mathrm{{{c}}}", [f"\\mathrm{{{c}}}"], 4) for c in string.ascii_lowercase]
    items += [(f"\\mathrm{{{c}}}", [f"\\mathrm{{{c}}}"], 5) for c in string.ascii_uppercase]
    items += [(f"\\mathcal{{{c}}}", [f"\\mathcal{{{c}}}"], 6) for c in string.ascii_uppercase]
    items += [(f"\\mathbb{{{c}}}", [f"\\mathbb{{{c}}}"], 7) for c in string.ascii_uppercase]
    items += [(g, [g], 8) for g in GREEK_LOW + GREEK_UP]
    items += [(op, [f"\\displaystyle {op}", f"\\textstyle {op}"], 9) for op in BIG_OPS]
    items += [(tok, exprs, 10) for tok, exprs in DELIMS]
    items += [(s, ["\\prime" if s == "'" else s], 11) for s in SYMS]
    return items


def _render_batch(preamble, exprs, dpi):
    latex_bin = shutil.which("latex") or "/Library/TeX/texbin/latex"
    dvipng_bin = shutil.which("dvipng") or "/Library/TeX/texbin/dvipng"
    env = {**os.environ, "HOME": "/tmp", "TEXMFVAR": "/tmp/texmf-var"}
    results = []
    for start in range(0, len(exprs), 90):
        chunk = exprs[start:start + 90]
        with tempfile.TemporaryDirectory() as d:
            lines = [
                r"\documentclass[12pt]{article}",
                r"\usepackage[paperwidth=16in,paperheight=115in,margin=0.2in]{geometry}\pagestyle{empty}",
                preamble, r"\setlength{\parindent}{0pt}\setlength{\parskip}{18pt}\begin{document}",
                *[r"\mbox{\rule[-1.8em]{5pt}{4.2em}\hspace{22pt}$" + c + r"$\hspace{22pt}\rule{5pt}{1em}}\par" for c in chunk],
                r"\end{document}",
            ]
            tex_p, dvi_p, png_p = os.path.join(d, "s.tex"), os.path.join(d, "s.dvi"), os.path.join(d, "s.png")
            Path(tex_p).write_text("\n".join(lines), encoding="utf-8")
            r1 = subprocess.run([latex_bin, "-interaction=nonstopmode", "-output-directory", d, tex_p], capture_output=True, text=True, env=env)
            if not os.path.exists(dvi_p):
                raise RuntimeError(f"LaTeX failed:\n{r1.stdout[-600:]}")
            subprocess.run([dvipng_bin, "-T", "tight", "-D", str(dpi), "-bg", "White", "-o", png_p, dvi_p], capture_output=True, env=env, check=True)
            img = cv2.imread(png_p, cv2.IMREAD_GRAYSCALE)
            edges = np.flatnonzero(np.diff(np.r_[False, (img < 235).any(axis=1), False]))
            bands = list(zip(edges[::2], edges[1::2]))
            if len(bands) != len(chunk):
                raise RuntimeError(f"Band mismatch: {len(bands)} vs {len(chunk)} (dpi={dpi})")
            for y0, y1 in bands:
                band = 255 - img[y0:y1]
                b_ink = (band > 30).astype(np.uint8)
                ce = np.flatnonzero(np.diff(np.r_[False, b_ink.any(axis=0), False]))
                lx1, rx0, rx1 = ce[1], ce[-2], ce[-1]
                ry = np.flatnonzero(b_ink[:, rx0:rx1].any(axis=1))
                em_px, y_base = float(max(4, ry[-1] - ry[0] + 1)), float(ry[-1] + 1)
                mid = band[:, lx1 + 6:rx0 - 6]
                mx, my, mw, mh = cv2.boundingRect((mid > 24).astype(np.uint8))
                geom = (mw / em_px, mh / em_px, (y_base - my) / em_px, (my + mh - y_base) / em_px)
                results.append((mid[my:my + mh, mx:mx + mw].copy(), geom))
    return results


def render():
    catalog = build_catalog()
    tasks = [(idx, expr) for idx, (_, exprs, _) in enumerate(catalog) for expr in exprs]
    exprs = [e for _, e in tasks]
    blocks, shapes, geoms, meta = [], [], [], []
    for pkg_id, (name, preamble, dpis) in enumerate(FONT_PACKAGES):
        for dpi in dpis:
            for (cls_i, _), (crop, geom) in zip(tasks, _render_batch(preamble, exprs, dpi)):
                blocks.append(crop.tobytes())
                shapes.append(crop.shape)
                geoms.append(geom)
                meta.append((cls_i, pkg_id, dpi))
            print(f"Rendered {name:10s} @{dpi}dpi -> {len(tasks)} glyphs", flush=True)
    np.savez_compressed(
        ROOT / "math.raw.npz", tokens=np.array([t for t, _, _ in catalog]),
        categories=np.array([c for _, _, c in catalog], dtype=np.int16),
        data=np.frombuffer(b"".join(blocks), dtype=np.uint8),
        shapes=np.array(shapes, dtype=np.int32), geoms=np.array(geoms, dtype=np.float32),
        meta=np.array(meta, dtype=np.int32),
    )


def augment(img, rng):
    h, w = img.shape
    scale = np.clip(rng.uniform(11, 38) / max(4, h), 0.38, 1.9)
    nw, nh = max(2, round(w * scale * rng.uniform(0.86, 1.16))), max(2, round(h * scale))
    src = np.pad(cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC), 5)
    m = cv2.getRotationMatrix2D((5 + nw / 2, 5 + nh / 2), rng.normal(0, 2.4), 1.0)
    m[0, 1] += rng.uniform(-0.09, 0.09)
    src = cv2.warpAffine(src, m, (nw + 10, nh + 10))
    if rng.random() < 0.75:
        src = cv2.GaussianBlur(src, (3, 3), rng.uniform(0.15, 0.95))
    mask = (src > min(rng.uniform(52, 168), 0.74 * max(1.0, float(src.max())))).astype(np.uint8)
    r = rng.random()
    if r < 0.12 and min(nh, nw) >= 5:
        return cv2.dilate(mask, np.ones((2, 2), np.uint8))
    if 0.12 <= r < 0.18 and min(nh, nw) >= 8:
        er = cv2.erode(mask, np.ones((2, 2), np.uint8))
        return er if er.any() else mask
    return mask


def fit():
    from glyph import feature, unit
    raw = np.load(ROOT / "math.raw.npz", allow_pickle=False)
    tokens = [str(t) for t in raw["tokens"]]
    n_cls, pixels = len(tokens), raw["data"]
    rng = np.random.default_rng(20261231)
    p_feats, p_cls, p_font, X_l, y_l = [], [], [], [], []
    cls_geoms = [[] for _ in range(n_cls)]
    pos = 0
    for (h, w), geom, (cls_i, pkg_id, _) in zip(raw["shapes"], raw["geoms"], raw["meta"]):
        img = pixels[pos:pos + h * w].reshape(h, w)
        pos += h * w
        m0 = (img >= min(105, 0.65 * max(1, int(img.max())))).astype(np.uint8)
        x, y, a, b = cv2.boundingRect(m0)
        if not (a and b):
            m0 = (img > 10).astype(np.uint8)
            x, y, a, b = cv2.boundingRect(m0)
        f0 = feature(m0[y:y + b, x:x + a])
        p_feats.append(f0); p_cls.append(cls_i); p_font.append(pkg_id); cls_geoms[cls_i].append(geom)
        X_l.append(f0); y_l.append(cls_i)
        for _ in range(14 if pkg_id == 0 else 8):
            ma = augment(img, rng)
            xa, ya, aa, ba = cv2.boundingRect(ma)
            X_l.append(feature(ma[ya:ya + ba, xa:xa + aa]) if (aa and ba) else f0)
            y_l.append(cls_i)

    X, y_arr = np.stack(X_l).astype(np.float32), np.array(y_l, dtype=np.int32)
    proto_mat = np.stack(p_feats).astype(np.float32)
    d = X.shape[1]
    gram = (X.T @ X).astype(np.float64)
    gram.flat[::d + 1] += 1.4
    rhs = np.column_stack([X[y_arr == c].sum(axis=0) if (y_arr == c).any() else np.zeros(d) for c in range(n_cls)]).astype(np.float64)
    w_lin = np.linalg.solve(gram, rhs).astype(np.float16)

    packed = np.rint(255.0 * proto_mat / np.maximum(1e-7, proto_mat.max(axis=-1, keepdims=True))).astype(np.uint8)
    basis = unit(packed.astype(np.float32))
    m_sz = len(basis)
    gram_k, rhs_k = np.zeros((m_sz, m_sz), dtype=np.float64), np.zeros((m_sz, n_cls), dtype=np.float64)
    for s in range(0, len(X), 2048):
        xb, yb = X[s:s + 2048], y_arr[s:s + 2048]
        phi = np.exp(10.0 * (xb @ basis.T - 1.0)).astype(np.float64)
        gram_k += phi.T @ phi
        for c in np.unique(yb):
            rhs_k[:, c] += phi[yb == c].sum(axis=0)
    gram_k.flat[::m_sz + 1] += 2.2
    w_ker = np.linalg.solve(gram_k, rhs_k).astype(np.float16)

    np.savez_compressed(
        ROOT / "math.npz", tokens=np.array(tokens), categories=raw["categories"],
        geometry=np.array([np.median(g, axis=0) for g in cls_geoms], dtype=np.float32),
        bank=packed, proto_cls=np.array(p_cls, dtype=np.int16), proto_font=np.array(p_font, dtype=np.int8),
        linear=w_lin, kernel=w_ker, samples=np.int32(len(X)),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["render", "fit", "all"])
    act = ap.parse_args().action
    if act in ("render", "all"):
        render()
    if act in ("fit", "all"):
        fit()
