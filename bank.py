"""Closed-form multi-prototype + RBF kernel + linear ridge math symbol scorer."""
from pathlib import Path
import numpy as np
from glyph import unit

ROOT = Path(__file__).resolve().parent
RARE_HEAVY = {
    "?", "\\imath", "\\jmath", "\\iota", "\\upsilon", "\\varsigma", "\\varpi", "\\bigotimes", "\\bigoplus",
    "\\bigcup", "\\bigcap", "\\coprod", "\\ddagger", "\\wp", "\\aleph", "\\emptyset", "\\varnothing",
    "\\angle", "\\vdots", "\\asymp", "\\models", "\\vdash", "\\doteq", "\\ni", "\\Leftarrow",
    "\\Longleftrightarrow", "\\Longrightarrow", "\\longleftarrow", "\\rightharpoonup", "\\uparrow",
    "\\downarrow", "\\backslash", "\\#", "\\$", "\\&",
}
MULTI_CC_ONLY = {";", ":", "=", "\\equiv", "\\approx", "\\div", "\\cdots", "\\ldots", "\\vdots", "!", "?"}


class SymbolBank:
    def __init__(self, path=None):
        with np.load(Path(path) if path else ROOT / "math.npz", allow_pickle=False) as d:
            self.tokens = [str(t) for t in d["tokens"]]
            self.cats = d["categories"].astype(np.int32)
            self.geom = d["geometry"].astype(np.float32)  # (C, 4): gw, gh, g_top, g_bot in em
            self.proto_cls = d["proto_cls"].astype(np.int32)
            self.basis = unit(d["bank"].astype(np.float32))
            self.w_lin = d["linear"].astype(np.float32)
            self.w_ker = d["kernel"].astype(np.float32)
        self.n_classes = len(self.tokens)
        self.tok_to_id = {t: i for i, t in enumerate(self.tokens)}
        cls_p = [np.flatnonzero(self.proto_cls == c) for c in range(self.n_classes)]
        self._proto_grid = np.zeros((self.n_classes, max(len(x) for x in cls_p)), dtype=np.int32)
        for c, idx in enumerate(cls_p):
            self._proto_grid[c, :len(idx)] = idx
            self._proto_grid[c, len(idx):] = idx[0]

        self.prior = np.zeros(self.n_classes, dtype=np.float32)
        self.single_cc_pen = np.zeros(self.n_classes, dtype=np.float32)
        cat_priors = {4: -0.048, 5: -0.048, 6: -0.026, 7: -0.036}
        for i, (t, cat) in enumerate(zip(self.tokens, self.cats)):
            self.prior[i] = cat_priors.get(int(cat), 0.0)
            if t in RARE_HEAVY:
                self.prior[i] -= 0.105
            if t in ("\\imath", "\\jmath", "?"):
                self.prior[i] -= 0.220
            if t in ("\\bullet", "\\circ", "\\star", "\\dagger"):
                self.prior[i] -= 0.040
            if t in MULTI_CC_ONLY:
                self.single_cc_pen[i] = -0.16

    def score_intrinsic(self, feats, wh_ratios, n_ccs=None):
        match = feats @ self.basis.T
        sim = match[:, self._proto_grid].max(axis=2)
        ker = np.exp(10.0 * (match - 1.0)) @ self.w_ker
        lin = feats @ self.w_lin
        bonus = 0.11 * np.clip(ker, -0.15, 0.95) + 0.065 * np.clip(lin, -0.15, 0.65)
        score = sim + bonus - 0.75 * bonus.max(axis=1, keepdims=True) + self.prior
        if n_ccs is not None:
            score += np.where((np.asarray(n_ccs) == 1)[:, None], self.single_cc_pen[None, :], 0.0)
        exp_ratio = np.maximum(0.05, self.geom[:, 0]) / np.maximum(0.05, self.geom[:, 1])
        log_err = np.abs(np.log(np.maximum(0.03, wh_ratios)[:, None] / exp_ratio[None, :]))
        tol = np.where(self.cats == 10, 0.90, np.where(self.cats == 9, 0.34, 0.15))[None, :]
        return score - np.minimum(0.20, 0.10 * np.maximum(0.0, log_err - tol)), sim

    def apply_baseline_geometry(self, base_scores, rel_h, rel_top, rel_bot):
        gh, gtop, gbot = self.geom[:, 1][None, :], self.geom[:, 2][None, :], self.geom[:, 3][None, :]
        flex = ((self.cats == 10) | (self.cats == 9))[None, :]
        pen = (0.28 * np.maximum(0.0, np.abs(rel_h[:, None] - gh) - 0.08)
               + 0.22 * np.maximum(0.0, np.abs(rel_top[:, None] - gtop) - 0.09)
               + 0.26 * np.maximum(0.0, np.abs(rel_bot[:, None] - gbot) - 0.08))
        big_pen = np.where((self.cats == 9)[None, :], np.where(rel_h[:, None] < 0.84, 0.12, 0.0), 0.0)
        return base_scores - np.where(flex, big_pen, np.minimum(0.32, pen))
