"""Offline CPU LaTeX-OCR without neural networks, gradient descent, or language models."""
import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_k, "1")
from functools import lru_cache
import numpy as np
from PIL import Image, ImageOps
from bank import SymbolBank
from segment import preprocess, extract_atoms
from parse import parse_formula

_NO_SPACE_BEFORE = {"_", "^", "{", "}", ")", "]", ",", ";", ":"}
_NO_SPACE_AFTER = {"_", "^", "{", "(", "["}


def format_latex(tokenized):
    """Compact space-tokenized LaTeX into clean human-readable LaTeX."""
    toks = tokenized.strip().split()
    if not toks:
        return ""
    out = [toks[0]]
    for prev, cur in zip(toks, toks[1:]):
        tight = (
            cur in _NO_SPACE_BEFORE
            or prev in _NO_SPACE_AFTER
            or (prev.startswith("\\") and prev not in ("\\,", "\\;", "\\:", "\\!", "\\quad", "\\qquad") and cur in ("{", "["))
            or (prev in ("\\left", "\\right") and not cur[0].isalpha())
        )
        out.append(cur if tight else " " + cur)
    return "".join(out)


def read_image(path):
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
            rgba = im.convert("RGBA")
            bg = Image.new("RGB", rgba.size, "white")
            bg.paste(rgba, mask=rgba.getchannel("A"))
            return np.asarray(bg.convert("L")).copy()
        return np.asarray(im.convert("L")).copy()


@lru_cache(maxsize=1)
def _default_bank():
    return SymbolBank()


class LaTeXOCR:
    def __init__(self, model_path=None):
        self.bank = SymbolBank(model_path) if model_path else _default_bank()

    def read(self, gray, compact=False):
        """Recognize a math formula grayscale image into LaTeX."""
        mask, _ = preprocess(gray)
        if not mask.any():
            return ""
        atoms, em = extract_atoms(mask, self.bank)
        if not atoms:
            return ""
        tex = parse_formula(atoms, self.bank, em)
        return format_latex(tex) if compact else tex


if __name__ == "__main__":
    import argparse
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("image", help="Path to cropped mathematical formula image")
    cli.add_argument("--tokenized", action="store_true", help="Output space-separated benchmark tokens")
    args = cli.parse_args()
    print(LaTeXOCR().read(read_image(args.image), compact=not args.tokenized))
