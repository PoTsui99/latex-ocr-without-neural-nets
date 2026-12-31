"""Reproducible public benchmark evaluator for IM2LATEX-100K Test and UniMER-Test."""
import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2
import numpy as np
import pyarrow.parquet as pq
from nltk.translate.bleu_score import corpus_bleu

cv2.setNumThreads(1)
ROOT = Path(__file__).resolve().parent
SPACE_TOKS = {"\\,", "\\;", "\\:", "\\!", "~", "\\", "\\quad", "\\qquad"}
_OP_NAMES = set((
    "arccos arcsin arctan arg cos cosh cot coth csc deg det dim exp gcd hom inf ker lg "
    "lim liminf limsup ln log max min Pr sec sin sinh sup tan tanh"
).split())
_OP_STAR = {"det", "gcd", "inf", "lim", "liminf", "limsup", "max", "min", "Pr", "sup"}


def myers_edit_distance(a, b):
    """Myers (1999) bit-parallel Levenshtein distance: ~77x faster via C PyLong bitvectors."""
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if la == 0 or lb == 0:
        return max(la, lb)
    i = 0
    while i < la and i < lb and a[i] == b[i]:
        i += 1
    while la > i and lb > i and a[la - 1] == b[lb - 1]:
        la -= 1
        lb -= 1
    a, b = a[i:la], b[i:lb]
    if not a or not b:
        return max(len(a), len(b))
    if len(a) > len(b):
        a, b = b, a
    m = len(a)
    peq = {}
    for idx, ch in enumerate(a):
        peq[ch] = peq.get(ch, 0) | (1 << idx)
    mask = (1 << m) - 1
    pv, mv, sc, high, get = mask, 0, m, 1 << (m - 1), peq.get
    for ch in b:
        eq = get(ch, 0)
        xv = eq | mv
        xh = (((eq & pv) + pv) ^ pv) | eq
        ph = mv | ((~(xh | pv)) & mask)
        mh = pv & xh
        if ph & high:
            sc += 1
        elif mh & high:
            sc -= 1
        ph = ((ph << 1) | 1) & mask
        mh = (mh << 1) & mask
        pv = mh | ((~(xv | ph)) & mask)
        mv = ph & xv
    return sc


def levenshtein_norm(a, b):
    mx = max(len(a), len(b))
    return 0.0 if mx == 0 else myers_edit_distance(a, b) / mx


def tokenize_13a(text):
    text = text.replace("<skipped>", "")
    text = re.sub(r"([\{-\~\[-\` -\&\(-\+\:-\@\/])", r" \1 ", text)
    text = re.sub(r"([^0-9])([\.,])", r"\1 \2 ", text)
    text = re.sub(r"([\.,])([^0-9])", r" \1 \2", text)
    text = re.sub(r"([0-9])(-)", r"\1 \2 ", text)
    return text.split()


def to_im2latex_norm(latex):
    toks, out, i = latex.strip().split(), [], 0
    while i < len(toks):
        t = toks[i]
        if t.startswith("\\") and t[1:] in _OP_NAMES:
            name = t[1:]
            out.extend(["\\operatorname*" if name in _OP_STAR else "\\operatorname", "{", *list(name), "}"])
        elif t == "'":
            out.extend(["^", "{", "\\prime", "}"])
        elif t == "\\mathcal" and i + 3 < len(toks) and toks[i + 1] == "{" and toks[i + 3] == "}":
            out.extend(["{", "\\cal", toks[i + 2], "}"])
            i += 4
            continue
        elif t in ("\\mathcal", "\\mathbf"):
            out.append("\\cal" if t == "\\mathcal" else "\\bf")
        else:
            out.append(t)
        i += 1
    return " ".join(out)


def score_predictions(preds, refs):
    bleu_tok = corpus_bleu([[r.split()] for r in refs], [p.split() for p in preds]) * 100.0
    bleu_13a = corpus_bleu([[tokenize_13a(r)] for r in refs], [tokenize_13a(p) for p in preds])
    edit_dis = float(np.mean([levenshtein_norm(p, r) for p, r in zip(preds, refs)]))
    em = float(np.mean([p.replace(" ", "") == r.replace(" ", "") for p, r in zip(preds, refs)])) * 100.0
    return {
        "im2latex_bleu": round(bleu_tok, 2),
        "unimer_bleu": round(bleu_13a, 4),
        "edit_dis": round(edit_dis, 4),
        "edit_sim": round((1.0 - edit_dis) * 100.0, 2),
        "str_em_nospace": round(em, 2),
    }


def decode_im2latex_crop(png_bytes):
    arr = cv2.imdecode(np.frombuffer(png_bytes, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if arr is None:
        return np.full((16, 16), 255, dtype=np.uint8)
    if arr.ndim == 3 and arr.shape[2] == 4:
        alpha = arr[:, :, 3]
        x, y, w, h = cv2.boundingRect((alpha > 0).astype(np.uint8))
        if w > 0 and h > 0:
            H, W = alpha.shape
            sub = arr[max(0, y - 4):min(H, y + h + 4), max(0, x - 4):min(W, x + w + 4)].astype(np.uint16)
            a = sub[:, :, 3:4]
            return cv2.cvtColor(((sub[:, :, :3] * a + 255 * (255 - a)) // 255).astype(np.uint8), cv2.COLOR_BGR2GRAY)
        return np.full((16, 16), 255, dtype=np.uint8)
    gray = arr if arr.ndim == 2 else cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
    x, y, w, h = cv2.boundingRect((gray < 255).astype(np.uint8))
    return gray[max(0, y - 4):min(gray.shape[0], y + h + 4), max(0, x - 4):min(gray.shape[1], x + w + 4)] if (w and h) else gray


def _render_tex_mask(formula, dpi=160):
    latex_bin, dvipng_bin = shutil.which("latex"), shutil.which("dvipng")
    if not (latex_bin and dvipng_bin):
        return None
    env = {**os.environ, "HOME": "/tmp", "TEXMFVAR": "/tmp/texmf-var"}
    doc = (
        "\\documentclass[12pt]{article}\n\\usepackage{amsmath,amssymb,amsfonts}\n\\pagestyle{empty}\n"
        f"\\begin{{document}}\n\\[\n{formula}\n\\]\n\\end{{document}}\n"
    )
    with tempfile.TemporaryDirectory() as d:
        tex_p, dvi_p, png_p = os.path.join(d, "f.tex"), os.path.join(d, "f.dvi"), os.path.join(d, "f.png")
        Path(tex_p).write_text(doc, encoding="utf-8")
        subprocess.run([latex_bin, "-interaction=nonstopmode", "-halt-on-error", "-output-directory", d, tex_p],
                       capture_output=True, env=env, timeout=8)
        if not os.path.exists(dvi_p):
            return None
        subprocess.run([dvipng_bin, "-T", "tight", "-D", str(dpi), "-bg", "White", "-o", png_p, dvi_p],
                       capture_output=True, env=env, timeout=8)
        img = cv2.imread(png_p, cv2.IMREAD_GRAYSCALE) if os.path.exists(png_p) else None
        if img is None:
            return None
        m = (img < 200).astype(np.uint8)
        x, y, w, h = cv2.boundingRect(m)
        return m[y:y + h, x:x + w] if (w and h) else np.zeros((1, 1), dtype=np.uint8)


def evaluate_rendered(preds, refs, workers=8):
    def pair_eval(pair):
        pm, rm = _render_tex_mask(pair[0]), _render_tex_mask(pair[1])
        if rm is None:
            return None
        if pm is None:
            return (0, 0, 0, 0.0)
        em = int(pm.shape == rm.shape and np.array_equal(pm, rm))
        pc, rc = pm[:, pm.any(axis=0)], rm[:, rm.any(axis=0)]
        em_nw = int(pc.shape == rc.shape and np.array_equal(pc, rc))
        H = max(pc.shape[0], rc.shape[0], 1)
        p_pad, r_pad = np.zeros((H, pc.shape[1]), np.uint8), np.zeros((H, rc.shape[1]), np.uint8)
        p_pad[(H - pc.shape[0]) // 2:(H - pc.shape[0]) // 2 + pc.shape[0]] = pc
        r_pad[(H - rc.shape[0]) // 2:(H - rc.shape[0]) // 2 + rc.shape[0]] = rc
        ps, rs = [p_pad[:, c].tobytes() for c in range(p_pad.shape[1])], [r_pad[:, c].tobytes() for c in range(r_pad.shape[1])]
        mx = max(len(ps), len(rs), 1)
        return (1, em, em_nw, 1.0 - myers_edit_distance(ps, rs) / mx)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        valid = [r for r in ex.map(pair_eval, zip(preds, refs)) if r is not None]
    if not valid:
        return {}
    arr = np.array(valid, dtype=np.float64)
    return {
        "compile_rate": round(float(arr[:, 0].mean() * 100.0), 2),
        "img_em": round(float(arr[:, 1].mean() * 100.0), 2),
        "img_em_nows": round(float(arr[:, 2].mean() * 100.0), 2),
        "img_edit_sim": round(float(arr[:, 3].mean() * 100.0), 2),
        "scored": len(valid),
    }


def run_worker(parquet_path, dataset, subset, shard_id, num_shards, limit, out_file):
    from latex_ocr import LaTeXOCR
    eng, preds = LaTeXOCR(), {}
    pf = pq.ParquetFile(parquet_path)
    if dataset == "im2latex":
        idx, seen = 0, 0
        for batch in pf.iter_batches(batch_size=256, columns=["image", "formula_normalized"]):
            imgs, norms = batch.column(0), batch.column(1)
            for r in range(batch.num_rows):
                norm = norms[r].as_py()
                if norm and norm.strip():
                    if limit and seen >= limit:
                        break
                    if seen % num_shards == shard_id:
                        preds[str(idx)] = eng.read(decode_im2latex_crop(imgs[r].as_py()["bytes"]))
                    seen += 1
                idx += 1
            if limit and seen >= limit:
                break
    else:
        start, end = {"CPE": (0, 5921), "SPE": (5921, 12683), "SCE": (12683, 17425)}[subset]
        if limit:
            end = min(end, start + limit)
        idx = 0
        for batch in pf.iter_batches(batch_size=256, columns=["image"]):
            b_end = idx + batch.num_rows
            if b_end <= start:
                idx = b_end
                continue
            if idx >= end:
                break
            imgs = batch.column(0)
            for r in range(batch.num_rows):
                g_i = idx + r
                if start <= g_i < end and (g_i - start) % num_shards == shard_id:
                    gray = cv2.imdecode(np.frombuffer(imgs[r].as_py()["bytes"], dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
                    preds[str(g_i)] = eng.read(gray) if gray is not None else ""
            idx = b_end
    Path(out_file).write_text(json.dumps(preds), encoding="utf-8")


def run_sharded(parquet_path, dataset, subset="ALL", workers=6, limit=0):
    with tempfile.TemporaryDirectory() as d:
        procs, files = [], []
        for k in range(workers):
            out_f = os.path.join(d, f"s_{k}.json")
            files.append(out_f)
            procs.append(subprocess.Popen([
                sys.executable, __file__, "--worker", "--parquet", str(parquet_path),
                "--dataset", dataset, "--subset", subset, "--shard-id", str(k),
                "--num-shards", str(workers), "--limit", str(limit), "--out", out_f,
            ]))
        for k, p in enumerate(procs):
            if p.wait() != 0:
                raise RuntimeError(f"Worker shard {k} failed")
        merged = {}
        for f in files:
            merged.update(json.loads(Path(f).read_text(encoding="utf-8")))
        return merged


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("data_dir", nargs="?", default="benchmarks", help="Directory with im2latex and unimer parquet files")
    ap.add_argument("--download", action="store_true", help="Download public parquet splits from Hugging Face Hub")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--smoke", action="store_true", help="Quick 200-sample smoke run per split")
    ap.add_argument("--output", default="results/scores.json")
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--parquet", default="", help=argparse.SUPPRESS)
    ap.add_argument("--dataset", default="im2latex", help=argparse.SUPPRESS)
    ap.add_argument("--subset", default="ALL", help=argparse.SUPPRESS)
    ap.add_argument("--shard-id", type=int, default=0, help=argparse.SUPPRESS)
    ap.add_argument("--num-shards", type=int, default=6, help=argparse.SUPPRESS)
    ap.add_argument("--limit", type=int, default=0, help=argparse.SUPPRESS)
    ap.add_argument("--out", default="", help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.worker:
        run_worker(args.parquet, args.dataset, args.subset, args.shard_id, args.num_shards, args.limit, args.out)
        return

    base = Path(args.data_dir)
    if args.download:
        from huggingface_hub import hf_hub_download
        hf_hub_download("yuntian-deng/im2latex-100k", "original/test-00000-of-00001.parquet", repo_type="dataset", local_dir=base / "im2latex")
        hf_hub_download("wanderkid/UniMER_Dataset", "data/test-00000-of-00001.parquet", repo_type="dataset", local_dir=base / "unimer")

    im_pq = base / "im2latex/original/test-00000-of-00001.parquet"
    uni_pq = base / "unimer/data/test-00000-of-00001.parquet"
    limit = 200 if args.smoke else 0
    results = {}

    if im_pq.exists():
        print(f"Evaluating IM2LATEX-100K Test ({args.workers} workers)...", flush=True)
        t_im = pq.read_table(im_pq, columns=["formula_normalized"])
        valid_idxs, im_refs = [], []
        for i in range(t_im.num_rows):
            norm = t_im["formula_normalized"][i].as_py()
            if norm and norm.strip():
                valid_idxs.append(i)
                im_refs.append(norm.strip())
                if limit and len(valid_idxs) >= limit:
                    break
        t0 = time.time()
        pmap = run_sharded(im_pq, "im2latex", workers=args.workers, limit=limit)
        dt = time.time() - t0
        preds_raw = [pmap[str(i)] for i in valid_idxs]
        preds_norm = [to_im2latex_norm(p) for p in preds_raw]
        refs_ns = [" ".join(t for t in r.split() if t not in SPACE_TOKS) for r in im_refs]
        preds_ns = [" ".join(t for t in p.split() if t not in SPACE_TOKS) for p in preds_norm]
        vis_n = min(40 if args.smoke else 120, len(im_refs))
        stride = max(1, len(im_refs) // vis_n)
        results["im2latex_100k_test"] = {
            "samples": len(im_refs),
            "seconds": round(dt, 2),
            "normalized": score_predictions(preds_norm, im_refs),
            "no_spacing_tokens": score_predictions(preds_ns, refs_ns),
            "visual_rendered": evaluate_rendered(preds_raw[::stride][:vis_n], im_refs[::stride][:vis_n]),
        }
        print("IM2LATEX-100K:", results["im2latex_100k_test"], flush=True)

    if uni_pq.exists():
        t_uni = pq.read_table(uni_pq, columns=["text"])["text"].to_pylist()
        results["unimer_test"] = {}
        for sub, s, e in [("SPE", 5921, 12683), ("SCE", 12683, 17425), ("CPE", 0, 5921)]:
            e_lim = min(e, s + limit) if limit else e
            print(f"Evaluating UniMER-Test [{sub}] ({e_lim - s} samples)...", flush=True)
            t1 = time.time()
            umap = run_sharded(uni_pq, "unimer", subset=sub, workers=args.workers, limit=limit)
            dt = time.time() - t1
            up = [umap[str(i)] for i in range(s, e_lim)]
            ur = [t_uni[i].strip() for i in range(s, e_lim)]
            sc = score_predictions(up, ur)
            results["unimer_test"][sub] = {
                "samples": len(ur), "seconds": round(dt, 2),
                "bleu": sc["unimer_bleu"], "edit_dis": sc["edit_dis"],
                "edit_sim": sc["edit_sim"], "str_em_nospace": sc["str_em_nospace"],
            }
            print(f"UniMER-{sub}:", results["unimer_test"][sub], flush=True)

    out_p = Path(args.output)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved results to {out_p}", flush=True)


if __name__ == "__main__":
    main()
