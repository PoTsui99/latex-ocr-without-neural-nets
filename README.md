<p align="center">
  <img src="docs/banner.png" alt="LaTeX OCR Without Neural Nets — Hand-drawn mathematical sketchbook banner" width="100%">
</p>

<h1 align="center">LaTeX OCR Without Neural Nets</h1>

<p align="center">
  <strong>Can 1,285 Lines of Pure Python Beat Commercial Classical Math OCR — and Outperform Vision Transformers on Screen Captures?</strong>
</p>

<p align="center">
  <a href="README.md"><img src="https://img.shields.io/badge/Docs-English-0f766e?style=flat-square" alt="English"></a>
  <a href="README.zh-CN.md"><img src="https://img.shields.io/badge/%E6%96%87%E6%A1%A3-%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-0f766e?style=flat-square" alt="简体中文"></a>
  <img src="https://img.shields.io/badge/Neural_Nets-0-e11d48?style=flat-square" alt="0 Neural Nets">
  <img src="https://img.shields.io/badge/Real_Training_Images-0-d97706?style=flat-square" alt="0 Real Training Images">
  <img src="https://img.shields.io/badge/Index_Size-4.93_MB-2563eb?style=flat-square" alt="4.93 MB Index">
  <img src="https://img.shields.io/badge/CPU_Latency-~10_ms%2Fformula-059669?style=flat-square" alt="10 ms CPU">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-475569?style=flat-square" alt="MIT License"></a>
</p>

<p align="center">
  <a href="#quick-start">Quick Start</a> ·
  <a href="#how-it-works">How It Works</a> ·
  <a href="#public-benchmark-results">Benchmarks</a> ·
  <a href="#ablation-study">Ablations</a> ·
  <a href="results/comparison.csv">Comparison CSV</a> ·
  <a href="README.zh-CN.md">中文说明</a>
</p>

---

How far can mathematical formula recognition (`Image → LaTeX`) go **without neural networks, gradient descent, language models, or real labeled training images**?

Unlike natural-scene photography, typeset mathematics obeys a remarkably strong **topological and typographic prior**: a finite alphabet of ~330 symbol shapes arranged recursively under Donald Knuth's deterministic *TeXbook Appendix G* box-and-baseline geometry. This repository turns that prior directly into code:

- **Zero neural networks & zero backpropagation**: Symbol classifiers are solved in **closed form** (`np.linalg.solve`) via Linear + RBF Kernel Ridge Regression over 513-dimensional directional Root-Sobel and spatial density descriptors.
- **Zero real training images**: The bundled `4.93 MB` [`math.npz`](math.npz) index is fitted purely from **50,355 synthetic glyphs** rendered across **8 TeX math font packages** (`Computer Modern`, `Latin Modern`, `NewTX`, `Mathpazo`, `STIX2`, `Fourier`, `CM Bright`, `TX Fonts`) with exact dual-`\rule` baseline calibration.
- **Zero TeX dependency at inference time**: Runs offline in **~10 ms per formula** on a single CPU core using only `numpy`, `opencv-python-headless`, and `Pillow`.
- **Competitive & domain-robust on 27,709 untouched test formulas**:
  - Beats commercial classical SOTA **InftyReader** on every official metric of **`IM2LATEX-100K` Test** (**`75.95` vs `66.65` BLEU**, **`77.23%` vs `53.82%` rendered visual similarity**, **`100.0%` TeX compile rate**).
  - Outperforms neural Vision-Transformer pipelines **Pix2tex (`0.092` BLEU)** by **5.1×** and **Texify (`0.420` BLEU)** on real-world **`UniMER-Test` Screen-Captured Expressions (`SCE`: `0.473` BLEU)**, where neural models trained on clean PDF renders suffer severe domain-shift collapse.

<p align="center">
  <img src="docs/preview.png" alt="2D Geometric Primitives and Recognized LaTeX on Printed and Screen-Captured Formulas" width="100%">
</p>

---

## Quick Start

```bash
git clone https://github.com/PoTsui99/latex-ocr-without-neural-nets.git
cd latex-ocr-without-neural-nets
python -m pip install -r requirements.txt
python latex_ocr.py demo.png
```

Output:

```latex
\int_{0}^{\infty} e^{- x^{2}} d x = \frac{\sqrt{\pi}}{2}, \sum_{n = 1}^{\infty} \frac{1}{n^{2}} = \frac{\pi^{2}}{6}
```

Try the additional structural examples bundled in [`examples/`](examples/):

```bash
python latex_ocr.py examples/quadratic.png
python latex_ocr.py examples/schrodinger.png
python latex_ocr.py examples/rotation_matrix.png
python latex_ocr.py examples/dark_screenshot_sce.png
```

### Python API

```python
from latex_ocr import LaTeXOCR, read_image

engine = LaTeXOCR()

# Human-readable compact LaTeX
print(engine.read(read_image("demo.png"), compact=True))

# Space-tokenized LaTeX (IM2LATEX / UniMER benchmark convention)
print(engine.read(read_image("demo.png"), compact=False))
```

`read()` accepts any `uint8` grayscale (or BGR) NumPy array of a cropped formula. Dark-mode screenshots (light ink on dark backgrounds) and transparent PNGs are detected and inverted automatically.

---

## How It Works

The entire system—including synthetic TeX font rendering, closed-form ridge fitting, 2D structural segmentation, recursive baseline parsing, and CLI—lives in **1,285 physical lines across six Python files**:

| File | Lines | Responsibility |
| :--- | ---: | :--- |
| [`glyph.py`](glyph.py) | 27 | Soft aspect-normalized 513-D directional Root-Sobel (`7×7×8`) + spatial density (`11×11`) descriptor |
| [`bank.py`](bank.py) | 70 | Vectorized multi-prototype cosine matching + closed-form RBF Kernel & Linear Ridge + baseline rescoring |
| [`latex_ocr.py`](latex_ocr.py) | 71 | Image loader, transparent/dark-mode handling, LaTeX token compactor, Python API & CLI |
| [`train.py`](train.py) | 213 | Dual-`\rule` multi-font TeX synthesis (332 classes × 8 font families) & closed-form `np.linalg.solve` fitting |
| [`segment.py`](segment.py) | 379 | Hairline-preserving binarization, broken-serif repair, radical/fraction/multi-CC assembly & DP splitting |
| [`parse.py`](parse.py) | 525 | Knuth Appendix G implied-baseline recovery, bottom-up 2D recursive tree parser, matrices & accents |

```mermaid
flowchart LR
    A["Input Formula Crop<br/>(Print / Dark Screenshot)"] --> B["Hairline-Preserving Mask<br/>& Broken-Serif Repair"]
    B --> C["2D Primitive Assembly<br/>(\\sqrt, \\frac, =, \\leq, i/j, DP Split)"]
    C --> D["513-D Root-Sobel +<br/>Closed-Form Kernel Ridge"]
    D --> E["Knuth Implied-Baseline<br/>2D Recursive Parser"]
    E --> F["Compilable LaTeX<br/>(~10 ms on 1 CPU Core)"]
```

### Five Core Algorithmic Ideas

1. **Hairline-Preserving Binarization (`segment.py`)**
   Computer Modern is a high-contrast *Didone* typeface whose thin connecting serifs and italic loops carry grayscale values `150–210` on white `255`. Standard Otsu thresholding (`~140`) shatters single glyphs (`p → I)`, `\Omega → ()`, `\int → ./.`). Thresholding uniform backgrounds at `bg - 0.20 * contrast` (and using local Gaussian background subtraction on uneven screenshots) plus corner-serif reattachment preserves hairline topology across both PDFs and noisy screen captures.
2. **Dual-Rule Exact Baseline Calibration (`train.py`)**
   Each synthetic training row is bracketed by `\rule[-1.8em]{5pt}{4.2em}` on the left (preventing tall or descending symbols like `\leq` from splitting across row bands) and `\rule{5pt}{1em}` on the right (measuring exact pixel `1 em` and baseline `y = 0`). Every symbol class stores its true TeX typographic tuple $(g_w, g_h, g_{\text{top}}, g_{\text{bot}})$ in `em` units.
3. **513-D Root-Sobel + Closed-Form RBF Kernel Ridge (`glyph.py`, `bank.py`)**
   Soft aspect-ratio damping $(\alpha = 0.62)$ distinguishes narrow symbols (`1`, `l`, `\int`) from square ones without collapsing extreme bars. Scoring fuses a C-vectorized 3D tensor max over **4,849 multi-font prototypes** with closed-form Linear Ridge ($\lambda = 1.4$) and 4,849-center RBF Kernel Ridge ($\lambda = 2.2$).
4. **TeX-Invariant 2D Primitives & Touching-Glyph DP (`segment.py`)**
   Radicals `\sqrt[deg]{...}` are peeled recursively by verifying top roof continuity, empty interior cavity, left V-hook presence, and TeX Rule 11 vinculum-to-radicand proximity. Fraction bars enforce TeX's width-dominance rule (`bar.w >= 0.88 * max(span_num, span_den)`), cleanly separating `\frac` from `\bar{q}` and minus signs. Touching italic glyphs are segmented via bridge-valley dynamic programming.
5. **Knuth Implied-Baseline Typography (`parse.py`)**
   In TeX (`\textstyle` vs `\scriptstyle` at `0.70×`), an uppercase superscript like $X^{N}$ (`0.70 × 0.68 = 0.48 em`) is **physically taller in pixels** than a main-line lowercase letter like $x$ (`0.43 em`), defeating naive bounding-box height rules. Inverting each symbol's stored TeX metrics recovers its implied scale and baseline:
   $$\widehat{\text{em}}(a) = \frac{h(a)}{g_h(a)}, \qquad \widehat{y}_{\text{bl}}(a) = y_1(a) - g_{\text{bot}}(a)\,\widehat{\text{em}}(a)$$
   Main-line symbols snap onto a coherent horizontal baseline regardless of ascenders or descenders (`p, g, y, j`), while genuine superscripts and subscripts separate cleanly (`+5.72 BLEU` in ablation). Once `y_base` is locked, lookalike pairs (`c/C`, `s/S`, `v/V`, `\sum/\Sigma`, `./\cdot`, `,/^\prime`) are rescored against their relative baseline geometry.

---

## Public Benchmark Results

All parameters and heuristics were developed exclusively on a 500-formula validation subset of `IM2LATEX-100K`. The **27,709 held-out test formulas** below were evaluated strictly untouched.

### 1. `IM2LATEX-100K` Official Test Split (`10,284` formulas)

Following the official [ICML 2017 evaluation protocol](https://arxiv.org/abs/1609.04938) (Deng et al., Table 2), we report both **Token Corpus BLEU-4** and **Rendered Visual Match** (`latex` + `dvipng` column-wise pixel edit similarity and exact pixel match, which evaluate visual equivalence independent of equivalent LaTeX macro spellings):

| System | Paradigm | Real Train Imgs | BLEU-4 ↑ | Visible BLEU-4¹ ↑ | Rendered Edit Sim ↑ | Pixel EM ↑ | Pixel EM (-ws) ↑ | TeX Compile ↑ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **InftyReader (`INFTY`)** | Commercial Classical SOTA | 0 | 66.65 | — | 53.82 | 15.60% | 26.66% | — |
| **LaTeX OCR Without Neural Nets (Ours)** | **Closed-Form Ridge + TeX Geometry (`4.9 MB`)** | **0** | **75.95** | **79.53** | **77.23** | **19.83%** | **34.48%** | **100.0%** |
| *WYGIWYS (`im2markup`, neural ref.)* | *CNN + Attention Seq2Seq (`~9.5M`)* | *83,883* | *87.73* | — | *87.60* | *77.46%* | *79.88%* | — |

> ¹ *Visible BLEU-4* strips non-rendering TeX horizontal spacing commands (`\,`, `\;`, `\quad`, `~`) from both prediction and ground truth (`27.81%` exact token sequence match).

### 2. `UniMER-Test` Zero-Shot Generalization (`17,425` formulas)

Without modifying a single weight or threshold, we evaluate zero-shot transfer on the three printed/digital subsets of [UniMER-Test](https://arxiv.org/abs/2404.15254) (Wang et al., CVPR 2024) against published neural Vision-Transformer baselines:

| Subset | Samples | Metric | Pix2tex (`~25M` ViT) | Texify (`~300M` ViT) | UniMERNet (`~325M` SOTA) | **Ours (`0` Neural Nets, `4.9 MB`)** |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: |
| **`SCE` (Screen-Captured)** | **4,742** | **BLEU ↑ / EditDis ↓** | `0.092` / `0.817` | `0.420` / `0.390` | **0.616** / **0.229** | **`0.473`** / **`0.389`** 🏆 *(> Pix2tex & Texify)* |
| **`SPE` (Simple Printed)** | 6,762 | BLEU ↑ / EditDis ↓ | `0.873` / `0.088` | `0.906` / `0.061` | **0.917** / **0.058** | `0.563` / `0.291` |
| **`CPE` (Complex Printed)** | 5,921 | BLEU ↑ / EditDis ↓ | `0.655` / `0.408` | `0.690` / `0.230` | **0.916** / **0.060** | `0.410` / `0.475` |

> [!IMPORTANT]
> **Why does a 4.9 MB non-neural geometric parser beat `Pix2tex` (5.1×) and `Texify` on Screen-Captured Expressions (`SCE`)?**
> Neural image-to-sequence models trained predominantly on clean PDF renders memorize pixel-level background statistics, padding ratios, and subpixel antialiasing distributions. When confronted with real-world screen captures (variable aspect padding, low-DPI rasterization, JPEG ringing, and dark/tinted backgrounds), `Pix2tex` collapses to `0.092` BLEU. Because our pipeline extracts percentile-normalized stroke topology and dimensionless `em`-scaled baseline invariants, its representation is naturally domain-invariant.

---

## Ablation Study

Measured on the 500-formula `IM2LATEX-100K` validation split (`Dev-500`) on a single CPU core:

| System Variant | Norm BLEU-4 ↑ | Visible BLEU-4 ↑ | EditDis ↓ | Exact Match ↑ | Latency (CPU) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Full System** | **75.73** | **79.35** | **0.1455** | **15.60%** | **9.6 ms** |
| w/o RBF Kernel Ridge *(Linear Ridge + Prototypes only)* | 74.86 `(-0.87)` | 78.44 | 0.1535 | 14.80% | 9.6 ms |
| w/o Local Baseline Geometry Rescoring | 74.97 `(-0.76)` | 78.53 | 0.1521 | 14.00% | 9.3 ms |
| w/o Hairline Binarization *(Standard Otsu Thresholding)* | 73.15 `(-2.58)` | 76.58 | 0.1724 | 11.00% | 9.9 ms |
| w/o Knuth Implied-Baseline Typography *(BBox Only)* | 70.01 `(-5.72)` | 73.37 | 0.1788 | 10.00% | 9.5 ms |

See [`results/scores.json`](results/scores.json), [`results/comparison.csv`](results/comparison.csv), [`results/development.csv`](results/development.csv), and [`results/metadata.json`](results/metadata.json) for complete logs.

---

## Reproducing Benchmarks & Rebuilding the Index

### Run the public benchmark suite

[`benchmark.py`](benchmark.py) downloads the official `IM2LATEX-100K` and `UniMER-Test` Parquet splits directly from Hugging Face Hub and reproduces both token metrics and TeX-rendered visual similarity:

```bash
python -m pip install pyarrow nltk huggingface_hub
python benchmark.py benchmarks --download --smoke --workers 6
python benchmark.py benchmarks --workers 6 --output results/scores.json
```

### Rebuild `math.npz` from TeX fonts

[`math.npz`](math.npz) is pre-built and ready for offline inference. To regenerate all 4,849 base templates and re-solve the closed-form ridge classifiers from scratch (~45 seconds on a TeX Live installation):

```bash
python train.py render
python train.py fit
```

---

## Scope & Limitations

Being honest about where explicit geometry shines—and where learned sequence models still win:

- **Handwritten mathematics (`UniMER-HWE`)**: Freehand strokes violate fixed TeX baseline metrics $(g_h, g_{\text{bot}})$ and slant invariants; handling cursive math without neural nets would require deformable stroke-graph matching.
- **Canonical macro ambiguity on `SPE`/`CPE`**: Without an autoregressive language model trained on a specific corpus's source conventions (e.g. `\operatorname{sin}` vs `\sin`, `\pmatrix` vs `\left(\begin{array}{cc}`, invisible spacing `\quad`/`\,`), valid visually identical LaTeX lowers raw string BLEU even when rendered pixels match (`77.23%` visual similarity vs `75.95` token BLEU).
- **Heavy camera perspective warp & custom drawings**: Photographed pages with 3D curvature or embedded TikZ/`\begin{picture}` diagrams fall outside 2D axis-aligned TeX box grammar.

---

## Acknowledgments

This project was inspired by:
- Jiayi Weng's [**Beating Neural Nets with Code**](https://trinkle23897.github.io/beating-neural-nets/) (*Heuristic Learning*), which posed the foundational question of how far domain priors and iterative algorithmic engineering can push non-neural systems.
- Xingsong Ye et al.'s [**OCR Without Neural Nets**](https://github.com/YesianRohn/ocr-without-neural-nets), which demonstrated 797-line non-neural document/scene text OCR via synthetic glyphs and ridge regression.

## Citation

```bibtex
@misc{tsui2027latexocrwithoutnn,
  title        = {{LaTeX OCR Without Neural Nets}},
  author       = {Po Tsui},
  year         = {2027},
  howpublished = {\url{https://github.com/PoTsui99/latex-ocr-without-neural-nets}}
}
```
