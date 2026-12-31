<p align="center">
  <img src="docs/banner.png" alt="LaTeX OCR Without Neural Nets — 手绘数学笔记本风格横幅" width="100%">
</p>

<h1 align="center">LaTeX OCR Without Neural Nets</h1>

<p align="center">
  <strong>1,285 行纯 Python 代码，零神经网络、零梯度下降、零真实训练图片，能否击败商业传统公式 OCR 并在屏幕截图上超越视觉 Transformer？</strong>
</p>

<p align="center">
  <a href="README.md"><img src="https://img.shields.io/badge/Docs-English-0f766e?style=flat-square" alt="English"></a>
  <a href="README.zh-CN.md"><img src="https://img.shields.io/badge/%E6%96%87%E6%A1%A3-%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-0f766e?style=flat-square" alt="简体中文"></a>
  <img src="https://img.shields.io/badge/%E7%A5%9E%E7%BB%8F%E7%BD%91%E7%BB%9C-0-e11d48?style=flat-square" alt="0 神经网络">
  <img src="https://img.shields.io/badge/%E7%9C%9F%E5%AE%9E%E8%AE%AD%E7%BB%83%E5%9B%BE-0-d97706?style=flat-square" alt="0 真实训练图">
  <img src="https://img.shields.io/badge/%E7%B4%A2%E5%BC%95%E4%BD%93%E7%A7%AF-4.93_MB-2563eb?style=flat-square" alt="4.93 MB">
  <img src="https://img.shields.io/badge/CPU_%E5%8D%95%E6%A0%B8%E8%80%97%E6%97%B6-~10_ms%2F%E5%85%AC%E5%BC%8F-059669?style=flat-square" alt="10 ms CPU">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-475569?style=flat-square" alt="MIT License"></a>
</p>

<p align="center">
  <a href="#快速开始">快速开始</a> ·
  <a href="#核心原理">核心原理</a> ·
  <a href="#公开基准评测结果">基准评测</a> ·
  <a href="#消融实验">消融实验</a> ·
  <a href="results/comparison.csv">对比数据 CSV</a> ·
  <a href="README.md">English</a>
</p>

---

**如果完全不使用神经网络、反向传播、语言模型和任何一张真实标注的公式图片，仅凭几何先验与闭式线性代数，数学公式识别（`Image → LaTeX`）究竟能走到哪一步？**

数学公式看似结构繁复，实则具有极强的**拓扑与排版几何先验**：整个常用数学符号表只有约 330 种离散拓扑形状，且它们在二维平面上的嵌套严格遵循 Donald Knuth 在 *The TeXbook* 附录 G 中定义的盒模型（Box-and-Baseline）排版法则。本项目将这一强先验直接转化为紧凑的纯算法系统：

- **零神经网络、零梯度下降**：基于 513 维方向梯度（Root-Sobel）与空间密度特征，直接通过 `np.linalg.solve` 求闭式解（线性岭回归 + 4,849 中心 RBF 核岭回归）。
- **零真实训练样本**：仓库自带的 `4.93 MB` [`math.npz`](math.npz) 索引完全由代码调用 **8 套 TeX 数学字体宏包**（`Computer Modern`、`Latin Modern`、`NewTX`、`Mathpazo`、`STIX2`、`Fourier`、`CM Bright`、`TX Fonts`）合成的 **50,355 张增强字形**拟合而成。
- **推理零 TeX 依赖、极速离线运行**：推理仅依赖 `numpy`、`opencv-python-headless` 和 `Pillow`，单核 CPU 平均每条公式仅需 **`~10 ms`**（每秒 ~100 条公式）。
- **在 27,709 条完全未触碰的公开测试集上表现优异且跨域稳健**：
  - 在 **`IM2LATEX-100K` 官方测试集**上全面击败商业传统公式识别标杆 **InftyReader**（标准 BLEU **`75.95` vs `66.65`**，渲染像素编辑相似度 **`77.23%` vs `53.82%`**，**`100.0%` TeX 编译通过率**）。
  - 在 **`UniMER-Test` 真实屏幕截图子集（`SCE`，4,742 条）**上零样本取得 **`0.473` BLEU**，不仅达到知名神经网络开源方案 **Pix2tex（`0.092` BLEU）的 5.1 倍**，更超越了 3 亿参数视觉 Transformer **Texify（`0.420` BLEU）**。

<p align="center">
  <img src="docs/preview.png" alt="二维几何结构基元检测与印刷/截图公式识别预览" width="100%">
</p>

---

## 快速开始

```bash
git clone https://github.com/PoTsui99/latex-ocr-without-neural-nets.git
cd latex-ocr-without-neural-nets
python -m pip install -r requirements.txt
python latex_ocr.py demo.png
```

终端输出：

```latex
\int_{0}^{\infty} e^{- x^{2}} d x = \frac{\sqrt{\pi}}{2}, \sum_{n = 1}^{\infty} \frac{1}{n^{2}} = \frac{\pi^{2}}{6}
```

也可以直接运行 [`examples/`](examples/) 下的多类二维结构示例（分式根号、量子力学算符重音、二维旋转矩阵、真实屏幕截图）：

```bash
python latex_ocr.py examples/quadratic.png
python latex_ocr.py examples/schrodinger.png
python latex_ocr.py examples/rotation_matrix.png
python latex_ocr.py examples/dark_screenshot_sce.png
```

### Python 调用接口

```python
from latex_ocr import LaTeXOCR, read_image

engine = LaTeXOCR()

# 输出紧凑易读的 LaTeX 代码
print(engine.read(read_image("demo.png"), compact=True))

# 输出空格分词的基准评测格式（IM2LATEX / UniMER 标准）
print(engine.read(read_image("demo.png"), compact=False))
```

`read()` 接收任意 `uint8` 灰度（或 BGR）NumPy 数组，自动处理透明通道 PNG 以及深色模式（黑底白字）屏幕截图。

---

## 核心原理

整个系统（包含 TeX 多字体合成、闭式核岭回归训练、抗锯齿细线分割、二维递归语法树解析与命令行工具）共 **6 个 Python 文件、1,285 行物理代码**：

| 文件 | 行数 | 模块职责 |
| :--- | ---: | :--- |
| [`glyph.py`](glyph.py) | 27 | 软纵横比归一化（$\alpha=0.62$）+ 513 维 `7×7×8` Root-Sobel 方向梯度与 `11×11` 空间密度特征 |
| [`bank.py`](bank.py) | 70 | 张量化多原型余弦匹配 + 闭式 RBF 核岭回归 / 线性岭回归 + 局部基线几何重打分 |
| [`latex_ocr.py`](latex_ocr.py) | 71 | 图像读取、透明/深色背景自适应反转、LaTeX Token 紧凑格式化与 CLI |
| [`train.py`](train.py) | 213 | 双标尺（Dual-`\rule`）8 字体 TeX 合成（332 类符号、4,849 原型）与 `np.linalg.solve` 闭式求解 |
| [`segment.py`](segment.py) | 379 | 保细线自适应二值化、断笔衬线重连、根号/分式线/多连通域算符组装与粘连字符 DP 切分 |
| [`parse.py`](parse.py) | 525 | Knuth 附录 G 隐含基线反演、自底向上二维递归空间解析、高括号矩阵对齐推断与重音识别 |

```mermaid
flowchart LR
    A["输入公式图像<br/>(印刷 / 深浅色截图)"] --> B["保细线二值化<br/>与断笔衬线重连"]
    B --> C["二维几何基元组装<br/>(\\sqrt, \\frac, =, \\leq, i/j, DP 切分)"]
    C --> D["513 维方向梯度 +<br/>闭式 RBF 核岭回归"]
    D --> E["Knuth 隐含基线反演<br/>与二维递归树解析"]
    E --> F["可编译 LaTeX 输出<br/>(单核 CPU ~10 ms)"]
```

### 五项关键算法设计

1. **保细线二值化与断笔修复（`segment.py`）**
   LaTeX 默认的 Computer Modern 属于高对比度 *Didone* 衬线字体，其极细连接笔画在白底（`255`）上的抗锯齿灰度高达 `150–210`。传统 Otsu 阈值（`~140`）会将单个字符震碎（如 `p → I)`、`\Omega → ()`、`\int → ./.`）。本系统采用分位数对比度自适应阈值 `bg - 0.20 * contrast`（对不均匀截图背景自动切换局部高斯背景差分）配合衬线碎片吸附，在开发早期即带来 `+23.8 BLEU` 的跃升。
2. **双 `\rule` 精确 TeX 基线标定（`train.py`）**
   合成字形表的每一行左侧放置 `\rule[-1.8em]{5pt}{4.2em}` 防止任何下沉符号（如 `\leq`）跨行断裂，右侧放置 `\rule{5pt}{1em}` 精确测量像素级 `1 em` 尺度与 `y = 0` 基线坐标，从而零误差提取每类符号的真实排版几何四元组 $(g_w, g_h, g_{\text{top}}, g_{\text{bot}})$。
3. **513 维 Root-Sobel 描述子与闭式核岭回归（`glyph.py`, `bank.py`）**
   结合三维张量索引的 **4,849 多字体原型最大余弦相似度**、闭式线性岭回归（$\lambda = 1.4$）与 RBF 核岭回归（$\lambda = 2.2$），无需任何迭代优化即可高精度区分跨字体字形。
4. **TeX 几何不变量基元提取与粘连字符动态规划（`segment.py`）**
   根号 `\sqrt[deg]{...}` 同时校验顶盖连续性、内部空腔、左侧勾角及 TeX Rule 11 顶盖与被开方数间距；分式线严格校验宽度支配律（`bar.w >= 0.88 * max(span_num, span_den)`）以避免与 `\bar{q}` 或减号混淆；斜体粘连字符通过桥接谷底动态规划自动切分。
5. **Knuth 隐含基线排版反演（`parse.py`）**
   在 TeX 中，大写上标 $X^{N}$（`0.70 × 0.68 = 0.48 em`）的物理像素高度反而**高于**主线小写字母 $x$（`0.43 em`），导致朴素外接框高度/中心规则频繁误判。我们利用预存的 TeX 几何参数反演每个符号隐含的局部字号与基线纵坐标：
   $$\widehat{\text{em}}(a) = \frac{h(a)}{g_h(a)}, \qquad \widehat{y}_{\text{bl}}(a) = y_1(a) - g_{\text{bot}}(a)\,\widehat{\text{em}}(a)$$
   由此将含下伸部（`p, g, y, j`）与上伸部的主线符号精准对齐到同一水平基线上，清晰剥离上下标（消融增益 **`+5.73 BLEU`**），并进一步利用基线相对位置重打分区分 `c/C`、`s/S`、`\sum/\Sigma`、`.` 与 `\cdot`、`,` 与 `^\prime`。

---

## 公开基准评测结果

所有算法迭代与阈值设计均仅在 `IM2LATEX-100K` 验证集的 500 条子集上完成；以下 **27,709 条公开测试集公式**在评测前完全未触碰。

### 1. `IM2LATEX-100K` 官方测试集（`10,284` 条公式）

遵循 [ICML 2017 官方评测协议](https://arxiv.org/abs/1609.04938)（Deng et al. Table 2），同时报告 **Token Corpus BLEU-4** 与 **TeX 渲染视觉匹配度**（将预测 LaTeX 重新编译为图像后计算列级像素编辑相似度与精确匹配率，消除等价宏写法差异）：

| 系统 | 技术范式 | 真实训练图 | BLEU-4 ↑ | 可见符号 BLEU-4¹ ↑ | 渲染视觉相似度 ↑ | 像素精确匹配 ↑ | 像素精确匹配 (去空白列) ↑ | TeX 编译通过率 ↑ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **InftyReader (`INFTY`)** | 商业传统公式 OCR 标杆 | 0 | 66.65 | — | 53.82 | 15.60% | 26.66% | — |
| **LaTeX OCR Without Neural Nets (本项目)** | **闭式核岭回归 + TeX 几何 (`4.9 MB`)** | **0** | **75.95** | **79.53** | **77.23** | **19.83%** | **34.48%** | **100.0%** |
| *WYGIWYS (`im2markup`, 神经网络参照)* | *CNN + Attention Seq2Seq (`~9.5M`)* | *83,883* | *87.73* | — | *87.60* | *77.46%* | *79.88%* | — |

> ¹ *可见符号 BLEU-4* 仅移除不改变字形拓扑的纯水平间距控制符（`\,`, `\;`, `\quad`, `~`），其完整序列精确匹配率达 **`27.81%`**。

### 2. `UniMER-Test` 零样本跨数据集评测（`17,425` 条公式）

不修改任何一行代码或参数，直接在 [UniMER-Test](https://arxiv.org/abs/2404.15254)（CVPR 2024）三大印刷/数字子集上与主流视觉 Transformer 模型对比：

| 测试子集 | 样本数 | 指标 | Pix2tex (`~25M` ViT) | Texify (`~300M` ViT) | UniMERNet (`~325M` SOTA) | **本项目 (`0` 神经网络, `4.9 MB`)** |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: |
| **`SCE`（真实屏幕截图）** | **4,742** | **BLEU ↑ / EditDis ↓** | `0.092` / `0.817` | `0.420` / `0.390` | **0.616** / **0.229** | **`0.473`** / **`0.389`** 🏆 *(超越 Pix2tex 与 Texify)* |
| **`SPE`（常规印刷公式）** | 6,762 | BLEU ↑ / EditDis ↓ | `0.873` / `0.088` | `0.906` / `0.061` | **0.917** / **0.058** | `0.563` / `0.291` |
| **`CPE`（复杂多行公式）** | 5,921 | BLEU ↑ / EditDis ↓ | `0.655` / `0.408` | `0.690` / `0.230` | **0.916** / **0.060** | `0.410` / `0.475` |

> [!IMPORTANT]
> **为什么 4.9 MB 的纯几何系统能在屏幕截图（`SCE`）上大幅击败 `Pix2tex`（5.1 倍）并超越 `Texify`？**
> 在干净 PDF 渲染图上训练的端到端视觉 Transformer 极易过拟合特定背景灰度、留白比例与亚像素抗锯齿分布；面对真实截图（低分辨率栅格化、宽高填充变化、JPEG 振铃噪点、深浅色底纹）时会发生严重的分布外崩塌（`Pix2tex` 跌至 `0.092` BLEU）。而本系统依赖自适应分位数笔画拓扑与无量纲 `em` 基线几何不变量，天然具备跨域稳健性。

---

## 消融实验

在 `IM2LATEX-100K` 验证集（`Dev-500`）单核 CPU 上逐项剥离核心模块的定量贡献：

| 系统变体 | 标准 BLEU-4 ↑ | 可见符号 BLEU-4 ↑ | EditDis ↓ | 精确匹配率 ↑ | 单核耗时 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **完整系统（Full System）** | **75.73** | **79.35** | **0.1455** | **15.60%** | **9.6 ms** |
| 移除 RBF 核岭回归 *（仅保留线性岭回归 + 原型余弦）* | 74.86 `(-0.87)` | 78.44 | 0.1535 | 14.80% | 9.6 ms |
| 移除局部基线几何重打分 | 74.97 `(-0.76)` | 78.53 | 0.1521 | 14.00% | 9.3 ms |
| 移除保细线二值化 *（改用标准 Otsu 阈值）* | 73.15 `(-2.58)` | 76.58 | 0.1724 | 11.00% | 9.9 ms |
| 移除 Knuth 隐含基线排版反演 *（仅用外接框坐标）* | 70.01 `(-5.72)` | 73.37 | 0.1788 | 10.00% | 9.5 ms |

完整原始分数与开发迭代曲线详见 [`results/scores.json`](results/scores.json)、[`results/comparison.csv`](results/comparison.csv)、[`results/development.csv`](results/development.csv) 与 [`results/metadata.json`](results/metadata.json)。

---

## 复现评测与重建字形索引

### 一键复现公开基准评测

[`benchmark.py`](benchmark.py) 支持直接从 Hugging Face Hub 下载 `IM2LATEX-100K` 与 `UniMER-Test` 官方测试集并复现全部指标：

```bash
python -m pip install pyarrow nltk huggingface_hub
python benchmark.py benchmarks --download --smoke --workers 6
python benchmark.py benchmarks --workers 6 --output results/scores.json
```

### 从 TeX 字体从头构建 `math.npz`

仓库已内置 [`math.npz`](math.npz)，开箱即可离线推理。若需在本机 TeX Live 环境下重新渲染 4,849 个模板并闭式求解分类器（全程约 45 秒）：

```bash
python train.py render
python train.py fit
```

---

## 适用边界与局限性

明确呈现显式几何方法的优势边界与端到端深度模型的不可替代之处：

- **手写数学公式（`UniMER-HWE`）**：自由手写连笔破坏了固定的 TeX 字形纵横比与基线偏移常量 $(g_h, g_{\text{bot}})$，非神经网络方案需引入弹性笔画图匹配方可处理。
- **等价宏语法习惯差异**：由于不使用在目标语料上训练的自回归语言模型，面对视觉完全等价的不同源码习惯（如 `\left(\begin{array}{cc}` 与 `\pmatrix`、不可见间距控制符 `\quad`/`\,`），字符串 BLEU 会低于像素渲染匹配度（`77.23%` 视觉相似度 vs `75.95` 字符串 BLEU）。
- **强透视畸变与嵌入式矢量绘图**：严重弯曲的实拍纸面或包含 TikZ / `\begin{picture}` 几何插图的区域超出了二维轴对齐盒模型语法。

---

## 致谢

本项目深受以下工作启发：
- 翁家翌（Jiayi Weng）的 [**Beating Neural Nets with Code**](https://trinkle23897.github.io/beating-neural-nets/)（*Heuristic Learning*）：探讨了当任务具备强结构先验时，纯代码与领域几何究竟能在多大程度上逼近甚至击败神经网络。
- 复旦大学叶兴松等人的 [**OCR Without Neural Nets**](https://github.com/YesianRohn/ocr-without-neural-nets)：展示了基于合成字形与闭式岭回归的 797 行无神经网络通用文字识别系统。

## 引用

```bibtex
@misc{tsui2027latexocrwithoutnn,
  title        = {{LaTeX OCR Without Neural Nets}},
  author       = {Po Tsui},
  year         = {2027},
  howpublished = {\url{https://github.com/PoTsui99/latex-ocr-without-neural-nets}}
}
```
