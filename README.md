# AI ENGG

My working notes for becoming an AI engineer — built from the maths up, not from the framework down.

Every topic is written as a self-contained Obsidian note with **runnable Python**. The goal is that nothing stays abstract: if a note claims `np.sum(A, axis=0)` collapses the rows, there's a code block next to it you can press *Run* on and watch it happen.

---

## What's in here

### Mathematics, Statistics & Optimization for AI

| Note | Covers |
|---|---|
| [Scalars, Vectors, Matrices & Tensors](Mathematics%2C%20Statistics%20%26%20Optimization%20for%20AI/Scalars%2C%20Vectors%2C%20Matrices%20%26%20Tensors.md) | `ndim` / `shape` / `size`, indexing, slicing, axis operations, broadcasting, transpose, `expand_dims` / `squeeze`, and how it all shows up as tensor shapes in a neural network |
| [Vector Operations, Norms, Distances & Cosine Similarity](Mathematics%2C%20Statistics%20%26%20Optimization%20for%20AI/Vector%20Operations%2C%20Norms%2C%20Distances%20%26%20Cosine%20Similarity.md) | Addition, scaling, elementwise products, the dot product and its geometry, L1/L2/L∞ norms, Euclidean / Manhattan / Minkowski / Chebyshev distances, projections, and cosine similarity behind embeddings and RAG |

### Planned

- Linear algebra — matrix multiplication, determinants, eigenvectors, SVD
- Calculus for ML — derivatives, gradients, the chain rule, backpropagation by hand
- Probability & statistics — distributions, Bayes, expectation, variance
- Optimization — gradient descent, learning rates, convergence
- Then: PyTorch, neural networks, training loops

---

## Getting the best experience

These notes are written **for Obsidian**. GitHub shows the raw Markdown, which means callouts render as plain blockquotes and the LaTeX doesn't typeset. Reading them in Obsidian is a different experience — and it's the only way to get the Run buttons.

### 1. Install Obsidian

Free, local-first, no account needed → [obsidian.md/download](https://obsidian.md/download)

### 2. Open this repo as a vault

```bash
git clone https://github.com/SathvikTati/AI-ENGG.git
```

Then in Obsidian: **Open folder as vault** → pick the cloned `AI-ENGG` folder.

A "vault" is just a folder of Markdown files. Nothing is imported or converted — Obsidian reads the files in place.

### 3. Set up Python

The code blocks need `numpy`. Keep it in a virtual environment so it never touches your system Python:

```bash
cd AI-ENGG
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

`.venv/` is gitignored. It's named with a leading dot on purpose — Obsidian skips dot-folders, so the thousands of files inside numpy stay out of your search results, file explorer and graph view.

### 4. Install the Execute Code plugin

This is what puts a **Run** button on every Python block.

1. Obsidian → **Settings** → **Community plugins**
2. Click **Turn on community plugins** (this leaves Obsidian's Restricted mode — required, since Restricted mode blocks all third-party plugins)
3. **Browse** → search `Execute Code` → **Install** → **Enable**
4. **Settings** → **Execute Code** → find **Python path** and paste the full path to the venv interpreter:

   ```
   /absolute/path/to/AI-ENGG/.venv/bin/python
   ```

   Not `python3` — that points at system Python, which doesn't have numpy and will fail with `ModuleNotFoundError`.

> Plugin: [twibiral/obsidian-execute-code](https://github.com/twibiral/obsidian-execute-code)

### 5. Switch to Reading view

Press **`Cmd/Ctrl + E`**.

The Run button **only appears in Reading view**, never in Editing or Live Preview. This trips up most people — the plugin is installed and working, the button just isn't rendered in the mode they're looking at.

---

## How the code blocks are written

Every Python block is **self-contained**: its own `import numpy as np`, its own data, and `print()` calls.

That's deliberate. The Execute Code plugin runs each block as a separate script, so a block that relied on a variable from an earlier block would crash. Self-contained blocks also mean you can copy any single one into a terminal and it just works.

Blocks that are pseudo-code (cheat sheets, reference lists) are tagged ` ```text ` instead of ` ```python `, so you don't get a Run button that's guaranteed to fail.

Some blocks demonstrate *failures* on purpose:

```python
try:
    a.reshape(4, 2)            # 6 elements won't fit in 4x2
except ValueError as e:
    print("ValueError:", e)
```

Seeing the real NumPy error message once makes it recognisable the next time it shows up in your own code.

---

## Repo layout

```
AI-ENGG/
├── Mathematics, Statistics & Optimization for AI/
│   └── Scalars, Vectors, Matrices & Tensors.md
├── requirements.txt      # pinned Python deps
├── .gitignore            # ignores .venv/, __pycache__/, .DS_Store
└── README.md
```

---

## Without Obsidian

You don't need any of the above to use the material. Open the `.md` files in any editor and copy the code blocks into a terminal, a Jupyter notebook, or [Google Colab](https://colab.research.google.com) — they're plain Python and run anywhere numpy is installed.
