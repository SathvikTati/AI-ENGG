---
title: "Scalars, Vectors, Matrices, Tensors, Shapes & Indexing"
topic: Linear Algebra Foundations
tags: [ai-engg, linear-algebra, numpy, tensors]
created: 2026-12-14
---

# Scalars, Vectors, Matrices, Tensors, Shapes & Indexing

> [!abstract] Why this matters
> Every ML/DL framework (NumPy, PyTorch, TensorFlow) is just *arrays moving through functions*. If you can predict the **shape** of an array without running the code, neural networks, batching and layer stacking stop being mysterious.

> [!tip]- Running the code in this note (setup — click to expand)
> Every `python` block is **self-contained**: its own `import numpy as np`, its own data, and `print()` so you see output.
>
> **In a terminal** — numpy lives in the vault's venv, not system Python:
> ```bash
> cd "/Users/sathvik.tati/Documents/Obsidian Vault/AI ENGG"
> source .venv/bin/activate
> ```
>
> **Run buttons inside Obsidian** — one-time setup:
> 1. Settings → **Community plugins** → *Turn on community plugins* (turns off Restricted mode)
> 2. **Browse** → search `Execute Code` → Install → Enable
> 3. Settings → Execute Code → **Python path**, paste:
>    `/Users/sathvik.tati/Documents/Obsidian Vault/AI ENGG/.venv/bin/python`
> 4. Switch the note to **Reading view** (`Cmd+E`) — the *Run* button only appears there, not in editing view.

---

## 1. The big picture

| Concept | Meaning | `ndim` | Example |
|---|---|---|---|
| Scalar | a single value | 0 | `5` |
| Vector | a sequence of values | 1 | `[10, 20, 30]` |
| Matrix | rows × columns | 2 | `[[1,2],[3,4]]` |
| Tensor | general N-dimensional array | 0+ | batch of images |

> [!tip] One idea to carry
> Scalars, vectors and matrices are all **special cases of tensors**. There is only one data structure: the N-dimensional array.

```
scalar  →  vector  →  matrix  →  3D tensor  →  4D tensor
  5     [1 2 3]    [[1 2]      [matrix,      [image batch]
                    [3 4]]      matrix, …]
```

---

## 2. Scalars (0-D)

A single number. No axes.

$$a = 10 \qquad a + b = 15 \qquad a \times b = 50$$

Real-world: temperature `30`, learning rate `0.001`, accuracy `0.95`, bias term `b`.

```python
import numpy as np

a = np.array(10)
print(a)          # 10
print(a.ndim)     # 0
print(a.shape)    # ()
```

> [!note] `shape = ()` — an empty tuple. Zero axes, so nothing to list.

---

## 3. Vectors (1-D)

An **ordered** collection of numbers along one axis.

$$v = [90,\ 85,\ 95] \quad \text{(marks in Maths, Physics, Chemistry)}$$

### Row vs column vector

| Type | Math form | Shape |
|---|---|---|
| Row vector | $[10\ \ 20\ \ 30]$ | `(1, 3)` |
| Column vector | $\begin{bmatrix}10\\20\\30\end{bmatrix}$ | `(3, 1)` |
| Plain 1-D array | `[10 20 30]` | `(3,)` |

Same numbers, **different shapes** — and shape is what decides whether an operation works.

### Operations

With $A=[1,2,3]$, $B=[4,5,6]$:

- Addition: $A + B = [5, 7, 9]$ *(elementwise)*
- Scalar multiply: $2A = [2, 4, 6]$
- **Dot product**: $A \cdot B = 1(4) + 2(5) + 3(6) = 32$

> [!important] The dot product is the single most used operation in neural networks — every neuron computes $\sum w_i x_i + b$.

```python
import numpy as np

v = np.array([10, 20, 30])
print(v.ndim)    # 1
print(v.shape)   # (3,)  ← the comma means "1-element tuple", not 2-D
print(v.size)    # 3

# the three vector operations
a = np.array([1, 2, 3])
b = np.array([4, 5, 6])
print(a + b)        # [5 7 9]
print(2 * a)        # [2 4 6]
print(np.dot(a, b)) # 32
```

---

## 4. Matrices (2-D)

Rows and columns.

$$A = \begin{bmatrix}1 & 2 & 3\\ 4 & 5 & 6\end{bmatrix} \quad \text{shape } (2,3)$$

**Real-world:** rows = students (samples), columns = subjects (features).

| Student | Maths | Physics | Chemistry |
|---|---|---|---|
| S1 | 90 | 85 | 95 |
| S2 | 80 | 75 | 88 |
| S3 | 70 | 90 | 85 |

→ shape `(3, 3)` = (samples, features). **This is what a dataset is.**

### Operations

$$A=\begin{bmatrix}1&2\\3&4\end{bmatrix},\quad B=\begin{bmatrix}5&6\\7&8\end{bmatrix}$$

- Addition (elementwise): $A+B=\begin{bmatrix}6&8\\10&12\end{bmatrix}$
- Multiplication (row · column): $AB=\begin{bmatrix}19&22\\43&50\end{bmatrix}$

> [!warning] Matrix multiply rule
> $(m, n) \times (n, p) \rightarrow (m, p)$. The **inner dimensions must match**. This is the #1 source of shape errors in deep learning.

```python
import numpy as np

M = np.array([[1, 2, 3],
              [4, 5, 6]])
print(M)
print(M.ndim)    # 2
print(M.shape)   # (2, 3)
print(M.size)    # 6

A = np.array([[1, 2], [3, 4]])
B = np.array([[5, 6], [7, 8]])
print(A + B)     # elementwise
print(A @ B)     # matrix multiply -> [[19 22] [43 50]]
```

---

## 5. Tensors (N-D)

A tensor is just an array with any number of axes.

### 3-D tensor — stack of matrices

Three $2\times2$ matrices stacked → shape `(3, 2, 2)`

- axis 0 = which matrix (3)
- axis 1 = rows (2)
- axis 2 = columns (2)

```python
import numpy as np

T = np.array([[[1, 2], [3, 4]],
              [[5, 6], [7, 8]],
              [[9, 10], [11, 12]]])
print(T.ndim)    # 3
print(T.shape)   # (3, 2, 2)
print(T.size)    # 12
```

### 4-D tensor — a batch of images

One RGB image of 64×64 → `(64, 64, 3)`
Ten such images → `(10, 64, 64, 3)`

| Axis | Meaning | Size |
|---|---|---|
| 0 | batch (images) | 10 |
| 1 | height | 64 |
| 2 | width | 64 |
| 3 | channels (R,G,B) | 3 |

> [!note] Channels-last vs channels-first
> - TensorFlow/Keras default: `(N, H, W, C)` → `(10, 64, 64, 3)`
> - **PyTorch default: `(N, C, H, W)`** → `(10, 3, 64, 64)`
>
> Same images, different axis order. Mixing them up is a classic bug.

### Shapes flowing through a CNN

```
Input images        (32, 224, 224, 3)
      ↓ conv
                    (32, 112, 112, 64)
      ↓ conv
                    (32,  56,  56, 128)
      ↓ flatten/pool
Feature vector      (32, 512)
      ↓ dense
Output (10 classes) (32, 10)
```

Notice: the **batch axis 32 never changes**. Everything else is the network reshaping information.

---

## 6. Dimensions (`ndim`) and axes

A **dimension** = a number of axes, *not* a number of elements.

```python
import numpy as np

a = np.array([10, 20, 30, 40, 50])
print(a.ndim)   # 1  ← one axis
print(a.size)   # 5  ← five elements
```

> [!danger] Never confuse these three
> ```text
> a.ndim    # number of axes
> a.shape   # size along each axis
> a.size    # total number of elements (product of shape)
> ```
> For `np.zeros((3,4,5))`: `ndim=3`, `shape=(3,4,5)`, `size=60` since $3\times4\times5=60$.

### What is an axis?

A direction along which data is organised. **Axis numbering starts at 0.**

For $A$ with shape `(2, 3)`:
- axis 0 → rows (down)
- axis 1 → columns (across)

For shape `(3, 2, 4)`: axis 0 = 3, axis 1 = 2, axis 2 = 4.

---

## 7. Shape and reshaping

| Data | Shape |
|---|---|
| `5` | `()` |
| `[1,2,3]` | `(3,)` |
| `[[1,2],[3,4]]` | `(2,2)` |
| three 2×2 matrices | `(3,2,2)` |
| 10 RGB 64×64 images | `(10,64,64,3)` |

### Reshape — same data, new shape

```python
import numpy as np

a = np.array([1, 2, 3, 4, 5, 6])   # (6,)
print(a.reshape(2, 3))             # [[1 2 3] [4 5 6]]
print(a.reshape(3, 2))             # [[1 2] [3 4] [5 6]]

try:
    a.reshape(4, 2)                # 6 != 4*2
except ValueError as e:
    print("ValueError:", e)
```

> [!important] The total number of elements must stay the same: $6 = 2\times3 = 3\times2$.

### `-1` = "you figure it out"

```python
import numpy as np

a = np.array([1, 2, 3, 4, 5, 6])
print(a.reshape(2, -1))          # NumPy computes 3 -> shape (2, 3)
print(a.reshape(-1).shape)       # (6,) flattened
```

Very common in real code: `x.reshape(batch_size, -1)` to flatten feature maps before a dense layer.

---

## 8. Indexing

Zero-based. Negative indices count from the end.

### 1-D

```
value:   10   20   30   40
index:    0    1    2    3
neg:     -4   -3   -2   -1
```

```python
import numpy as np

a = np.array([10, 20, 30, 40])
print(a[0])     # 10
print(a[2])     # 30
print(a[-1])    # 40  (last)
```

### 2-D — `array[row, column]`

$$A = \begin{bmatrix}10&20&30\\40&50&60\\70&80&90\end{bmatrix}$$

| | col 0 | col 1 | col 2 |
|---|---|---|---|
| **row 0** | `[0,0]`=10 | `[0,1]`=20 | `[0,2]`=30 |
| **row 1** | `[1,0]`=40 | `[1,1]`=50 | `[1,2]`=60 |
| **row 2** | `[2,0]`=70 | `[2,1]`=80 | `[2,2]`=90 |

```python
import numpy as np

A = np.array([[10, 20, 30],
              [40, 50, 60],
              [70, 80, 90]])
print(A[1, 1])   # 50
print(A[0, 2])   # 30
print(A[2, 0])   # 70
```

### 3-D — one index per axis

```python
import numpy as np

T = np.array([[[1, 2], [3, 4]],
              [[5, 6], [7, 8]]])    # shape (2,2,2)
print(T[1, 0, 1])   # 6
#        │  │  └─ column 1
#        │  └──── row 0
#        └─────── matrix 1 (the second one)
```

General rule: **one index per axis** to reach a single element.

---

## 9. Slicing — `array[start:stop:step]`

> [!warning] `start` is **included**, `stop` is **excluded**.

```python
import numpy as np

a = np.array([10, 20, 30, 40, 50, 60])
print(a[1:4])    # [20 30 40]
print(a[:3])     # first three
print(a[2:])     # from index 2 to end
print(a[::2])    # every second element
print(a[::-1])   # reversed
```

### Matrix slicing

```python
import numpy as np

A = np.array([[10, 20, 30],
              [40, 50, 60],
              [70, 80, 90]])

print(A[:2, :])     # first two rows
print(A[:, :2])     # first two columns
print(A[:2, :2])    # top-left 2x2 block
print(A[:, 1])      # column 1 -> [20 50 80]
print(A[1, :])      # row 1    -> [40 50 60]
```

> [!tip] Reading the colon
> `:` = everything on this axis · `:2` = up to (not incl.) 2 · `1:` = from 1 to the end.
> Mental template: `A[rows, columns]`.

---

## 10. Axis-based operations

```python
import numpy as np

A = np.array([[10, 20, 30],
              [40, 50, 60]])        # shape (2,3)

print(np.sum(A))           # 210
print(np.sum(A, axis=0))   # [50 70 90]  column sums
print(np.sum(A, axis=1))   # [ 60 150]   row sums
```

| Call | Result | What happened |
|---|---|---|
| `np.sum(A)` | `210` | everything collapsed |
| `np.sum(A, axis=0)` | `[50 70 90]` | rows collapsed → column sums |
| `np.sum(A, axis=1)` | `[60 150]` | columns collapsed → row sums |

> [!important] The mental model that actually works
> **The axis you name is the axis that disappears.**
> `(2,3)` with `axis=0` → `(3,)` · with `axis=1` → `(2,)` · no axis → `()`

### Keep the axis around

```python
import numpy as np

A = np.array([[10, 20, 30],
              [40, 50, 60]])
print(np.sum(A, axis=0).shape)                  # (3,)
print(np.sum(A, axis=0, keepdims=True).shape)   # (1, 3)
```

Needed constantly in neural nets so the result still broadcasts against the original array (e.g. softmax, normalisation).

---

## 11. Transpose — swapping axes

$$A = \begin{bmatrix}1&2&3\\4&5&6\end{bmatrix}_{(2,3)} \quad\Longrightarrow\quad A^{T}=\begin{bmatrix}1&4\\2&5\\3&6\end{bmatrix}_{(3,2)}$$

```python
import numpy as np

A = np.array([[1, 2, 3],
              [4, 5, 6]])
print(A.T)           # [[1 4] [2 5] [3 6]]
print(A.T.shape)     # (3, 2)

# N-D: give the new axis order explicitly
X = np.zeros((2, 3, 4))
print(np.transpose(X, (2, 0, 1)).shape)   # (4, 2, 3)
# old axis 2 -> new axis 0, old 0 -> new 1, old 1 -> new 2
```

This is exactly how you convert channels-last ↔ channels-first image tensors.

---

## 12. Broadcasting

Operating on arrays of **different** shapes without manually copying data.

```python
import numpy as np

A = np.array([[1, 2, 3],
              [4, 5, 6]])     # (2,3)
B = np.array([10, 20, 30])    # (3,)

print(A + B)    # [[11 22 33] [14 25 36]]

try:
    A + np.array([1, 2])      # (2,3) vs (2,) -> incompatible
except ValueError as e:
    print("ValueError:", e)
```

NumPy acts as if `B` were stretched to `[[10,20,30],[10,20,30]]` — without actually allocating it.

### The rule

Compare shapes **right to left**. Two dimensions are compatible if they are **equal** or **one of them is 1**.

| Shape A | Shape B | Compatible? | Why |
|---|---|---|---|
| `(2,3)` | `(2,3)` | ✅ | identical |
| `(2,3)` | `(3,)` | ✅ | 3 == 3 |
| `(2,3)` | `(1,3)` | ✅ | 1 stretches |
| `(2,3)` | `(2,1)` | ✅ | 1 stretches |
| `(2,3)` | `(2,)` | ❌ | 3 vs 2 — mismatch |

> [!note] Why you care
> Adding a bias vector to a whole batch (`(32,10) + (10,)`) and normalising data are broadcasting. It is everywhere in deep learning.

---

## 13. `expand_dims` and `squeeze`

Right values, wrong shape → fix the shape, not the data.

```python
import numpy as np

a = np.array([1, 2, 3])                   # (3,)
print(np.expand_dims(a, axis=0).shape)    # (1, 3)  row vector
print(np.expand_dims(a, axis=1).shape)    # (3, 1)  column vector

b = np.array([[1, 2, 3]])                 # (1, 3)
print(np.squeeze(b).shape)                # (3,)    drops size-1 axes
```

Classic use: a model expects a batch, you have one sample → `np.expand_dims(img, axis=0)` turns `(224,224,3)` into `(1,224,224,3)`.

---

## 14. Putting it together — a real ML example

Predict house prices from size, bedrooms, bathrooms:

$$X = \begin{bmatrix}1000&2&1\\1500&3&2\\2000&4&2\\1200&2&1\\1800&3&2\end{bmatrix}_{(5,3)} \qquad y = [200000, 300000, 400000, 240000, 350000]_{(5,)}$$

- `X` shape `(5, 3)` → 5 samples × 3 features (a **matrix**)
- `y` shape `(5,)` → 5 targets (a **vector**)

The linear model:

$$\hat{y} = Xw + b$$

| Term | What it is | Shape |
|---|---|---|
| $X$ | input matrix | `(5, 3)` |
| $w$ | weight vector | `(3,)` |
| $b$ | bias scalar | `()` |
| $\hat{y}$ | predictions | `(5,)` |

Shape check: $(5,3) \times (3,) \rightarrow (5,)$, then `+ b` broadcasts. ✅
**This single equation is the whole of linear regression — and one layer of a neural network.**

---

## 15. NumPy cheat sheet

```text
np.array([...])        # create
a.ndim                 # number of axes
a.shape                # size per axis
a.size                 # total elements
a.dtype                # element type
a.reshape(r, c)        # change shape (-1 = infer)
a.T                    # transpose
np.transpose(a, order) # reorder axes
a[0] / a[1:4]          # index / slice
np.sum(a, axis=0)      # axis reduction (also mean, max, min)
np.expand_dims(a, ax)  # add an axis
np.squeeze(a)          # drop size-1 axes
np.zeros(shape)        # filled with 0
np.ones(shape)         # filled with 1
```

---

## 16. Knowledge check

1. Dimension of a scalar?
2. Shape of `np.array([1,2,3,4])`?
3. A matrix with 3 rows and 5 columns — shape?
4. Shape of `np.zeros((2,3,4))`?
5. What does `A[1,2]` select?
6. Total size of a `(2,3,4)` array?
7. Shape after `np.array([1,2,3,4,5,6]).reshape(3,2)`?
8. What does `np.sum(A, axis=0)` do to a 2-D matrix?

> [!success]- Answers
> 1. **0** — no axes
> 2. **`(4,)`** — one axis, four elements
> 3. **`(3, 5)`** — (rows, columns)
> 4. **`(2, 3, 4)`**
> 5. **Second row, third column** (zero-based)
> 6. **24** = 2×3×4
> 7. **`(3, 2)`**
> 8. **Sums each column** (collapses the row axis → shape `(3,)` for a `(2,3)` input)

---

## 17. Learning order (don't skip ahead)

1. Scalars, vectors, matrices — representation
2. Tensors and axes — multi-dimensional thinking
3. `shape` / `ndim` / `size` / `reshape` / `expand_dims` / `squeeze`
4. Indexing and slicing
5. Axis operations + broadcasting
6. Linear algebra — dot product, matmul, transpose
7. PyTorch / TensorFlow tensors

> [!quote] The one skill to build
> Create NumPy arrays and **predict their shape before running the code**. Once that is automatic, PyTorch tensors, batches, layers and model inputs stop being guesswork.

---

## Quick recall table

| Term | Remember as |
|---|---|
| Scalar | one value, 0 axes |
| Vector | one axis |
| Matrix | two axes |
| Tensor | any number of axes |
| Dimension (`ndim`) | **how many** axes |
| Shape | **how big** each axis is |
| Size | total elements |
| Indexing | one index per axis |
| Axis in a reduction | the axis that disappears |
