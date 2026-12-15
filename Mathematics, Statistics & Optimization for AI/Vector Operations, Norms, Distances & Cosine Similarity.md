---
title: "Vector Operations, Dot Products, Norms, Distances, Projections & Cosine Similarity"
topic: Linear Algebra Foundations
tags: [ai-engg, linear-algebra, numpy, vectors, embeddings]
created: 2026-12-15
---

# Vector Operations, Dot Products, Norms, Distances, Projections & Cosine Similarity

> [!abstract] Why this matters
> A neuron is a dot product. A nearest-neighbour search is a distance. PCA is a projection. Semantic search is cosine similarity. These five operations are not separate topics — they are **four views of the same `a · b`**, and almost every model you will build is made of them.

> [!tip] Setup
> Code blocks here are self-contained and need numpy from the vault venv. Setup steps live in [[Scalars, Vectors, Matrices & Tensors#Running the code in this note (setup — click to expand)|the previous note]].

---

## 1. A vector has two properties

$$a = [3, 4]$$

Read as an arrow from the origin to the point $(3,4)$. It carries:

- **Magnitude** — how long it is ($5$, by Pythagoras)
- **Direction** — where it points ($\approx 53°$ above the x-axis)

Nearly every idea below is about one of these two, or about separating them:

| Operation | Cares about magnitude? | Cares about direction? |
|---|---|---|
| Norm | ✅ only | ❌ |
| Distance | ✅ | ✅ (through the difference) |
| Dot product | ✅ | ✅ (both mixed together) |
| **Cosine similarity** | ❌ **deliberately ignores it** | ✅ only |
| Projection | ✅ | ✅ (splits one along the other) |

In ML a vector is a **data point**: $x = [85, 90, 75]$ is one student as (maths, physics, chemistry). The *dimension* is the number of features.

### 1.1 Notation

$$a = \begin{bmatrix} a_1 \\ a_2 \\ \vdots \\ a_n \end{bmatrix} \in \mathbb{R}^n$$

- $a_i$ is the $i$-th **component** (1-indexed in maths, **0-indexed in NumPy** — a constant source of off-by-one bugs)
- $n$ is the **dimension**: $[3,4] \in \mathbb{R}^2$, a 768-number embedding lives in $\mathbb{R}^{768}$
- $\mathbb{R}^n$ means "all vectors of $n$ real numbers"

You cannot picture $\mathbb{R}^{768}$, and you do not need to. **Every formula below works identically in any dimension** — that is the entire reason we use algebra instead of drawings.

### 1.2 Two ways to describe the same vector

| Form | Describes | $[3,4]$ becomes |
|---|---|---|
| **Cartesian** $(x, y)$ | components along each axis | $x=3,\ y=4$ |
| **Polar** $(r, \theta)$ | magnitude and direction | $r=5,\ \theta \approx 53.13°$ |

$$r = \sqrt{x^2+y^2} \qquad \theta = \arctan\!\left(\tfrac{y}{x}\right) \qquad x = r\cos\theta \qquad y = r\sin\theta$$

Polar form makes the magnitude/direction split explicit — and that split is exactly what norms (magnitude only) and cosine similarity (direction only) each isolate.

```python
import numpy as np

a = np.array([3.0, 4.0])

r = np.linalg.norm(a)
theta = np.arctan2(a[1], a[0])          # arctan2 handles all four quadrants
print(f"cartesian {a}  ->  r={r:.2f}, theta={np.degrees(theta):.2f} deg")

back = np.array([r * np.cos(theta), r * np.sin(theta)])
print("and back again:", np.round(back, 10))

# why arctan2, not arctan: these two differ by 180 degrees
for v in ([1.0, 1.0], [-1.0, -1.0]):
    v = np.array(v)
    print(v, "naive arctan:", round(float(np.degrees(np.arctan(v[1] / v[0]))), 1),
          " arctan2:", round(float(np.degrees(np.arctan2(v[1], v[0]))), 1))
```

### 1.3 Three vectors with special names

| Name | Definition | Why it matters |
|---|---|---|
| **Zero vector** $\mathbf{0}$ | all components $0$ | has **no direction** — breaks cosine similarity and projection (division by zero) |
| **Unit vector** $\hat{a}$ | $\lVert \hat{a} \rVert = 1$ | pure direction, magnitude stripped out |
| **Basis vector** $e_i$ | $1$ in slot $i$, $0$ elsewhere | the axes themselves; $e_1 = [1,0]$, $e_2 = [0,1]$ |

**Normalising** turns any non-zero vector into a unit vector:

$$\hat{a} = \frac{a}{\lVert a \rVert} \qquad \widehat{[3,4]} = \frac{[3,4]}{5} = [0.6,\ 0.8]$$

```python
import numpy as np

a = np.array([3.0, 4.0])
unit = a / np.linalg.norm(a)
print("unit:", unit, " its length:", np.linalg.norm(unit))

# every vector = magnitude x direction
print("rebuilt:", np.linalg.norm(a) * unit)

# the zero vector has no direction - guard before normalising
z = np.array([0.0, 0.0])
n = np.linalg.norm(z)
print("normalised zero vector:", z / n if n else "undefined - cannot normalise")
```

> [!important] Normalising is the single most common preprocessing step in embedding pipelines
> Once every vector has length $1$, cosine similarity collapses into a plain dot product — which is a fast matrix multiply. Vector databases do this once at insert time so every later search is cheap.

---

## 2. Vector operations

All of these are **elementwise** — position $i$ meets position $i$ — and all require **matching shapes**.

### Addition and subtraction

$$[2,3] + [4,5] = [6,8] \qquad [8,6] - [3,2] = [5,4]$$

Addition = walk one displacement, then the other. Subtraction = the arrow **from** $b$ **to** $a$. That second reading is the one worth keeping: distance is built directly on it.

### Scalar multiplication

$$3 \cdot [2,3] = [6,9]$$

Stretches length, leaves direction alone — except:

| Scalar | Effect |
|---|---|
| $k > 1$ | longer, same direction |
| $0 < k < 1$ | shorter, same direction |
| $k = 0$ | collapses to the zero vector |
| $k < 0$ | **flips direction** |

### Elementwise product and quotient

$$[2,3,4] \odot [5,6,7] = [10,18,28] \qquad [10,20,30] \oslash [2,4,5] = [5,5,6]$$

> [!warning] `a * b` is **not** the dot product
> In NumPy `*` is elementwise and returns a **vector**; `np.dot` / `@` returns a **scalar**. Confusing them is a silent bug — the shapes often still work, so you get wrong numbers instead of an error.

```python
import numpy as np

a = np.array([2, 3])
b = np.array([4, 5])

print("add      ", a + b)      # [6 8]
print("subtract ", a - b)      # [-2 -2]
print("scale    ", 3 * a)      # [6 9]
print("elemwise ", a * b)      # [ 8 15]  <- a vector
print("dot      ", a @ b)      # 23       <- a scalar

# feature weighting: the everyday use of elementwise multiply
features = np.array([10, 20, 30])
weights  = np.array([0.5, 1.0, 2.0])
print("weighted ", features * weights)   # [ 5. 20. 60.]
```

**Where `⊙` shows up in AI:** LSTM/GRU gates, attention masks, dropout masks, per-feature scaling.

### Algebraic properties

These hold for vectors just as they do for numbers, which is why you can rearrange expressions freely:

| Property | Statement |
|---|---|
| Commutative (addition) | $a + b = b + a$ |
| Associative | $(a+b)+c = a+(b+c)$ |
| Additive identity | $a + \mathbf{0} = a$ |
| Additive inverse | $a + (-a) = \mathbf{0}$ |
| Distributive over scalars | $k(a+b) = ka + kb$ |
| Distributive over addition | $(k+m)a = ka + ma$ |

**Subtraction is not commutative**: $a - b = -(b - a)$. They have the same length and opposite directions — which is why *distance* uses $\lVert a-b \rVert$, whose absolute values and squares wash the sign out.

### The geometry: triangle and parallelogram

Two equivalent pictures of $a+b$:

- **Triangle (tip-to-tail)** — place $b$'s tail at $a$'s tip; the sum runs from $a$'s tail to $b$'s tip. This is "walk, then walk again".
- **Parallelogram** — draw both from the origin and complete the parallelogram; the sum is the diagonal. The *other* diagonal is $a-b$.

And a fact used constantly in proofs:

$$\lVert a + b \rVert \le \lVert a \rVert + \lVert b \rVert \qquad \textbf{(triangle inequality)}$$

A detour through $b$ is never shorter than going direct. Equality only when $a$ and $b$ point the same way.

```python
import numpy as np

a = np.array([2.0, 3.0])
b = np.array([4.0, 5.0])

print("|a+b| =", round(float(np.linalg.norm(a + b)), 4))
print("|a|+|b| =", round(float(np.linalg.norm(a) + np.linalg.norm(b)), 4), " -> <= holds")

same = np.array([2.0, 3.0]), np.array([4.0, 6.0])     # b is exactly 2a
print("same direction:", round(float(np.linalg.norm(same[0] + same[1])), 4),
      "vs", round(float(np.linalg.norm(same[0]) + np.linalg.norm(same[1])), 4), "-> equal")

print("a-b =", a - b, "   b-a =", b - a, "  same length:",
      np.linalg.norm(a - b) == np.linalg.norm(b - a))
```

### When shapes do not match

```python
import numpy as np

a = np.array([2, 3])
try:
    print(a + np.array([4, 5, 6]))        # (2,) + (3,)
except ValueError as e:
    print("ValueError:", e)

# but a scalar broadcasts against any shape - no error, and intentional
print("a + 10 =", a + 10)

# and a (1,) array broadcasts too, which can silently hide a bug
print("a + [10] =", a + np.array([10]))
```

> [!warning] Broadcasting is a double-edged tool
> `(3,) + (3,)` is a true vector sum. `(3,) + (1,)` and `(3,) + scalar` are broadcasts — NumPy stretches the smaller operand rather than raising. If you expected two real vectors and one was accidentally length-1, you get plausible numbers instead of an error. Assert shapes when it matters.

### Safe elementwise division

```python
import numpy as np

a = np.array([10.0, 20.0, 30.0])
b = np.array([2.0, 0.0, 5.0])         # note the zero

with np.errstate(divide="ignore", invalid="ignore"):
    raw = a / b
print("unguarded:", raw)              # [ 5. inf  6.] - inf silently poisons later maths

safe = np.divide(a, b, out=np.zeros_like(a), where=b != 0)
print("guarded:  ", safe)             # [5. 0. 6.]

eps = 1e-8                            # the trick used all over deep learning
print("epsilon:  ", np.round(a / (b + eps), 4))
```

> [!danger] `inf` and `nan` propagate
> NumPy does not raise on division by zero for float arrays — it returns `inf` or `nan` and carries on. One `nan` entering a loss turns every downstream gradient into `nan`, and training dies with no error message. This is why normalisation layers all carry an epsilon: `x / (std + 1e-8)`.

---

## 3. Dot product

Two vectors in, **one number** out.

$$a \cdot b = \sum_{i=1}^{n} a_i b_i \qquad [2,3]\cdot[4,5] = 8 + 15 = 23$$

### The geometric form — where the meaning lives

$$a \cdot b = \lVert a \rVert \, \lVert b \rVert \cos\theta$$

So the dot product is **"how much they agree" × "how big they are"**. The sign alone tells you the angle:

| Angle $\theta$ | $\cos\theta$ | Dot product | Meaning |
|---|---|---|---|
| $0°$ | $1$ | maximum positive | same direction |
| $< 90°$ | $> 0$ | positive | broadly agree |
| $90°$ | $0$ | **exactly zero** | **perpendicular / orthogonal** |
| $> 90°$ | $< 0$ | negative | broadly disagree |
| $180°$ | $-1$ | most negative | opposite |

> [!important] Dot product $= 0$ means orthogonal
> This single fact powers PCA components, orthogonal bases, and the "independent directions" idea throughout ML.

```python
import numpy as np

a = np.array([2, 3])
b = np.array([4, 5])
print(np.dot(a, b), a @ b)                  # 23 23

# the sign is the angle
pairs = {"same":      (np.array([1, 0]), np.array([2, 0])),
         "perpendicular": (np.array([1, 0]), np.array([0, 5])),
         "opposite":  (np.array([1, 0]), np.array([-3, 0]))}
for name, (u, v) in pairs.items():
    print(f"{name:14} dot = {np.dot(u, v):6.1f}")

# recover the angle from the two formulas
theta = np.degrees(np.arccos(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))))
print(f"angle between a and b: {theta:.2f} degrees")
```

### Why it is *the* operation in AI

A linear model's prediction **is** a dot product:

$$\hat{y} = x \cdot w + b$$

With $x = [1000, 3, 2]$ (sqft, beds, baths) and $w = [2000, 50000, 30000]$:

$$\hat{y} = 1000(2000) + 3(50000) + 2(30000) + b = 2{,}210{,}000 + b$$

A neuron is the same line. A dense layer is many of them at once — which is exactly what matrix multiplication is: **a grid of dot products**.

### Properties of the dot product

| Property | Statement | Why it is useful |
|---|---|---|
| Commutative | $a \cdot b = b \cdot a$ | order never matters |
| Distributive | $a \cdot (b+c) = a\cdot b + a\cdot c$ | lets you expand expressions |
| Scalar-associative | $(ka)\cdot b = k(a\cdot b)$ | scale factors pull straight out |
| **Self dot** | $a \cdot a = \lVert a \rVert^2$ | **the bridge from dot products to norms** |
| Zero | $a \cdot \mathbf{0} = 0$ | — |

That fourth row is the one to internalise:

$$\lVert a \rVert = \sqrt{a \cdot a}$$

Norms are not a new idea — they are the dot product of a vector with itself. Which means §4 and §5 are both still the dot product in disguise.

### Why the two formulas agree

The algebraic form $\sum a_i b_i$ and the geometric form $\lVert a\rVert\lVert b\rVert\cos\theta$ look unrelated. The law of cosines connects them. For the triangle with sides $a$, $b$, $a-b$:

$$\lVert a-b \rVert^2 = \lVert a \rVert^2 + \lVert b \rVert^2 - 2\lVert a \rVert \lVert b \rVert \cos\theta$$

Expand the left side with the self-dot rule:

$$\lVert a-b \rVert^2 = (a-b)\cdot(a-b) = a\cdot a - 2(a\cdot b) + b\cdot b = \lVert a \rVert^2 - 2(a\cdot b) + \lVert b \rVert^2$$

Set the two right-hand sides equal; $\lVert a \rVert^2$ and $\lVert b \rVert^2$ cancel, leaving

$$-2(a\cdot b) = -2\lVert a \rVert \lVert b \rVert\cos\theta \quad\Longrightarrow\quad a\cdot b = \lVert a \rVert \lVert b \rVert\cos\theta \;\;\blacksquare$$

```python
import numpy as np

a = np.array([2.0, 3.0])
b = np.array([4.0, 5.0])

print("sum of products:", float(np.sum(a * b)))

cos_t = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
print("|a||b|cos(theta):", round(float(np.linalg.norm(a) * np.linalg.norm(b) * cos_t), 10))

print("a.a =", np.dot(a, a), " |a|^2 =", np.linalg.norm(a) ** 2)

# law-of-cosines expansion, verified term by term
lhs = np.linalg.norm(a - b) ** 2
rhs = np.dot(a, a) - 2 * np.dot(a, b) + np.dot(b, b)
print("|a-b|^2 both ways:", round(float(lhs), 10), round(float(rhs), 10))
```

### Many dot products at once

One dot product is $n$ multiplications and $n-1$ additions — $O(n)$. The reason deep learning is fast is that thousands of them are issued as **one matrix multiply**, which GPUs execute in parallel.

```python
import numpy as np

rng = np.random.default_rng(0)
X = rng.random((4, 3))          # 4 samples, 3 features
w = np.array([2.0, -1.0, 0.5])  # one weight vector
b = 0.1

slow = np.array([np.dot(x, w) + b for x in X])   # loop: one dot product per sample
fast = X @ w + b                                  # one matmul, bias broadcast

print("per-sample loop:", np.round(slow, 4))
print("single matmul  :", np.round(fast, 4))
print("identical:", np.allclose(slow, fast))

# a full dense layer: 3 inputs -> 2 outputs is a (4,3) @ (3,2) grid of dot products
W = rng.random((3, 2))
print("layer output shape:", (X @ W).shape)      # (4, 2)
```

> [!note] Shapes for a dense layer
> $(\text{batch}, \text{in}) \times (\text{in}, \text{out}) \rightarrow (\text{batch}, \text{out})$. Every entry of that output is one dot product between a sample row and a weight column. "Neural network" and "organised pile of dot products" are nearly the same sentence.

---

## 4. Norms — the length of one vector

A norm answers *how big*, collapsing a whole vector to a single non-negative number.

### L2 (Euclidean) — the default

$$\lVert a \rVert_2 = \sqrt{\sum_i a_i^2} \qquad \lVert [3,4] \rVert_2 = \sqrt{9+16} = 5$$

Straight-line length. Plain Pythagoras.

### L1 (Manhattan / taxicab)

$$\lVert a \rVert_1 = \sum_i |a_i| \qquad \lVert [3,-4,5] \rVert_1 = 3+4+5 = 12$$

Distance walked along a city grid — no diagonals.

### L∞ (maximum)

$$\lVert a \rVert_\infty = \max_i |a_i| \qquad \lVert [3,-8,5] \rVert_\infty = 8$$

Only the single largest component matters.

### Same vector, three answers

For $a = [3,4]$:

| Norm | Calculation | Result |
|---|---|---|
| L1 | $3 + 4$ | **7** |
| L2 | $\sqrt{9+16}$ | **5** |
| L∞ | $\max(3,4)$ | **4** |

Always $\lVert a \rVert_\infty \le \lVert a \rVert_2 \le \lVert a \rVert_1$.

```python
import numpy as np

a = np.array([3, 4])
print("L1 ", np.linalg.norm(a, ord=1))        # 7.0
print("L2 ", np.linalg.norm(a))               # 5.0  (ord=2 is the default)
print("Linf", np.linalg.norm(a, ord=np.inf))  # 4.0

# normalising: scale to length 1, direction untouched
unit = a / np.linalg.norm(a)
print("unit vector", unit, "length", np.linalg.norm(unit))   # [0.6 0.8] 1.0
```

> [!note] Why norms matter in ML
> - **L2 regularization** (ridge, weight decay) — penalises $\lVert w \rVert_2^2$, shrinking weights smoothly toward zero
> - **L1 regularization** (lasso) — penalises $\lVert w \rVert_1$, which drives some weights to **exactly zero**, so it doubles as feature selection
> - **Gradient clipping** — if $\lVert g \rVert_2$ exceeds a threshold, rescale it; this is what stops exploding gradients
> - **Normalising embeddings** to unit length, which makes dot product and cosine similarity identical

### The general $L_p$ norm

L1, L2 and L∞ are three settings of one dial:

$$\lVert a \rVert_p = \left( \sum_i |a_i|^p \right)^{1/p}$$

| $p$ | Name | Behaviour |
|---|---|---|
| $1$ | Manhattan | sums all parts equally |
| $2$ | Euclidean | squares first, so large parts dominate |
| $3,4,\dots$ | — | leans further toward the largest part |
| $\infty$ | maximum | only the largest part survives |

```python
import numpy as np

a = np.array([3.0, -4.0, 5.0])
for p in [1, 2, 3, 5, 10, np.inf]:
    label = "inf" if p == np.inf else str(p)
    print(f"L{label:>3} = {np.linalg.norm(a, ord=p):.4f}")
print("-> as p grows the norm slides down toward max(|a_i|) =", np.max(np.abs(a)))
```

### What makes something a norm

Any valid norm obeys three rules — worth knowing because they are what let you treat norms as "length" at all:

| Rule | Statement | In words |
|---|---|---|
| Non-negativity | $\lVert a \rVert \ge 0$, and $=0$ **only** for $\mathbf{0}$ | nothing has negative length |
| Homogeneity | $\lVert ka \rVert = \lvert k \rvert\,\lVert a \rVert$ | doubling a vector doubles its length |
| Triangle inequality | $\lVert a+b \rVert \le \lVert a \rVert + \lVert b \rVert$ | no shortcut through a detour |

### The unit ball — and why L1 creates sparsity

Draw every vector of length exactly $1$ under each norm:

| Norm | Shape of $\lVert a \rVert = 1$ in 2-D | Where its corners sit |
|---|---|---|
| L1 | **diamond** | on the axes: $(\pm1,0)$, $(0,\pm1)$ |
| L2 | **circle** | no corners at all |
| L∞ | **square** | at $(\pm1,\pm1)$ |

This picture explains the single most-asked question about regularization:

> [!important] Why L1 zeroes weights and L2 only shrinks them
> Training looks for the point where the loss contours first touch the penalty ball.
> The **L1 diamond has sharp corners, and those corners lie on the axes** — a point on an axis has other coordinates **exactly zero**. Contours tend to hit a corner, so weights land on zero and features drop out.
> The **L2 circle has no corners**: contact can happen anywhere, so weights shrink smoothly toward zero without reaching it.
> That is lasso vs ridge, in one geometric sentence.

```python
import numpy as np

# all these vectors have L1 norm 1 - the diamond's edge
pts = np.array([[1.0, 0.0], [0.0, 1.0], [0.5, 0.5], [0.8, -0.2]])
for v in pts:
    print(v, " L1:", round(float(np.linalg.norm(v, 1)), 3),
          " L2:", round(float(np.linalg.norm(v)), 3))

print("\nnote the corners [1,0] and [0,1]: L1 = L2 = 1, and one component is exactly 0")
print("that is sparsity - the feature is switched off entirely")
```

### Gradient clipping, the everyday use

```python
import numpy as np

def clip_by_norm(g, max_norm):
    n = np.linalg.norm(g)
    return g if n <= max_norm else g * (max_norm / n)      # direction kept, length capped

for g in (np.array([3.0, 4.0]), np.array([300.0, 400.0])):
    c = clip_by_norm(g, 5.0)
    print(f"grad {g} norm {np.linalg.norm(g):7.1f}  ->  {c} norm {np.linalg.norm(c):.1f}")
print("-> the exploding gradient is rescaled, not redirected")
```

---

## 5. Distance — how far apart two vectors are

> [!important] The one identity to remember
> $$d(a,b) = \lVert a - b \rVert$$
> **Distance is just the norm of the difference.** Every distance below is its matching norm applied to $a-b$ — so there is nothing new to memorise.

With $a = [2,3]$, $b = [5,7]$, so $a - b = [-3,-4]$:

| Distance | Formula | From $[-3,-4]$ | Result |
|---|---|---|---|
| Manhattan (L1) | $\sum_i \lvert a_i-b_i \rvert$ | $3+4$ | **7** |
| Euclidean (L2) | $\sqrt{\sum_i (a_i-b_i)^2}$ | $\sqrt{9+16}$ | **5** |
| Minkowski ($p{=}3$) | $\left(\sum_i \lvert a_i-b_i \rvert^p\right)^{1/p}$ | $(27+64)^{1/3}$ | **≈ 4.498** |
| Chebyshev (L∞) | $\max_i \lvert a_i-b_i \rvert$ | $\max(3,4)$ | **4** |

**Minkowski is the general case** — it is a dial, not a separate metric: $p{=}1$ gives Manhattan, $p{=}2$ gives Euclidean, $p \to \infty$ gives Chebyshev.

```python
import numpy as np

a = np.array([2, 3])
b = np.array([5, 7])
d = a - b

print("Manhattan", np.linalg.norm(d, ord=1))        # 7.0
print("Euclidean", np.linalg.norm(d))               # 5.0
print("Chebyshev", np.linalg.norm(d, ord=np.inf))   # 4.0

p = 3
print("Minkowski p=3", np.sum(np.abs(d) ** p) ** (1 / p))   # 4.4979...

# distance really is the norm of the difference
print(np.linalg.norm(a - b) == np.linalg.norm(d))   # True
```

### Choosing one

| Distance | Typical use |
|---|---|
| Euclidean | KNN, K-Means, anything spatial — the default |
| Manhattan | grid movement; sometimes steadier in high dimensions |
| Minkowski | when you want to tune $p$ |
| Chebyshev | when only the worst-case coordinate matters |

> [!danger] Scale your features first
> Age $= 25$, salary $= 100000$. In Euclidean distance, salary contributes differences in the tens of thousands while age contributes tens — **salary silently becomes the only feature that matters**. Standardise or normalise before any distance-based algorithm (KNN, K-Means, DBSCAN, SVM with RBF).

```python
import numpy as np

raw = np.array([[25, 100000.0],    # person A
                [35,  40000.0],    # person B
                [26, 101000.0]])   # person C, nearly identical to A

def euclid(u, v):
    return np.linalg.norm(u - v)

print("UNSCALED  A-B:", round(euclid(raw[0], raw[1]), 2),
      " A-C:", round(euclid(raw[0], raw[2]), 2))

scaled = (raw - raw.mean(axis=0)) / raw.std(axis=0)   # z-score each column
print("SCALED    A-B:", round(euclid(scaled[0], scaled[1]), 2),
      " A-C:", round(euclid(scaled[0], scaled[2]), 2))
print("-> unscaled, the 10-year age gap is invisible next to salary")
```

### What makes something a distance

A function $d(a,b)$ is a **metric** only if all four hold:

| Rule | Statement |
|---|---|
| Non-negativity | $d(a,b) \ge 0$ |
| Identity | $d(a,b) = 0 \iff a = b$ |
| Symmetry | $d(a,b) = d(b,a)$ |
| Triangle inequality | $d(a,c) \le d(a,b) + d(b,c)$ |

All four Minkowski distances qualify. Worth knowing because **metric-tree indexes (ball trees, KD-trees, HNSW) rely on the triangle inequality to skip candidates** — it is what makes nearest-neighbour search faster than brute force. A similarity that breaks it cannot use those shortcuts.

```python
import numpy as np

a, b, c = np.array([0.0, 0.0]), np.array([3.0, 0.0]), np.array([3.0, 4.0])
d = lambda u, v: float(np.linalg.norm(u - v))

print("d(a,c) =", d(a, c))
print("d(a,b) + d(b,c) =", d(a, b) + d(b, c), " -> direct route is never longer")
print("symmetry:", d(a, b) == d(b, a))
print("identity:", d(a, a) == 0)
```

### Similarity is not distance

The two are inverses, and mixing them up flips your rankings:

| | Big value means | Range |
|---|---|---|
| **Distance** | far apart, **dissimilar** | $[0, \infty)$ |
| **Similarity** | **close**, alike | typically $[-1,1]$ or $[0,1]$ |

Convert cosine similarity to a distance with:

$$d_{\cos}(a,b) = 1 - \cos(a,b)$$

Giving $0$ for identical direction, $1$ for orthogonal, $2$ for opposite.

> [!warning] Cosine distance is **not** a true metric
> It violates the triangle inequality. That is why vector databases often store **normalised** vectors and use Euclidean distance instead — on unit vectors the two rank identically, via $\lVert a-b \rVert^2 = 2 - 2(a \cdot b)$, but Euclidean keeps the metric properties the index needs.

```python
import numpy as np

def cos_sim(u, v):
    return float(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v)))

a = np.array([1.0, 2.0]); b = np.array([2.0, 4.0]); c = np.array([0.0, 1.0])
for name, u, v in [("a,b (same dir)", a, b), ("a,c", a, c)]:
    s = cos_sim(u, v)
    print(f"{name:15} similarity {s:+.4f}   distance {1 - s:.4f}")

# on UNIT vectors, euclidean distance and cosine rank things the same way
ua, ub = a / np.linalg.norm(a), c / np.linalg.norm(c)
print("\n|a-b|^2 =", round(float(np.linalg.norm(ua - ub) ** 2), 6),
      "   2-2cos =", round(2 - 2 * cos_sim(ua, ub), 6))
```

### The curse of dimensionality

In high dimensions, **every point drifts to roughly the same distance from every other point**. The gap between the nearest and farthest neighbour shrinks toward nothing, and "nearest" stops meaning much.

```python
import numpy as np

rng = np.random.default_rng(0)
print(f"{'dims':>5} {'nearest':>9} {'farthest':>9} {'contrast':>9}")
for dim in (2, 10, 100, 1000):
    pts = rng.random((500, dim))
    q = rng.random(dim)
    d = np.linalg.norm(pts - q, axis=1)
    near, far = d.min(), d.max()
    print(f"{dim:>5} {near:>9.3f} {far:>9.3f} {(far - near) / near:>9.3f}")
print("\n-> contrast collapses as dims grow: distances stop discriminating")
```

This is why embeddings are kept to a few hundred–few thousand dimensions, why PCA exists, and part of why **cosine similarity is preferred over raw Euclidean distance in high-dimensional embedding spaces** — angles stay informative longer than lengths do.

### Distances for non-numeric data

| Distance | Works on | Idea |
|---|---|---|
| **Hamming** | strings, binary codes | count of positions that differ |
| **Jaccard** | sets | $1 - \dfrac{\lvert A \cap B \rvert}{\lvert A \cup B \rvert}$ |
| **Edit (Levenshtein)** | text | insertions/deletions/substitutions to convert one into the other |

```python
import numpy as np

x = np.array([1, 0, 1, 1, 0])
y = np.array([1, 1, 1, 0, 0])
print("hamming:", int(np.sum(x != y)), "positions differ")

A, B = {"cat", "dog", "fish"}, {"dog", "fish", "bird"}
print("jaccard distance:", round(1 - len(A & B) / len(A | B), 4))
```

---

## 6. Projection — the shadow of one vector on another

**How much of $a$ points along $b$?** Shine a light perpendicular to $b$; the shadow $a$ casts is the projection.

$$\text{proj}_b\,a = \frac{a \cdot b}{b \cdot b}\, b = \frac{a \cdot b}{\lVert b \rVert^2}\, b$$

### Worked example

$a = [3,4]$, $b = [2,0]$ (i.e. $b$ lies flat along the x-axis):

1. $a \cdot b = (3)(2) + (4)(0) = 6$
2. $b \cdot b = 4 + 0 = 4$
3. $\dfrac{6}{4} = 1.5$
4. $1.5 \cdot [2,0] = \mathbf{[3,0]}$

The leftover is perpendicular to $b$:

$$\underbrace{[3,4]}_{\text{original}} = \underbrace{[3,0]}_{\parallel \text{ to } b} + \underbrace{[0,4]}_{\perp \text{ to } b}$$

> [!important] This split is the whole idea
> Any vector decomposes into **a part along $b$** and **a part orthogonal to $b$**. PCA, least squares, Gram–Schmidt and QR are all this one move, repeated.

### Scalar vs vector projection

| | Scalar projection | Vector projection |
|---|---|---|
| Formula | $\dfrac{a \cdot b}{\lVert b \rVert}$ | $\dfrac{a \cdot b}{\lVert b \rVert^2}\,b$ |
| Returns | a number | a vector |
| Means | signed **length** of the shadow | the shadow **itself** |
| Example | $6/2 = 3$ | $[3,0]$ |

Negative scalar projection = $a$ leans **against** $b$ (angle over $90°$).

```python
import numpy as np

a = np.array([3, 4])
b = np.array([2, 0])

if not np.any(b):
    raise ValueError("cannot project onto the zero vector")

vector_proj = (np.dot(a, b) / np.dot(b, b)) * b
scalar_proj = np.dot(a, b) / np.linalg.norm(b)

print("vector projection", vector_proj)   # [3. 0.]
print("scalar projection", scalar_proj)   # 3.0

perpendicular = a - vector_proj
print("perpendicular part", perpendicular)                  # [0. 4.]
print("dot with b (should be 0):", np.dot(perpendicular, b))
print("parts rebuild a:", vector_proj + perpendicular)      # [3. 4.]
```

> [!warning] $b$ cannot be the zero vector — $\lVert b \rVert^2 = 0$ makes the formula undefined. Guard it, as above.

**In AI:** PCA (project data onto principal components), dimensionality reduction, least-squares regression (project $y$ onto the column space of $X$), removing a bias direction from embeddings.

### Where the formula comes from

The projection is not a definition pulled from nowhere — it is the answer to an optimisation. We want the multiple of $b$ that lands **closest** to $a$:

$$\min_t\ \lVert a - tb \rVert^2$$

Expand with the self-dot rule:

$$\lVert a-tb \rVert^2 = (a-tb)\cdot(a-tb) = a\cdot a - 2t(a\cdot b) + t^2 (b\cdot b)$$

A quadratic in $t$. Differentiate and set to zero:

$$\frac{d}{dt} = -2(a\cdot b) + 2t(b\cdot b) = 0 \quad\Longrightarrow\quad t = \frac{a\cdot b}{b\cdot b}$$

Substituting $t$ back gives $\text{proj}_b\,a = \frac{a\cdot b}{b\cdot b}b$. **The projection is a least-squares solution** — which is precisely why linear regression and PCA both reduce to projections.

```python
import numpy as np

a = np.array([3.0, 4.0])
b = np.array([2.0, 0.0])

ts = np.linspace(-1, 3, 41)
errors = [np.linalg.norm(a - t * b) ** 2 for t in ts]
best_t = ts[int(np.argmin(errors))]

print("t that minimises |a - t*b|^2 by brute force:", round(float(best_t), 3))
print("t from the formula a.b / b.b           :", round(float(np.dot(a, b) / np.dot(b, b)), 3))
```

### Orthogonal decomposition, stated once

$$a = \underbrace{\text{proj}_b\,a}_{a_{\parallel}} + \underbrace{\left(a - \text{proj}_b\,a\right)}_{a_{\perp}}, \qquad a_{\perp} \cdot b = 0$$

Every vector splits into the part $b$ explains and the part it cannot. In regression language: **fitted values plus residual**, and the residual is orthogonal to whatever you fitted on.

### Gram–Schmidt: building perpendicular axes

Repeated projection turns any set of directions into mutually orthogonal ones — the engine behind QR decomposition and orthogonal bases.

```python
import numpy as np

v1 = np.array([3.0, 1.0])
v2 = np.array([2.0, 2.0])

u1 = v1 / np.linalg.norm(v1)                   # first axis: just normalise
w2 = v2 - np.dot(v2, u1) * u1                  # strip off everything along u1
u2 = w2 / np.linalg.norm(w2)

print("u1:", np.round(u1, 4), " u2:", np.round(u2, 4))
print("dot(u1,u2) =", round(float(np.dot(u1, u2)), 12), "-> orthogonal")
print("lengths:", round(float(np.linalg.norm(u1)), 6), round(float(np.linalg.norm(u2)), 6))
```

### Least squares is a projection

Fitting $y \approx Xw$ projects $y$ onto the space spanned by $X$'s columns. Setting the residual orthogonal to every column gives the **normal equations**:

$$X^{T}(y - Xw) = 0 \quad\Longrightarrow\quad w = (X^{T}X)^{-1}X^{T}y$$

```python
import numpy as np

X = np.array([[1.0, 1.0], [1.0, 2.0], [1.0, 3.0], [1.0, 4.0]])   # bias column + feature
y = np.array([2.1, 3.9, 6.2, 7.8])

w = np.linalg.inv(X.T @ X) @ X.T @ y
fitted = X @ w
residual = y - fitted

print("weights        :", np.round(w, 4))
print("fitted values  :", np.round(fitted, 4))
print("residual       :", np.round(residual, 4))
print("residual . X   :", np.round(X.T @ residual, 10), "-> orthogonal to both columns")
```

That last line is the whole theorem made visible: the residual is perpendicular to the data, exactly like $a_\perp$ above.

### PCA in miniature

PCA finds the direction of greatest variance, then projects onto it — dimensionality reduction as one projection.

```python
import numpy as np

rng = np.random.default_rng(1)
t = rng.normal(size=60)
data = np.column_stack([t * 2.0, t * 1.0]) + rng.normal(scale=0.25, size=(60, 2))
centred = data - data.mean(axis=0)

cov = np.cov(centred.T)
vals, vecs = np.linalg.eigh(cov)
pc1 = vecs[:, int(np.argmax(vals))]            # eigenvector of the largest eigenvalue

scores = centred @ pc1                          # scalar projection onto PC1: 2-D -> 1-D
explained = vals.max() / vals.sum()

print("principal direction:", np.round(pc1, 4))
print("variance explained :", f"{explained:.1%}")
print("shape", centred.shape, "->", scores.shape, "with most of the structure kept")
```

---

## 7. Cosine similarity — direction only

$$\cos(a,b) = \frac{a \cdot b}{\lVert a \rVert\,\lVert b \rVert}$$

Divide the dot product by both lengths and the magnitudes cancel out. From $a \cdot b = \lVert a \rVert \lVert b \rVert \cos\theta$, what remains is literally $\cos\theta$ — **the angle, and nothing else**.

### Why "ignore magnitude" is the point

$a = [1,2]$ and $b = [2,4]$ are different lengths but the same direction → similarity $= 1$.

For text, length tracks how *long* a document is; direction tracks what it is *about*. A 50-word and a 5,000-word article on the same topic should score as similar — cosine delivers that, raw dot product does not.

| Value | Angle | Meaning |
|---|---|---|
| $+1$ | $0°$ | identical direction |
| $+0.5$ | $60°$ | fairly aligned |
| $0$ | $90°$ | unrelated / orthogonal |
| $-0.5$ | $120°$ | fairly opposed |
| $-1$ | $180°$ | exactly opposite |

### Worked example

$a = [2,3]$, $b = [4,5]$:

$$a\cdot b = 23, \quad \lVert a \rVert = \sqrt{13}, \quad \lVert b \rVert = \sqrt{41}$$
$$\cos = \frac{23}{\sqrt{13}\sqrt{41}} = \frac{23}{\sqrt{533}} \approx 0.9962$$

Nearly $1$ — these two point almost the same way.

```python
import numpy as np

def cosine_similarity(u, v):
    nu, nv = np.linalg.norm(u), np.linalg.norm(v)
    if nu == 0 or nv == 0:
        raise ValueError("cosine similarity is undefined for the zero vector")
    return float(np.dot(u, v) / (nu * nv))

print(round(cosine_similarity(np.array([2, 3]), np.array([4, 5])), 4))   # 0.9962

for name, u, v in [("same direction, different length", [1, 2], [2, 4]),
                   ("perpendicular",                    [1, 0], [0, 1]),
                   ("opposite",                         [1, 0], [-1, 0])]:
    print(f"{name:34} {cosine_similarity(np.array(u), np.array(v)):+.1f}")
```

### The semantic-search engine, in nine lines

```python
import numpy as np

def cosine_similarity(u, v):
    return float(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v)))

query = np.array([0.8, 0.6, 0.2])          # "How can I learn Python programming?"
docs = {"Python programming tutorial":  np.array([0.75, 0.65, 0.25]),
        "Italian cooking recipes":      np.array([0.10, 0.20, 0.90]),
        "Introduction to machine learning": np.array([0.70, 0.60, 0.30])}

ranked = sorted(((cosine_similarity(query, v), k) for k, v in docs.items()), reverse=True)
for score, name in ranked:
    print(f"{score:.4f}  {name}")
```

This ranking loop **is** a vector database, minus the indexing that keeps it fast over millions of rows. It is also step 3 of RAG:

```
query → embedding model → vector → cosine similarity vs stored vectors
      → top-k documents → stuffed into the LLM prompt → answer
```

> [!warning] Two honest caveats
> Those numbers are illustrative, not real embeddings. And high cosine similarity means **directionally similar in that model's space** — not "means the same thing". The embedding model's quality decides whether the two coincide.

> [!note] If vectors are already unit length, cosine similarity **is** the dot product ($\lVert a \rVert = \lVert b \rVert = 1$ makes the denominator $1$). This is why embedding pipelines normalise once up front — then search is a plain, fast matrix multiply.

### Cosine similarity is centred correlation

Subtract each vector's mean before taking cosine similarity and you get **Pearson's correlation coefficient**:

$$r = \frac{(a-\bar{a})\cdot(b-\bar{b})}{\lVert a-\bar{a} \rVert\,\lVert b-\bar{b} \rVert} = \cos\big(a - \bar{a},\ b - \bar{b}\big)$$

So correlation is not a separate statistic — it is cosine similarity on mean-centred data. In recommender systems this is exactly the difference between plain cosine and **adjusted cosine**, which removes the fact that some users rate everything high.

```python
import numpy as np

def cos_sim(u, v):
    return float(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v)))

a = np.array([1.0, 2.0, 3.0, 4.0])
b = np.array([2.0, 4.0, 5.0, 9.0])

print("plain cosine      :", round(cos_sim(a, b), 6))
print("centred cosine    :", round(cos_sim(a - a.mean(), b - b.mean()), 6))
print("np.corrcoef       :", round(float(np.corrcoef(a, b)[0, 1]), 6), "-> identical")

harsh  = np.array([1.0, 2.0, 1.0, 5.0])      # same taste, stingy scores
gen    = np.array([3.0, 4.0, 3.0, 7.0])      # same taste, generous scores
print("\nraw cosine of two raters:", round(cos_sim(harsh, gen), 4))
print("adjusted (centred)      :", round(cos_sim(harsh - harsh.mean(), gen - gen.mean()), 4))
```

### Where cosine similarity misleads

> [!danger] Four traps
> 1. **Undefined for the zero vector** — the denominator is $0$. An all-zero embedding (empty string, out-of-vocabulary input) crashes or returns `nan`. Guard it.
> 2. **Magnitude is discarded on purpose** — if *intensity* matters (word counts, spend, engagement), cosine throws that signal away and you may want Euclidean instead.
> 3. **High similarity ≠ same meaning** — it means "close in this model's space". Antonyms often score high because they appear in identical contexts; `good` and `bad` are famously near-neighbours in many embedding spaces.
> 4. **Scores are not comparable across models** — $0.85$ from one encoder and $0.85$ from another mean nothing to each other. Calibrate thresholds per model, on your own data.

```python
import numpy as np

def cos_sim(u, v):
    nu, nv = np.linalg.norm(u), np.linalg.norm(v)
    if nu == 0 or nv == 0:
        return float("nan")
    return float(np.dot(u, v) / (nu * nv))

short = np.array([1.0, 1.0])
long_ = np.array([100.0, 100.0])
print("cosine (ignores length) :", cos_sim(short, long_))
print("euclidean (does not)    :", round(float(np.linalg.norm(short - long_)), 2))
print("zero vector             :", cos_sim(np.zeros(2), short), "<- guarded, not a crash")
```

### Searching many vectors at once

Real retrieval compares a query against millions of rows — never in a Python loop.

```python
import numpy as np

rng = np.random.default_rng(42)
docs = rng.normal(size=(1000, 64))              # 1000 documents, 64 dims
query = rng.normal(size=64)

docs_n = docs / np.linalg.norm(docs, axis=1, keepdims=True)   # normalise every row
query_n = query / np.linalg.norm(query)

scores = docs_n @ query_n                        # one matmul = 1000 cosine similarities
top5 = np.argsort(-scores)[:5]

print("top 5 indices:", top5)
print("their scores :", np.round(scores[top5], 4))
print("score range  :", round(float(scores.min()), 4), "to", round(float(scores.max()), 4))
```

> [!important] `keepdims=True` is doing real work here
> `np.linalg.norm(docs, axis=1)` returns shape `(1000,)`, which will not broadcast against `(1000, 64)`. With `keepdims=True` it is `(1000, 1)`, which broadcasts down the rows correctly. Drop it and you get a shape error — or worse, a silent wrong answer.

---

## 8. How they all relate

Everything above is one expression, $a \cdot b$, viewed five ways. With $a = [2,3]$, $b = [4,5]$:

| Concept | Measures | Returns | Value |
|---|---|---|---|
| Dot product | alignment **and** magnitude | scalar | $23$ |
| L2 norm of $a$ | length of $a$ alone | scalar | $3.606$ |
| L2 distance | separation | scalar | $2.828$ |
| Projection of $a$ on $b$ | component of $a$ along $b$ | **vector** | $[2.244,\ 2.805]$ |
| Cosine similarity | direction only | scalar in $[-1,1]$ | $0.9962$ |

### Four identities worth memorising

$$\textbf{1.}\quad d(a,b) = \lVert a-b \rVert \qquad\qquad \textbf{2.}\quad a \cdot b = \lVert a \rVert \lVert b \rVert \cos\theta$$
$$\textbf{3.}\quad \cos(a,b) = \frac{a \cdot b}{\lVert a \rVert \lVert b \rVert} \qquad\qquad \textbf{4.}\quad \text{proj}_b\,a = \frac{a \cdot b}{\lVert b \rVert^2}\,b$$

Identity 2 is the hinge: **3 and 4 are both it, rearranged.**

### The dependency chain

Everything in this note descends from one definition:

```text
                a · b = Σ aᵢbᵢ
                     │
        ┌────────────┼──────────────────┐
        │            │                  │
   a · a = ‖a‖²   a·b = ‖a‖‖b‖cosθ   proj_b a = (a·b / ‖b‖²) b
        │            │                  │
     NORMS        COSINE SIM         PCA, least squares,
   (L1, L2, L∞)   = a·b / (‖a‖‖b‖)   Gram–Schmidt
        │
   DISTANCES
   d(a,b) = ‖a − b‖
```

Learn the dot product and its two forms, and the rest is bookkeeping.

### One identity that keeps reappearing

$$\lVert a - b \rVert^2 = \lVert a \rVert^2 + \lVert b \rVert^2 - 2(a \cdot b)$$

For **unit vectors** it collapses to $\lVert a-b \rVert^2 = 2 - 2\cos(a,b)$ — the exact reason normalised embeddings can be searched with Euclidean distance while ranking the same as cosine.

```python
import numpy as np

a = np.array([2.0, 3.0])
b = np.array([4.0, 5.0])

lhs = np.linalg.norm(a - b) ** 2
rhs = np.dot(a, a) + np.dot(b, b) - 2 * np.dot(a, b)
print("general identity:", round(float(lhs), 10), "==", round(float(rhs), 10))

ua, ub = a / np.linalg.norm(a), b / np.linalg.norm(b)
cos = float(np.dot(ua, ub))
print("unit vectors    :", round(float(np.linalg.norm(ua - ub) ** 2), 10),
      "==", round(2 - 2 * cos, 10))
print("-> smaller euclidean distance == larger cosine, so rankings match exactly")
```

### Picking the right tool

| You want to know | Use | Why |
|---|---|---|
| How big is this vector? | **norm** | one vector, one number |
| How far apart are these two? | **distance** | magnitude of the gap |
| How aligned are these two, regardless of size? | **cosine similarity** | scale-invariant |
| Raw score of a linear model | **dot product** | alignment and magnitude together |
| How much of $a$ lies along $b$? | **projection** | returns a vector |
| Documents of different lengths | **cosine** | length should not decide topic |
| Features on different scales | **scale first, then distance** | or one feature dominates |

---

## 9. Everything in one script

```python
import numpy as np

a = np.array([2, 3])
b = np.array([4, 5])

print("a =", a, "  b =", b, "\n")

print("--- operations ---")
print("addition      ", a + b)
print("subtraction   ", a - b)
print("scalar x3     ", 3 * a)
print("elementwise   ", a * b)

print("\n--- dot product ---")
print("a . b         ", np.dot(a, b))

print("\n--- norms of a ---")
print("L1            ", np.linalg.norm(a, ord=1))
print("L2            ", round(float(np.linalg.norm(a)), 4))
print("L-infinity    ", np.linalg.norm(a, ord=np.inf))

print("\n--- distances a to b ---")
print("Euclidean     ", round(float(np.linalg.norm(a - b)), 4))
print("Manhattan     ", np.sum(np.abs(a - b)))
print("Chebyshev     ", np.max(np.abs(a - b)))

print("\n--- projection of a onto b ---")
print("vector        ", (np.dot(a, b) / np.dot(b, b)) * b)
print("scalar        ", round(float(np.dot(a, b) / np.linalg.norm(b)), 4))

print("\n--- cosine similarity ---")
cos = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
print("cos(a, b)     ", round(float(cos), 4))
print("angle (deg)   ", round(float(np.degrees(np.arccos(cos))), 2))
```

Change `a` and `b` and re-run. Try $b = -a$, then $b \perp a$, then $b = 10a$ — watch which numbers move and which refuse to.

---

## 10. Where each one shows up in AI

| Concept | Application |
|---|---|
| Vector addition | combining representations, residual connections |
| Vector subtraction | errors, gradients, analogy arithmetic (`king - man + woman`) |
| Scalar multiplication | learning-rate scaling, gradient steps |
| Elementwise product | LSTM/GRU gates, attention masks, dropout |
| **Dot product** | **every linear layer and neuron** |
| L1 norm | lasso regularization, sparsity |
| L2 norm | ridge, weight decay, gradient clipping |
| Euclidean distance | KNN, K-Means, DBSCAN |
| Manhattan distance | grid problems, some high-dimensional settings |
| Projection | PCA, dimensionality reduction, least squares |
| **Cosine similarity** | **embeddings, semantic search, RAG, recommenders** |

### A neuron

$$z = w \cdot x + b \qquad y = f(z)$$

A dot product, a bias, an activation. That is the entire unit — stack thousands and you have a network.

### RAG, as vector operations

| Step | Operation |
|---|---|
| Embed the query | text → vector |
| Compare to stored docs | **cosine similarity** |
| Rank and take top-k | sort |
| Build the prompt | concatenate |
| Generate | LLM |

---

## 11. Knowledge check

1. $[1,2,3] \cdot [4,5,6] = ?$
2. Two vectors have dot product $0$. What is the angle between them?
3. $\lVert [5,-12] \rVert_2 = ?$
4. $\lVert [5,-12] \rVert_1$ and $\lVert [5,-12] \rVert_\infty = ?$
5. Euclidean distance between $[1,1]$ and $[4,5]$?
6. Cosine similarity of $[3,0]$ and $[7,0]$?
7. Does `a * b` in NumPy give the dot product?
8. Which $p$ in Minkowski gives Manhattan distance?
9. Why normalise features before KNN?
10. Projection of $[5,2]$ onto $[1,0]$?
11. If $a \cdot a = 49$, what is $\lVert a \rVert$?
12. Why does L1 regularization produce exact zeros while L2 does not?
13. Cosine distance between two vectors whose cosine similarity is $0.8$?
14. Two unit vectors have $\lVert a - b \rVert^2 = 0.5$. What is their cosine similarity?
15. Your embeddings are already normalised. Which is cheaper — cosine similarity or a dot product, and why?
16. What breaks if you compute cosine similarity against an all-zero embedding?
17. Why does nearest-neighbour search get unreliable at 1000 dimensions?

> [!success]- Answers
> 1. $4+10+18 = $ **32**
> 2. **$90°$** — orthogonal
> 3. $\sqrt{25+144} = \sqrt{169} = $ **13**
> 4. L1 $= 5+12 = $ **17**; L∞ $= $ **12**
> 5. $\sqrt{9+16} = $ **5**
> 6. **$1.0$** — same direction; the different lengths are exactly what cosine throws away
> 7. **No** — that is elementwise and returns a vector. Use `np.dot(a,b)` or `a @ b`
> 8. **$p=1$** ($p=2$ gives Euclidean)
> 9. Otherwise a large-scale feature (salary) dominates the distance and small-scale ones (age) are ignored
> 10. $\frac{5}{1}[1,0] = $ **$[5,0]$** — projecting onto the x-axis just keeps the x-component
> 11. **$7$** — since $a \cdot a = \lVert a \rVert^2$
> 12. The **L1 unit ball is a diamond whose corners sit on the axes**, and a point on an axis has other coordinates exactly zero; loss contours tend to touch at a corner. The L2 ball is a circle with no corners, so contact happens anywhere and weights only shrink
> 13. $1 - 0.8 = $ **$0.2$**
> 14. From $\lVert a-b \rVert^2 = 2 - 2\cos$: $\cos = (2 - 0.5)/2 = $ **$0.75$**
> 15. **The dot product** — identical result, but it skips two norm computations (each an $O(n)$ pass plus a square root) per comparison. Over millions of rows that is the whole cost difference
> 16. The denominator $\lVert a \rVert \lVert b \rVert$ becomes $0$ → division by zero → `nan`, which then silently propagates. Guard with an explicit zero check
> 17. **Curse of dimensionality** — distances concentrate, so the nearest and farthest neighbours end up almost equidistant and "nearest" loses meaning

---

## Quick recall

| Term | One line |
|---|---|
| Dot product | multiply pairwise, add up → one number |
| $a\cdot b = 0$ | perpendicular |
| Norm | length of **one** vector |
| L1 / L2 / L∞ | sum of \|parts\| / straight line / largest part |
| Distance | $\lVert a-b \rVert$ — the norm of the difference |
| Projection | the shadow of $a$ on $b$; splits $a$ into ∥ and ⊥ |
| Cosine similarity | dot product with magnitude divided out = $\cos\theta$ |
| Range of cosine | $[-1, +1]$ |
| Unit vectors | cosine similarity and dot product coincide |
