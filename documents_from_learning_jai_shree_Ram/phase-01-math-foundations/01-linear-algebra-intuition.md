# Phase 1 · Lesson 01 — Linear Algebra Intuition

**Repo lesson:** `phases/01-math-foundations/01-linear-algebra-intuition/`
**Code:** `code/vectors.py` (pure Python, no NumPy)
**Status:** teaching in progress. Post-quiz not yet asked.

---

## 1. Why this matters

Every AI model stores its data as lists of numbers (vectors) and changes them with grids of numbers (matrices). A sentence embedding, an image's pixels, or a patient's lab values are all vectors. A neural network layer is a matrix multiplied by a vector.

---

## 2. A vector is a list of numbers and an arrow

`a = [1, 2, 3]` means: start at the origin (0, 0, 0), move 1 step along x, 2 along y, 3 along z.

| Component | Meaning |
|-----------|---------|
| `1` | x-coordinate (right) |
| `2` | y-coordinate (up) |
| `3` | z-coordinate (out of the page) |

In 2D the same idea is easier to draw. The figure below shows `a = (4, 2)` and `b = (1, 3)`, both starting at the origin.

![Two vectors from the origin with the angle between them](figures/dot-product-angle.svg)

**How to read it**
- Each arrow starts at (0, 0) and ends at its coordinates.
- Length of an arrow = its magnitude, `|a| = √(4² + 2²) = √20 ≈ 4.47`.
- The angle θ is measured between the two arrows.

### Example: `v = Vector([3, 4])`

In this lesson's custom `Vector` class, `Vector([3, 4])` stores the two components in `v.components` and sets `v.dim` to `2`. It represents a 2D vector with x-component 3 and y-component 4. The arrow starts at `(0, 0)` and ends at `(3, 4)`.

![Vector v from the origin to the point (3, 4), with its components, length, angle, and normalized direction](figures/vector-3-4.svg)

**Figure 1.2. `Vector([3, 4])` is a two-dimensional arrow from the origin to `(3, 4)`.** Read the arrow from the origin to its endpoint; the dashed guides show its x- and y-components. Source: `code/vectors.py`, `Vector.__init__` and `Vector.magnitude`.

Figure colors: blue = vector; amber = x-component guide; violet = y-component guide; green = angle.

| Property | Calculation | Result |
|----------|-------------|--------|
| Coordinates | x = 3, y = 4 | endpoint `(3, 4)` |
| Dimension | number of components | `v.dim = 2` |
| Magnitude | `√(3² + 4²) = √(9 + 16)` | `5` |
| Direction from positive x-axis | `atan2(4, 3)` | about `53.13°`, or `0.927` radians |
| Unit vector | `v / |v| = [3/5, 4/5]` | `[0.6, 0.8]` |

The unit vector keeps the direction but has length 1: `√(0.6² + 0.8²) = 1`. The angle is measured counterclockwise from the positive x-axis.

The expression `Vector([3, 4])` here is the constructor for this course's custom class; other Python libraries can use different vector APIs.

---

## 3. Dot product: multiply matching positions, then add

For `a = [1, 2, 3]` and `b = [4, 5, 6]`:

```
a · b = (1×4) + (2×5) + (3×6)
      =   4   +  10   +  18
      = 32
```

**Prediction check:** you guessed **32**, and you said "over 20". Both are correct. A useful sanity check: every term is positive, and the largest term is 18, so the total must be bigger than 18.

Your first prediction was correct: `a · b = 32`, which is over 20. The geometric reason is explained in the section "Why a big dot product means same direction" below.

---

## 4. The geometric meaning: a · b = |a| |b| cos θ

The dot product is also:

```
a · b = |a| × |b| × cos θ
```

where θ is the angle between the arrows. This connects a number (the sum) with a picture (the angle).

For our 2D example:

| Quantity | Value |
|----------|-------|
| a · b (algebra) | 4×1 + 2×3 = **10** |
| \|a\| \|b\| | √20 × √10 = √200 ≈ **14.14** |
| cos θ = 10 / 14.14 | ≈ **0.707** |
| θ | arccos(0.707) = **45°** |

Check: both formulas give the same answer, so the geometric picture and the sum agree.

### What cos θ tells you

```
 cos θ      θ       arrows point...         dot product sign
 ------     -----   ---------------------   ----------------
   1         0°     same direction           positive, biggest
  0.707     45°     roughly together         positive, large
   0       90°     perpendicular (at right angles)   zero
  -0.707   135°     roughly opposite         negative
  -1       180°     exactly opposite         negative, most negative
```

**Key rules to remember**
- Same direction → dot product is positive; its value also scales with the vectors' lengths.
- Perpendicular → dot product is exactly 0.
- Opposite → dot product is negative.

### Dividing by the lengths gives cosine similarity

`cos θ = (a · b) / (|a| |b|)` depends only on the angle, not on the length. The code in `vectors.py` prints this as `cosine_similarity(a, b) = 0.9746` for the question's `a` and `b`.

Why 0.9746 and not 1? The angle is about 12.9°, so the vectors are close, but not the same direction.

---

## 5. Other operations from the lesson (with the real output)

| Operation | Example from `vectors.py` | What it means |
|-----------|---------------------------|---------------|
| Add / subtract | `a + b = [5, 7, 9]` | Place arrows tip to tail. |
| Scale | `a × 3 = [3, 6, 9]` | Same direction, 3× longer. |
| Normalize | `â = a / \|a\|` (length 1) | Keep direction, drop length. |
| Projection | project `[3, 4]` onto `[1, 0]` → `[3, 0]` | Shadow of one vector on another. Residual `[0, 4]` is perpendicular, and its dot product with `[1, 0]` is 0. |
| Linear independence | `{e1, e2, 2·e1 + e2}` is **not** independent | The third vector adds no new direction. |
| Gram-Schmidt | Turns any set into perpendicular unit vectors | Used to build clean coordinate systems. |
| Rank | `[[1,2],[2,4]]` has rank 1 | The second row is a multiple of the first, so the matrix flattens space onto one line. |
| Matrix × vector | 3D input → 2D output | This is one neural-network layer with no bias or activation. |

---

## 5a. Walkthrough of `Vector.dot` (and how it differs from `+`)

```python
def dot(self, other):
    return sum(a * b for a, b in zip(self.components, other.components))
```

1. `zip(...)` pairs matching positions: `[1, 2, 3]` and `[4, 5, 6]` become `(1, 4), (2, 5), (3, 6)`.
2. `a * b` multiplies each pair, giving `4, 10, 18`.
3. `sum(...)` adds them, giving **32** (one number).

Practice (learner): `[2, 3] · [4, 5]` is `2×4 + 3×5 = 8 + 15 = 23`.

| Operation | Code | `[2, 3]` and `[4, 5]` | Result type |
|-----------|------|------------------------|-------------|
| Add | `a + b` (`__add__`) | `[2+4, 3+5] = [6, 8]` | a vector |
| Dot product | `a.dot(b)` | `2×4 + 3×5 = 23` | one number (scalar) |

Learner's first answer mixed these up (said "sum is [6, 8]"). Rule: **add keeps the shape, dot collapses to a single number.**

---

## 5b. Independence, dependence, and rank — in plain words

**Think of a vector as a move.** `[1, 2]` means "go 1 right, 2 up". A **combination** of vectors means: repeat each move some number of times, then add the results.

```
c1 × v1 + c2 × v2        (c1, c2 are plain numbers: how many times to use each move)
```

The set of all places you can reach this way is called the **span**.

### Independent: every vector gives you a new direction

`a = [2, 1]` and `b = [1, 2]` point different ways. Neither is a multiple of the other, so together they can reach **every point in the plane**. Each one is needed.

### Dependent: some vector is redundant

`u = [1, 2]` and `w = [2, 4]`. Since `w = 2u`, using `w` is the same as using `u` twice. Everything you can reach is `c × [1, 2]`, which is just **one line**. `w` added nothing new.

![Dependent vectors fill a line, independent vectors fill a plane](figures/independence-rank.svg)

**Figure 1.3. Dependent vectors stay on one line, while independent vectors can reach the whole plane.** Left: `w = 2u`, so they share a line (rank 1). Right: `a` and `b` point in different directions (rank 2). Source: lesson note, section 5b.

### The test: can a non-zero combination give zero?

Vectors are **dependent** if you can pick numbers, not all zero, that give `[0, 0]`:

```
2 × [1, 2]  −  1 × [2, 4]  =  [2, 4] − [2, 4]  =  [0, 0]     coefficients 2 and −1 (not zero)  →  dependent
```

Vectors are **independent** if the only way to get `[0, 0]` is to use all zeros:

```
c1 × [2, 1] + c2 × [1, 2] = [0, 0]   →   only c1 = 0 and c2 = 0 works   →   independent
```

A three-vector example in 2D: `[1, 0]`, `[0, 1]`, `[3, 2]` are **dependent**, because `3×[1, 0] + 2×[0, 1] − 1×[3, 2] = [0, 0]`.

**Rule of thumb:** in 2D, at most 2 vectors can be independent; in 3D, at most 3. A third vector in 2D always has nowhere new to point.

### Rank: how many independent rows a matrix really has

Rank = number of independent rows (it equals the number of independent columns).

| Matrix | What happens | Rank |
|--------|--------------|------|
| `[[1, 0], [0, 1]]` | two different directions | **2** |
| `[[1, 2], [2, 4]]` | row 2 = 2 × row 1 (redundant) | **1** |
| `[[1, 2, 3], [2, 4, 6], [1, 0, 1]]` | row 2 = 2 × row 1; row 3 is new | **2** |

Rank = how much **real, non-repeated information** the matrix holds.

### Why ML cares

- **Redundant features:** if one column is a copy or multiple of another, the data really has fewer dimensions than it seems (rank is lower than the column count).
- **LoRA (Phase 11):** fine-tuning a 1000×1000 weight matrix would change 1,000,000 numbers. LoRA instead learns two thin matrices (1000×8 and 8×1000), which is `8,000 + 8,000 = 16,000` numbers. Their product has rank at most 8. That is about 62× fewer numbers to train.

---

## 6. Build it from scratch vs. production library

- **From scratch (`vectors.py`):** `dot` is `sum(a*b for a, b in zip(...))`. Every step is visible.
- **Production (NumPy):** `np.dot(a, b)` or `a @ b`. Same result, and much faster on large arrays.

Ask yourself: what does NumPy do for you that the scratch version makes you write by hand? (Answer: speed, plus shape checks and broadcasting.)

---

## 7. Where this shows up later in the course

| Idea | Where it appears |
|------|------------------|
| Dot product / cosine similarity | Embedding search and RAG (Phase 11) |
| Matrix × vector | Every neural-network layer (Phase 3) |
| Projection, orthogonality | PCA, dimensionality reduction (Phase 2) |
| Rank, low-rank structure | LoRA fine-tuning (Phase 11) |
| Q · K dot products | Attention in Transformers (Phase 7) |
| Medical imaging | An MRI slice is a matrix of pixel values. Model layers transform it with the same operations above. |

---

## 8. Key terms

- **Vector:** ordered list of numbers; also a direction and length.
- **Dimension:** number of components.
- **Magnitude / norm `|a|`:** length of the arrow.
- **Dot product `a · b`:** sum of products of matching components.
- **Cosine similarity:** dot product divided by both lengths.
- **Orthogonal:** dot product = 0 (perpendicular).
- **Projection:** the part of one vector that lies along another.
- **Linearly independent:** no vector can be built from the others.
- **Rank:** number of independent rows (or columns) of a matrix.

---

## 8a. Why a big dot product means "same direction"

Learner's first answer: "both vectors are moving in the same direction means same meaning" (partly right).

Corrected explanation:

- **Exactly the same direction:** one vector is a positive multiple of the other, so their dot product is positive (unless one is the zero vector).
- **Opposite directions:** their dot product is negative.
- **Perpendicular:** the dot product is exactly 0.
- **General rule:** `a · b = |a| |b| cos θ`. The cosine of the angle determines the sign: positive for angles below 90°, zero at 90°, and negative above 90°.
- **"Same meaning":** that comes later, with embeddings. Here, "same direction" is just the geometry.

Worked check: `[1, 2] · [1, -2] = 1×1 + 2×(-2) = -3`. The angle is greater than 90°, so the dot product is negative even though the first components have matching signs.

## 9. Open items

- [x] Reasoning for the prediction. Learner's answer: "both vectors are moving in the same direction means same meaning" (partly right). Corrected: same direction means every `aᵢ × bᵢ` is positive, so the products add up. Opposite directions make the sum negative, and perpendicular vectors cancel to 0.
- [ ] Walk through the `dot` method line by line in `vectors.py`.
- [ ] Post-quiz from `quiz.json`, and log the score in `LEARNING.md`.
