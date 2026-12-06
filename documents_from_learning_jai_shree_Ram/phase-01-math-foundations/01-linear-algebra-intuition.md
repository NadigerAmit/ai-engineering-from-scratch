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

---

## 3. Dot product: multiply matching positions, then add

For `a = [1, 2, 3]` and `b = [4, 5, 6]`:

```
a · b = (1×4) + (2×5) + (3×6)
      =   4   +  10   +  18
      = 32
```

**Prediction check:** you guessed **32**, and you said "over 20". Both are correct. A useful sanity check: every term is positive, and the largest term is 18, so the total must be bigger than 18.

Your reasoning sentence is still open. Ask yourself: why would numbers that point the same way give a big total?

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
- Same direction → dot product is large and positive.
- Perpendicular → dot product is exactly 0. This is how you test "unrelated" in linear algebra.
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

- **Same direction:** every position has the same sign, so every product `aᵢ × bᵢ` is positive, and they add up to a big total.
- **Opposite directions:** the signs flip, so the total is negative.
- **Perpendicular:** the mixed signs cancel to exactly 0.
- **"Same meaning":** that comes later, with embeddings. Here, "same direction" is just the geometry.

Worked check: `a = [1, 2]`, `c = [1, -2]` gives `1×1 + 2×(-2) = -3`. The signs differ, so the total is negative.

## 9. Open items

- [x] Reasoning for the prediction. Learner's answer: "both vectors are moving in the same direction means same meaning" (partly right). Corrected: same direction means every `aᵢ × bᵢ` is positive, so the products add up. Opposite directions make the sum negative, and perpendicular vectors cancel to 0.
- [ ] Walk through the `dot` method line by line in `vectors.py`.
- [ ] Post-quiz from `quiz.json`, and log the score in `LEARNING.md`.
