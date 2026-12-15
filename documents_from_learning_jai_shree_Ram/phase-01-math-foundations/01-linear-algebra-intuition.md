# Phase 1 · Lesson 01 — Linear Algebra Intuition

**Repo lesson:** `phases/01-math-foundations/01-linear-algebra-intuition/`
**Code:** `code/vectors.py` (pure Python, no NumPy)
**Status:** in progress. Post-quiz 3/3 covers only independence, rank, and LoRA. Still to cover in depth: basis, projection, Gram-Schmidt, matrices as transformations, code walkthrough, NumPy/PyTorch, exercises.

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

### How to calculate rank (the "cross out repeats" method)

Treat each row as a vector. Go down the rows one by one and ask: **"Can this row be built from the rows I already kept?"**
- Yes → cross it out (it is redundant).
- No → keep it.

**Rank = number of rows you kept.**

Worked example: `[[1, 1], [2, 2], [1, 0]]`

| Row | Question | Decision |
|-----|----------|----------|
| `[1, 1]` | First non-zero row | keep (count = 1) |
| `[2, 2]` | Is it a multiple of `[1, 1]`? Yes, `2 × [1, 1]` | cross out |
| `[1, 0]` | Is it a multiple of `[1, 1]`? No (`[1, 0]` has a 0 where `[1, 1]` has a 1) | keep (count = 2) |

**Rank = 2.**

### Same idea as arithmetic: subtract multiples (row elimination)

Make redundant rows turn into `[0, 0]` by subtracting multiples of earlier rows:

```
R1 = [1, 1]
R2 = [2, 2]   →  R2 − 2×R1 = [0, 0]      (all zeros → redundant)
R3 = [1, 0]   →  R3 −   R1 = [0, −1]     (not zeros → new information)

Rows left:  [1, 1], [0, 0], [0, −1]
Non-zero rows = 2  →  rank = 2
```

**Rank = count of non-zero rows after the subtraction.** I checked this with NumPy: `np.linalg.matrix_rank` gives 2.

### Two handy shortcuts

- **Upper limit:** rank is at most `min(rows, columns)`. A 3×2 matrix can never have rank above 2, because in 2D you cannot have 3 independent vectors.
- **Zero row** → always redundant. A zero row adds nothing.

### Why ML cares

- **Redundant features:** if one column is a copy or multiple of another, the data really has fewer dimensions than it seems (rank is lower than the column count).
- **LoRA (Phase 11):** fine-tuning a 1000×1000 weight matrix would change 1,000,000 numbers. LoRA instead learns two thin matrices (1000×8 and 8×1000), which is `8,000 + 8,000 = 16,000` numbers. Their product has rank at most 8. That is about 62× fewer numbers to train.

---

## 5c. Basis — the complete explanation

### 5c.1 The three ideas you need first

| Idea | Meaning | Example |
|------|---------|---------|
| **Combination** | Scale each vector by a number, then add: `c1·v1 + c2·v2` | `2·[1,0] + 3·[0,1] = [2,3]` |
| **Span** | The set of **all** points you can reach with combinations | `[1,2]` alone spans a line; `[1,0]` and `[0,1]` together span the whole plane |
| **Independent** | No vector is a combination of the others (nothing redundant) | `[1,0]`, `[0,1]` yes. `[1,2]`, `[2,4]` no. |

### 5c.2 Definition

> A **basis** of a space is a set of vectors that is **independent** and **spans** the space.

Each condition does one job:

| Condition | Job | If it fails |
|-----------|-----|-------------|
| **Spans** | Every point can be reached (a recipe exists). | Some points are unreachable. |
| **Independent** | Every point has exactly **one** recipe. | A point has many recipes, so the coordinates are ambiguous. |

**Why independence gives exactly one recipe.** Suppose one point has two recipes:

```
x = c1·v1 + c2·v2 = d1·v1 + d2·v2
subtract:   (c1 − d1)·v1 + (c2 − d2)·v2 = 0
```

If `v1`, `v2` are independent, the only way a combination equals zero is when all the coefficients are zero. So `c1 = d1` and `c2 = d2`: the two recipes are the same recipe.

**Dimension.** Every basis of a space has the same number of vectors, and that number is the dimension. 2D always needs exactly 2 vectors, and 3D exactly 3.

### 5c.3 Coordinates are just the recipe

The numbers you write in `[3, 4]` are the amounts of the standard basis vectors:

```
e1 = [1, 0]     e2 = [0, 1]
[3, 4] = 3·e1 + 4·e2        coordinates (3, 4)
```

The standard basis is the one we use without noticing. A different basis gives the **same point** but different coordinates.

### 5c.4 The same point in a different basis

Take `a = [1, 1]` and `b = [1, -1]`. Find `c1, c2` so that `c1·a + c2·b = [3, 4]`. Write it per position:

```
position 1:   c1·1 + c2·1    = 3     →   c1 + c2 = 3
position 2:   c1·1 + c2·(-1) = 4     →   c1 − c2 = 4

add the two equations:        2·c1 = 7   →   c1 = 3.5
put back into c1 + c2 = 3:    c2 = 3 − 3.5 = −0.5
```

Check: `3.5·[1,1] + (−0.5)·[1,−1] = [3.5 − 0.5, 3.5 + 0.5] = [3, 4]` ✓

![The same point [3, 4] described in two different bases](figures/basis-coordinates.svg)

**Figure 1.4. The point `[3, 4]` does not change; only the recipe changes with the basis.** Left: 3 of `e1` plus 4 of `e2`. Right: 3.5 of `a` plus −0.5 of `b`. Source: this section.

### 5c.5 The same thing in matrix form

Put the basis vectors in the **columns** of a matrix `B`:

```
B = [[1,  1],        column 1 = a = [1, 1]
     [1, -1]]        column 2 = b = [1, -1]
```

Key fact: **a matrix times a vector is a combination of the matrix's columns.**

```
B @ [c1, c2] = c1·(column 1) + c2·(column 2)

B @ [3.5, -0.5] = [1·3.5 + 1·(-0.5),  1·3.5 + (-1)·(-0.5)] = [3, 4]  ✓
```

So "find the coordinates of `x`" means "solve `B c = x`", which gives `c = B⁻¹ x`. For a 2×2 matrix `[[p, q], [r, s]]`:

```
det = p·s − q·r              inverse = (1/det) · [[ s, −q], [−r,  p]]

B: det = (1)(−1) − (1)(1) = −2
B⁻¹ = (−1/2) · [[−1, −1], [−1, 1]] = [[0.5, 0.5], [0.5, −0.5]]

c = B⁻¹ @ [3, 4] = [0.5·3 + 0.5·4,  0.5·3 − 0.5·4] = [3.5, −0.5]  ✓
```

NumPy agrees: `np.linalg.solve(B, [3, 4])` gives `[3.5, -0.5]`.

This matrix-times-vector idea is exactly what Lesson 2 builds on, and it is why a neural network layer (`W @ x`) can be read as "mix the columns of `W`".

### 5c.6 When a set is NOT a basis (three failure cases)

| Set (in 2D) | Spans the plane? | Independent? | Basis? | What goes wrong |
|-------------|------------------|--------------|--------|-----------------|
| `[1,0]`, `[0,1]` | yes | yes | **yes** | |
| `[1,1]`, `[1,-1]` | yes | yes | **yes** | |
| `[1,2]`, `[2,4]` | no | no | **no** | Everything is a multiple of `[1,2]`, so it spans only a line. |
| `[1,2]` alone | no | yes | **no** | Too few vectors. One vector spans only a line. |
| `[1,0]`, `[0,1]`, `[3,2]` | yes | no | **no** | Too many. Recipes are not unique. |

**Proof that `[1,2]`, `[2,4]` cannot reach `[1, 0]`:**

```
c1·[1,2] + c2·[2,4] = [1, 0]
position 1:   c1 + 2·c2   = 1
position 2:   2·c1 + 4·c2 = 0   →  divide by 2:  c1 + 2·c2 = 0

c1 + 2·c2 would have to equal both 1 and 0. Impossible.  →  [1, 0] is unreachable.
```

**Non-unique recipes with too many vectors** (all give `[3, 2]`):

```
3·[1,0] + 2·[0,1] + 0·[3,2]      = [3, 2]
0·[1,0] + 0·[0,1] + 1·[3,2]      = [3, 2]
1.5·[1,0] + 1·[0,1] + 0.5·[3,2]  = [3, 2]
```

### 5c.7 A quick test: is it a basis?

For `n` vectors in `n`-dimensional space, put them in the columns of a square matrix `M`. These statements are all equivalent:

```
the vectors form a basis
⟺  they are independent
⟺  rank(M) = n
⟺  det(M) ≠ 0
⟺  M has an inverse
```

| Columns | Matrix | det | Basis? |
|---------|--------|-----|--------|
| `[1,1]`, `[1,-1]` | `[[1,1],[1,-1]]` | −2 | yes |
| `[1,2]`, `[2,4]` | `[[1,2],[2,4]]` | 1·4 − 2·2 = **0** | no |
| `[1,1]`, `[1,2]` | `[[1,1],[1,2]]` | 1·2 − 1·1 = 1 | yes |
| `[1,0,0]`, `[0,1,0]`, `[2,1,0]` | 3×3 | 0 (rank 2) | no in 3D |

Rank, determinant, and inverse are three views of one fact: **do the columns cover all directions without repeating?**

### 5c.8 Rank in terms of a basis

Rank = the dimension of the space the columns can reach = the number of vectors in a basis of that space. `[[1,2],[2,4]]` has rank 1 because the columns span only a line, and one vector `[1,2]` is a basis for that line.

### 5c.9 Special bonus: a basis made of perpendicular vectors is easy

`a = [1,1]` and `b = [1,-1]` are perpendicular: `a · b = 1·1 + 1·(−1) = 0`. For a perpendicular basis, you do not need to solve equations. Each coordinate is a projection:

```
c1 = (x · a) / (a · a) = (3·1 + 4·1) / 2        = 7/2  = 3.5   ✓
c2 = (x · b) / (b · b) = (3·1 + 4·(−1)) / 2     = −1/2 = −0.5  ✓
```

This previews **projection** (next topic) and **Gram-Schmidt**, which turns any basis into a perpendicular one so the coordinates are easy.

### 5c.10 Why AI cares about basis

- **Embeddings:** a 768-number embedding is a set of coordinates in some basis. A neural-network layer changes the basis (and more), which changes how the same information is described.
- **PCA (Phase 2):** pick a new basis whose directions line up with where the data varies most, then keep only the first few coordinates.
- **Features:** a set of dependent features is a set that is not a basis. The model has infinitely many weight settings that fit equally well.
- **Rank and LoRA:** rank counts the dimensions of the basis you actually need.

### 5c.11 Practice and answers

1. Are `[1,1]`, `[1,2]` a basis for 2D? Find the coordinates of `[3,4]`.
2. Are `[1,2]`, `[2,4]` a basis for 2D?
3. Are `[1,0,0]`, `[0,1,0]`, `[2,1,0]` a basis for 3D?

Answers:
1. **Yes.** det = 1·2 − 1·1 = 1 ≠ 0. Solve `c1 + c2 = 3` and `c1 + 2·c2 = 4`: subtract to get `c2 = 1`, so `c1 = 2`. Coordinates **(2, 1)**: `2·[1,1] + 1·[1,2] = [3,4]` ✓
2. **No.** det = 0, since the second vector is 2× the first. They span only a line.
3. **No.** `[2,1,0] = 2·[1,0,0] + [0,1,0]`, so the rank is 2, not 3. They stay in the flat xy-plane and can never reach `[0,0,1]`.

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
- [x] Walk through the `dot` method line by line in `vectors.py` (section 5a).
- [x] Post-quiz from `quiz.json`: **3/3** (full questions and explanations in section 10).

## 10. Quiz: questions, answers, and explanations

The lesson's `quiz.json` has 5 questions: 2 "pre" (before the lesson) and 3 "post" (after). The learner answered the 3 post questions and scored **3/3**. The 2 pre questions were not asked, so they are listed here for revision.

### Post-quiz (asked, learner scored 3/3)

**Q1. Three vectors `v1 = [1,0,0]`, `v2 = [0,1,0]`, `v3 = [2,1,0]`. Are they linearly independent?**

- A) Yes, because there are three vectors in 3D space
- **B) No, because `v3 = 2*v1 + v2`, so `v3` is a linear combination of the others** ← correct (learner: B)
- C) Yes, because none of the vectors are identical
- D) No, because they all have a zero component

Why B is right:
- `2×[1,0,0] + 1×[0,1,0] = [2,1,0]`, so `v3` can be built from `v1` and `v2`. It adds no new direction.
- All three vectors have `z = 0`, so they lie in the flat xy-plane and can never reach `[0,0,1]`. They span only a 2D plane, so the rank is 2, not 3.
- Why the others are wrong:
  - A: the number of vectors does not decide independence. What matters is whether each one adds a new direction.
  - C: "not identical" is far too weak. `[1,2]` and `[2,4]` are different but still dependent.
  - D: a zero component does not make vectors dependent. `[1,0]` and `[0,1]` each contain a 0 and are independent.
- Checked with NumPy: the matrix of these three rows has rank 2.

**Q2. What does the rank of a matrix tell you in machine learning?**

- **A) The number of linearly independent columns, indicating how many dimensions of useful information it contains** ← correct (learner: A)
- B) The maximum value in the matrix
- C) How fast the matrix can be multiplied
- D) The number of non-zero entries in the matrix

Why A is right:
- Rank counts the independent directions, which is the real, non-repeated information in the matrix. (Independent rows and independent columns always give the same count.)
- In ML, a **rank-deficient** feature matrix (rank lower than the number of columns) means redundant features. This leads to infinitely many weight solutions and the need for **regularization**.
- Why the others are wrong: B and D are about the values and the count of entries, not about how they relate. `[[1,2],[2,4]]` has 4 non-zero entries but rank 1. C confuses rank with speed.

**Q3. How does LoRA (Low-Rank Adaptation) use linear algebra to fine-tune large language models efficiently?**

- **A) It decomposes weight updates into two small low-rank matrices instead of updating the full weight matrix** ← correct (learner: A)
- B) It removes unused rows from weight matrices to shrink the model
- C) It freezes the embedding layer and only trains the output head
- D) It converts all weights from float32 to int8

Why A is right:
- LoRA assumes the *change* to a big weight matrix is low-rank (it lives in a small subspace). So it writes the update as the product of two thin matrices.
- Lesson example: a `4096×4096` update becomes `4096×16` times `16×4096` (rank 16). Trainable numbers drop from `16,777,216` (about 16M) to `131,072` (about 131K), roughly **128× fewer**.
- Our smaller example from section 5b: `1000×1000` = 1,000,000 numbers versus `1000×8 + 8×1000` = 16,000.
- Why the others are wrong: B is pruning. C is partial freezing, a different method. D is quantization, which shrinks the *precision* of numbers and does not reduce how many are trained.

### Pre-quiz (not asked; for revision)

**P1. What does the dot product of two vectors measure?**

- A) The number of dimensions the vectors share
- **B) How similar or aligned the two vectors are** ← correct
- C) The distance between the two vectors
- D) The angle between the vectors in degrees

Why B is right: positive means the same general direction (similar), zero means perpendicular (unrelated), negative means opposite (dissimilar). This is the basis of similarity search in AI (see sections 3 and 4).
- Why the others are wrong: the dot product is one number, not a count (A), not a distance (C), and not an angle in degrees (D). The angle comes from `cos θ = (a · b) / (|a||b|)`, which needs the lengths and `arccos`.

**P2. In AI, what does "embedding" refer to?**

- A) The process of converting code to machine instructions
- B) A technique for compressing model weights
- C) Inserting one model inside another
- **D) A vector representation that captures the meaning of something (word, image, user)** ← correct

Why D is right: an embedding maps things like words, images, or users to vectors in a high-dimensional space, where similar items are close together. It is the bridge between real-world concepts and the vector maths from this lesson.
- This also finishes the thought from section 8a: "same direction" means "similar meaning" only *when the vectors are embeddings*.

### Practice results (not from the quiz file)

| Matrix | Rank | Why |
|--------|------|-----|
| `[[1,2],[2,4]]` | 1 | row 2 = 2 × row 1 |
| `[[1,1],[2,2],[1,0]]` | 2 | row 2 = 2 × row 1; `[1,0]` is new |
| `[[1,2],[3,6],[0,0]]` | 1 | row 2 = 3 × row 1; zero row adds nothing |
