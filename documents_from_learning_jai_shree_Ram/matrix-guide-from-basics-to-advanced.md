# Matrix Guide for AI and ML: From Basics to Advanced

*A step-by-step guide for software engineers who want to learn, or refresh, the matrix mathematics behind AI and machine learning.*

*This guide contains, and reorganises, the earlier document "Understanding Determinants (`det`) in Linear Algebra and Artificial Intelligence". Every section of that document is still here, now placed where a learner needs it.*

**Audience:** Software engineers learning AI and machine learning  
**Purpose:** Team technical learning and knowledge sharing  
**Prerequisites:** Basic mathematics and Python programming

## Start Here: How to Use This Guide

### The learning path

The guide moves from the simplest ideas to the most advanced, in five parts. Do them in order the first time.

| Part | Sections | After this part you can... | Suggested pace |
|---|---|---|---|
| **1. Foundations** | 1–10 | Read shapes and symbols; add, scale, and take dot products of vectors; multiply matrices; see a matrix as a transformation | Weeks 1–2 |
| **2. The Core** | 11–30 | Compute and interpret determinants; solve linear systems; explain rank, inverses, projections, least squares | Weeks 3–4 |
| **3. Advanced** | 31–39 | Use eigenvalues, covariance, SVD, PCA, and gradients | Weeks 5–7 |
| **4. Applications** | 40–50 | See the maths inside neural networks, attention, LoRA, graphs, Gaussians, and flows | Week 8 onward |
| **5. Practice and Reference** | 51–63 | Avoid numerical traps, debug shapes, look things up | Reference |

### How to study each section

1. **Read the "In plain words" box** at the top of a section. It gives the idea in one or two sentences.
2. **Look at the picture** (if there is one) before reading the formulas.
3. **Work one small example by hand** (a 2 × 2 matrix is enough).
4. **Run the code** and change the numbers. Break it on purpose (for example make a matrix singular) and watch what happens.
5. **Do the checkpoint** at the end of each part before moving on.

### If you meet a word you do not know

Early sections sometimes *preview* a later idea (for example the word "determinant" appears before its own section). Each preview says where the idea is explained. Do not stop to master it. The glossary is Section 61.

### Symbols you will meet

| Symbol | Say it as | Meaning |
|---|---|---|
| $x,\ v,\ a$ | "x", "v", "a" | Usually a vector (a list of numbers) |
| $A,\ W,\ X$ | "capital A", ... | Usually a matrix (a table of numbers) |
| $A^T$ | "A transpose" | The matrix flipped so rows become columns |
| $A^{-1}$ | "A inverse" | The matrix that undoes $A$ |
| $\Vert v\Vert$ | "norm of v" | The length of a vector |
| $\sum$ | "sum" | Add up a list of terms |
| $\in$ | "in" | "Belongs to" (for example $x\in\mathbb{R}^3$: $x$ is a list of 3 real numbers) |
| $\mathbb{R}$ | "the reals" | All real numbers |
| $\approx,\ \ne$ | "approximately", "not equal" | |
| $\Rightarrow$ | "implies" | If the left is true, so is the right |
| $\lambda$ | "lambda" | An eigenvalue (Section 32) |
| $\sigma$ | "sigma" | A singular value (Section 34) or a standard deviation |
| $\Sigma$ | "capital sigma" | A covariance matrix (Section 31); in $\sum$ form it means "sum" |
| $\mu$ | "mu" | A mean (average) |
| $\theta$ | "theta" | An angle, or the parameters of a model |
| $\eta$ | "eta" | A learning rate |
| $\epsilon$ | "epsilon" | A very small number |

### One mental model to carry through everything

> A matrix is a **function** that takes a vector in and gives a vector out. Almost every concept below (rank, determinant, eigenvalues, SVD) is a different way of asking *"what does this function do to space?"*

All code uses NumPy unless stated. Install with `pip install numpy scipy`.

### Colour key for the geometric figures

Many sections include pictures drawn on coordinate axes (x to the right, y up). A colour means the same thing in every figure:

Figures are drawn on coordinate axes (x to the right, y up). Gridlines are one unit apart unless the tick labels say otherwise. A colour means the same thing in every figure:

| Colour | Meaning |
|---|---|
| Blue | Input space: the unit square, the unit circle, the basis vectors $e_1,e_2$, and the first equation of a system |
| Violet | The output after a transformation, and the second equation or column of a system |
| Green | The answer: an area, a fitted line, a projection, PC1, an eigenvector after $A$ |
| Olive | Special axes: eigenvectors, singular vectors, PC2 |
| Plum | Data points and tracked points |
| Indigo | Orientation arcs and the steps of an iteration |
| Rose | Collapse, lost dimension, residual or error |
| Grey | Reference only, such as an equal-distance circle |

To regenerate every figure, run `node matrix-guide-figures/src/build.mjs` from this folder. Each figure is drawn by a script, not by hand, so the numbers in the pictures are computed from the matrices in the text.

---

# Part 1: Foundations: Vectors and Matrices

**Goal:** understand what vectors and matrices are, how to read their shapes and symbols, how to multiply them, and how a matrix moves points around the plane.

**Sections:** 1–10. **Suggested pace:** weeks 1–2.

**You will be able to:** read shapes such as `(100, 5) @ (5, 3) -> (100, 3)`; add, scale, and take dot products of vectors; multiply small matrices by hand; describe a 2 × 2 matrix as a transformation of the plane.

**Reading tip:** this part contains short *previews* of words you will learn properly later (determinant, eigenvalue, covariance). They are marked as previews. Do not stop to master them; each has its own section.

**Checkpoint:** Section 10.

## 1. Why Matrices Matter in AI

> **In plain words:** Almost everything an AI model touches is stored as a grid of numbers, and almost everything it does is multiply those grids together. Learning matrices is learning the language the models are written in.

### 1.1 A matrix is a grid of numbers

A **matrix** is a table of numbers arranged in rows and columns. You already use tables every day:

| Real-world thing | How it becomes a matrix |
|---|---|
| A spreadsheet of houses | Each row is a house, each column is a measurement (size, bedrooms, age) |
| A grey-scale photo | Each entry is the brightness of one pixel |
| A set of word embeddings | Each row is the list of numbers that represents one word |
| A neural-network layer | The weights that connect inputs to outputs |
| Friendships in a network | Entry (i, j) is 1 if person i knows person j |

```python
import numpy as np

# 3 houses (rows) described by 3 features (columns): size, bedrooms, age
X = np.array([[120, 3, 10],
              [ 80, 2, 25],
              [200, 5,  2]])
print(X.shape)        # (3, 3)

# A tiny 3x3 grey-scale "image": 0 = black, 255 = white
image = np.array([[  0, 128, 255],
                  [ 64, 128, 192],
                  [255, 128,   0]])
print(image[0, 2])    # 255  (row 0, column 2)
```

### 1.2 A matrix is also an action

The second, more powerful way to see a matrix is as a **machine**: you feed in a vector (a list of numbers) and it produces a new vector.

```python
# Turn each house into a made-up price estimate: 2 per m2, 10 per bedroom, -1 per year of age
w = np.array([2.0, 10.0, -1.0])
print(X @ w)          # [260. 155. 448.]
```

Here the matrix `X` acted on the vector `w` and produced one number per house. A neural network layer does exactly this, with thousands of rows and columns instead of three.

> **Remember this:** a matrix is **data** (a table) *and* a **function** (a machine that changes vectors). Different parts of this guide use one view or the other, and the key skill is switching between them.

### 1.3 Where matrices appear in AI

| In AI you will hear about | The matrix idea behind it | Where in this guide |
|---|---|---|
| Embeddings and semantic search | Vectors compared with dot products and cosine similarity | Sections 4, 5 |
| A neural-network layer `y = Wx + b` | Matrix times vector, then add | Sections 7, 41 |
| Training and backpropagation | Gradients are matrices of derivatives | Section 36 |
| Attention in transformers | Three matrix multiplications and a softmax | Section 45 |
| Fine-tuning with LoRA | A low-rank (thin) matrix update | Sections 24, 47 |
| PCA and compression | Eigenvectors and SVD of data | Sections 32, 34, 35 |
| Gaussian models and normalizing flows | Covariance matrices and determinants | Sections 31, 42, 43 |
| Numerical bugs such as NaN and exploding loss | Conditioning, singular matrices | Sections 51, 54 |

### 1.4 What you do not need to worry about

You do not need to be fast at hand calculation. The goal is **understanding what each operation means** so you can read papers, debug shapes, and trust (or distrust) a number that comes out of a library. We will compute small examples by hand to build intuition, then let NumPy do the heavy lifting.

## 2. Scalars, Vectors, and Matrices

### 2.1 Scalar

A scalar is a single number, such as `25`.

### 2.2 Vector

A vector is an ordered collection of numbers:

$$
v=\begin{bmatrix}3\\ 4\end{bmatrix}
$$

Its Euclidean magnitude is:

$$
\Vert v\Vert=\sqrt{3^2+4^2}=5
$$

In an AI system, a programme might be represented by a feature vector such as `[0.8, 0.3, 0.9]`, with values describing action, comedy, and drama. Learned embeddings can have hundreds or thousands of dimensions.

**A single vector has no determinant.**

### 2.3 Matrix

A matrix is a rectangular arrangement of numbers:

$$
A=\begin{bmatrix}2&3\\ 1&4\end{bmatrix}
$$

This is a `2 × 2` square matrix. Only square matrices have determinants. A `2 × 3` matrix does not.

Matrices appear in neural-network weights, coordinate transformations, covariance calculations, and attention computations.

## 3. Notation, Shapes, and Indexing

### 3.1 Notation used in ML books

| Symbol | Meaning | Example |
|---|---|---|
| $x$ (lowercase) | vector | a feature vector |
| $A$, $W$, $X$ (uppercase) | matrix | weights, data |
| $a_{ij}$ or `A[i, j]` | entry in row `i`, column `j` | `A[0, 1]` |
| $A^T$ | transpose | rows become columns |
| $A^{-1}$ | inverse | undoes `A` |
| $I$ | identity matrix | does nothing |
| $\mathbb{R}^{m\times n}$ | all real matrices with `m` rows and `n` columns | `W ∈ R^{3×4}` |
| $\Vert\cdot\Vert$ | norm | length / size |
| $\odot$ | element-wise (Hadamard) product | `A * B` in NumPy |

**Row-then-column rule:** an `m × n` matrix has **m rows** and **n columns**. The entry `A[i, j]` is row `i`, column `j`. (Python counts from 0; maths books count from 1.)

### 3.2 Shape is the most important thing

When you read ML code, first read the **shapes**. A matrix multiplication `A @ B` is valid only if the inner dimensions match:

$$
(m\times n)\cdot(n\times p)=(m\times p)
$$

```python
import numpy as np

A = np.zeros((2, 3))   # 2 rows, 3 columns
B = np.zeros((3, 4))
print((A @ B).shape)   # (2, 4)
```

### 3.3 Data matrix convention in ML

Most ML libraries store a dataset as a matrix `X` with shape `(n_samples, n_features)`:

$$
X=\begin{bmatrix}
\text{height}_1&\text{weight}_1&\text{age}_1\\
\text{height}_2&\text{weight}_2&\text{age}_2\\
\vdots&\vdots&\vdots
\end{bmatrix}
$$

- **Rows** = examples (people, images, sentences).
- **Columns** = features.

> **Watch out:** Maths textbooks often use *column* vectors and write $y=Wx$. Deep-learning code often uses *row* vectors and writes `y = x @ W`. Both are the same idea with $W$ transposed. Always check which convention a library or paper uses.

### 3.4 Rank-0, 1, 2, 3 tensors

| Name | NumPy shape | Example |
|---|---|---|
| Scalar | `()` | learning rate |
| Vector | `(n,)` | one embedding |
| Matrix | `(m, n)` | weight matrix, batch of embeddings |
| 3D tensor | `(b, m, n)` | batch of matrices, e.g. attention scores per head |
| 4D tensor | `(b, c, h, w)` | batch of images |

A **tensor** is simply the generalisation of vectors and matrices to more axes. Everything in this guide applies slice-by-slice to batches of matrices.

## 4. Vectors in Action: Add, Scale, Measure, Compare

> **In plain words:** A vector is an arrow (or just a short list of numbers). You can add arrows, stretch them, measure them, and ask how much two of them point the same way. The last question is the **dot product**, the single most-used operation in machine learning.

### 4.1 Adding vectors

Add vectors by adding matching entries:

$$
\begin{bmatrix}3\\ 1\end{bmatrix}+\begin{bmatrix}1\\ 2\end{bmatrix}=\begin{bmatrix}4\\ 3\end{bmatrix}
$$

Picture it as walking: take the first arrow, then start the second where the first ended (**tip to tail**). The result is the arrow from the start to the end. The order does not matter.

### 4.2 Scaling vectors

Multiplying a vector by a number (a **scalar**) multiplies every entry:

$$
2\begin{bmatrix}3\\ 1\end{bmatrix}=\begin{bmatrix}6\\ 2\end{bmatrix},\qquad
0.5\begin{bmatrix}3\\ 4\end{bmatrix}=\begin{bmatrix}1.5\\ 2\end{bmatrix},\qquad
-1\begin{bmatrix}3\\ 4\end{bmatrix}=\begin{bmatrix}-3\\ -4\end{bmatrix}
$$

A number above 1 stretches the arrow, between 0 and 1 shrinks it, and a negative number flips it. Combining the two ideas gives a **linear combination**, for example $3u+2v$. Almost everything in linear algebra is built from linear combinations.

![Vector addition tip to tail, scaling, and length from the right triangle rule](matrix-guide-figures/fig-mg-vector-basics.svg)

**Adding vectors places them tip to tail, scaling keeps them on their own line, and length follows the right-triangle rule.** Read left to right: the green arrow on the left is the sum, and the right plot shows the lengths 3, 4, and 5 of one vector. Computed by `matrix-guide-figures/src/figs-c.mjs`.

### 4.3 Length of a vector

The length (or **norm**) comes from Pythagoras. For $a=(3,4)$:

$$
\Vert a\Vert=\sqrt{3^2+4^2}=5
$$

Dividing a vector by its own length gives a **unit vector** of length 1 that points the same way: $(3,4)/5=(0.6,0.8)$. Unit vectors let us talk about direction without worrying about size.

### 4.4 The dot product: how much do two vectors agree?

Multiply matching entries and add:

$$
a\cdot b=a_1b_1+a_2b_2+\dots
$$

Example with $a=(3,1)$ and $b=(1,2)$: $a\cdot b=3\cdot1+1\cdot2=5$.

The dot product has a geometric meaning:

$$
a\cdot b=\Vert a\Vert\ \Vert b\Vert\cos\theta
$$

where $\theta$ is the angle between the vectors. So:

| Dot product | Angle | Meaning |
|---|---|---|
| Positive | less than 90 degrees | The vectors point in broadly the same direction |
| Zero | exactly 90 degrees | The vectors are **perpendicular** (orthogonal): they share nothing |
| Negative | more than 90 degrees | The vectors point in broadly opposite directions |

![Dot product for similar, perpendicular and opposite vectors](matrix-guide-figures/fig-mg-dot-product.svg)

**The dot product is positive for similar directions, zero at a right angle, and negative for opposite directions.** Read left to right: the indigo mark is the angle between the blue and violet vectors, and the green dot is the shadow of b on a. Computed by `matrix-guide-figures/src/figs-c.mjs`.

```python
import numpy as np

u = np.array([3, 1])
v = np.array([1, 2])
print(u + v)                       # [4 3]
print(3 * u + 2 * v)               # [11  7]   a linear combination

a = np.array([3, 4])
print(np.linalg.norm(a))           # 5.0
print(a / np.linalg.norm(a))       # [0.6 0.8]

a, b = np.array([3, 1]), np.array([1, 2])
dot = a @ b
cos = dot / (np.linalg.norm(a) * np.linalg.norm(b))
print(dot, round(cos, 4), np.degrees(np.arccos(cos)))   # 5  0.7071  45.0 (approximately)
print(np.array([3, 1]) @ np.array([-1, 3]))              # 0  -> perpendicular
```

### 4.5 Why AI cares: similarity

An **embedding** turns a word, image, or product into a vector. Similar things get vectors that point in similar directions, so **cosine similarity** (the cosine of the angle) measures similarity regardless of vector length:

```python
import numpy as np

def cosine(a, b):
    return (a @ b) / (np.linalg.norm(a) * np.linalg.norm(b))

dog   = np.array([0.9, 0.1])
puppy = np.array([0.8, 0.2])
car   = np.array([0.1, 0.9])
print(round(cosine(dog, puppy), 3))   # 0.991  very similar
print(round(cosine(dog, car), 3))     # 0.22   not similar
```

Search engines, recommendation systems, and retrieval-augmented generation all rely on this idea. Section 5 adds more ways to measure size and distance.

> **Careful:** a single vector has **no determinant**. The determinant (Section 12) belongs to *square matrices*. Dot products and determinants are different tools; Section 21 compares them.

## 5. Norms, Distances, and Similarity

> **Reading tip:** the matrix-norm rows and the Mahalanobis row use ideas explained later (singular values in Section 34, covariance in Section 31). On a first read, focus on vector norms, cosine similarity, and Euclidean or Manhattan distance.

A **norm** measures size. Different norms answer different questions.

**In simple terms:** a norm turns a whole vector (or matrix) into **one non-negative number** that says "how big is it?". There is more than one reasonable way to measure "big", so there are several norms. The family is written $L_p$ and all of its members follow one recipe:

1. Ignore signs: take the absolute value of every entry.
2. Raise each one to the power $p$.
3. Add them up.
4. Take the $p$-th root.

$$
\Vert x\Vert_p=\Bigl(\sum_i \lvert x_i\rvert^{p}\Bigr)^{1/p}
$$

Only the choice of $p$ changes: $p=1$ gives $L_1$, $p=2$ gives $L_2$, $p=3$ gives $L_3$, and letting $p\to\infty$ gives $L_\infty$.

### 5.1 Vector norms

#### Worked example: $`x=\begin{bmatrix}3\\ -4\end{bmatrix}`$

Think of $x$ as a walk: 3 steps east, then 4 steps south (the minus sign only means the direction). The signs do not matter for size, so first take absolute values: $\lvert3\rvert=3$ and $\lvert-4\rvert=4$.

**$L_1$ norm (Manhattan, "city-block" length):** add the absolute values.

$$
\Vert x\Vert_1=\lvert3\rvert+\lvert-4\rvert=3+4=7
$$

*Meaning:* how many blocks you walk in a city where you can only go along streets, not diagonally.

**$L_2$ norm (Euclidean, "straight-line" length):** square, add, square root. This is Pythagoras.

$$
\Vert x\Vert_2=\sqrt{3^2+(-4)^2}=\sqrt{9+16}=\sqrt{25}=5
$$

*Meaning:* the distance "as the crow flies" from the start to the end of the walk.

**$L_3$ norm:** cube the absolute values, add, take the cube root. Because we cube the *absolute* values, the minus sign is gone before we add.

$$
\Vert x\Vert_3=\bigl(\lvert3\rvert^3+\lvert-4\rvert^3\bigr)^{1/3}=(27+64)^{1/3}=91^{1/3}\approx4.498
$$

*Meaning:* like $L_2$ but it pays even more attention to the largest entry, because cubing makes big numbers count for much more than small ones. It is rarely used in practice; it is shown here to make the pattern of the $L_p$ family clear.

**$L_\infty$ norm (max norm):** the largest absolute value.

$$
\Vert x\Vert_\infty=\max(\lvert3\rvert,\lvert-4\rvert)=4
$$

*Meaning:* the single biggest entry, and nothing else counts.

**Pattern:** as $p$ grows, the norm shrinks towards the largest entry, $4$:

| $p$ | Norm | Value for $x=(3,-4)$ |
|---|---|---:|
| 1 | $L_1$ | $7$ |
| 2 | $L_2$ | $5$ |
| 3 | $L_3$ | $\approx4.498$ |
| $\infty$ | $L_\infty$ | $4$ |

For a given vector, $\Vert x\Vert_1\ge\Vert x\Vert_2\ge\Vert x\Vert_3\ge\Vert x\Vert_\infty$. Small $p$ counts every entry; large $p$ only listens to the biggest one.

#### Summary table

| Norm | Formula | Value | ML use |
|---|---|---|---|
| $L_1$ | $\sum\lvert x_i\rvert$ | $7$ | Lasso regularisation (promotes sparsity), Manhattan distance |
| $L_2$ | $\sqrt{\sum x_i^2}$ | $5$ | Ridge regularisation (weight decay), Euclidean distance |
| $L_3$ | $\bigl(\sum\lvert x_i\rvert^3\bigr)^{1/3}$ | $\approx4.498$ | Rare; shows how $L_p$ moves between $L_2$ and $L_\infty$ |
| $L_\infty$ | $\max\lvert x_i\rvert$ | $4$ | Adversarial-robustness constraints |

#### What each norm is used for, in simple terms

- **$L_1$ (sum of sizes).** Used when you want many entries to be exactly zero. Adding an $L_1$ penalty to a model's weights (Lasso) makes unimportant weights shrink all the way to 0, so the model keeps only a few useful features. It is also the "city-block" distance between two points.
- **$L_2$ (straight-line length).** The everyday notion of length and distance. An $L_2$ penalty on weights (Ridge, weight decay) keeps all weights small without forcing them to zero. It is also the default distance for comparing embeddings and the length used to turn a vector into a unit vector.
- **$L_3$.** Seldom used directly. It sits between $L_2$ and $L_\infty$ and is mostly a teaching example of the general $L_p$ idea.
- **$L_\infty$ (largest entry).** Used when the worst single entry matters, for example "no pixel may change by more than 4 levels" in adversarial-robustness limits, or when checking the largest error.

Why the choice matters: with $L_2$ one large error of 4 is squared to 16 and dominates the total, so $L_2$ punishes big mistakes much more than small ones. $L_1$ treats a 4 as simply four times a 1.

```mermaid
flowchart LR
    X["x = (3, -4)"] --> A["take absolute values<br/>(3, 4)"]
    A --> L1["L1: add<br/>3 + 4 = 7"]
    A --> L2["L2: square, add, root<br/>sqrt(9 + 16) = 5"]
    A --> L3["L3: cube, add, cube root<br/>(27 + 64)^(1/3) = 4.498"]
    A --> LI["L-infinity: max<br/>4"]
```

### 5.2 Matrix norms

**In simple terms:** a matrix norm is also one number for "how big is this matrix?", but there are two different ideas of "big":

- **Entry-wise norms** treat the matrix as a long list of numbers (flatten it) and use the vector recipe from 5.1.
- **Operator (induced) norms** ask a different question: *how much can this matrix stretch a vector?* They are defined as $\Vert A\Vert=\max_{x\ne0}\Vert Ax\Vert/\Vert x\Vert$.

#### Worked example: $`A=\begin{bmatrix}1&2\\ 3&4\end{bmatrix}`$

**Entry-wise versions (flatten to $[1,2,3,4]$ and apply the vector recipe):**

$$
\text{entry-wise }L_1=1+2+3+4=10,\qquad
\Vert A\Vert_F=\sqrt{1+4+9+16}=\sqrt{30}\approx5.477
$$

$$
\text{entry-wise }L_3=(1+8+27+64)^{1/3}=100^{1/3}\approx4.642,\qquad
\text{entry-wise }L_\infty=4
$$

The entry-wise $L_2$ norm has its own name, the **Frobenius norm**.

**Operator versions (how much can $A$ stretch a vector?):**

- **Operator 1-norm = largest column sum of absolute values.** Columns $(1,3)$ and $(2,4)$ sum to $4$ and $6$, so $\Vert A\Vert_1=6$.
- **Operator $\infty$-norm = largest row sum of absolute values.** Rows $(1,2)$ and $(3,4)$ sum to $3$ and $7$, so $\Vert A\Vert_\infty=7$.
- **Operator 2-norm (spectral norm) = largest singular value.** $\sigma_1\approx5.465$. It is the true maximum stretch of any unit vector, found with the SVD (Section 34). It is slightly smaller than the Frobenius norm $5.477$, because Frobenius adds up *all* the singular values squared: $\sigma_1^2+\sigma_2^2=5.465^2+0.366^2=30$.
- **Nuclear norm = sum of singular values:** $5.465+0.366\approx5.831$.
- **Operator 3-norm:** exists, but has no simple formula (it is expensive to compute), so libraries rarely offer it. Use the entry-wise $L_3$ above if you need a "3-norm" of a matrix.

**Check with the vector from 5.1:** multiply $A$ by a vector and compare sizes. For $x=(3,-4)$, $`Ax=(1\cdot3+2\cdot(-4),\;3\cdot3+4\cdot(-4))=(-5,-7)`$. Its length is $\sqrt{25+49}\approx8.60$ and $\Vert x\Vert_2=5$, so $A$ stretched $x$ by $8.60/5\approx1.72$. That is below the maximum stretch $\Vert A\Vert_2\approx5.465$, as it must be: a matrix can never stretch a vector by more than its operator norm.

| Norm | Definition | Value for $A$ | Notes |
|---|---|---:|---|
| **Frobenius** $\Vert A\Vert_F$ | $\sqrt{\sum_{ij}a_{ij}^2}$ | $\sqrt{30}\approx5.477$ | The "L2 of a flattened matrix"; used in weight decay and low-rank approximation error |
| **Spectral (2-norm)** $\Vert A\Vert_2$ | largest singular value $\sigma_1$ | $\approx5.465$ | Maximum stretch factor of the matrix; used in spectral normalisation (GANs) and Lipschitz bounds |
| **Nuclear** $\Vert A\Vert_*$ | sum of singular values | $\approx5.831$ | Convex proxy for rank (matrix completion) |
| **Operator 1-norm** $\Vert A\Vert_1$ | largest absolute column sum | $6$ | Worst-case stretch when sizes are measured with $L_1$ |
| **Operator $\infty$-norm** $\Vert A\Vert_\infty$ | largest absolute row sum | $7$ | Worst-case stretch when sizes are measured with $L_\infty$ |

**What they are used for, in simple terms:**

- **Frobenius:** "total size" of all weights. Penalising it (weight decay) keeps a layer's weights small, and the Frobenius error $\Vert A-A_k\Vert_F$ measures how good a compressed (low-rank) copy of $A$ is.
- **Spectral:** "how much can this layer blow up its input?" Keeping it near 1 stabilises training of GANs and deep networks, and it bounds how sensitive the output is to small input changes (Lipschitz bound).
- **Nuclear:** encourages a matrix to be low rank, which is useful for filling in missing entries (recommendation systems).
- **Operator 1 and $\infty$:** cheap upper bounds for the spectral norm, because they only need column or row sums.

```python
import numpy as np

x = np.array([3., -4.])
print(np.linalg.norm(x, 1), np.linalg.norm(x, 2), np.linalg.norm(x, np.inf))  # 7 5 4
print(np.linalg.norm(x, 3))       # 4.4979... = 91 ** (1/3)

A = np.array([[1., 2.], [3., 4.]])
print(np.linalg.norm(A, 'fro'))   # sqrt(30) = 5.477...
print(np.linalg.norm(A, 2))       # 5.465... largest singular value
print(np.linalg.norm(A, 1))       # 6.0  largest column sum
print(np.linalg.norm(A, np.inf))  # 7.0  largest row sum
print(np.linalg.norm(A, 'nuc'))   # 5.831... sum of singular values
print(np.linalg.norm(A.ravel(), 3))  # 4.6415... entry-wise L3 of the flattened matrix
```

Note: for a matrix, `np.linalg.norm(A, 1)` and `np.linalg.norm(A, np.inf)` give the **operator** norms (column and row sums), not the entry-wise ones. To get the entry-wise version, flatten first with `A.ravel()`.

### 5.3 Cosine similarity and the dot product, revisited

$$
\cos\theta=\frac{a\cdot b}{\Vert a\Vert\Vert b\Vert}
$$

Range $[-1,1]$. If the vectors are pre-normalised to length 1, cosine similarity equals the dot product — which is why vector databases normalise embeddings and then use fast dot products.

**Cosine similarity for a whole batch at once:**

```python
import numpy as np

E = np.random.randn(5, 8)                              # 5 embeddings of dim 8
E_unit = E / np.linalg.norm(E, axis=1, keepdims=True)  # normalise each row
sim = E_unit @ E_unit.T                                 # 5x5 cosine similarity matrix
print(np.round(np.diag(sim), 6))                        # all ones
print(np.allclose(sim, sim.T))                          # symmetric
```

This `E @ E.T` pattern (a **Gram matrix**) is the basis of attention scores, kernel methods, and similarity search.

### 5.4 Distances

| Distance | Formula | Note |
|---|---|---|
| Euclidean | $\Vert x-y\Vert_2$ | Default |
| Manhattan | $\Vert x-y\Vert_1$ | More robust to outliers |
| Cosine distance | $1-\cos\theta$ | Ignores magnitude |
| **Mahalanobis** | $\sqrt{(x-\mu)^T\Sigma^{-1}(x-\mu)}$ | Distance that accounts for correlation and scale; appears in the exponent of the Gaussian in Section 42 |

**Mahalanobis example:** both points below are the same Euclidean distance from the mean, but the one that goes *against* the correlation is far more unusual (distance 2.35 versus 1.22), because the data rarely varies in that direction.

```python
import numpy as np

mu = np.array([0., 0.])
Sigma = np.array([[4., 2.], [2., 3.]])      # positive correlation

def mahalanobis(x):
    return np.sqrt((x - mu) @ np.linalg.solve(Sigma, x - mu))

with_corr = np.array([2., 2.])      # along the correlation direction
against_corr = np.array([2., -2.])  # against it; same Euclidean distance 2.83

print(np.linalg.norm(with_corr), np.linalg.norm(against_corr))   # 2.83  2.83
print(mahalanobis(with_corr), mahalanobis(against_corr))         # 1.22  2.35
```

> Anomaly detection uses Mahalanobis distance because $\det(\Sigma)$ and $\Sigma^{-1}$ encode the shape of the normal data cloud.

## 6. Special Matrices You Must Recognise

> **Reading tip:** a few rows mention determinants, eigenvalues, and positive-definite matrices. They are previews; each has its own section later (Sections 12, 32, 33). On a first read, focus on what each matrix *looks like* and where it appears.

Recognising structure is a superpower: special matrices are cheaper to store, faster to compute with, and have guaranteed properties.

| Matrix type | Definition | Example | Where it appears in AI |
|---|---|---|---|
| **Zero** | all entries 0 | `np.zeros((2,2))` | Initialisation, masks |
| **Identity** $I$ | 1 on the diagonal, 0 elsewhere; $AI=IA=A$ | $`\begin{bmatrix}1&0\\ 0&1\end{bmatrix}`$ | Residual connections ($x + f(x)$ behaves like $(I+F)x$) |
| **Diagonal** | non-zero only on the diagonal | $`\begin{bmatrix}2&0\\ 0&3\end{bmatrix}`$ | Scaling features, variance matrices, singular values $\Sigma$ |
| **Symmetric** | $A=A^T$ | $`\begin{bmatrix}4&2\\ 2&3\end{bmatrix}`$ | Covariance, Hessian, kernel (Gram) matrices |
| **Triangular** | zeros above (lower) or below (upper) the diagonal | $`\begin{bmatrix}1&0\\ 2&3\end{bmatrix}`$ | LU, Cholesky, causal attention masks |
| **Orthogonal** | $Q^TQ=I$, columns are perpendicular unit vectors | rotation matrices | PCA/SVD, stable weight initialisation, QR |
| **Permutation** | reorders rows or columns | $`\begin{bmatrix}0&1\\ 1&0\end{bmatrix}`$ | Sorting, shuffling, pivoting in LU |
| **Positive (semi-)definite** | $x^TAx\ge0$ for all $x$ | covariance matrices | Covariance, convex optimisation, kernels |
| **Sparse** | mostly zeros | adjacency matrix of a graph | Graph neural networks, TF-IDF, recommender systems |
| **Low-rank** | few independent rows/columns | $uv^T$ | LoRA, matrix factorisation, compression |
| **Stochastic** | rows are probability distributions (sum to 1) | $`\begin{bmatrix}0.9&0.1\\ 0.5&0.5\end{bmatrix}`$ | Markov chains, attention weights after softmax |

### Quick facts (worth memorising)

- **Diagonal matrix:** $\det=$ product of diagonal entries. Inverse = reciprocal of each diagonal entry.
- **Triangular matrix:** $\det=$ product of the diagonal entries.
- **Orthogonal matrix:** $Q^{-1}=Q^T$ (inverse is free), $|\det(Q)|=1$, and it never changes lengths or angles. Rotations have $\det=+1$; reflections have $\det=-1$.
- **Symmetric matrix:** all eigenvalues are real, and eigenvectors can be chosen perpendicular.

```python
import numpy as np

I = np.eye(3)
D = np.diag([2.0, 3.0, 4.0])
print("det(D) =", np.linalg.det(D))          # ~24.0 = 2*3*4 (floating-point noise possible)
print("inverse of D diagonal:", np.diag(np.linalg.inv(D)))  # [0.5, 0.333.., 0.25]

theta = np.pi / 6   # 30 degrees
Q = np.array([[np.cos(theta), -np.sin(theta)],
              [np.sin(theta),  np.cos(theta)]])
print("Q^T Q =\n", np.round(Q.T @ Q, 10))     # identity
print("det(Q) =", np.round(np.linalg.det(Q), 10))  # 1.0
```

## 7. Matrix Operations, Step by Step

> **In plain words:** To multiply two matrices, take a row from the first and a column from the second, multiply matching entries, and add. The product describes doing one transformation after the other.

### 7.1 Addition and scalar multiplication

Matrices of the same shape add element by element:

$$
\begin{bmatrix}1&2\\ 3&4\end{bmatrix}+\begin{bmatrix}10&20\\ 30&40\end{bmatrix}=\begin{bmatrix}11&22\\ 33&44\end{bmatrix},
\qquad
3\begin{bmatrix}1&2\\ 3&4\end{bmatrix}=\begin{bmatrix}3&6\\ 9&12\end{bmatrix}
$$

**AI use:** gradient updates $W\leftarrow W-\eta\nabla W$ are exactly a scalar multiplication followed by a matrix subtraction.

### 7.2 Transpose

Flip across the diagonal: $(A^T)_{ij}=A_{ji}$.

$$
\begin{bmatrix}1&2&3\\ 4&5&6\end{bmatrix}^T=\begin{bmatrix}1&4\\ 2&5\\ 3&6\end{bmatrix}
$$

Key rules: $(A^T)^T=A$, $(A+B)^T=A^T+B^T$, and — important — **order reverses**:

$$
(AB)^T=B^TA^T
$$

### 7.3 Element-wise (Hadamard) product vs matrix product

`A * B` multiplies matching entries (shapes must match or broadcast). `A @ B` is the true matrix product. They are completely different operations.

$$
\begin{bmatrix}1&2\\ 3&4\end{bmatrix}\odot\begin{bmatrix}5&6\\ 7&8\end{bmatrix}=\begin{bmatrix}5&12\\ 21&32\end{bmatrix}
\quad\text{but}\quad
\begin{bmatrix}1&2\\ 3&4\end{bmatrix}\begin{bmatrix}5&6\\ 7&8\end{bmatrix}=\begin{bmatrix}19&22\\ 43&50\end{bmatrix}
$$

**AI use of Hadamard:** applying masks, dropout (`x * mask`), gating in LSTMs/GRUs, and attention masks.

### 7.4 Matrix multiplication: three ways to see it

Take $A$ of shape `m × n` and $B$ of shape `n × p`. The result $C=AB$ has shape `m × p`.

**View 1 — dot products (the calculation rule).** $C_{ij}$ is the dot product of **row `i` of A** with **column `j` of B**:

$$
C_{ij}=\sum_{k=1}^{n}A_{ik}B_{kj}
$$

**View 2 — column combination (the geometric meaning).** Each column of $AB$ is a *weighted mix of the columns of A*, with weights taken from the matching column of $B$:

$$
A\begin{bmatrix}x_1\\ x_2\end{bmatrix}=x_1\ (\text{col}_1\text{ of }A)+x_2\ (\text{col}_2\text{ of }A)
$$

This is the most useful view: **$Ax$ is a linear combination of the columns of $A$.** It explains rank, column space, and why a layer `Wx` can only output vectors inside the span of `W`'s columns.

**View 3 — sum of outer products.**

$$
AB=\sum_{k=1}^{n}(\text{col}_k\text{ of }A)(\text{row}_k\text{ of }B)
$$

Each term is a rank-1 matrix. This view is the key to SVD, low-rank approximation, and LoRA.

### 7.5 Worked example

$$
A=\begin{bmatrix}1&2&3\\ 4&5&6\end{bmatrix}\ (2\times3),\qquad
B=\begin{bmatrix}7&8\\ 9&10\\ 11&12\end{bmatrix}\ (3\times2)
$$

$$
C_{11}=1\cdot7+2\cdot9+3\cdot11=58,\qquad C_{12}=1\cdot8+2\cdot10+3\cdot12=64
$$

$$
C_{21}=4\cdot7+5\cdot9+6\cdot11=139,\qquad C_{22}=4\cdot8+5\cdot10+6\cdot12=154
$$

$$
AB=\begin{bmatrix}58&64\\ 139&154\end{bmatrix}\ (2\times2)
$$

```python
import numpy as np

A = np.array([[1, 2, 3], [4, 5, 6]])
B = np.array([[7, 8], [9, 10], [11, 12]])
print(A @ B)
# [[ 58  64]
#  [139 154]]

# View 2: columns of A mixed by a column of B
col_mix = 7 * A[:, 0] + 9 * A[:, 1] + 11 * A[:, 2]
print(col_mix)            # [ 58 139]  == first column of A @ B

# View 3: sum of outer products
C = sum(np.outer(A[:, k], B[k, :]) for k in range(3))
print(np.array_equal(C, A @ B))   # True
```

### 7.6 Matrix multiplication is NOT commutative

$$
A=\begin{bmatrix}1&2\\ 3&4\end{bmatrix},\quad P=\begin{bmatrix}0&1\\ 1&0\end{bmatrix}
$$

$$
AP=\begin{bmatrix}2&1\\ 4&3\end{bmatrix}\ (\text{columns swapped}),\qquad
PA=\begin{bmatrix}3&4\\ 1&2\end{bmatrix}\ (\text{rows swapped})
$$

So $AB\ne BA$ in general. What *does* hold:

| Rule | Statement |
|---|---|
| Associative | $(AB)C=A(BC)$ |
| Distributive | $A(B+C)=AB+AC$ |
| Transpose reverses order | $(AB)^T=B^TA^T$ |
| Inverse reverses order | $(AB)^{-1}=B^{-1}A^{-1}$ (if both invertible) |
| Identity | $AI=IA=A$ |

**Practical consequence of associativity:** the order of parenthesisation changes the cost, not the result. For `A: 1000×10`, `B: 10×1000`, `x: 1000×1`:

- `(A @ B) @ x` costs about $1000\cdot10\cdot1000+1000\cdot1000=10^7$ operations.
- `A @ (B @ x)` costs about $10\cdot1000+1000\cdot10=2\times10^4$ operations.

Same answer, roughly 500× cheaper. Efficient attention and LoRA implementations exploit exactly this.

### 7.7 Matrix–vector product as a layer

For a neural-network layer, with `W` of shape `(out, in)`:

```python
import numpy as np

W = np.array([[1., 2.], [3., 4.], [5., 6.]])   # 3 outputs, 2 inputs
x = np.array([2., 3.])
b = np.array([0.5, 0.5, 0.5])
print(W @ x + b)    # [ 8.5 18.5 28.5]
```

Here `W` is `3 × 2` (rectangular): it maps a 2D input to a 3D output. It has **no determinant** and **no ordinary inverse**, which is typical in deep learning.

### 7.8 Batched multiplication

Processing a batch of `N` inputs at once is a single matrix multiplication:

```python
import numpy as np

N, d_in, d_out = 4, 5, 3
X = np.random.randn(N, d_in)     # N samples as rows
W = np.random.randn(d_in, d_out) # row-vector convention
b = np.random.randn(d_out)

Y = X @ W + b                    # shape (N, d_out); b is broadcast over rows
print(Y.shape)                   # (4, 3)
```

This is why GPUs matter: a batch becomes one big matrix multiplication, which is exactly what GPU hardware is optimised for.

### 7.9 Broadcasting

NumPy and PyTorch stretch size-1 axes automatically:

```python
import numpy as np

X = np.array([[1., 2., 3.],
              [4., 5., 6.]])        # (2, 3)
mean = X.mean(axis=0)               # (3,)  column means
print(X - mean)                     # (2,3) - (3,) -> broadcast across rows
```

Broadcasting is convenient but a classic source of silent bugs, for example `(n,) + (n, 1)` produces an `(n, n)` matrix, not an `(n,)` vector.

### 7.10 `einsum`: one notation for everything

`np.einsum` (and `torch.einsum`) writes tensor contractions by naming axes. Repeated letters are summed.

```python
import numpy as np

A = np.random.randn(2, 3)
B = np.random.randn(3, 4)
x = np.random.randn(3)

print(np.allclose(np.einsum("ij,jk->ik", A, B), A @ B))   # matrix product
print(np.allclose(np.einsum("ij,j->i", A, x), A @ x))     # matrix-vector
print(np.allclose(np.einsum("ij,ij->", A, A), (A * A).sum()))  # sum of squares

# Batched attention scores: (batch, tokens, dim) x (batch, tokens, dim)
Q = np.random.randn(8, 5, 16)
K = np.random.randn(8, 5, 16)
scores = np.einsum("bid,bjd->bij", Q, K)   # (8, 5, 5)
print(scores.shape)
```

## 8. Matrices as Linear Transformations

> **In plain words:** A matrix is a machine that moves every point of the plane. To see what it does, watch where the two arrows $e_1=(1,0)$ and $e_2=(0,1)$ land; those landing spots are the columns of the matrix.
>
> **Preview:** the column labelled $\det$ in the table below is the *determinant*, one number saying how much the machine stretches areas (2: areas double; 0: the plane is squashed flat; negative: the picture is flipped like a mirror). Section 12 explains it fully; you can ignore that column for now.

Later, determinants (Section 12) will measure how a matrix changes area. Here we look at the standard transformations by name. The columns of a matrix tell you **where the basis vectors land**:

$$
A=\begin{bmatrix}\uparrow&\uparrow\\ A\hat e_1&A\hat e_2\\ \downarrow&\downarrow\end{bmatrix}
$$

Column 1 is where $\hat e_1=(1,0)$ goes; column 2 is where $\hat e_2=(0,1)$ goes. Everything else follows by linearity.

| Transformation | Matrix | $\det$ | Effect |
|---|---|---|---|
| Scaling by $s_x,s_y$ | $`\begin{bmatrix}s_x&0\\ 0&s_y\end{bmatrix}`$ | $s_xs_y$ | Stretch/shrink axes |
| Rotation by $\theta$ | $`\begin{bmatrix}\cos\theta&-\sin\theta\\ \sin\theta&\cos\theta\end{bmatrix}`$ | $+1$ | Rotate, preserve area and lengths |
| Reflection (over x-axis) | $`\begin{bmatrix}1&0\\ 0&-1\end{bmatrix}`$ | $-1$ | Flip orientation |
| Horizontal shear by $k$ | $`\begin{bmatrix}1&k\\ 0&1\end{bmatrix}`$ | $+1$ | Slant, preserve area |
| Projection onto x-axis | $`\begin{bmatrix}1&0\\ 0&0\end{bmatrix}`$ | $0$ | Collapse 2D to a line (singular) |

![Six standard transformations of the unit square with their determinants](matrix-guide-figures/fig-mg-standard-maps.svg)

**Scaling, rotation, reflection, shear, projection, and a composition each have a determinant that says what happens to area.** Read row by row: blue is the unit square, violet its image, and the red segment is a collapsed square. Computed by `matrix-guide-figures/src/figs-a.mjs`.

### 8.1 Composition = matrix multiplication

Apply `B` first, then `A`: the combined transformation is $AB$ (read right to left).

Example: rotate 90° counter-clockwise, then scale x by 2:

$$
R=\begin{bmatrix}0&-1\\ 1&0\end{bmatrix},\quad S=\begin{bmatrix}2&0\\ 0&1\end{bmatrix},\quad
SR=\begin{bmatrix}0&-2\\ 1&0\end{bmatrix},\quad \det(SR)=2
$$

Check with the rule $\det(SR)=\det(S)\det(R)=2\cdot1=2$.

```python
import numpy as np

R = np.array([[0., -1.], [1., 0.]])   # rotate 90 degrees
S = np.array([[2., 0.], [0., 1.]])    # scale x by 2
v = np.array([1., 0.])

print(S @ (R @ v))     # [0. 1.]  : rotate first -> (0,1), scale x does nothing
print((S @ R) @ v)     # same
print((R @ S) @ v)     # [0. 2.]  : different order, different answer
```

![Rotate then scale compared with scale then rotate, ending at different points](matrix-guide-figures/fig-mg-noncommute.svg)

**Rotating then scaling lands at (0,1), but scaling then rotating lands at (0,2), so the order of matrices matters.** Read each plot from the blue vector $v$: the indigo arc is the 90 degree rotation, and the green point is the final result. Computed by `matrix-guide-figures/src/figs-a.mjs`.

### 8.2 Why a stack of linear layers collapses

Two linear layers with no activation function in between:

$$
y=W_2(W_1x)=(W_2W_1)x
$$

are exactly **one** linear layer. This is the fundamental reason neural networks need nonlinear activations (ReLU, GELU, tanh): without them, depth adds nothing.

```python
import numpy as np

W1 = np.random.randn(5, 3)
W2 = np.random.randn(2, 5)
x = np.random.randn(3)
print(np.allclose(W2 @ (W1 @ x), (W2 @ W1) @ x))   # True
```

### 8.3 Affine transformations and homogeneous coordinates

A layer $y=Wx+b$ is *affine*, not purely linear (a linear map always sends 0 to 0). Appending a constant 1 to the input absorbs the bias into the matrix:

$$
\begin{bmatrix}y\\ 1\end{bmatrix}=\begin{bmatrix}W&b\\ 0&1\end{bmatrix}\begin{bmatrix}x\\ 1\end{bmatrix}
$$

Computer vision and graphics use this to express rotation, scaling **and translation** as one matrix multiplication. The same trick is why linear regression often adds a column of ones to $X$.

### 8.4 Data transformation in practice: whitening preview

Real data clouds are ellipses. A linear map can turn that ellipse back into a circle (called *whitening*), which is why covariance matrices, eigenvalues, and SVD (Sections 32–35) are so central to ML.

## 9. Matrix Cheat Sheet — Basics

| Question | Answer |
|---|---|
| Can I multiply `(2×3)` by `(2×3)`? | No: inner dims 3 and 2 differ. Use `A @ B.T`. |
| Is `AB = BA`? | Not in general. |
| Is `(AB)ᵀ = AᵀBᵀ`? | No. It is `BᵀAᵀ`. |
| What does `A * B` mean in NumPy? | Element-wise product. |
| What does `A @ B` mean? | Matrix product. |
| Output shape of `(m×n)(n×p)`? | `m × p` |
| Does a `2×3` matrix have a determinant? | No, only square matrices do. |

## 10. Checkpoint 1: Foundations

Try these before moving on. Answers are directly below, followed by a code check.

1. With $u=(2,-1)$ and $v=(0,3)$, compute $2u+v$.
2. What is the length of $(6,8)$?
3. Compute the dot product of $(1,2,3)$ and $(4,-5,6)$.
4. `X` has shape `(100, 5)` and `W` has shape `(5, 3)`. What is the shape of `X @ W`? Can you compute `W @ X`?
5. Compute $`\begin{bmatrix}1&2\\ 3&4\end{bmatrix}\begin{bmatrix}0&1\\ 1&0\end{bmatrix}`$. What did the second matrix do?
6. Apply the matrix $`\begin{bmatrix}0&-1\\ 1&0\end{bmatrix}`$ to the vector $(2,0)$. Describe the result.
7. Are $(1,2)$ and $(-2,1)$ perpendicular?

### Answers

1. $2u+v=(4,-2)+(0,3)=(4,1)$.
2. $\sqrt{6^2+8^2}=\sqrt{100}=10$.
3. $1\cdot4+2\cdot(-5)+3\cdot6=4-10+18=12$.
4. `X @ W` has shape `(100, 3)`. `W @ X` is not defined because the inner sizes `3` and `100` differ.
5. $`\begin{bmatrix}2&1\\ 4&3\end{bmatrix}`$. The second matrix swapped the **columns** of the first (multiplied on the left it would swap the rows).
6. $(0,2)$: the vector was rotated 90 degrees counter-clockwise (the matrix is a rotation).
7. Yes: $1\cdot(-2)+2\cdot1=0$.

```python
import numpy as np

print(2 * np.array([2, -1]) + np.array([0, 3]))            # [ 4 -2] + [0 3] = [4 1]
print(np.linalg.norm([6, 8]))                              # 10.0
print(np.dot([1, 2, 3], [4, -5, 6]))                       # 12
print((np.zeros((100, 5)) @ np.zeros((5, 3))).shape)       # (100, 3)
print(np.array([[1, 2], [3, 4]]) @ np.array([[0, 1], [1, 0]]))   # [[2 1] [4 3]]
print(np.array([[0, -1], [1, 0]]) @ np.array([2, 0]))      # [0 2]
print(np.dot([1, 2], [-2, 1]))                             # 0
```

If these felt comfortable, you are ready for Part 2. If not, re-read the sections listed in the table in Section 1.

---

# Part 2: The Core: Determinants, Linear Systems, Rank, and Inverses

**Goal:** learn the central ideas of linear algebra: the determinant, solving equations, rank, the inverse, and orthogonality.

**Sections:** 11–30. **Suggested pace:** weeks 3–4.

**Why the determinant lives here:** once you see matrices as transformations (Section 8), the determinant is the natural next question: *how much does a transformation stretch area?* The answer then explains when a linear system has one solution (Section 23), when a matrix has an inverse (Section 25), and what rank means (Section 24).

**You will be able to:** compute 2 × 2 and 3 × 3 determinants and explain what the number means; solve small linear systems; explain rank, the inverse, projections, and least squares in plain words.

**Checkpoint:** Section 30.

## 11. Introduction to Determinants

Determinants connect linear algebra to geometry, probability, and certain AI models. This guide explains how to calculate them, interpret them, and decide when they are useful.

> **Important:** A single vector does not have a determinant. A determinant is defined for a **square matrix**. Multiple vectors can be arranged as columns of a square matrix, whose determinant can then be calculated.

## 12. What Is a Determinant?

> **In plain words:** The determinant is one number that summarises a square matrix: how much it stretches area (or volume), with a minus sign if the picture is flipped. If it is 0, the matrix squashes space flat and cannot be undone.

A determinant is a scalar calculated from a square matrix, written `det(A)` or $|A|$.

For the matrix above:

$$
\det(A)=5
$$

A determinant tells us:

1. Whether a square matrix is invertible.
2. Whether its linear transformation collapses dimensions.
3. How it scales area or volume.
4. Whether it preserves or reverses orientation.

## 13. Calculating a 2 × 2 Determinant

For:

$$
A=\begin{bmatrix}a&b\\ c&d\end{bmatrix}
$$

The formula is:

$$
\boxed{\det(A)=ad-bc}
$$

### Example 1: Positive determinant

$$
A=\begin{bmatrix}2&3\\ 1&4\end{bmatrix}
$$

$$
\det(A)=(2\times4)-(3\times1)=8-3=\boxed{5}
$$

### Example 2: Negative determinant

$$
B=\begin{bmatrix}1&3\\ 4&2\end{bmatrix}
$$

$$
\det(B)=(1\times2)-(3\times4)=2-12=\boxed{-10}
$$

The negative sign indicates orientation reversal. The absolute value, `10`, is the area scaling factor.

## 14. Geometric Meaning: Area and Volume

Consider a unit square with corners `(0,0)`, `(1,0)`, `(0,1)`, and `(1,1)`. Its area is 1.

Apply:

$$
A=\begin{bmatrix}2&0\\ 0&3\end{bmatrix}
$$

This doubles the X coordinate and triples the Y coordinate. The square becomes a `2 × 3` rectangle, with area 6.

$$
\det(A)=2\times3-0=6
$$

In two dimensions:

$$
\boxed{\text{New area}=|\det(A)|\times\text{Original area}}
$$

In three dimensions, the absolute determinant gives the **volume scaling factor**.

The determinant is *signed*: its sign tracks orientation, while its absolute value tracks area or volume scaling.

## 15. What Does a Zero Determinant Mean?

Consider:

$$
A=\begin{bmatrix}2&4\\ 1&2\end{bmatrix}
$$

$$
\det(A)=2\times2-4\times1=0
$$

The first row is twice the second. The rows are linearly dependent. Geometrically, this transformation collapses a two-dimensional region onto a line, leaving zero area.

A matrix with zero determinant is **singular** and cannot be inverted.

For a system $Ax=b$, a singular coefficient matrix cannot give a unique solution. Depending on `b`, the system may have no solution or infinitely many.

![Three plots of the unit square under matrices with determinant +5, -10, and 0](matrix-guide-figures/fig-mg-det-sign.svg)

**The sign of the determinant records orientation, and a zero determinant collapses the plane onto a line.** Read left to right: the indigo arc shows the turn from $e_1$ to $e_2$, which keeps its direction for $A$, reverses for $B$, and disappears for $S$. Computed by `matrix-guide-figures/src/figs-a.mjs`.

## 16. How Vectors Relate to Determinants

Take two vectors:

$$
v_1=\begin{bmatrix}2\\ 1\end{bmatrix},\qquad
v_2=\begin{bmatrix}3\\ 4\end{bmatrix}
$$

Place them in a matrix as **columns**:

$$
A=\begin{bmatrix}2&3\\ 1&4\end{bmatrix}
$$

Then:

$$
\det(A)=5
$$

The parallelogram spanned by the vectors has area $|5|=5$.

Now take:

$$
v_1=\begin{bmatrix}2\\ 1\end{bmatrix},\qquad
v_2=\begin{bmatrix}4\\ 2\end{bmatrix}=2v_1
$$

The vectors lie on the same line, so the spanned parallelogram has zero area:

$$
\det\begin{bmatrix}2&4\\ 1&2\end{bmatrix}=0
$$

**Rule:** For `n` vectors in `n` dimensions, a nonzero determinant means the vectors are linearly independent. A zero determinant means they are dependent.

![The unit square and the parallelogram it becomes under A, with areas 1 and 5](matrix-guide-figures/fig-mg-area-scaling.svg)

**A 2×2 matrix with determinant 5 turns the unit square into a parallelogram of area 5.** Read left to right: the columns of $A$, $(2,1)$ and $(3,4)$, are exactly where $e_1$ and $e_2$ land, and they are the two sides of the parallelogram. Computed by `matrix-guide-figures/src/figs-a.mjs`.

## 17. Calculating a 3 × 3 Determinant

For:

$$
A=\begin{bmatrix}a&b&c\\ d&e&f\\ g&h&i\end{bmatrix}
$$

Expand along the first row:

$$
\det(A)=a(ei-fh)-b(di-fg)+c(dh-eg)
$$

Example:

$$
A=\begin{bmatrix}1&2&3\\ 0&1&4\\ 5&6&0\end{bmatrix}
$$

$$
\begin{aligned}
\det(A)&=1(1\times0-4\times6)\\
&\quad-2(0\times0-4\times5)\\
&\quad+3(0\times6-1\times5)\\
&=-24+40-15=\boxed{1}
\end{aligned}
$$

A determinant of 1 means volume is preserved. The transformation may still shear, rotate, stretch, or compress individual directions.

## 18. Calculate a Determinant with NumPy

Install:

```bash
pip install numpy
```

Example:

```python
import numpy as np

# Create a square matrix.
A = np.array([[2, 3],
              [1, 4]])

# Compute its determinant.
det_A = np.linalg.det(A)

print("Matrix A:")
print(A)
print("Determinant:", det_A)
```

Mathematically, the answer is exactly `5`. Floating-point output may be `5.000000000000001` or another close value.

## 19. Calculate a Determinant with PyTorch

```python
import torch

# Double precision reduces rounding error for this example.
A = torch.tensor([[2.0, 3.0],
                  [1.0, 4.0]], dtype=torch.float64)

# torch.linalg.det requires a square matrix.
det_A = torch.linalg.det(A)
print("Determinant:", det_A.item())  # Approximately 5.0
```

### CUDA-capable GPU example

```python
import torch

# Fall back to CPU if CUDA is unavailable.
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", device)

A = torch.tensor([[2.0, 3.0],
                  [1.0, 4.0]],
                 dtype=torch.float64,
                 device=device)

print("Determinant:", torch.linalg.det(A).item())
```

For tiny matrices, GPU overhead may outweigh acceleration. GPUs are more attractive for sufficiently large or batched workloads.

## 20. Singular Matrices in Python

```python
import numpy as np

A = np.array([[2.0, 4.0],
              [1.0, 2.0]])

det_A = np.linalg.det(A)
print("Determinant:", det_A)

if np.isclose(det_A, 0.0):
    print("Determinant is approximately zero.")
else:
    print("Determinant is not approximately zero.")
```

This example is singular, but **checking whether a determinant is near zero is not a generally reliable numerical singularity test**. Its magnitude depends on matrix scale and dimension.

Better diagnostics include:

```python
print("Rank:", np.linalg.matrix_rank(A))
print("Condition number:", np.linalg.cond(A))
```

## 21. Determinant Versus Dot Product

Take:

$$
a=\begin{bmatrix}2\\ 3\end{bmatrix},\qquad
b=\begin{bmatrix}4\\ 5\end{bmatrix}
$$

The **dot product** is:

$$
a\cdot b=2\times4+3\times5=23
$$

It relates to vector alignment:

$$
a\cdot b=\Vert a\Vert\Vert b\Vert\cos\theta
$$

Put the vectors into a matrix as columns:

$$
M=\begin{bmatrix}2&4\\ 3&5\end{bmatrix}
$$

The **determinant** is:

$$
\det(M)=2\times5-4\times3=-2
$$

| Property | Dot product | Determinant |
|---|---|---|
| Input | Two equal-length vectors | Square matrix |
| Output | Scalar | Scalar |
| Interpretation | Magnitude and alignment | Signed area/volume scaling |
| Typical AI usage | Embeddings and attention | Probability transformations and matrix analysis |
| Can be negative or zero? | Yes | Yes |

Dot products are far more common in everyday deep-learning calculations.

## 22. DICE Example: Programme Embeddings

Imagine two simplified two-dimensional programme embeddings:

```python
programme_A = [0.8, 0.6]
programme_B = [0.4, 0.3]
```

Their dot product is:

$$
A\cdot B=0.8\times0.4+0.6\times0.3=0.5
$$

Construct a matrix:

$$
M=\begin{bmatrix}0.8&0.4\\ 0.6&0.3\end{bmatrix}
$$

Its determinant is:

$$
\det(M)=0.8\times0.3-0.4\times0.6=0
$$

The vectors are linearly dependent because $B=0.5A$. Their cosine similarity is 1, meaning they point in the same direction.

**Do not use determinant as a semantic-similarity metric.** In DICE programme discovery, embedding search would normally use cosine similarity or dot products. A zero determinant indicates linear dependence, not semantic similarity by itself.

## 23. Systems of Linear Equations

> **In plain words:** A linear system asks: *which input $x$ does the matrix turn into the output $b$?* There is exactly one answer when the matrix does not squash space ($\det\ne0$).

Almost every ML training procedure can be traced back to solving or approximating

$$
Ax=b
$$

### 23.1 A concrete example

$$
\begin{aligned}2x+y&=5\\ x+3y&=10\end{aligned}
\quad\Longleftrightarrow\quad
\begin{bmatrix}2&1\\ 1&3\end{bmatrix}\begin{bmatrix}x\\ y\end{bmatrix}=\begin{bmatrix}5\\ 10\end{bmatrix}
$$

$\det(A)=2\cdot3-1\cdot1=5\ne0$, so there is exactly one solution: $x=1,\ y=3$. Check: $2(1)+3=5$ ✓ and $1+3(3)=10$ ✓.

**Geometric picture:** each equation is a line; the solution is where the lines cross. Column picture: find the combination of the columns $`\begin{bmatrix}2\\ 1\end{bmatrix}`$ and $`\begin{bmatrix}1\\ 3\end{bmatrix}`$ that produces $`\begin{bmatrix}5\\ 10\end{bmatrix}`$.

![The system as two crossing lines and as a weighted sum of two column vectors](matrix-guide-figures/fig-mg-system-pictures.svg)

**The same system is two crossing lines in the row picture and one weighted sum of columns in the column picture.** Read left to right: both pictures land on the answer $(x,y)=(1,3)$, the right one as $1\cdot\text{col}_1+3\cdot\text{col}_2=b$. Computed by `matrix-guide-figures/src/figs-a.mjs`.

### 23.2 Gaussian elimination

Use row operations to convert $A$ to upper-triangular form, then back-substitute.

$$
\left[\begin{array}{cc|c}2&1&5\\ 1&3&10\end{array}\right]
\xrightarrow{R_2\leftarrow R_2-\tfrac12R_1}
\left[\begin{array}{cc|c}2&1&5\\ 0&2.5&7.5\end{array}\right]
$$

Back-substitute: $2.5y=7.5\Rightarrow y=3$, then $2x+3=5\Rightarrow x=1$.

The product of the pivots gives the determinant: $2\times2.5=5$ ✓. This is exactly how `np.linalg.det` works internally (via LU factorisation, Section 53).

### 23.3 The three possible outcomes

| Situation | $\det(A)$ | Number of solutions | Picture (2D) |
|---|---|---|---|
| Independent equations | $\ne0$ | Exactly one | Two lines cross |
| Contradictory (parallel lines) | $=0$ | None | Parallel, never meet |
| Redundant (same line) | $=0$ | Infinitely many | Lines overlap |

Example of no solution: $x+y=1,\ 2x+2y=5$ — the matrix $`\begin{bmatrix}1&1\\ 2&2\end{bmatrix}`$ is singular and $b$ is not in its column space.

![Two lines crossing once, two parallel lines, and two lines that coincide](matrix-guide-figures/fig-mg-system-cases.svg)

**A square linear system has one solution when the determinant is not zero, and none or infinitely many when it is zero.** Read left to right: the second and third plots have $\det=0$; the lines are parallel, or the same line. Computed by `matrix-guide-figures/src/figs-a.mjs`.

### 23.4 Solve in code

```python
import numpy as np

A = np.array([[2., 1.], [1., 3.]])
b = np.array([5., 10.])

x = np.linalg.solve(A, b)
print(x)                         # [1. 3.]
print(np.allclose(A @ x, b))     # True
```

### 23.5 More equations than unknowns: least squares

In real ML there are usually **many more data points than parameters**, so $Ax=b$ has no exact solution. We instead minimise the error:

$$
\min_x\Vert Ax-b\Vert_2^2
$$

Setting the gradient to zero gives the **normal equations**:

$$
\boxed{A^TAx=A^Tb\quad\Longrightarrow\quad x=(A^TA)^{-1}A^Tb}
$$

**Worked example — fit a line $y=\beta_0+\beta_1t$ through $(1,1),(2,2),(3,2)$:**

$$
X=\begin{bmatrix}1&1\\ 1&2\\ 1&3\end{bmatrix},\quad y=\begin{bmatrix}1\\ 2\\ 2\end{bmatrix}
$$

$$
X^TX=\begin{bmatrix}3&6\\ 6&14\end{bmatrix},\quad X^Ty=\begin{bmatrix}5\\ 11\end{bmatrix},\quad \det(X^TX)=42-36=6
$$

$$
\beta=\frac16\begin{bmatrix}14&-6\\ -6&3\end{bmatrix}\begin{bmatrix}5\\ 11\end{bmatrix}
=\frac16\begin{bmatrix}4\\ 3\end{bmatrix}=\begin{bmatrix}0.667\\ 0.5\end{bmatrix}
$$

So the best line is $y\approx0.667+0.5t$.

```python
import numpy as np

t = np.array([1., 2., 3.])
y = np.array([1., 2., 2.])
X = np.column_stack([np.ones_like(t), t])   # add bias column of ones

beta_normal = np.linalg.solve(X.T @ X, X.T @ y)      # normal equations
beta_lstsq, *_ = np.linalg.lstsq(X, y, rcond=None)   # preferred, numerically stable
print(beta_normal)   # [0.66666667 0.5       ]
print(beta_lstsq)    # [0.66666667 0.5       ]
```

**Notice the determinant here:** $\det(X^TX)=6\ne0$ means the features are independent. If two feature columns were duplicates (**multicollinearity**), $X^TX$ would be singular, the normal equations would fail, and you would need regularisation (Section 50).

**Prefer `lstsq` (QR/SVD based) over the normal equations:** forming $X^TX$ squares the condition number and amplifies numerical error.

## 24. Rank, Span, Basis, and the Four Fundamental Subspaces

> **In plain words:** Rank counts how many independent directions a matrix really uses. A matrix with three columns but rank 2 is secretly doing only two directions' worth of work.

### 24.1 Linear combinations, span, independence

- A **linear combination** of vectors $v_1,\dots,v_k$ is $c_1v_1+\dots+c_kv_k$.
- The **span** is the set of all such combinations (a line, plane, or higher-dimensional flat through the origin).
- Vectors are **linearly independent** if none can be written using the others. Equivalent: $c_1v_1+\dots+c_kv_k=0$ only when all $c_i=0$.
- A **basis** is a set of independent vectors whose span is the whole space. The number of basis vectors is the **dimension**.

### 24.2 Rank

The **rank** of a matrix is the number of linearly independent columns, which always equals the number of linearly independent rows. It is the dimension of what the matrix can reach.

$$
A=\begin{bmatrix}1&2&3\\ 2&4&6\\ 1&0&1\end{bmatrix}
$$

Row 2 is $2\times$ row 1, so only two rows are independent: $\text{rank}(A)=2$. Also $\det(A)=0$ (check: $1(4-0)-2(2-6)+3(0-4)=4+8-12=0$ ✓).

```python
import numpy as np

A = np.array([[1, 2, 3],
              [2, 4, 6],
              [1, 0, 1]], dtype=float)
print("rank:", np.linalg.matrix_rank(A))   # 2
print("det :", np.linalg.det(A))           # ~0
```

**Rank rules:**

- $\text{rank}(A)\le\min(m,n)$.
- A square `n × n` matrix is invertible **iff** $\text{rank}=n$ (called *full rank*) **iff** $\det\ne0$.
- $\text{rank}(AB)\le\min(\text{rank}(A),\text{rank}(B))$: multiplying can never create new dimensions.

### 24.3 The four fundamental subspaces (Strang's picture)

For an `m × n` matrix $A$ with rank $r$:

| Subspace | Lives in | Dimension | Meaning |
|---|---|---|---|
| **Column space** $C(A)$ | $\mathbb{R}^m$ | $r$ | All possible outputs $Ax$ |
| **Null space** $N(A)$ | $\mathbb{R}^n$ | $n-r$ | Inputs that map to 0 (information destroyed) |
| **Row space** $C(A^T)$ | $\mathbb{R}^n$ | $r$ | Directions in the input that actually matter |
| **Left null space** $N(A^T)$ | $\mathbb{R}^m$ | $m-r$ | Outputs that can never be produced |

**Rank–nullity theorem:** $\text{rank}(A)+\dim N(A)=n$.

**Intuition for ML:** a layer `W: 1000 → 10` has rank at most 10, so at least 990 input dimensions are in its null space — the layer is *deliberately blind* to them. Compression is exactly discarding null-space directions.

```python
import numpy as np
from scipy.linalg import null_space

A = np.array([[1., 2., 3.],
              [2., 4., 6.],
              [1., 0., 1.]])
N = null_space(A)
print(N.shape)                  # (3, 1)  -> nullity 1 = 3 - rank 2
print(np.allclose(A @ N, 0))    # True
```

![A rank 2 matrix in 3D: its columns span a plane and the null vector maps to the origin](matrix-guide-figures/fig-mg-column-space-3d.svg)

**A rank 2 matrix in 3D sends every input onto one plane and squeezes the null vector to the origin.** Read from the origin: col1 and col2 span the violet plane, col3 lies inside it, and the rose arrow is the direction that is lost. Computed by `matrix-guide-figures/src/figs-b.mjs`.

### 24.4 Why rank matters in AI

| Situation | Role of rank |
|---|---|
| Duplicate/correlated features | Low rank of $X$ means redundant features and unstable regression |
| LoRA fine-tuning | Weight *updates* are assumed to be low rank |
| Embedding collapse | An embedding matrix of low effective rank means the model uses few directions |
| Compression (SVD, PCA) | Keep the top-$k$ directions: a rank-$k$ approximation |
| Recommender systems | User × item matrix is approximated by a low-rank product |
| Attention | Score matrix $QK^T$ has rank at most $d_k$, regardless of sequence length |

## 25. Determinant and Matrix Inverse

> **In plain words:** The inverse is the matrix's "undo" button. It exists only when the matrix loses no information, that is when $\det\ne0$.

If:

$$
y=Ax
$$

and `A` is invertible, then:

$$
x=A^{-1}y
$$

For a `2 × 2` matrix:

$$
A^{-1}=\frac{1}{ad-bc}
\begin{bmatrix}d&-b\\ -c&a\end{bmatrix}
$$

The denominator is the determinant, so an inverse exists only when:

$$
\boxed{\det(A)\ne0}
$$

In numerical code, prefer solving the system directly:

```python
x = np.linalg.solve(A, b)
```

rather than explicitly computing:

```python
x = np.linalg.inv(A) @ b
```

## 26. The Matrix Inverse and the Pseudo-Inverse

> **In plain words:** In code we rarely build an inverse. We *solve* the system, or use the pseudo-inverse when the matrix is not square or loses information.

### 26.1 Definition and rules

$A^{-1}$ satisfies $AA^{-1}=A^{-1}A=I$ and exists only for square matrices with $\det\ne0$ (equivalently, full rank).

| Rule | Formula |
|---|---|
| Inverse of a product | $(AB)^{-1}=B^{-1}A^{-1}$ |
| Inverse of a transpose | $(A^T)^{-1}=(A^{-1})^T$ |
| Inverse of a diagonal matrix | Reciprocals of the diagonal entries |
| Inverse of an orthogonal matrix | $Q^{-1}=Q^T$ |
| Determinant of an inverse | $\det(A^{-1})=1/\det(A)$ |

### 26.2 Worked 3 × 3 inverse by hand (Gauss–Jordan)

You rarely do this by hand in practice, but doing it once builds intuition. Reduce $[A\mid I]$ to $[I\mid A^{-1}]$.

For the matrix from Section 17, $`A=\begin{bmatrix}1&2&3\\ 0&1&4\\ 5&6&0\end{bmatrix}`$ with $\det(A)=1$:

$$
A^{-1}=\begin{bmatrix}-24&18&5\\ 20&-15&-4\\ -5&4&1\end{bmatrix}
$$

Because $\det(A)=1$, the inverse has integer entries (the adjugate divided by 1).

```python
import numpy as np

A = np.array([[1, 2, 3],
              [0, 1, 4],
              [5, 6, 0]], dtype=float)
A_inv = np.linalg.inv(A)
print(np.round(A_inv))
# [[-24.  18.   5.]
#  [ 20. -15.  -4.]
#  [ -5.   4.   1.]]
print(np.allclose(A @ A_inv, np.eye(3)))   # True
```

### 26.3 The Moore–Penrose pseudo-inverse $A^+$

For non-square or singular matrices, the pseudo-inverse gives the "best possible inverse". It returns the **minimum-norm least-squares solution** of $Ax=b$:

$$
x=A^+b,\qquad A^+=V\Sigma^+U^T\ \ (\text{from the SVD } A=U\Sigma V^T)
$$

where $\Sigma^+$ reciprocates the non-zero singular values and leaves zeros alone.

```python
import numpy as np

A = np.array([[1., 2.],
              [3., 4.],
              [5., 6.]])            # 3x2, no ordinary inverse
b = np.array([1., 2., 3.])
x = np.linalg.pinv(A) @ b
print(x)                             # [0. 0.5]
print(np.allclose(A @ x, b))         # True (b lies in the column space)
```

**Rule of thumb:** in code, use `np.linalg.solve` for square systems, `np.linalg.lstsq` for tall systems, and `np.linalg.pinv` for rank-deficient problems. Avoid `np.linalg.inv` unless you really need the inverse itself.

## 27. Determinant Toolbox: Rules You Can Use in Calculations

> **In plain words:** These are shortcuts for working with determinants without expanding everything from scratch.

Section 12 explained what a determinant means. These rules let you calculate and reason with it quickly.

| Rule | Formula | Why it is useful |
|---|---|---|
| Product | $\det(AB)=\det(A)\det(B)$ | Composition multiplies scaling factors |
| Transpose | $\det(A^T)=\det(A)$ | Rows and columns behave the same |
| Inverse | $\det(A^{-1})=1/\det(A)$ | Inverse undoes the scaling |
| Scalar | $\det(cA)=c^n\det(A)$ for `n × n` | Scaling every entry by `c` scales volume by $c^n$, *not* $c$ |
| Triangular / diagonal | product of diagonal entries | Fast calculation |
| Swap two rows | sign flips | Orientation reverses |
| Multiply one row by `c` | determinant multiplies by `c` | Stretch one direction |
| Add a multiple of one row to another | unchanged | This is why elimination is safe |
| Identical or proportional rows | $=0$ | Dependent rows |
| Eigenvalues | $\det(A)=\prod\lambda_i$ | Link to Section 32 |
| Singular values | $\lvert\det(A)\rvert=\prod\sigma_i$ | Link to Section 34 |
| Orthogonal matrix | $\det(Q)=\pm1$ | Rotations and reflections |
| Sum | $\det(A+B)\ne\det(A)+\det(B)$ | Determinant is **not** linear |

### 27.1 Worked verification

$$
A=\begin{bmatrix}2&3\\ 1&4\end{bmatrix},\quad B=\begin{bmatrix}1&3\\ 4&2\end{bmatrix}
$$

From Section 13: $\det(A)=5$, $\det(B)=-10$.

$$
AB=\begin{bmatrix}2\cdot1+3\cdot4&2\cdot3+3\cdot2\\ 1\cdot1+4\cdot4&1\cdot3+4\cdot2\end{bmatrix}=\begin{bmatrix}14&12\\ 17&11\end{bmatrix}
$$

$$
\det(AB)=14\cdot11-12\cdot17=154-204=-50=5\times(-10)\ \checkmark
$$

```python
import numpy as np

A = np.array([[2., 3.], [1., 4.]])
B = np.array([[1., 3.], [4., 2.]])
d = np.linalg.det

print(np.isclose(d(A @ B), d(A) * d(B)))        # True  (-50)
print(np.isclose(d(A.T), d(A)))                 # True
print(np.isclose(d(np.linalg.inv(A)), 1/d(A)))  # True
print(np.isclose(d(3 * A), 3**2 * d(A)))        # True  (c^n, n = 2)
print(np.isclose(d(A + B), d(A) + d(B)))        # False: det is not additive
```

### 27.2 Determinant by row reduction (the practical method)

Convert to triangular form tracking row swaps, then multiply the diagonal.

$$
\begin{bmatrix}1&2&3\\ 0&1&4\\ 5&6&0\end{bmatrix}
\xrightarrow{R_3\leftarrow R_3-5R_1}
\begin{bmatrix}1&2&3\\ 0&1&4\\ 0&-4&-15\end{bmatrix}
\xrightarrow{R_3\leftarrow R_3+4R_2}
\begin{bmatrix}1&2&3\\ 0&1&4\\ 0&0&1\end{bmatrix}
$$

No swaps, so $\det=1\times1\times1=1$ ✓ (matches Section 17). This method costs $O(n^3)$, whereas cofactor expansion costs $O(n!)$ and is unusable beyond tiny matrices.

### 27.3 Cofactor expansion (when it is handy)

Expanding along any row or column works. Choose the row or column with the most zeros:

$$
\det\begin{bmatrix}3&0&0\\ 2&5&0\\ 7&1&4\end{bmatrix}=3\cdot(5\cdot4-0\cdot1)=60
$$

(consistent with the triangular rule: $3\cdot5\cdot4=60$).

### 27.4 Determinant of a block matrix

For block-triangular matrices:

$$
\det\begin{bmatrix}A&B\\ 0&D\end{bmatrix}=\det(A)\det(D)
$$

This is used to simplify Gaussian and covariance-block computations.

### 27.5 The determinant and the log-determinant in ML

- Multivariate Gaussian: needs $\log|\Sigma|$ (Section 52).
- Normalizing flows: need $\log|\det J|$, so architectures are designed to make $J$ triangular, whose log-determinant is $\sum\log|\text{diagonal}|$ — cost $O(n)$ instead of $O(n^3)$.
- Gaussian processes and Bayesian linear models: the marginal likelihood contains $\log|K|$.

For a positive-definite matrix, compute it cheaply and stably from its Cholesky factor $L$ ($\Sigma=LL^T$):

$$
\log|\Sigma|=2\sum_i\log L_{ii}
$$

```python
import numpy as np

Sigma = np.array([[4., 2.], [2., 3.]])
L = np.linalg.cholesky(Sigma)
print(2 * np.log(np.diag(L)).sum())      # 2.0794...
print(np.linalg.slogdet(Sigma)[1])       # same: log(8)
```

## 28. Orthogonality, Projections, Gram–Schmidt, and QR

> **In plain words:** *Orthogonal* means "at a right angle". *Projecting* means dropping a perpendicular, like the shadow of one vector on another. Least squares is exactly this shadow idea.

### 28.1 Orthogonal vectors and projections

Vectors are **orthogonal** if $a\cdot b=0$. The projection of $b$ onto the direction $a$:

$$
\mathrm{proj}_a(b)=\frac{a\cdot b}{a\cdot a}\ a
$$

Example: project $b=(3,4)$ onto $a=(1,0)$: $\frac{3}{1}(1,0)=(3,0)$. The leftover $(0,4)$ is orthogonal to $a$.

### 28.2 Projection matrix

Projection onto the column space of $A$:

$$
P=A(A^TA)^{-1}A^T,\qquad P^2=P,\quad P=P^T
$$

**Link to regression:** the fitted values $\hat y=X\hat\beta=Py$ are the **projection of $y$ onto the column space of $X$**. Least squares *is* orthogonal projection. The residual $y-\hat y$ is orthogonal to every feature column.

```python
import numpy as np

X = np.column_stack([np.ones(3), [1., 2., 3.]])
y = np.array([1., 2., 2.])
P = X @ np.linalg.inv(X.T @ X) @ X.T
y_hat = P @ y
residual = y - y_hat
print(np.round(y_hat, 4))                 # [1.1667 1.6667 2.1667]
print(np.allclose(X.T @ residual, 0))     # True: residual is orthogonal to the features
print(np.allclose(P @ P, P))              # True: projecting twice changes nothing
```

![Least squares fit and the projection of b onto the line through a](matrix-guide-figures/fig-mg-lstsq-projection.svg)

**Least squares drops a perpendicular: the best fit is the projection of the data onto what the model can reach.** Read left to right: the line fit on the left is the same operation as the vector projection on the right, and the dashed rose residuals are perpendicular to the model space. Computed by `matrix-guide-figures/src/figs-a.mjs`.

### 28.3 Gram–Schmidt and QR decomposition

Gram–Schmidt turns any independent set of vectors into an orthonormal set. In matrix form, this is the **QR decomposition**:

$$
A=QR
$$

where $Q$ has orthonormal columns and $R$ is upper triangular.

**Why you care:** QR is the numerically stable way to solve least squares, to compute orthonormal bases, and is the engine inside the QR algorithm for eigenvalues. Orthogonal weight initialisation in deep networks is commonly produced via QR of a random Gaussian matrix.

```python
import numpy as np

A = np.random.randn(5, 3)
Q, R = np.linalg.qr(A)            # reduced QR: Q is 5x3, R is 3x3
print(np.allclose(Q.T @ Q, np.eye(3)))   # True
print(np.allclose(Q @ R, A))             # True
```

### 28.4 Why orthogonal matrices are loved in deep learning

- They preserve vector length: $\Vert Qx\Vert=\Vert x\Vert$, so activations and gradients neither explode nor vanish when passing through them.
- Their inverse is free ($Q^T$).
- Their condition number is exactly 1 (perfectly conditioned).

This is the motivation behind orthogonal initialisation and orthogonal/unitary RNNs.

## 29. Matrix Cheat Sheet — Intermediate

| I need to… | Use | NumPy |
|---|---|---|
| Solve $Ax=b$, `A` square | LU | `np.linalg.solve(A, b)` |
| Fit a model with many more rows than columns | QR/SVD least squares | `np.linalg.lstsq(X, y, rcond=None)` |
| Handle rank-deficient or non-square | pseudo-inverse | `np.linalg.pinv(A)` |
| Check independence of features | rank | `np.linalg.matrix_rank(X)` |
| Measure sensitivity to noise | condition number | `np.linalg.cond(A)` |
| Log-determinant of covariance | slogdet / Cholesky | `np.linalg.slogdet(S)` |
| Orthonormal basis | QR | `np.linalg.qr(A)` |
| Cosine similarity of a batch | normalise then `@` | `E_unit @ E_unit.T` |

## 30. Mini Exercises (Basic and Intermediate)

Try each by hand, then check in NumPy. Answers are directly below the questions.

1. Compute $`\begin{bmatrix}1&2\\ 0&1\end{bmatrix}\begin{bmatrix}3\\ 4\end{bmatrix}`$.
2. If `A` is `5 × 3` and `B` is `3 × 7`, what is the shape of `AB`? Of `(AB)ᵀ`? Can you compute `BA`?
3. Compute $`\det\begin{bmatrix}3&1\\ 6&2\end{bmatrix}`$. What does the result say about the columns?
4. Find the rank of $`\begin{bmatrix}1&2&3\\ 2&4&6\\ 3&6&9\end{bmatrix}`$.
5. If $\det(A)=4$ and `A` is `3 × 3`, what is $\det(2A)$? What is $\det(A^{-1})$?
6. Why can two stacked linear layers with no activation be replaced by one layer?

### Answers to the exercises

1. $`\begin{bmatrix}1\cdot3+2\cdot4\\ 0\cdot3+1\cdot4\end{bmatrix}=\begin{bmatrix}11\\ 4\end{bmatrix}`$ (a shear applied to $(3,4)$).
2. `AB` is `5 × 7`; `(AB)ᵀ` is `7 × 5`. `BA` is **not** defined: `(3×7)(5×3)` has mismatched inner dimensions `7` and `5`.
3. $3\cdot2-1\cdot6=0$. The columns $(3,6)$ and $(1,2)$ are proportional, so the matrix is singular, collapsing the plane onto a line.
4. Rank 1: every row is a multiple of $(1,2,3)$.
5. $\det(2A)=2^3\cdot4=32$ and $\det(A^{-1})=1/4$.
6. $W_2(W_1x)=(W_2W_1)x$ by associativity, so their composition is one matrix; depth only helps if a nonlinearity sits between layers.

---

# Part 3: Advanced: Covariance, Eigenvalues, SVD, PCA, and Matrix Calculus

**Goal:** learn the tools that explain how data and models behave: covariance, eigenvalues, the SVD, PCA, and derivatives of matrices.

**Sections:** 31–39. **Suggested pace:** weeks 5–7. Take one section at a time and run the code.

**Prerequisites:** Parts 1 and 2. Everything here builds on matrix multiplication, transformations, rank, and the determinant.

**You will be able to:** compute and interpret eigenvalues and eigenvectors; recognise positive-definite matrices; use the SVD for compression and conditioning; implement PCA; derive and check gradients for a linear layer.

**Checkpoint:** Section 39.

## 31. Covariance Matrices: How Data Spreads

> **In plain words:** Covariance records how two measurements move together (both rise together: positive; one rises while the other falls: negative). The covariance matrix collects every such pair for a whole dataset.

Covariance measures how two variables vary together. For two variables:

$$
\Sigma=\begin{bmatrix}
\sigma_x^2&\mathrm{Cov}(x,y)\\
\mathrm{Cov}(x,y)&\sigma_y^2
\end{bmatrix}
$$

Example:

$$
\Sigma=\begin{bmatrix}4&2\\ 2&3\end{bmatrix}
$$

$$
\det(\Sigma)=4\times3-2\times2=8
$$

For a positive-definite covariance matrix, its determinant is related to the distribution's overall uncertainty volume. In two dimensions, the area of a fixed-probability Gaussian ellipse is proportional to:

$$
\sqrt{\det(\Sigma)}
$$

It is **not** directly proportional to the determinant itself. Compare determinants only for the same variables, units, and dimensionality.

## 32. Eigenvalues and Eigenvectors

> **In plain words:** Most arrows change direction when a matrix acts on them. An *eigenvector* is a special arrow that only gets longer or shorter; its *eigenvalue* says by how much (a negative value also flips it).

### 32.1 The core idea

Most vectors change direction when multiplied by a matrix. Special vectors, **eigenvectors**, only get stretched or flipped:

$$
\boxed{Av=\lambda v}
$$

$v\ne0$ is an **eigenvector** and the scalar $\lambda$ is its **eigenvalue**. The eigenvalue is the stretch factor along that special direction.

### 32.2 How to compute them (2 × 2 by hand)

Rewrite as $(A-\lambda I)v=0$. A non-zero $v$ exists only if $A-\lambda I$ is singular, i.e.

$$
\det(A-\lambda I)=0\qquad\text{(the characteristic equation)}
$$

**Example:**

$$
A=\begin{bmatrix}2&1\\ 1&2\end{bmatrix},\qquad
\det\begin{bmatrix}2-\lambda&1\\ 1&2-\lambda\end{bmatrix}=(2-\lambda)^2-1=\lambda^2-4\lambda+3=0
$$

$$
(\lambda-3)(\lambda-1)=0\ \Rightarrow\ \lambda_1=3,\ \lambda_2=1
$$

Eigenvectors:

- For $\lambda=3$:

$$
(A-3I)v=\begin{bmatrix}-1&1\\ 1&-1\end{bmatrix}v=0
\ \Rightarrow\
v_1=\begin{bmatrix}1\\ 1\end{bmatrix}
$$

- For $\lambda=1$:

$$
(A-I)v=\begin{bmatrix}1&1\\ 1&1\end{bmatrix}v=0
\ \Rightarrow\
v_2=\begin{bmatrix}1\\ -1\end{bmatrix}
$$

**Geometric meaning:** this matrix stretches by 3 along the diagonal $(1,1)$ and by 1 along $(1,-1)$. It turns the unit circle into an ellipse whose axes point along the eigenvectors.

```python
import numpy as np

A = np.array([[2., 1.], [1., 2.]])
vals, vecs = np.linalg.eigh(A)      # eigh: for symmetric matrices (real, sorted)
print(vals)                          # [1. 3.]
print(vecs)                          # columns are unit-length eigenvectors
print(np.allclose(A @ vecs[:, 1], vals[1] * vecs[:, 1]))   # True
```

![The unit circle and the ellipse it becomes, with eigenvectors along the ellipse axes](matrix-guide-figures/fig-mg-eigen-ellipse.svg)

**Eigenvectors keep their direction under A and become the axes of the ellipse that A makes from the unit circle.** Read left to right: the olive eigenvectors only change length, while the blue vector $u$ turns toward a new direction. Computed by `matrix-guide-figures/src/figs-b.mjs`.

### 32.3 Two beautiful identities

For any square matrix with eigenvalues $\lambda_1,\dots,\lambda_n$:

$$
\boxed{\det(A)=\prod_i\lambda_i\qquad\mathrm{tr}(A)=\sum_i\lambda_i}
$$

Check: $\det=3\cdot1=3$ ✓ ($2\cdot2-1\cdot1=3$) and $\mathrm{tr}=3+1=4$ ✓ ($2+2$).

**This is the deepest meaning of the determinant**: it is the product of how much the matrix stretches along each of its eigen-directions. A zero eigenvalue means a collapsed direction, hence $\det=0$.

Covariance check from Section 31: $`\Sigma=\begin{bmatrix}4&2\\ 2&3\end{bmatrix}`$ has eigenvalues $\frac{7\pm\sqrt{17}}{2}\approx5.56,\ 1.44$, and $5.56\times1.44\approx8=\det(\Sigma)$ ✓.

### 32.4 Diagonalisation and matrix powers

If $A$ has $n$ independent eigenvectors, stack them as columns of $V$ and eigenvalues on the diagonal of $\Lambda$:

$$
A=V\Lambda V^{-1}\quad\Longrightarrow\quad A^k=V\Lambda^kV^{-1}
$$

Raising a matrix to a power only requires raising the eigenvalues to that power. For symmetric matrices, $V$ is orthogonal, so $A=Q\Lambda Q^T$ (the **spectral theorem**).

### 32.5 Which matrices behave nicely?

| Matrix type | Eigenvalues | Eigenvectors |
|---|---|---|
| Symmetric (covariance, Hessian) | All real | Orthogonal |
| Positive definite | All $>0$ | Orthogonal (if symmetric) |
| Orthogonal / rotation | Magnitude 1 (may be complex) | — |
| Stochastic (Markov) | Largest is 1 | Stationary distribution |
| General real matrix | May be complex | May be fewer than $n$ |

A pure 2D rotation has **no real eigenvector** (no direction is preserved); its eigenvalues are complex, $e^{\pm i\theta}$.

### 32.6 Power iteration: finding the dominant eigenvector

Repeatedly multiply a random vector by $A$ and normalise; it converges to the eigenvector with the largest $|\lambda|$. This is the idea behind Google's original PageRank.

```python
import numpy as np

def power_iteration(A, iters=100):
    v = np.random.randn(A.shape[0])
    for _ in range(iters):
        v = A @ v
        v /= np.linalg.norm(v)
    return v @ A @ v, v        # Rayleigh quotient gives the eigenvalue

A = np.array([[2., 1.], [1., 2.]])
lam, v = power_iteration(A)
print(round(lam, 6))           # 3.0
print(np.round(np.abs(v), 4))  # [0.7071 0.7071]
```

### 32.7 Where eigenvalues appear in AI/ML

| Topic | Role of eigenvalues/eigenvectors |
|---|---|
| **PCA** | Eigenvectors of the covariance matrix = principal directions; eigenvalues = variance along each |
| **PageRank / spectral ranking** | Dominant eigenvector of the link matrix |
| **Spectral clustering** | Eigenvectors of the graph Laplacian |
| **Exploding/vanishing gradients (RNNs)** | Repeated multiplication by $W$ behaves like $\lambda^t$: $\lvert\lambda\rvert>1$ explodes, $\lvert\lambda\rvert<1$ vanishes |
| **Optimisation (Hessian)** | Eigenvalues of the Hessian describe curvature: all positive = minimum, mixed signs = saddle point |
| **Condition number of the Hessian** | $\lambda_{\max}/\lambda_{\min}$ controls how slow gradient descent is |
| **Stability of dynamical systems / Markov chains** | Eigenvalues with magnitude $<1$ decay |
| **Random-matrix analysis of weights** | Eigenvalue spectrum of $W^TW$ diagnoses training health |

**RNN intuition in code:**

```python
import numpy as np

for scale in (0.9, 1.0, 1.1):
    W = scale * np.eye(2)           # eigenvalues all equal to `scale`
    h = np.array([1., 1.])
    for _ in range(50):
        h = W @ h
    print(scale, np.linalg.norm(h))   # 0.9 -> ~0.007, 1.0 -> 1.41, 1.1 -> ~166
```

![Three spiral plots for eigenvalue magnitudes 0.9, 1.0, and 1.1](matrix-guide-figures/fig-mg-stability.svg)

**Repeated multiplication by W shrinks, keeps, or grows a vector according to the magnitude of its eigenvalues.** Read left to right: each dot is one multiplication, starting at $(2,0)$ and turning 30 degrees per step; only the size factor differs between plots. Computed by `matrix-guide-figures/src/figs-b.mjs`.

## 33. Positive Definite Matrices and Covariance

> **In plain words:** A positive-definite matrix behaves like a positive number: it describes a bowl-shaped surface with one lowest point, and it is what a valid covariance matrix looks like.

### 33.1 Definition

A symmetric matrix $A$ is:

| Name | Condition | Eigenvalues |
|---|---|---|
| Positive definite (PD) | $x^TAx>0$ for all $x\ne0$ | all $>0$ |
| Positive semi-definite (PSD) | $x^TAx\ge0$ | all $\ge0$ |
| Indefinite | takes both signs | mixed signs |

$x^TAx$ is a **quadratic form**: a bowl shape for PD, a flat-bottomed trough for PSD, and a saddle for indefinite.

### 33.2 Why it matters

- **Every covariance matrix is PSD.** $x^T\Sigma x=\mathrm{Var}(w^Tx)\ge0$: a variance cannot be negative.
- If $\Sigma$ is PSD but has a zero eigenvalue, then $\det(\Sigma)=0$: some feature is exactly a linear combination of the others, and the Gaussian density formula in Section 42 breaks (division by zero). This is why practitioners add a small **jitter** $\epsilon I$ (`Sigma + 1e-6 * np.eye(n)`).
- A PD **Hessian** at a critical point means a local minimum; a PD Hessian everywhere means a convex function, so gradient descent finds the global minimum.
- Kernel (Gram) matrices in SVMs and Gaussian processes must be PSD.
- **Gram matrices are always PSD:** $A^TA$ is PSD for any $A$ (since $x^TA^TAx=\Vert Ax\Vert^2\ge0$).

### 33.3 Testing and using PD matrices

```python
import numpy as np

S = np.array([[4., 2.], [2., 3.]])
print(np.linalg.eigvalsh(S))        # [1.438 5.561] -> all positive -> PD

# Cholesky succeeds only for PD matrices. Failure is a quick PD test.
try:
    np.linalg.cholesky(S)
    print("PD")
except np.linalg.LinAlgError:
    print("Not PD")

# Bad "covariance" (duplicate feature) -> singular
X = np.random.randn(100, 1)
X2 = np.hstack([X, 2 * X])          # second column = 2 * first
C = np.cov(X2.T)
print(np.linalg.eigvalsh(C))        # one eigenvalue ~ 0
print(np.linalg.det(C))             # ~ 0
```

### 33.4 Cholesky decomposition: the "square root" of a covariance matrix

$$
\Sigma=LL^T,\qquad L\ \text{lower-triangular}
$$

Uses: fast solves with $\Sigma$, the log-determinant (Section 27.5), and **sampling** from a multivariate Gaussian: if $z\sim\mathcal N(0,I)$, then $\mu+Lz\sim\mathcal N(\mu,\Sigma)$.

```python
import numpy as np

mu = np.array([1., 2.])
Sigma = np.array([[4., 2.], [2., 3.]])
L = np.linalg.cholesky(Sigma)

z = np.random.randn(200000, 2)
samples = mu + z @ L.T
print(np.round(samples.mean(axis=0), 2))     # ~[1. 2.]
print(np.round(np.cov(samples.T), 2))        # ~[[4. 2.] [2. 3.]]
```

This is the reparameterisation trick used in Variational Autoencoders: $z=\mu+L\epsilon$ makes sampling differentiable.

### 33.5 Whitening

Using the eigendecomposition $\Sigma=Q\Lambda Q^T$, the transform $x_{white}=\Lambda^{-1/2}Q^T(x-\mu)$ produces data with identity covariance. Whitening decorrelates features, equalises scales, and speeds up optimisation. Notice it needs $\Lambda^{-1/2}$ — impossible when an eigenvalue is 0, the same singularity problem as $\det=0$.

![Covariance ellipses with two points, and the same picture after whitening](matrix-guide-figures/fig-mg-covariance-whitening.svg)

**Whitening turns covariance ellipses into circles, so ordinary distance in the new space equals Mahalanobis distance in the old one.** Read left to right: points P and Q are equally far from the centre in the left plot, but Q lies against the correlation and is farther once whitened. Computed by `matrix-guide-figures/src/figs-b.mjs`.

## 34. Singular Value Decomposition (SVD)

> **In plain words:** Any matrix is three simple moves: rotate, stretch along the axes, rotate again. The stretch amounts are the singular values; big ones carry the important information.

The SVD is the single most useful matrix factorisation in ML. It works for **every** matrix (any shape, any rank).

### 34.1 Statement

$$
\boxed{A=U\Sigma V^T}
$$

For $A$ of shape `m × n`:

| Factor | Shape | Meaning |
|---|---|---|
| $U$ | `m × m` | Orthogonal; output directions (left singular vectors) |
| $\Sigma$ | `m × n` | Diagonal; singular values $\sigma_1\ge\sigma_2\ge\dots\ge0$ |
| $V^T$ | `n × n` | Orthogonal; input directions (right singular vectors) |

### 34.2 Geometric meaning: any matrix = rotate, stretch, rotate

$$
x\ \xrightarrow{\ V^T\ }\ \text{rotate/reflect}\ \xrightarrow{\ \Sigma\ }\ \text{stretch each axis by }\sigma_i\ \xrightarrow{\ U\ }\ \text{rotate/reflect}
$$

A unit circle becomes an ellipse whose semi-axes have lengths $\sigma_1,\sigma_2$. So:

- $\sigma_1=\Vert A\Vert_2$ is the maximum stretch.
- The determinant (Section 12) is $\lvert\det(A)\rvert=\prod\sigma_i$: the area scaling of the ellipse.
- The **rank** is the number of non-zero singular values.
- The **condition number** is $\kappa=\sigma_{\max}/\sigma_{\min}$ (Section 51).

### 34.3 Worked example

$$
A=\begin{bmatrix}3&0\\ 4&5\end{bmatrix}
$$

$`A^TA=\begin{bmatrix}25&20\\ 20&25\end{bmatrix}`$ has eigenvalues $45$ and $5$, so $\sigma_1=\sqrt{45}=3\sqrt5\approx6.708$ and $\sigma_2=\sqrt5\approx2.236$.

Check against the determinant: $\det(A)=3\cdot5-0\cdot4=15$ and $\sigma_1\sigma_2=3\sqrt5\cdot\sqrt5=15$ ✓.

Condition number: $\kappa=\sigma_1/\sigma_2=3$.

```python
import numpy as np

A = np.array([[3., 0.], [4., 5.]])
U, s, Vt = np.linalg.svd(A)
print(s)                                   # [6.7082 2.2361]
print(np.isclose(np.prod(s), abs(np.linalg.det(A))))   # True: |det| = product of singular values
print(s[0] / s[-1], np.linalg.cond(A))     # 3.0  3.0
print(np.allclose(U @ np.diag(s) @ Vt, A)) # True
```

![The unit circle followed through V transpose, sigma, and U to its final ellipse](matrix-guide-figures/fig-mg-svd-steps.svg)

**Every matrix acts as a rotation, then a stretch along the axes, then another rotation, and the stretches are the singular values.** Read the four plots in order, left to right and top to bottom; the plum dot is one point followed through all steps and ends at $A(1,0)=(3,4)$. Computed by `matrix-guide-figures/src/figs-b.mjs`.

### 34.4 SVD and eigenvalues are related

- $A^TA=V\Sigma^T\Sigma V^T$, so the right singular vectors are the eigenvectors of $A^TA$ and $\sigma_i^2$ are its eigenvalues.
- For a symmetric PSD matrix (like covariance), the SVD **equals** the eigendecomposition.
- For a non-square matrix, eigenvalues do not exist but singular values do. This is why SVD is the general tool.

### 34.5 Low-rank approximation (Eckart–Young theorem)

Writing the SVD as a sum of rank-1 pieces (View 3 of matrix multiplication):

$$
A=\sum_{i=1}^{r}\sigma_i\ u_iv_i^T
$$

Keeping only the top $k$ terms gives the **best possible rank-$k$ approximation** in both Frobenius and spectral norm:

$$
A_k=\sum_{i=1}^{k}\sigma_iu_iv_i^T,\qquad\Vert A-A_k\Vert_F^2=\sum_{i>k}\sigma_i^2
$$

**Storage savings:** an `m × n` matrix needs $mn$ numbers; a rank-$k$ version needs $k(m+n+1)$. For a `1000 × 1000` image, rank 50 stores about $50\times2001\approx100{,}000$ numbers instead of $1{,}000{,}000$ — 10× smaller.

```python
import numpy as np

np.random.seed(0)
# Build a 200x100 matrix that is truly rank 5 plus small noise
signal = np.random.randn(200, 5) @ np.random.randn(5, 100)
A = signal + 0.01 * np.random.randn(200, 100)

U, s, Vt = np.linalg.svd(A, full_matrices=False)
print(np.round(s[:8], 2))        # 5 big values, then tiny noise values

k = 5
A_k = (U[:, :k] * s[:k]) @ Vt[:k, :]
err = np.linalg.norm(A - A_k) / np.linalg.norm(A)
print(f"relative error with rank {k}: {err:.4f}")   # ~0.005
```

### 34.6 Applications of SVD in AI/ML

| Application | How SVD is used |
|---|---|
| **PCA** | Principal components come from the SVD of the centred data matrix |
| **Image/data compression** | Keep top-$k$ singular triplets |
| **LoRA / low-rank adapters** | Fine-tuning updates $\Delta W\approx BA$ with rank $r\ll d$ |
| **Recommender systems** | Factorise the user × item matrix (matrix factorisation, Netflix-prize era) |
| **Latent semantic analysis (LSA)** | SVD of the term × document matrix finds topics |
| **Pseudo-inverse and least squares** | $A^+=V\Sigma^+U^T$ |
| **Noise reduction** | Drop small singular values |
| **Model compression** | Replace a big `W` with two thin matrices |
| **Diagnosing embeddings** | Plot the singular value spectrum to see how many dimensions are really used |
| **Numerical conditioning** | $\sigma_{\max}/\sigma_{\min}$ |

### 34.7 Compressing a weight matrix

A dense layer `W: 4096 × 4096` has $4096^2\approx16.8$M parameters. Replacing it with a rank-$r$ factorisation $W\approx AB$, where $A$ is `4096 × r` and $B$ is `r × 4096`:

| Rank $r$ | Parameters $2\cdot4096\cdot r$ | Fraction of original |
|---|---|---|
| 8 | 65,536 | 0.39% |
| 64 | 524,288 | 3.1% |
| 512 | 4,194,304 | 25% |

LoRA does exactly this for the *update* to the weights, training only $A$ and $B$.

## 35. PCA: Step by Step

> **In plain words:** PCA finds the directions along which the data varies most and keeps only those, compressing the data while losing as little as possible.

Principal Component Analysis finds the directions along which data varies most. It ties together covariance, eigenvectors, SVD, and projection.

### 35.1 The algorithm

1. **Centre** the data: subtract each column's mean, $X_c=X-\bar x$.
2. Compute the covariance matrix $\Sigma=\frac{1}{n-1}X_c^TX_c$.
3. Compute its eigenvectors (principal directions) and eigenvalues (variance along each).
4. Sort by eigenvalue, keep the top $k$ eigenvectors in a matrix $W_k$ (`d × k`).
5. **Project:** $Z=X_cW_k$ gives `n × k` reduced data.

The fraction of variance kept is $\sum_{i\le k}\lambda_i/\sum_i\lambda_i$.

### 35.2 From scratch

```python
import numpy as np

np.random.seed(1)
# 500 points in 2D, strongly correlated
mean = [0, 0]
cov = [[3.0, 2.0],
       [2.0, 2.0]]
X = np.random.multivariate_normal(mean, cov, size=500)

# 1. centre
Xc = X - X.mean(axis=0)

# 2. covariance
Sigma = (Xc.T @ Xc) / (len(Xc) - 1)

# 3. eigendecomposition (symmetric -> eigh)
vals, vecs = np.linalg.eigh(Sigma)
order = np.argsort(vals)[::-1]
vals, vecs = vals[order], vecs[:, order]

print("eigenvalues:", np.round(vals, 2))
print("explained variance ratio:", np.round(vals / vals.sum(), 3))

# 4/5. keep 1 component and project
Z = Xc @ vecs[:, :1]          # (500, 1)
X_back = Z @ vecs[:, :1].T    # reconstruct in 2D
print("reconstruction error:", np.mean((Xc - X_back) ** 2).round(3))
```

![Correlated data with principal axes, and the data projected onto PC1](matrix-guide-figures/fig-mg-pca.svg)

**PCA picks the direction of greatest spread as PC1 and keeps most of the variance by projecting onto it.** Read left to right: the arrows show the axes at two standard deviations, and the dashed lines on the right show points moving onto the PC1 line. The 80 points are seeded synthetic data, so the variances differ a little from the NumPy run above. Computed by `matrix-guide-figures/src/figs-b.mjs`.

### 35.3 The same result via SVD (how libraries do it)

For centred $X_c=U\Sigma V^T$, the principal directions are the columns of $V$ and the variances are $\sigma_i^2/(n-1)$.

```python
U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
print(np.round(s**2 / (len(Xc) - 1), 2))   # equals the eigenvalues above
print(np.round(np.abs(Vt[0]), 3), np.round(np.abs(vecs[:, 0]), 3))  # same direction
```

SVD is preferred because it avoids explicitly forming $X_c^TX_c$ (which squares the condition number).

### 35.4 Connection to the determinant

The total spread of the cloud is $\det(\Sigma)=\prod\lambda_i$: the **generalised variance**. PCA discarding components with tiny $\lambda_i$ is discarding the directions that make $\det(\Sigma)$ nearly zero.

### 35.5 Practical PCA advice

- **Always centre**; usually also standardise features of different units (otherwise large-unit features dominate).
- Choose $k$ by explained variance (e.g. 95%) or by a scree plot.
- PCA is linear; for curved structure use kernel PCA, t-SNE/UMAP (visualisation) or autoencoders.
- scikit-learn: `from sklearn.decomposition import PCA; PCA(n_components=0.95).fit_transform(X)`.

## 36. Matrix Calculus: The Mathematics of Learning

> **In plain words:** Training a model means nudging its matrices to reduce an error. Matrix calculus gives the direction of each nudge (the gradient) and how it flows backwards through the layers (backpropagation).

Training a model means changing matrices to reduce a loss, so we need derivatives with respect to vectors and matrices.

### 36.1 Gradient, Jacobian, Hessian

| Object | Function | Shape | Meaning |
|---|---|---|---|
| **Gradient** $\nabla_xf$ | scalar $f:\mathbb{R}^n\to\mathbb{R}$ | `n` | Direction of steepest increase |
| **Jacobian** $J$ | vector $f:\mathbb{R}^n\to\mathbb{R}^m$ | `m × n`, $J_{ij}=\partial f_i/\partial x_j$ | Local linear approximation of $f$ |
| **Hessian** $H$ | scalar $f$ | `n × n`, $H_{ij}=\partial^2f/\partial x_i\partial x_j$ | Curvature; symmetric |

The Jacobian of a linear map $f(x)=Ax$ is just $A$. That is why the determinant (Section 43) of the Jacobian measures local volume change for nonlinear maps.

### 36.2 Identities to memorise

For constant matrix $A$ and vectors $x,b$:

| Function | Gradient w.r.t. $x$ |
|---|---|
| $a^Tx$ | $a$ |
| $x^Tx=\Vert x\Vert^2$ | $2x$ |
| $x^TAx$ | $(A+A^T)x$ (equals $2Ax$ if $A$ symmetric) |
| $\Vert Ax-b\Vert^2$ | $2A^T(Ax-b)$ |

Setting the last one to zero reproduces the **normal equations** from Section 23.5: $A^TAx=A^Tb$.

For the determinant and log-determinant (for invertible $A$):

$$
\frac{\partial\log|\det A|}{\partial A}=A^{-T},\qquad
\frac{\partial\det A}{\partial A}=\det(A)\ A^{-T}
$$

### 36.3 Gradient descent for linear regression

Loss: $L(w)=\frac1n\Vert Xw-y\Vert^2$. Gradient: $\nabla L=\frac2nX^T(Xw-y)$. Update: $w\leftarrow w-\eta\nabla L$.

```python
import numpy as np

np.random.seed(0)
X = np.random.randn(200, 3)
true_w = np.array([2.0, -1.0, 0.5])
y = X @ true_w + 0.01 * np.random.randn(200)

w = np.zeros(3)
lr = 0.1
for _ in range(500):
    grad = 2 / len(X) * X.T @ (X @ w - y)
    w -= lr * grad
print(np.round(w, 3))        # ~[ 2.  -1.   0.5]
```

**How fast does it converge?** The speed depends on the condition number of $X^TX$ (ratio of largest to smallest eigenvalue). Badly scaled features, a large $\kappa$, make the loss surface a long narrow valley and gradient descent zig-zags. This is the practical reason to standardise features.

![Gradient descent paths on a round bowl and on a stretched bowl](matrix-guide-figures/fig-mg-descent-conditioning.svg)

**Gradient descent runs straight in a round bowl but zig-zags and slows down in a stretched one.** Read left to right: the grey contours are the loss, the indigo dots are the steps from the same start, and the step counts are computed. Computed by `matrix-guide-figures/src/figs-b.mjs`.

### 36.4 Backpropagation through one linear layer

For $y=Wx$ with upstream gradient $g=\partial L/\partial y$:

$$
\boxed{\frac{\partial L}{\partial W}=g\ x^T,\qquad
\frac{\partial L}{\partial x}=W^Tg}
$$

- $\partial L/\partial W$ is an **outer product** (View 3 of multiplication): shape `(out × in)`, matching `W`.
- $W^T$ sends the gradient backwards. This is why backprop is described as "multiplying by transposes".

For a batch $Y=XW$ (row convention), $\partial L/\partial W=X^TG$ and $\partial L/\partial X=GW^T$.

**Verify against numerical differentiation:**

```python
import numpy as np

np.random.seed(0)
W = np.random.randn(3, 2)
x = np.random.randn(2)
t = np.array([1., 0., -1.])

def loss(W):
    y = W @ x
    return 0.5 * np.sum((y - t) ** 2)

# analytic gradient
g = (W @ x) - t                  # dL/dy
dW = np.outer(g, x)              # g x^T

# numerical gradient
eps = 1e-6
num = np.zeros_like(W)
for i in range(W.shape[0]):
    for j in range(W.shape[1]):
        Wp = W.copy(); Wp[i, j] += eps
        Wm = W.copy(); Wm[i, j] -= eps
        num[i, j] = (loss(Wp) - loss(Wm)) / (2 * eps)

print(np.allclose(dW, num, atol=1e-6))   # True
dx = W.T @ g                              # gradient w.r.t. the input
```

**Gradient checking like this is a standard way to debug hand-written layers.**

### 36.5 Chain rule with Jacobians

For $L(f(g(x)))$, the gradient is the product of Jacobians **applied from the output backwards**. Because multiplication is associative, backprop picks the cheap ordering: it multiplies a *row vector* by Jacobians (vector–Jacobian products), never forming a huge Jacobian explicitly. This is the efficiency trick behind reverse-mode automatic differentiation in PyTorch/TensorFlow/JAX.

### 36.6 Hessian, curvature, and optimisation

At a critical point ($\nabla f=0$):

| Hessian eigenvalues | Point type |
|---|---|
| all $>0$ | local minimum |
| all $<0$ | local maximum |
| mixed signs | saddle point (very common in deep networks) |

Newton's method uses $x\leftarrow x-H^{-1}\nabla f$: it needs $\det(H)\ne0$ and an $O(n^3)$ solve, so large models use first-order methods (SGD, Adam) or Hessian approximations (L-BFGS, K-FAC, Shampoo).

## 37. Matrix Cheat Sheet — Advanced

| Concept | Formula | One-line meaning |
|---|---|---|
| Eigen | $Av=\lambda v$ | Directions only stretched, not rotated |
| Determinant | $\det A=\prod\lambda_i=\prod\pm\sigma_i$ | Total volume scaling |
| Trace | $\mathrm{tr}A=\sum\lambda_i$ | Sum of stretches; also sum of diagonal |
| Spectral theorem | $A=Q\Lambda Q^T$ (symmetric) | Rotate, stretch along axes, rotate back |
| SVD | $A=U\Sigma V^T$ | Rotate, stretch, rotate; works for any matrix |
| Rank | # non-zero $\sigma_i$ | Effective dimensionality |
| Condition number | $\sigma_{\max}/\sigma_{\min}$ | Sensitivity to error |
| Frobenius norm | $\sqrt{\sum\sigma_i^2}$ | Total "energy" |
| Spectral norm | $\sigma_{\max}$ | Maximum stretch |
| Pseudo-inverse | $V\Sigma^+U^T$ | Best-effort inverse |
| Cholesky | $\Sigma=LL^T$ | Square root of a PD matrix |
| QR | $A=QR$ | Orthonormal basis + triangle |

## 38. Putting It Together: What Each Concept Tells You

| Question about a matrix `A` | Tool that answers it |
|---|---|
| Can I invert it? | $\det\ne0$, full rank, no zero singular value |
| How much does it scale volume? | $\lvert\det A\rvert$ |
| Does it flip orientation? | sign of $\det A$ |
| In which directions does it only stretch? | eigenvectors |
| What is the maximum stretch? | largest singular value |
| How many dimensions does it keep? | rank |
| How sensitive are solutions to noise? | condition number |
| What is its best low-rank approximation? | truncated SVD |
| Is it a valid covariance? | symmetric + eigenvalues $\ge0$ |
| How do I change it to reduce a loss? | matrix calculus / gradients |

## 39. Checkpoint 3: Challenge Exercises and Answers

> **In plain words:** these exercises mix ideas from Parts 2 and 3. Try them on paper first, then check the answers.

7. **Eigen.** Find eigenvalues of $`\begin{bmatrix}5&0\\ 0&2\end{bmatrix}`$ and $`\begin{bmatrix}0&1\\ 1&0\end{bmatrix}`$. *Answer:* $5,2$ (diagonal matrices: the diagonal entries) and $+1,-1$ (eigenvectors $(1,1)$ and $(1,-1)$; the matrix swaps coordinates, a reflection with $\det=-1$ ✓).
8. **SVD & determinant.** If $A$ has singular values $4$ and $0.5$, what is $|\det A|$ and $\kappa$? *Answer:* $|\det A|=2$, $\kappa=8$.
9. **Trace/determinant.** A `2 × 2` matrix has $\mathrm{tr}=5$ and $\det=6$. Find its eigenvalues. *Answer:* $\lambda^2-5\lambda+6=0\Rightarrow2$ and $3$.
10. **LoRA.** A layer is `1024 × 1024`. How many trainable parameters does LoRA with $r=16$ use, and what percentage of the full layer? *Answer:* $2\cdot1024\cdot16=32{,}768$; $32{,}768/1{,}048{,}576=3.125$ percent.
11. **Gradient.** For $y=Wx$ with $W\in\mathbb{R}^{3\times4}$, what is the shape of $\partial L/\partial W$ and $\partial L/\partial x$? *Answer:* `3 × 4` and `4`.
12. **PD test.** Is $`\begin{bmatrix}1&2\\ 2&1\end{bmatrix}`$ positive definite? *Answer:* No. Eigenvalues are $3$ and $-1$ ($\det=-3<0$), so it is indefinite.

Run a quick self-check:

```python
import numpy as np
print(np.linalg.eigvalsh(np.array([[1., 2.], [2., 1.]])))   # [-1.  3.]
print(np.linalg.eigvals(np.array([[0., 1.], [1., 0.]])))    # [ 1. -1.]
```

---

---

# Part 4: Matrices at Work in AI

**Goal:** see the ideas from Parts 1 to 3 inside real AI systems.

**Sections:** 40–50. **Suggested pace:** week 8, then dip in as needed. Each application is fairly self-contained: pick the one you are working on.

**What you will see:** where determinants matter in AI, neural-network layers, Gaussian models, normalizing flows, computer vision, attention, embeddings, LoRA, convolution, graphs and Markov chains, and ridge regression.

## 40. Where Determinants Matter in AI

| AI area | Why determinants matter |
|---|---|
| Linear algebra | Check invertibility and linear independence |
| Statistics | Understand covariance and multivariate spread |
| Gaussian models | Normalize probability density |
| Normalizing flows | Correct densities after invertible transformations |
| Numerical computing | Identify singularity; complement rank and condition-number checks |
| Computer vision | Understand geometric area scaling |
| Dimensionality reduction | Analyze covariance structure |

## 41. Application: Neural Networks

A common neural-network layer computes:

$$
y=Wx+b
$$

where `x` is an input vector, `W` a weight matrix, `b` a bias vector, and `y` an output vector.

For:

$$
x=\begin{bmatrix}2\\ 3\end{bmatrix},\quad
W=\begin{bmatrix}1&2\\ 3&4\end{bmatrix},\quad
b=\begin{bmatrix}0\\ 0\end{bmatrix}
$$

We get:

$$
y=Wx=\begin{bmatrix}1(2)+2(3)\\ 3(2)+4(3)\end{bmatrix}
=\begin{bmatrix}8\\ 18\end{bmatrix}
$$

And:

$$
\det(W)=1\times4-2\times3=-2
$$

This matrix is invertible, doubles areas, and reverses orientation.

**Crucial distinction:** Standard neural networks normally do **not** calculate determinants during each forward pass. They mainly use matrix multiplication, nonlinear activations, gradients, and backpropagation. Many weight matrices are rectangular and have no determinant.

## 42. Application: Multivariate Gaussian Probability

A one-dimensional Gaussian density is:

$$
p(x)=\frac{1}{\sqrt{2\pi\sigma^2}}
\exp\left(-\frac{(x-\mu)^2}{2\sigma^2}\right)
$$

For `n` dimensions and a positive-definite covariance matrix:

$$
\boxed{
p(x)=\frac{1}{(2\pi)^{n/2}|\Sigma|^{1/2}}
\exp\left(-\frac12(x-\mu)^T\Sigma^{-1}(x-\mu)\right)
}
$$

Here `x` is a vector, $\mu$ the mean vector, and $\Sigma$ the covariance matrix.

**Why the determinant?** It accounts for the distribution's spread so that the density integrates to 1.

Example:

$$
\Sigma=\begin{bmatrix}4&0\\ 0&9\end{bmatrix},\qquad
\det(\Sigma)=36
$$

In two dimensions, the normalization factor is:

$$
\frac{1}{2\pi\sqrt{36}}=\frac{1}{12\pi}
$$

This is also the density at the mean. Probability *density* is not the same as probability over a region.

## 43. Application: Generative AI and Normalizing Flows

> **In plain words:** A flow reshapes a simple cloud of probability into a complicated one. When the reshaping stretches space, the density must thin out by the same factor, and that factor is the determinant of the Jacobian.

Some generative models, called **normalizing flows**, transform a simple probability distribution into a complex one using invertible transformations.

Let:

$$
z=f(x)
$$

The **Jacobian matrix** $J_f$ contains the partial derivatives of the transformation.

For:

$$
f(x,y)=\begin{bmatrix}2x\\ 3y\end{bmatrix}
$$

Its Jacobian is:

$$
J_f=\begin{bmatrix}2&0\\ 0&3\end{bmatrix}
$$

So:

$$
\det(J_f)=6
$$

The transformation expands area by a factor of 6, so the resulting density is divided by 6.

The change-of-variables formula, when $z=f(x)$, is:

$$
\boxed{p_X(x)=p_Z(f(x))|\det(J_f(x))|}
$$

Equivalently:

$$
p_Z(z)=\frac{p_X(f^{-1}(z))}
{|\det(J_f(f^{-1}(z)))|}
$$

Calculating a large arbitrary Jacobian determinant can be expensive, so flow architectures often use structured transformations with efficient determinants.

## 44. Application: Computer Vision

A coordinate transformation can be written:

$$
\begin{bmatrix}x'\\ y'\end{bmatrix}
=A\begin{bmatrix}x\\ y\end{bmatrix}
$$

For:

$$
A=\begin{bmatrix}2&0\\ 0&2\end{bmatrix}
$$

We have $\det(A)=4$. Both axes double, and a geometric region of area 100 becomes area 400.

This helps explain scaling, image registration, and coordinate mapping. Real pixel interpolation and resampling involve additional considerations.

## 45. Application: The Transformer's Attention Is Just Matrices

> **In plain words:** Each word makes a query, compares it with every other word's key using dot products, turns the scores into weights, and mixes the words' values using those weights. All of it is matrix multiplication.

Attention for one head:

$$
\mathrm{Attention}(Q,K,V)=\mathrm{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V
$$

With `n` tokens, key dimension $d_k$, value dimension $d_v$:

| Matrix | Shape | Meaning |
|---|---|---|
| $Q=XW_Q$ | `n × d_k` | What each token is looking for |
| $K=XW_K$ | `n × d_k` | What each token offers |
| $V=XW_V$ | `n × d_v` | Content to be mixed |
| $QK^T$ | `n × n` | Pairwise similarity (a Gram-type matrix of dot products) |
| softmax (row-wise) | `n × n` | Row-stochastic: each row sums to 1 |
| Output | `n × d_v` | Each token is a weighted average of the value rows |

**Why divide by $\sqrt{d_k}$?** If entries of $q,k$ have variance 1, the dot product has variance $d_k$. Dividing by $\sqrt{d_k}$ restores unit variance, so the softmax does not saturate (which would kill gradients).

```python
import numpy as np

def softmax(x):
    x = x - x.max(axis=-1, keepdims=True)    # numerical stability
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)

np.random.seed(0)
n, d = 4, 8
X = np.random.randn(n, d)
Wq, Wk, Wv = (np.random.randn(d, d) for _ in range(3))

Q, K, V = X @ Wq, X @ Wk, X @ Wv
scores = Q @ K.T / np.sqrt(d)          # (4, 4)
A = softmax(scores)                    # each row sums to 1
out = A @ V                            # (4, 8)

print(np.round(A.sum(axis=1), 6))      # [1. 1. 1. 1.]
print(out.shape)                       # (4, 8)

# Causal mask: token i may only attend to tokens <= i (lower-triangular)
mask = np.tril(np.ones((n, n)))
masked = np.where(mask == 1, scores, -1e9)
A_causal = softmax(masked)
print(np.round(A_causal, 2))           # upper triangle is 0
```

**Matrix insights about attention:**

- The `n × n` score matrix is why attention costs $O(n^2)$ memory/time in sequence length.
- $\mathrm{rank}(QK^T)\le d_k$: the score matrix is low rank when $n\gg d_k$.
- Multi-head attention splits $d$ into several smaller heads: reshaping and batched matrix multiplication, nothing more.
- A **causal mask** is a triangular matrix, applied element-wise.

## 46. Application: Embeddings as Matrix Lookups

An embedding layer is a matrix $E$ of shape `(vocab_size, d)`. Selecting the embedding of token id `i` is the same as multiplying a **one-hot** vector by $E$:

$$
e_i=\text{onehot}_i^T\ E=E[i,:]
$$

In practice, libraries index the row directly (`E[i]`) instead of doing a huge multiplication by a mostly-zero vector.

```python
import numpy as np

vocab, d = 6, 3
E = np.random.randn(vocab, d)
i = 4
onehot = np.zeros(vocab); onehot[i] = 1
print(np.allclose(onehot @ E, E[i]))   # True
```

**Output layer / weight tying:** the final language-model layer computes logits $=hE^T$, reusing the same matrix to score every vocabulary token.

## 47. Application: LoRA and Low-Rank Adaptation

Instead of updating a frozen weight $W_0\in\mathbb{R}^{d\times k}$ directly, LoRA learns a low-rank update:

$$
W=W_0+\Delta W=W_0+BA,\qquad B\in\mathbb{R}^{d\times r},\ A\in\mathbb{R}^{r\times k},\ r\ll\min(d,k)
$$

- $\mathrm{rank}(BA)\le r$, so $\Delta W$ is singular (rank-deficient): $\det(\Delta W)=0$ when $r<d$.
- Parameters trained: $r(d+k)$ instead of $dk$. For $d=k=4096,\ r=8$: 65,536 vs 16,777,216 — about **0.39%** (Section 34.7).
- The forward pass computes `x @ A.T @ B.T` — cheap thin multiplications. Associativity (Section 7.6) lets us avoid ever forming the big `ΔW`.

```python
import numpy as np

d, k, r = 512, 512, 4
W0 = np.random.randn(d, k)
B = np.zeros((d, r))                  # LoRA initialises B to zero -> start equals base model
A = np.random.randn(r, k) * 0.01

x = np.random.randn(k)
y = W0 @ x + B @ (A @ x)              # cheap path: never builds B @ A

print(np.allclose(y, W0 @ x))         # True at init because B = 0
print("trainable params:", B.size + A.size, "vs full:", W0.size)
```

## 48. Application: Convolution as Matrix Multiplication

A 1D convolution with kernel $[w_1,w_2,w_3]$ is a matrix–vector product with a **Toeplitz** matrix (constant diagonals). The same trick (**im2col**) turns 2D convolutions into big matrix multiplications, which is how GPUs run CNNs efficiently.

```python
import numpy as np

x = np.array([1., 2., 3., 4., 5.])
w = np.array([1., 0., -1.])

# "valid" correlation as a matrix: each row is the kernel shifted by one
n_out = len(x) - len(w) + 1
T = np.zeros((n_out, len(x)))
for i in range(n_out):
    T[i, i:i+len(w)] = w
print(T)
print(T @ x)                                  # [-2. -2. -2.]
print(np.correlate(x, w, mode='valid'))       # same
```

Note that $T$ is **not square** (`3 × 5`), has no determinant, and uses very few distinct parameters (3). Weight sharing means structured, highly constrained matrices.

## 49. Application: Graphs and Markov Chains

### 49.1 Adjacency and Laplacian matrices

For a graph with adjacency matrix $A$ and degree matrix $D$ (diagonal of row sums), the **graph Laplacian** is $L=D-A$.

- $L$ is symmetric and PSD; its smallest eigenvalue is 0.
- The number of zero eigenvalues equals the number of connected components.
- Spectral clustering uses its low eigenvectors.
- Graph neural networks propagate features with a normalised $\hat A$: $H^{(l+1)}=\sigma(\hat AH^{(l)}W^{(l)})$.

```python
import numpy as np

# Two disconnected edges: nodes {0,1} and {2,3}
A = np.array([[0, 1, 0, 0],
              [1, 0, 0, 0],
              [0, 0, 0, 1],
              [0, 0, 1, 0]], dtype=float)
D = np.diag(A.sum(axis=1))
L = D - A
print(np.round(np.linalg.eigvalsh(L), 6))   # [0. 0. 2. 2.]  -> two zero eigenvalues = two components
print(np.linalg.det(L))                     # 0.0: the Laplacian is always singular
```

### 49.2 Markov chains

A **stochastic matrix** $P$ (rows sum to 1) gives transition probabilities: $\pi_{t+1}=\pi_tP$.

$$
P=\begin{bmatrix}0.9&0.1\\ 0.5&0.5\end{bmatrix}
$$

The long-run (stationary) distribution satisfies $\pi P=\pi$: it is a **left eigenvector with eigenvalue 1**. Solving gives $\pi=(5/6,\ 1/6)$. Check: $\tfrac56(0.9)+\tfrac16(0.5)=0.75+0.0833=0.8333=\tfrac56$ ✓.

```python
import numpy as np

P = np.array([[0.9, 0.1], [0.5, 0.5]])
pi = np.array([1.0, 0.0])
for _ in range(100):
    pi = pi @ P
print(np.round(pi, 4))                    # [0.8333 0.1667]

vals, vecs = np.linalg.eig(P.T)           # left eigenvectors of P
k = np.argmin(np.abs(vals - 1))
stat = np.real(vecs[:, k]); stat /= stat.sum()
print(np.round(stat, 4))                  # [0.8333 0.1667]
print(np.round(np.linalg.eigvals(P), 4))  # [1.  0.4]: the 0.4 controls how fast it converges
```

Applications: PageRank, reinforcement-learning transition models, hidden Markov models, and the attention matrix itself (row-stochastic).

## 50. Application: Regression, Regularisation, and Multicollinearity

### 50.1 The determinant warning sign

In linear regression, $\hat\beta=(X^TX)^{-1}X^Ty$. If two features are nearly duplicates, $\det(X^TX)\approx0$, the inverse explodes, and small noise gives wildly different coefficients.

### 50.2 Ridge regression fixes it

Add $\lambda I$:

$$
\hat\beta_{ridge}=(X^TX+\lambda I)^{-1}X^Ty
$$

Every eigenvalue of $X^TX$ is shifted up by $\lambda$: $\lambda_i\to\lambda_i+\lambda$, so none is zero and the matrix becomes invertible. In SVD terms, each singular value $\sigma_i$ is damped by $\sigma_i/(\sigma_i^2+\lambda)$ instead of $1/\sigma_i$.

```python
import numpy as np

np.random.seed(0)
x1 = np.random.randn(100)
x2 = x1 + 1e-6 * np.random.randn(100)        # nearly identical feature
X = np.column_stack([x1, x2])
y = 3 * x1 + 0.1 * np.random.randn(100)

XtX = X.T @ X
print("det(XtX):", np.linalg.det(XtX))        # tiny
print("cond:", f"{np.linalg.cond(XtX):.2e}")  # huge

lam = 1e-2
beta_ridge = np.linalg.solve(XtX + lam * np.eye(2), X.T @ y)
print("ridge coefficients:", np.round(beta_ridge, 3))   # ~[1.5 1.5]: shares the weight sensibly
```

Weight decay in neural networks is the same idea: adding $\frac\lambda2\Vert W\Vert_F^2$ to the loss.

---

# Part 5: Practice and Reference

**Goal:** keep your numerical work correct and find things quickly.

**Sections:** 51–63. Read the numerical sections once, then keep the cheat sheets, quick reference, and glossary open while you code.

**Contents:** numerical stability, the cost of operations, shape debugging, common misconceptions, API quick reference, the study roadmap, resources, glossary, and the final takeaways.

## 51. Determinants and Numerical Stability

A nonzero determinant does **not** guarantee good numerical conditioning.

Consider:

$$
A=\begin{bmatrix}1&0\\ 0&0.000001\end{bmatrix}
$$

Its determinant is $10^{-6}$, and its 2-norm condition number is $1,000,000$.

Now consider:

$$
B=\begin{bmatrix}0.001&0\\ 0&0.001\end{bmatrix}
$$

Its determinant is also $10^{-6}$, but its condition number is `1`.

Same determinant, very different sensitivity to numerical errors.

**For numerical stability, examine singular values and condition numbers rather than relying on determinant magnitude alone.**

![Unit circle mapped by two matrices with equal determinant but different shapes](matrix-guide-figures/fig-mg-conditioning-shapes.svg)

**Two matrices can share a determinant of 0.1 while one is badly conditioned and the other is perfectly conditioned.** Read left to right: the thin ellipse has lost most of one direction, while the small circle shrinks every direction equally. The example above uses 1e-6, which is too thin to draw, so the picture uses 0.1. Computed by `matrix-guide-figures/src/figs-b.mjs`.

## 52. Why AI Libraries Use `slogdet()`

For large matrices, a determinant may overflow or underflow floating-point representation. It is often more stable to work with:

$$
\log|\det(A)|
$$

NumPy provides `np.linalg.slogdet(A)`, and PyTorch provides `torch.linalg.slogdet(A)`.

```python
import torch

A = torch.tensor([[4.0, 2.0],
                  [2.0, 3.0]], dtype=torch.float64)

sign, log_abs_det = torch.linalg.slogdet(A)
print("Sign:", sign.item())
print("Log absolute determinant:", log_abs_det.item())
```

Here:

$$
\det(A)=8,\qquad\log(8)\approx2.07944
$$

Log-determinants appear in Gaussian log-likelihoods, probabilistic ML, normalizing flows, and statistical optimization.

## 53. Computational Cost

A general dense `n × n` determinant is often computed using LU factorization, with approximate complexity:

$$
O(n^3)
$$

Increasing matrix dimension from `100` to `1000` increases the dominant arithmetic work by roughly:

$$
(1000/100)^3=1000
$$

This is not a runtime prediction. Hardware, matrix structure, precision, memory, and implementation affect actual performance.

## 54. Numerical Linear Algebra for Practitioners

### 54.1 Golden rules

| Rule | Reason |
|---|---|
| Never compute `inv(A) @ b`; use `solve(A, b)` | Faster and more accurate |
| Prefer `lstsq` to the normal equations | Normal equations square the condition number |
| Use `slogdet`, not `log(det(A))` | Avoid overflow/underflow |
| Use `eigh`/`eigvalsh` for symmetric matrices | Faster, real, sorted, more accurate |
| Use `np.allclose` / `np.isclose`, never `==` on floats | Rounding error |
| Check `cond(A)` before trusting an inverse | Large condition number = lost digits |
| Add jitter `εI` to covariance matrices | Keeps them positive definite |
| Standardise features | Improves conditioning and optimisation speed |
| Use sparse formats for sparse data | Memory and speed (`scipy.sparse`) |
| Use `float64` for numerical diagnostics, `float32`/`bfloat16` for training | Precision vs speed trade-off |

### 54.2 How many digits do you lose?

A rule of thumb: you lose about $\log_{10}(\kappa)$ decimal digits of accuracy. With `float64` (≈16 digits) and $\kappa=10^{10}$, only about 6 correct digits remain.

```python
import numpy as np

# Hilbert matrices are famously ill-conditioned
for n in (3, 6, 10):
    H = 1.0 / (np.arange(1, n + 1)[:, None] + np.arange(n))
    print(n, f"cond={np.linalg.cond(H):.2e}", f"det={np.linalg.det(H):.2e}")
```

Both the determinant and the condition number deteriorate, but the condition number is the one that predicts the error.

### 54.3 Precision formats in deep learning

| Format | Bits | Typical use |
|---|---|---|
| float64 | 64 | Scientific checks, diagnostics |
| float32 | 32 | Default training |
| float16 | 16 | Mixed-precision training (needs loss scaling) |
| bfloat16 | 16 | Same exponent range as float32, lower precision; common on modern accelerators |
| int8 / int4 | 8 / 4 | Quantised inference |

Reducing precision effectively adds noise to every matrix entry; well-conditioned matrices tolerate it, ill-conditioned ones do not.

### 54.4 Cost of common operations (for an `n × n` matrix)

| Operation | Typical cost |
|---|---|
| Matrix–vector product | $O(n^2)$ |
| Matrix–matrix product | $O(n^3)$ (practical algorithms) |
| LU / determinant / solve | $O(n^3)$ |
| Cholesky | about $\tfrac13n^3$ |
| Eigendecomposition / SVD | $O(n^3)$ with a larger constant |
| Triangular solve | $O(n^2)$ |
| Diagonal operations | $O(n)$ |

**Practical takeaway:** structure (diagonal, triangular, low-rank, sparse, orthogonal) turns $O(n^3)$ problems into $O(n)$ or $O(n^2)$ ones. A lot of ML architecture design is about choosing structured matrices.

### 54.5 Sparse matrices

```python
import numpy as np
from scipy import sparse

dense = np.zeros((1000, 1000))
dense[0, 1] = 5.0
dense[500, 7] = 2.0
S = sparse.csr_matrix(dense)
print(S.nnz, "non-zeros")                  # 2
print(S.data.nbytes + S.indices.nbytes + S.indptr.nbytes, "bytes (sparse)")   # about 4 KB
print(dense.nbytes, "bytes (dense)")       # 8,000,000
```

## 55. Debugging Matrix Shape Errors

The most common ML error messages are shape mismatches. A checklist:

1. **Print shapes everywhere:** `print(x.shape, W.shape)`.
2. Write the shape equation on paper: $(b,d_{in})\cdot(d_{in},d_{out})\to(b,d_{out})$.
3. Check **row vs column vector** conventions between your code and the paper/library.
4. Watch for `(n,)` versus `(n,1)`: they behave differently in broadcasting.
5. When in doubt, `reshape(-1, 1)` or `[:, None]` to make shapes explicit.

```python
import numpy as np

a = np.arange(3)            # shape (3,)
b = np.arange(3)[:, None]   # shape (3, 1)
print((a + b).shape)        # (3, 3)   -- silent broadcast, usually a bug
print((a + a).shape)        # (3,)

# Typical mistake: wrong operand order
X = np.random.randn(10, 4)
W = np.random.randn(4, 2)
# W @ X would raise: (4,2)@(10,4) mismatched -> ValueError
print((X @ W).shape)        # (10, 2)
```

| Symptom | Likely cause |
|---|---|
| `matmul: Input operand 1 has a mismatch in its core dimension` | Inner dimensions differ; transpose one operand |
| Loss is a vector instead of a scalar | Missing `.mean()` / `.sum()` |
| Result is `(n, n)` instead of `(n,)` | Accidental broadcasting of `(n,)` with `(n, 1)` |
| `LinAlgError: Singular matrix` | Rank-deficient matrix; check `matrix_rank`, duplicates, add jitter/ridge |
| `NaN` in `log(det)` or Gaussian log-likelihood | Singular or non-PD covariance; use Cholesky, add `εI` |
| Training diverges | Check the spectral norm of weights and the learning rate against curvature |

## 56. Common Misconceptions

1. **“Every vector has a determinant.”** False. Determinants belong to square matrices.
2. **“Every neural network calculates determinants.”** False. Standard forward passes generally do not.
3. **“A negative determinant is bad.”** False. It indicates orientation reversal.
4. **“Zero determinant means all matrix entries are zero.”** False. Nonzero rows can still be dependent.
5. **“A large determinant means a better AI model.”** False. It is not a model-quality metric.
6. **“A small determinant always means instability.”** False. Conditioning requires more careful analysis.

## 57. Determinant Summary Table

| Concept | Key understanding |
|---|---|
| Vector | Ordered collection of numbers |
| Matrix | Rectangular arrangement of numbers |
| Determinant | Scalar defined for a square matrix |
| `2 × 2` formula | `ad - bc` |
| Positive determinant | Orientation preserved |
| Negative determinant | Orientation reversed |
| Zero determinant | Matrix is singular |
| Absolute determinant | Area/volume scaling factor |
| Matrix inverse | Exists only when determinant is nonzero |
| Covariance determinant | Related to multivariate spread |
| Gaussian distribution | Determinant normalizes density |
| Normalizing flow | Jacobian determinant adjusts density |
| Ordinary neural network | Determinant generally not part of forward pass |
| Embedding similarity | Usually dot product or cosine similarity |
| Numerical stability | Examine condition numbers and singular values |

## 58. NumPy and PyTorch Quick Reference

| Task | NumPy | PyTorch |
|---|---|---|
| Matrix product | `A @ B` | `A @ B` or `torch.matmul(A, B)` |
| Element-wise product | `A * B` | `A * B` |
| Transpose | `A.T` | `A.T` or `A.mT` (last two dims) |
| Identity | `np.eye(n)` | `torch.eye(n)` |
| Determinant | `np.linalg.det(A)` | `torch.linalg.det(A)` |
| Sign and log-det | `np.linalg.slogdet(A)` | `torch.linalg.slogdet(A)` |
| Inverse | `np.linalg.inv(A)` | `torch.linalg.inv(A)` |
| Solve $Ax=b$ | `np.linalg.solve(A, b)` | `torch.linalg.solve(A, b)` |
| Least squares | `np.linalg.lstsq(A, b, rcond=None)` | `torch.linalg.lstsq(A, b)` |
| Rank | `np.linalg.matrix_rank(A)` | `torch.linalg.matrix_rank(A)` |
| Norm | `np.linalg.norm(A)` | `torch.linalg.norm(A)` |
| Condition number | `np.linalg.cond(A)` | `torch.linalg.cond(A)` |
| Eigen (general) | `np.linalg.eig(A)` | `torch.linalg.eig(A)` |
| Eigen (symmetric) | `np.linalg.eigh(A)` | `torch.linalg.eigh(A)` |
| SVD | `np.linalg.svd(A)` | `torch.linalg.svd(A)` |
| QR | `np.linalg.qr(A)` | `torch.linalg.qr(A)` |
| Cholesky | `np.linalg.cholesky(A)` | `torch.linalg.cholesky(A)` |
| Pseudo-inverse | `np.linalg.pinv(A)` | `torch.linalg.pinv(A)` |
| Trace | `np.trace(A)` | `torch.trace(A)` |
| Outer product | `np.outer(a, b)` | `torch.outer(a, b)` |
| Batched matmul | `A @ B` on `(b, m, n)` arrays | same |
| Einsum | `np.einsum("ij,jk->ik", A, B)` | `torch.einsum("ij,jk->ik", A, B)` |

The PyTorch `torch.linalg` functions accept **batches** of matrices (extra leading dimensions), which is how determinants or SVDs of many small matrices are computed in one call.

## 59. Topic Order of the Original Guide

> **Note:** this is the topic order of the original guide. The guide you are reading now follows a beginner-first path (see **Start Here**), so use this section as a compact checklist of topics.

### Phase 1: Vector Fundamentals

1. Scalars and vectors.
2. Vector addition and subtraction.
3. Vector magnitude.
4. Dot products.
5. Cosine similarity.

**Application:** Semantic embeddings and similarity search.

### Phase 2: Matrix Fundamentals

1. Matrix representation.
2. Matrix multiplication.
3. Matrix transpose.
4. Matrix inverse.
5. Matrix rank.
6. Determinants.

**Application:** Neural-network weight transformations.

### Phase 3: Advanced Linear Algebra

1. Linear independence.
2. Eigenvalues.
3. Eigenvectors.
4. Singular Value Decomposition (SVD).
5. Covariance matrices.
6. Principal Component Analysis (PCA).

**Application:** Dimensionality reduction and numerical properties of ML systems.

### Phase 4: Deep-Learning Mathematics

1. Partial derivatives.
2. Gradients.
3. Chain rule.
4. Jacobian matrices.
5. Backpropagation.
6. Optimization algorithms.

**Application:** Understanding how neural networks learn.

### Phase 5: Probability and Generative Models

1. Probability distributions.
2. Gaussian distributions.
3. Covariance and correlation.
4. Likelihood and log-likelihood.
5. Change of variables.
6. Normalizing flows.

**Application:** Probabilistic and generative AI.

## 60. Suggested Study Roadmap and Resources

Section 59 gave a *topic* order. Here is a *time-boxed* plan for a working engineer, with a practical deliverable at each step.

| Week | Topic | Sections | Practical deliverable |
|---|---|---|---|
| 1 | Vectors, dot product, norms, cosine similarity | 2, 4, 5 | Build a tiny semantic-search with normalised embeddings and `E @ E.T` |
| 2 | Matrix multiplication, transformations, special matrices | 3, 6–8 | Implement a 2-layer MLP forward pass by hand in NumPy |
| 3 | Determinants and linear systems | 11–23 | Solve linear regression three ways: normal equations, `lstsq`, gradient descent |
| 4 | Rank, inverse, determinant rules, orthogonality | 24–28 | Show residuals are orthogonal to features |
| 5 | Eigenvalues, definiteness, covariance | 31, 32–33 | Compute Mahalanobis distance; sample a Gaussian via Cholesky |
| 6 | SVD and PCA | 34–35 | Compress an image with truncated SVD; implement PCA from scratch |
| 7 | Matrix calculus and backpropagation | 36 | Write backprop for a linear layer and verify with gradient checking |
| 8 | Attention, LoRA, graph/Markov applications | 45–49 | Implement single-head attention with a causal mask; add a LoRA layer |
| 9+ | Numerical practice and probabilistic models | 50, 54, 42–43 | Implement a multivariate Gaussian log-likelihood with `slogdet`; try a simple normalizing flow |

### How to learn effectively

1. **Calculate by hand once** (2 × 2 or 3 × 3), then verify in NumPy.
2. **Always ask the geometric question:** what does this do to the unit square or unit circle?
3. **Always check shapes** before reading the maths.
4. **Run the code in this guide** and change numbers: break it (make a matrix singular, scale a column by 1e6) and watch what happens to `det`, `cond`, and `rank`.
5. **Connect each concept to a real model** using the application tables in Sections 32–50.

### Recommended resources

- **3Blue1Brown — "Essence of Linear Algebra"** (YouTube): the best visual intuition for transformations, determinants, eigenvectors.
- **Gilbert Strang — MIT 18.06 Linear Algebra** (free lectures) and *Introduction to Linear Algebra*: the standard deep treatment, including the four subspaces.
- **Mathematics for Machine Learning** (Deisenroth, Faisal, Ong; free PDF): linear algebra, calculus, probability aimed directly at ML.
- **Matrix Cookbook** (Petersen & Pedersen): a reference list of matrix identities and derivatives.
- **Trefethen & Bau — *Numerical Linear Algebra***: for conditioning, stability, and the algorithms behind NumPy.
- **Immersive Linear Algebra** (immersivemath.com): interactive visual book.
- **fast.ai Computational Linear Algebra**: practical, code-first course.

## 61. Glossary of Matrix Terms

| Term | Plain-English meaning |
|---|---|
| **Basis** | A minimal set of independent vectors that can build every vector in a space |
| **Column space** | All outputs a matrix can produce |
| **Condition number** | How much errors in the input can be amplified: $\sigma_{\max}/\sigma_{\min}$ |
| **Covariance matrix** | Table of how every pair of variables varies together |
| **Determinant** | Signed volume-scaling factor of a square matrix |
| **Diagonalisable** | Can be written as $V\Lambda V^{-1}$ |
| **Eigenvalue / eigenvector** | Stretch factor / direction that is only stretched by the matrix |
| **Full rank** | Rank equals the smaller dimension; no lost information |
| **Gram matrix** | $A^TA$ or $AA^T$: all pairwise dot products |
| **Hessian** | Matrix of second derivatives (curvature) |
| **Jacobian** | Matrix of first derivatives of a vector function |
| **Low-rank** | Built from few independent directions |
| **Null space** | Inputs the matrix sends to zero |
| **Orthogonal matrix** | Rotation/reflection: $Q^TQ=I$ |
| **Positive definite** | Symmetric matrix with all eigenvalues $>0$; a bowl-shaped quadratic |
| **Pseudo-inverse** | Best-effort inverse for any matrix |
| **Rank** | Number of independent columns (or rows) |
| **Singular matrix** | Square matrix with $\det=0$; not invertible |
| **Singular value** | Stretch factor along an SVD axis, always $\ge0$ |
| **Span** | Everything reachable by combining given vectors |
| **Sparse** | Mostly zeros |
| **Trace** | Sum of diagonal entries = sum of eigenvalues |

## 62. Determinants: Final Takeaway

The determinant is **not** a measure of vector magnitude or semantic similarity.

Instead, for a linear transformation represented by a square matrix:

$$
\boxed{\text{Determinant}=\text{signed volume scaling factor}}
$$

It tells us whether the transformation expands, contracts, reverses orientation, collapses dimensions, or can be inverted.

In AI, determinants are particularly relevant to matrix analysis, covariance, multivariate Gaussian densities, normalizing flows, and geometric transformations.

For everyday work with embeddings, transformers, and neural networks, **dot products, matrix multiplication, gradients, and cosine similarity** are generally more immediately useful.

## 63. Final Takeaway: The Whole Guide

If you remember only a handful of ideas from this guide, remember these:

1. **A matrix is a linear function.** Its columns say where the basis vectors go.
2. **Matrix multiplication is composition**, and it is not commutative; shapes tell you what is legal.
3. **Determinant = volume scaling = product of eigenvalues = product of singular values (in absolute value).** Zero means information is lost and the matrix cannot be inverted.
4. **Rank = how many dimensions survive.** Low rank is both a danger (collinearity) and a tool (LoRA, compression).
5. **SVD is the master tool:** rank, norm, condition number, pseudo-inverse, PCA, and best low-rank approximation all come from it.
6. **Covariance matrices are PSD;** their eigenvalues and determinant describe the shape and volume of your data cloud.
7. **Backpropagation is just transposed matrix multiplication** (and the chain rule).
8. **In code, be numerically careful:** `solve` not `inv`, `slogdet` not `det`, `lstsq` not normal equations, check `cond`, add jitter, standardise features.

With these, you can read most ML papers' linear algebra with confidence and debug the matrix side of real AI systems.

---

**Document purpose:** Internal technical learning and knowledge sharing  
**Target audience:** Software engineers learning AI and machine learning  
**Prerequisites:** Basic mathematics and Python programming
