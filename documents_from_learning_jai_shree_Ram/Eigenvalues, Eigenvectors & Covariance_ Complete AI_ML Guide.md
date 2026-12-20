# Eigenvalues, Eigenvectors, and Covariance Matrices: From Engineering Mathematics to AI/ML

**Audience:** Software engineers refreshing linear algebra for AI and machine learning  
**Tools:** NumPy, SciPy, scikit-learn, PyTorch  
**Goal:** Understand the intuition, calculations, and practical applications, especially PCA and embeddings.

> **New to this?** You do not need to know any advanced maths. If you can multiply a small matrix by a vector, you can follow this guide. Every idea is shown first in plain words, then as a picture, then as a tiny worked example with numbers. Look for the **"In plain words"** boxes: they give the one-sentence version.

### Roadmap

```mermaid
flowchart LR
    I["1-3 Intuition<br/>special directions"] --> C["4-7 Calculation<br/>find eigenvalues by hand and NumPy"]
    C --> V["8-12 Covariance<br/>how features move together"]
    V --> P["13-17 PCA<br/>find the main axes of data"]
    P --> A["18-24 Applications<br/>networks, graphs, vision"]
    A --> X["25-28 Practice<br/>mistakes, exercises, summary"]
```

The plots in this guide are computed from the numbers in the text and live in `eigen-guide-figures/`. To regenerate them, run `python3 eigen-guide-figures/src/build.py` from this folder (requires NumPy and Matplotlib). Diagrams are Mermaid blocks that render on GitHub and in VS Code's Markdown preview.

### Words you will meet

| Word | Simple meaning |
|---|---|
| Vector | A list of numbers; an arrow from the origin |
| Matrix | A grid of numbers that moves or reshapes arrows |
| Eigenvector | An arrow that a matrix only stretches or flips, never turns |
| Eigenvalue | The stretch factor for that arrow |
| Variance | How spread out one feature is |
| Covariance | Whether two features rise and fall together |
| PCA | A method that finds the directions where the data varies most |

---

## 1. The intuition: special directions in a cloud of data

> **An eigenvector is a special direction that stays on the same line when a matrix transforms it. Its eigenvalue tells you how much that direction stretches or shrinks.**

Think of data as a **cloud of points on a grid**. A matrix $A$ is a rule that pushes, pulls, shears, reflects, or rotates the grid and its points. Most arrows drawn from the origin change angle after the transformation. An **eigenvector** $v$ does not move off its original *line*: the transformed arrow is a scalar multiple of itself.

$$
\boxed{Av=\lambda v}
$$

- $A$: square matrix representing a linear transformation.
- $v\ne0$: eigenvector, a special direction.
- $\lambda$: eigenvalue, its scaling factor.
- $Av$: transformed vector.

> **In plain words:** a matrix usually *turns* arrows. An eigenvector is an arrow it does **not** turn: the matrix only makes it longer, shorter, or flips it. The eigenvalue $\lambda$ is the number that says by how much.

**Precision:** A negative eigenvalue reverses the arrow, but it remains on the same line. A zero eigenvalue collapses it to the origin. The data-cloud picture is particularly useful for a **covariance matrix**, whose eigenvectors identify the principal axes of the cloud.

### A physical analogy

Imagine drawing several arrows on a rubber sheet and stretching the sheet horizontally twice as much and vertically three times as much. Most diagonal arrows change angle. But arrows exactly along the horizontal or vertical axes remain on their respective lines. Those axes are eigenvector directions.

![Left: the unit square stretched by 2 in x and 3 in y, with the axis arrows staying on their axes and the diagonal arrow turning. Right: the unit circle becomes an ellipse under a 2 by 2 matrix, with two eigenvector lines](eigen-guide-figures/fig-eg-directions.svg)

**Arrows along an eigenvector direction only get longer or shorter, and every other arrow also turns.** Read left to right: on the left, the arrows along the axes stay on their axes (they only stretch), while the diagonal arrow $(1,1)$ becomes $(2,3)$ and changes direction. On the right, the matrix from Section 5 turns a circle into an ellipse, and the two dashed lines are its eigenvector directions with $\lambda=5$ and $\lambda=2$. Computed by `eigen-guide-figures/src/build.py`.

---

## 2. Refresh: vectors, matrices, and transformations

A vector is an ordered list of numbers:

$$
v=\begin{bmatrix}1\cr 1\end{bmatrix}
$$

A matrix is a rectangular arrangement of numbers. A square matrix can transform vectors of the matching dimension:

$$
A=\begin{bmatrix}2&0\cr 0&3\end{bmatrix}
$$

**How to multiply a matrix by a vector (row times column):** each output entry is one row of the matrix multiplied entry-by-entry with the vector and added up.

$$
\begin{bmatrix}2&0\cr 0&3\end{bmatrix}\begin{bmatrix}1\cr 1\end{bmatrix}=\begin{bmatrix}2\cdot1+0\cdot1\cr 0\cdot1+3\cdot1\end{bmatrix}=\begin{bmatrix}2\cr 3\end{bmatrix}
$$

The vector `[1,1]` changes direction, so it is **not** an eigenvector of this matrix.

But:

$$
A\begin{bmatrix}1\cr 0\end{bmatrix}=2\begin{bmatrix}1\cr 0\end{bmatrix}
$$

$$
A\begin{bmatrix}0\cr 1\end{bmatrix}=3\begin{bmatrix}0\cr 1\end{bmatrix}
$$

Thus:

| Eigenvector direction | Eigenvalue | Effect |
|---|---:|---|
| $[1,0]^T$ | 2 | Horizontal direction doubles |
| $[0,1]^T$ | 3 | Vertical direction triples |

Any nonzero multiple of an eigenvector is also an eigenvector with the same eigenvalue. The numerical representation is therefore not unique.

> **In plain words:** an eigenvector is really a *direction* (a line through the origin). $[1,0]$, $[5,0]$ and $[-3,0]$ all describe the same direction, so any of them can be used.


### 2.1 How This Connects to What we 've Already Learned

Your mathematical learning path now connects naturally:

- **Vectors:** Represent information.
- **Dot products:** Measure alignment.
- **Vector projection:** Extract components along a direction.
- **Matrices:** Transform vectors.
- **Determinants:** Describe volume scaling and invertibility.
- **Eigenvectors:** Identify special transformation directions.
- **Eigenvalues:** Measure scaling along those directions.
- **PCA:** Uses eigenvectors and eigenvalues to find useful lower-dimensional representations.

```mermaid
flowchart LR
    V["Vectors"] --> D["Dot product<br/>and projection"]
    V --> M["Matrices"]
    M --> DET["Determinant"]
    M --> E["Eigenvectors<br/>and eigenvalues"]
    D --> CV["Covariance matrix"]
    E --> PCA["PCA"]
    CV --> PCA
```

## 3. Meaning of positive, negative, zero, and complex eigenvalues

| Eigenvalue | Interpretation along an eigenvector |
|---|---|
| $1$ | Unchanged |
| $2$ | Twice as long |
| $0.5$ | Half as long |
| $-1$ | Same length, reversed direction |
| $-2$ | Twice as long, reversed direction |
| $0$ | Collapses to zero |

![Six rows of arrows, each showing an arrow before and after multiplication by eigenvalues 1, 2, 0.5, -1, -2 and 0](eigen-guide-figures/fig-eg-eigenvalue-meaning.svg)

**The eigenvalue is just a multiplier on the arrow's length, and a negative sign flips it.** Read top to bottom: the grey arrow is the eigenvector before the matrix acts, and the coloured arrow is $\lambda v$ after. Computed by `eigen-guide-figures/src/build.py`.

General real matrices can also have **complex eigenvalues**. For example, a 90-degree planar rotation has no nonzero real eigenvector: every nonzero real arrow changes direction. Its eigenvalues are $i$ and $-i$ over the complex numbers.

![Three arrows rotated by 90 degrees, each pointing in a new direction](eigen-guide-figures/fig-eg-rotation.svg)

**A pure rotation turns every arrow, so no arrow stays on its own line.** That is why a rotation has no real eigenvector. You can ignore complex eigenvalues on a first read: the covariance matrices used for PCA never have them.

---

# Part I: Calculating Eigenvalues and Eigenvectors

## 4. Where does the characteristic equation come from?

Start with:

$$
Av=\lambda v
$$

Using identity matrix $I$:

$$
Av-\lambda Iv=0
$$

$$
\boxed{(A-\lambda I)v=0}
$$

To have a **nonzero** solution $v$, the matrix $A-\lambda I$ must be singular. Thus:

$$
\boxed{\det(A-\lambda I)=0}
$$

This is the **characteristic equation**. Solve it for eigenvalues, then solve $(A-\lambda I)v=0$ for each eigenvector.

**Why does "singular" give a nonzero solution?** If $A-\lambda I$ could be inverted, the only solution of $(A-\lambda I)v=0$ would be $v=0$. We want a non-zero $v$, so the matrix must be non-invertible, and a matrix is non-invertible exactly when its determinant is 0.

> **In plain words:** to find eigenvalues, try to find the numbers $\lambda$ that make the matrix $A-\lambda I$ "flatten" something. Those numbers are the eigenvalues.

```mermaid
flowchart TD
    A["Start with a square matrix A"] --> B["Form A - lambda I"]
    B --> C["Set det(A - lambda I) = 0"]
    C --> D["Solve the polynomial<br/>to get the eigenvalues"]
    D --> E["For each eigenvalue,<br/>solve (A - lambda I) v = 0"]
    E --> F["Eigenvector v<br/>(any non-zero multiple works)"]
    F --> G["Check: A v = lambda v"]
```

## 5. Complete manual calculation for a 2 × 2 matrix

Take:

$$
A=\begin{bmatrix}4&2\cr 1&3\end{bmatrix}
$$

### Step 1: Form $A-\lambda I$

$$
A-\lambda I=\begin{bmatrix}4-\lambda&2\cr 1&3-\lambda\end{bmatrix}
$$

### Step 2: Set its determinant to zero

Recall $`\det\begin{bmatrix}a&b\cr c&d\end{bmatrix}=ad-bc`$.

$$
(4-\lambda)(3-\lambda)-2=0
$$

Expand the brackets: $(4-\lambda)(3-\lambda)=12-4\lambda-3\lambda+\lambda^2=\lambda^2-7\lambda+12$. Subtracting 2 gives:

$$
\lambda^2-7\lambda+10=0
$$

### Step 3: Factor the polynomial

Look for two numbers that multiply to $10$ and add to $7$: they are $5$ and $2$.

$$
(\lambda-5)(\lambda-2)=0
$$

$$
\boxed{\lambda_1=5,\quad\lambda_2=2}
$$

### Step 4: Eigenvector for $\lambda=5$

$$
A-5I=\begin{bmatrix}-1&2\cr 1&-2\end{bmatrix}
$$

Let $v=[x,y]^T$. Then $-x+2y=0$, so $x=2y$. (The second row, $x-2y=0$, says the same thing, which is what you expect: the rows of a singular matrix are redundant.) Choosing $y=1$:

$$
\boxed{v_1=\begin{bmatrix}2\cr 1\end{bmatrix}}
$$

Verify:

$$
Av_1=\begin{bmatrix}10\cr 5\end{bmatrix}=5v_1
$$

### Step 5: Eigenvector for $\lambda=2$

$$
A-2I=\begin{bmatrix}2&2\cr 1&1\end{bmatrix}
$$

Then $x+y=0$, so $x=-y$. Choosing $y=1$:

$$
\boxed{v_2=\begin{bmatrix}-1\cr 1\end{bmatrix}}
$$

Verify:

$$
Av_2=\begin{bmatrix}-2\cr 2\end{bmatrix}=2v_2
$$

### Result

| Eigenvalue | One corresponding eigenvector |
|---:|---|
| 5 | $[2,1]^T$ |
| 2 | $[-1,1]^T$ |

**Reading the result:** along the direction $[2,1]$ the matrix stretches arrows 5 times, and along $[-1,1]$ it stretches them 2 times. Every other arrow is a mix of these two, so it ends up turned. This is the ellipse in the figure in Section 1.

## 6. Useful shortcuts: trace and determinant

For a 2 × 2 matrix:

$$
\boxed{\lambda^2-\mathrm{tr}(A)\lambda+\det(A)=0}
$$

- Trace: sum of diagonal elements.
- Determinant: product of eigenvalues (counting multiplicity).

For our example:

$$
\mathrm{tr}(A)=4+3=7=5+2
$$

$$
\det(A)=4(3)-2(1)=10=5(2)
$$

In general, for an $n\times n$ matrix:

$$
\mathrm{tr}(A)=\sum_i\lambda_i,\qquad\det(A)=\prod_i\lambda_i
$$

**Use this as a free check:** after finding eigenvalues, add them and compare with the trace, multiply them and compare with the determinant. If either check fails, you made an arithmetic slip.

**Shortcut in action:** for $`A=\begin{bmatrix}4&2\cr 1&3\end{bmatrix}`$ you can skip expanding the determinant. Write $\lambda^2-7\lambda+10=0$ straight from $\mathrm{tr}=7$ and $\det=10$.

## 7. NumPy: compute and verify

```python
import numpy as np

A = np.array([[4.0, 2.0],
              [1.0, 3.0]])

values, vectors = np.linalg.eig(A)

print("Eigenvalues:", values)
print("Eigenvectors (columns):\n", vectors)

for i, lam in enumerate(values):
    v = vectors[:, i]  # Each COLUMN is an eigenvector.
    print("lambda =", lam)
    print("Av =", A @ v)
    print("lambda*v =", lam * v)
    print("Verified:", np.allclose(A @ v, lam * v))
```

Numerical libraries usually normalize eigenvectors to length 1. They may choose the opposite sign or a different order; those results can still be correct.

Expected output (values may be printed in a different order or with opposite signs):

```text
Eigenvalues: [5. 2.]
Eigenvectors (columns):
 [[ 0.89442719 -0.70710678]
 [ 0.4472136   0.70710678]]
```

These are the hand-calculated vectors scaled to length 1: $[2,1]/\sqrt5\approx[0.894,0.447]$ and $[-1,1]/\sqrt2\approx[-0.707,0.707]$.

---

# Part II: Covariance Matrices Explained from Scratch

## 8. What is variance?

Variance measures how much values spread around their mean.

For sample data $x_1,\ldots,x_n$:

$$
\bar x=\frac1n\sum_{i=1}^n x_i
$$

$$
\boxed{s_x^2=\frac{1}{n-1}\sum_{i=1}^n(x_i-\bar x)^2}
$$

This is **sample variance**. For a complete population, the corresponding population variance divides by $n$ instead of $n-1$.

Example: $x=[1,2,3]$.

- Mean: $\bar x=2$.
- Deviations: $[-1,0,1]$.
- Sum of squared deviations: $1+0+1=2$.
- Sample variance: $2/(3-1)=1$.

Higher variance means more spread in that variable, in its squared units.

> **In plain words:** variance answers "how spread out is this one feature?". Values that are all close to the average give a small variance; values scattered far from the average give a large one. We square the distances so that values below and above the mean do not cancel out.

## 9. What is covariance?

**Covariance measures whether two variables tend to move together.**

For sample observations $(x_i,y_i)$:

$$
\boxed{\mathrm{Cov}(X,Y)=\frac{1}{n-1}\sum_{i=1}^n(x_i-\bar x)(y_i-\bar y)}
$$

Interpretation:

- **Positive covariance:** higher X tends to occur with higher Y.
- **Negative covariance:** higher X tends to occur with lower Y.
- **Near-zero covariance:** little *linear* co-variation; nonlinear relationships may still exist.

![Three scatter plots: points rising together with positive covariance, points falling with negative covariance, and a round cloud with near-zero covariance](eigen-guide-figures/fig-eg-covariance-signs.svg)

**Covariance is positive when the cloud slopes up, negative when it slopes down, and near zero when it is a round blob.** Read left to right: the number in each title is the sample covariance of that synthetic cloud. Computed by `eigen-guide-figures/src/build.py`.

> **In plain words:** covariance asks "when feature X is above its average, is feature Y usually above its average too?". Yes gives a positive number, no (Y is usually below) gives a negative number, and no pattern gives about zero.

Covariance depends on measurement units and scale. **Correlation** standardizes it:

$$
\rho_{XY}=\frac{\mathrm{Cov}(X,Y)}{\sigma_X\sigma_Y}
$$

Correlation lies between -1 and 1 when both standard deviations are nonzero.

## 10. Manual covariance example

Suppose three simplified programme observations have two features:

| Programme | Feature X | Feature Y |
|---|---:|---:|
| P1 | 1 | 2 |
| P2 | 2 | 4 |
| P3 | 3 | 6 |

Means:

$$
\bar x=2,\qquad\bar y=4
$$

Centered data:

| Programme | $x_i-\bar x$ | $y_i-\bar y$ |
|---|---:|---:|
| P1 | -1 | -2 |
| P2 | 0 | 0 |
| P3 | 1 | 2 |

Sample variances:

$$
s_x^2=\frac{1+0+1}{2}=1
$$

$$
s_y^2=\frac{4+0+4}{2}=4
$$

Sample covariance:

$$
\mathrm{Cov}(X,Y)=\frac{(-1)(-2)+0+(1)(2)}{2}=2
$$

The positive covariance indicates the features rise together in this small dataset.

Because Y is exactly $2X$ here, the correlation is a perfect $\rho=\dfrac{2}{\sqrt1\cdot\sqrt4}=1$.

Check with NumPy (`rowvar=False` means "each column is a feature"):

```python
import numpy as np

X = np.array([[1, 2], [2, 4], [3, 6]], dtype=float)
print(np.cov(X, rowvar=False))
# [[1. 2.]
#  [2. 4.]]
```

## 11. What is a covariance matrix?

> **A covariance matrix is a square table that records the variance of each feature and the covariance between every pair of features.**

For two variables:

$$
\boxed{C=\begin{bmatrix}\mathrm{Var}(X)&\mathrm{Cov}(X,Y)\cr \ mathrm{Cov}(Y,X)&\mathrm{Var}(Y)\end{bmatrix}}
$$

Because $\mathrm{Cov}(X,Y)=\mathrm{Cov}(Y,X)$, covariance matrices are symmetric.

For our example:

$$
\boxed{C=\begin{bmatrix}1&2\cr 2&4\end{bmatrix}}
$$

**Read it like this:**

- Top-left `1`: variance of X.
- Bottom-right `4`: variance of Y.
- Off-diagonal `2`: X and Y co-vary positively.

```mermaid
flowchart LR
    D["Data table<br/>n samples x d features"] --> M["Subtract each<br/>column's mean"]
    M --> XC["Centered data X_c"]
    XC --> P["X_c^T X_c / (n-1)"]
    P --> C["Covariance matrix C<br/>d x d, symmetric"]
```

### Matrix form for many features

If $X_c$ is the **mean-centered data matrix** with $n$ rows (samples) and $d$ columns (features), then:

$$
\boxed{C=\frac{X_c^T X_c}{n-1}}
$$

The covariance matrix has shape $d\times d$, regardless of the number of samples.

For 10,000 programme embeddings with 384 features, the covariance matrix is `384 × 384`.

## 12. Why covariance matrices have special eigenvalues

Every covariance matrix is **symmetric positive semidefinite**. This means:

- Its eigenvalues are real and nonnegative (apart from tiny numerical rounding errors).
- Its eigenvectors can be chosen orthonormal.
- Each eigenvector defines a principal axis of variation.
- Each eigenvalue gives the variance along its corresponding **unit** eigenvector.

For the covariance matrix:

$$
C=\begin{bmatrix}1&2\cr 2&4\end{bmatrix}
$$

The eigenvalues are $5$ and $0$, with unit eigenvectors:

$$
u_1=\frac{1}{\sqrt5}\begin{bmatrix}1\cr 2\end{bmatrix},\qquad u_2=\frac{1}{\sqrt5}\begin{bmatrix}-2\cr 1\end{bmatrix}
$$

**How to see this quickly (Section 6 shortcut):** $\mathrm{tr}(C)=1+4=5$ and $\det(C)=1\cdot4-2\cdot2=0$, so $\lambda^2-5\lambda+0=0$, giving $\lambda(\lambda-5)=0$, so $\lambda=5$ and $\lambda=0$.

**Check:** $`Cu_1=\frac1{\sqrt5}\begin{bmatrix}1+4\cr 2+8\end{bmatrix}=\frac5{\sqrt5}\begin{bmatrix}1\cr 2\end{bmatrix}=5u_1`$ and $`Cu_2=\frac1{\sqrt5}\begin{bmatrix}-2+2\cr -4+4\end{bmatrix}=0`$.

Interpretation:

- Along $u_1$, variance is **5**.
- Along $u_2$, variance is **0**.
- The data cloud lies exactly on a line in this idealized example.

This is the bridge between **eigenvectors** and **PCA**.

> **In plain words:** the covariance matrix describes the *shape* of the data cloud. Its eigenvectors are the directions of the cloud's long and short axes, and its eigenvalues say how stretched the cloud is along each one. Here the cloud is a perfect line (variance 5 along the line, 0 across it).

---

# Part III: PCA and the Cloud-of-Points Picture

## 13. What is PCA?

**Principal Component Analysis (PCA)** finds orthogonal directions along which centered data varies the most, then projects the data onto a selected number of those directions.

Imagine a tilted, elongated cloud of points:

- The **long axis** is the direction of greatest variance (first principal component).
- The **short axis** is a perpendicular direction with less variance (second principal component).
- The covariance matrix's eigenvectors give those axes.
- The corresponding eigenvalues measure the variance along them.

PCA does not simply pick existing feature columns. It creates new axes as linear combinations of the original features.

![A cloud of points with two arrows along its long and short axes labelled PC1 with eigenvalue 3 and PC2 with eigenvalue 1](eigen-guide-figures/fig-eg-principal-axes.svg)

**The eigenvectors of the covariance matrix are the long and short axes of the cloud, and the eigenvalues say how spread out the data is along each.** Read the picture: the points were generated with covariance $`C=\begin{bmatrix}2&1\cr 1&2\end{bmatrix}`$ (Exercise B), whose eigenvectors are $[1,1]$ (PC1, $\lambda=3$) and $[1,-1]$ (PC2, $\lambda=1$). Arrow length is proportional to the standard deviation $\sqrt\lambda$. Computed by `eigen-guide-figures/src/build.py`.

> **In plain words:** PCA looks at a cloud of data and asks "which direction is the cloud longest?". It uses that direction as the first new axis. The second axis is the next-longest direction at a right angle to the first, and so on. If the cloud is almost flat, you can keep just the first axis and lose little.

## 14. PCA calculation: step by step

For a dataset with rows as samples:

1. Compute each feature mean.
2. Subtract each mean from its feature column.
3. Compute covariance $C=X_c^TX_c/(n-1)$.
4. Find eigenvalues/eigenvectors of $C$.
5. Sort eigenvalues descending and reorder eigenvectors accordingly.
6. Choose the top $k$ unit eigenvectors as columns of $W$.
7. Project centered data: $Z=X_cW$.

```mermaid
flowchart TD
    A["Data X<br/>n samples x d features"] --> B["Center: subtract column means"]
    B --> C["Covariance C = X_c^T X_c / (n-1)"]
    C --> D["Eigen-decomposition of C<br/>(use eigh)"]
    D --> E["Sort eigenvalues<br/>largest first"]
    E --> F["Keep top k eigenvectors<br/>as columns of W"]
    F --> G["Project: Z = X_c W<br/>n x k reduced data"]
```

![Points projected onto the first principal axis, with grey lines showing each point moving straight onto the axis](eigen-guide-figures/fig-eg-pca-projection.svg)

**Projecting onto PC1 drops each point straight onto the long axis, which keeps as much of the spread as possible with a single number per point.** Read the picture: blue points are the original 2D data, orange points are their positions on PC1, and the grey lines are the information thrown away. The title reports the share of variance kept by this sample. Computed by `eigen-guide-figures/src/build.py`.

**Worked mini-example.** The line data from Section 10 has $W=u_1=\tfrac1{\sqrt5}[1,2]^T$. The centered points are $(-1,-2),(0,0),(1,2)$, so their scores are $`Z=[-\sqrt5,\,0,\,\sqrt5]\approx[-2.236,0,2.236]`$. Two numbers per point became one, and nothing was lost because the points lie exactly on a line.

### Explained variance ratio

$$
\boxed{r_i=\frac{\lambda_i}{\sum_j\lambda_j}}
$$

For eigenvalues `[4, 1]`, the first component explains $`4/(4+1)=80\%`$ of total variance.

For eigenvalues `[5, 0]`, the first component explains 100% of total variance.

**Caution:** High retained variance does not automatically mean high predictive usefulness or high semantic retrieval accuracy.

## 15. PCA from scratch with NumPy

```python
import numpy as np

# Rows = samples, columns = features.
X = np.array([[1.0, 2.0],
              [2.0, 4.0],
              [3.0, 6.0]])

# 1. Center each feature.
means = X.mean(axis=0)
X_centered = X - means

# 2. Sample covariance matrix.
C = (X_centered.T @ X_centered) / (len(X) - 1)

# 3. eigh is appropriate for symmetric matrices.
eigenvalues, eigenvectors = np.linalg.eigh(C)

# 4. Sort by descending eigenvalue.
order = np.argsort(eigenvalues)[::-1]
eigenvalues = eigenvalues[order]
eigenvectors = eigenvectors[:, order]

# 5. Project onto the leading principal component.
W = eigenvectors[:, :1]
Z = X_centered @ W

print("Means:", means)
print("Centered data:\n", X_centered)
print("Covariance matrix:\n", C)
print("Eigenvalues:", eigenvalues)
print("Eigenvectors (columns):\n", eigenvectors)
print("Explained variance ratios:", eigenvalues / eigenvalues.sum())
print("Projected data:\n", Z)
```

Expected covariance matrix:

```text
[[1. 2.]
 [2. 4.]]
```

Expected eigenvalues (descending): approximately `[5, 0]`. Projected scores may have their signs reversed depending on the eigenvector sign convention.

Expected output of the key lines (the second eigenvalue may print as a tiny number such as `1e-17` instead of exactly `0`):

```text
Eigenvalues: [5. 0.]
Explained variance ratios: [1. 0.]
Projected data:
 [[-2.23606798]
 [ 0.        ]
 [ 2.23606798]]
```

## 16. PCA with scikit-learn

```python
import numpy as np
from sklearn.decomposition import PCA

X = np.array([[1.0, 2.0],
              [2.0, 4.0],
              [3.0, 6.0]])

pca = PCA(n_components=1)
Z = pca.fit_transform(X)

print("Reduced shape:", Z.shape)              # (3, 1)
print("Principal axis:", pca.components_)      # Sign may vary
print("Explained variance:", pca.explained_variance_)
print("Explained variance ratio:", pca.explained_variance_ratio_)
```

scikit-learn often uses **Singular Value Decomposition (SVD)** internally for PCA rather than explicitly forming a covariance matrix. The principal directions are mathematically related.

## 17. DICE example: compressing programme embeddings

Suppose DICE stores 100,000 programme embeddings, each with 384 dimensions.

- Data matrix shape: `100000 × 384`.
- Feature covariance matrix shape: `384 × 384`.
- PCA could project embeddings to 128 dimensions.
- The projected data matrix would have shape `100000 × 128`.

This could reduce storage and some computation, but PCA preserves **variance**, not necessarily semantic neighborhood relationships. Evaluate retrieval quality (for example, Recall@K and nDCG@K) on labeled programme queries before deploying embedding compression. Fit PCA only on training data to avoid leakage into evaluation.

---

# Part IV: Other AI/ML Applications

## 18. Neural networks and repeated transformations

A linear layer is $y=Wx+b$. For a square $W$, eigenvalues describe special scaling directions of its linear part.

For repeated linear dynamics:

$$
x_{t+1}=Wx_t\quad\Rightarrow\quad x_t=W^t x_0
$$

Along an eigenvector $v$:

$$
W^t v=\lambda^t v
$$

- $|\lambda|>1$: growth along that eigenvector.
- $|\lambda|<1$: decay.
- $|\lambda|=1$: unchanged magnitude along that eigenvector.

For a general matrix, stability is more nuanced, especially with non-normal matrices and defective eigenvalues. Modern nonlinear networks cannot be understood solely from weight eigenvalues.

> **In plain words:** if you apply the same matrix again and again, directions with $|\lambda|>1$ blow up and directions with $|\lambda|<1$ fade away. This is why very deep or recurrent networks can have *exploding* or *vanishing* signals.

**Tiny example:** $`W=\begin{bmatrix}1.1&0\cr 0&0.5\end{bmatrix}`$ has eigenvalues $1.1$ and $0.5$. After 10 steps the first direction is multiplied by $1.1^{10}\approx2.59$ and the second by $0.5^{10}\approx0.001$.

## 19. Spectral clustering

Represent items as a graph: nodes are programmes, weighted edges indicate similarity. Form a graph Laplacian from the adjacency and degree matrices. Eigenvectors of the Laplacian provide coordinates that reveal graph structure and can be clustered using algorithms such as k-means.

Graph construction and choice of normalized versus unnormalized Laplacian strongly affect results.

```mermaid
flowchart LR
    I["Items<br/>(programmes)"] --> G["Similarity graph<br/>adjacency matrix W"]
    G --> L["Graph Laplacian<br/>L = D - W"]
    L --> E["Smallest eigenvectors<br/>of L"]
    E --> K["k-means on the<br/>eigenvector coordinates"]
    K --> CL["Clusters"]
```

> **In plain words:** eigenvectors can turn "who is connected to whom" into coordinates, so that items in the same tightly connected group land close together and are easy to cluster.

## 20. Computer vision

Image-gradient structure matrices have eigenvalues that describe local directional intensity variation:

- Two small eigenvalues: flat region.
- One large and one small: edge-like region.
- Two large: corner-like region.

| Region | Eigenvalue pattern | Why |
|---|---|---|
| Flat wall | both small | Brightness barely changes in any direction |
| Edge | one large, one small | Brightness changes across the edge, not along it |
| Corner | both large | Brightness changes in every direction |

This intuition is used in feature and corner detection.

## 21. Eigendecomposition and diagonalization

If $A$ has enough independent eigenvectors:

$$
\boxed{A=PDP^{-1}}
$$

- $P$: eigenvectors as columns.
- $D$: eigenvalues on the diagonal.

Then:

$$
A^m=PD^mP^{-1}
$$

This makes repeated transformations easier to analyze. **Not every square matrix is diagonalizable.**

> **In plain words:** $A=PDP^{-1}$ says "switch to the eigenvector axes ($P^{-1}$), stretch each axis by its eigenvalue ($D$), then switch back ($P$)". In the eigenvector axes the matrix is just simple stretching, which is why powers $A^m$ are easy: you only raise each eigenvalue to the power $m$.

**Example with the matrix from Section 5:** $`P=\begin{bmatrix}2&-1\cr 1&1\end{bmatrix}`$, $`D=\begin{bmatrix}5&0\cr 0&2\end{bmatrix}`$. Then $A^{3}=PD^{3}P^{-1}$ uses $D^3=\mathrm{diag}(125,8)$, with no need to multiply $A$ by itself three times.

For a real symmetric matrix, the spectral theorem gives:

$$
\boxed{A=QDQ^T},\qquad Q^TQ=I
$$

This is why symmetric covariance matrices are particularly convenient.

## 22. Eigenvalues versus singular values

| Property | Eigenvalues | Singular values |
|---|---|---|
| Matrix type | Square | Square or rectangular |
| Sign | Can be negative or complex | Always nonnegative real |
| Core meaning | Scaling along invariant directions | Stretching along orthogonal input/output directions |
| Common AI use | PCA theory, spectral methods | PCA computation, compression, low-rank approximation |

Singular values satisfy:

$$
\sigma_i=\sqrt{\lambda_i(A^TA)}
$$

For general rectangular matrices in ML, SVD is often the more useful tool.

> **In plain words:** eigenvalues only make sense for square matrices and can be negative or complex. Singular values work for any matrix and are always zero or positive, so they are the safer, more general "how much does this matrix stretch" numbers.

## 23. PyTorch example

```python
import torch

C = torch.tensor([[1.0, 2.0],
                  [2.0, 4.0]], dtype=torch.float64)

# eigh for symmetric/Hermitian matrices.
values, vectors = torch.linalg.eigh(C)
print("Eigenvalues:", values)
print("Eigenvectors (columns):\n", vectors)

for i in range(len(values)):
    v = vectors[:, i]
    print("Verified:", torch.allclose(C @ v, values[i] * v))
```

On supported CUDA hardware, tensors can be placed on `device="cuda"`, but GPU acceleration is not necessarily beneficial for tiny matrices.

## 24. Which library function should I use?

| Task | NumPy | PyTorch |
|---|---|---|
| General square matrix | `np.linalg.eig(A)` | `torch.linalg.eig(A)` |
| Real symmetric matrix | `np.linalg.eigh(A)` | `torch.linalg.eigh(A)` |
| Rectangular matrix decomposition | `np.linalg.svd(A)` | `torch.linalg.svd(A)` |
| Sample covariance | `np.cov(X, rowvar=False)` | `torch.cov(X.T)` |

Use `eigh` for symmetric covariance matrices: it exploits their structure and returns real eigenvalues.

```mermaid
flowchart TD
    Q["Which matrix do you have?"] --> R{"Square?"}
    R -->|"No (rectangular)"| S["Use SVD<br/>np.linalg.svd"]
    R -->|"Yes"| T{"Symmetric?<br/>(e.g. covariance matrix)"}
    T -->|"Yes"| U["Use eigh<br/>real eigenvalues, orthogonal vectors"]
    T -->|"No"| V["Use eig<br/>may return complex values"]
```

---

# Part V: Common Misconceptions and Practice

## 25. Common misconceptions

1. **Every vector is an eigenvector:** false; it must satisfy $Av=\lambda v$ and be nonzero.
2. **Eigenvectors never reverse:** false; negative eigenvalues reverse direction but preserve the line.
3. **Eigenvalues are always positive:** false for general matrices; covariance matrices have nonnegative eigenvalues.
4. **Every real matrix has real eigenvalues:** false; rotations may have complex eigenvalues.
5. **Every square matrix is diagonalizable:** false.
6. **A large eigenvalue always means a useful feature:** false; in PCA it means high variance, not guaranteed predictive value.
7. **Covariance equals correlation:** false; covariance has units, correlation is normalized.
8. **PCA always improves ML:** false; important low-variance predictive information may be lost.
9. **Zero covariance means independence:** false in general; nonlinear dependence may remain.

## 26. Practice exercises

### Exercise A: Simple diagonal matrix

Find eigenvalues and eigenvectors of:

$$
A=\begin{bmatrix}3&0\cr 0&5\end{bmatrix}
$$

**Check:** eigenvalues 3 and 5, directions `[1,0]` and `[0,1]`.

<details>
<summary>Hint and solution</summary>

For a diagonal matrix, $\det(A-\lambda I)=(3-\lambda)(5-\lambda)=0$, so $\lambda=3,5$. The matrix only scales the axes, so the eigenvectors are the axis directions $[1,0]$ (for 3) and $[0,1]$ (for 5). The eigenvalues of a diagonal matrix are simply its diagonal entries.

</details>

### Exercise B: Symmetric matrix

$$
A=\begin{bmatrix}2&1\cr 1&2\end{bmatrix}
$$

**Check:** eigenvalues 3 and 1; directions `[1,1]` and `[1,-1]`.

<details>
<summary>Hint and solution</summary>

Use the Section 6 shortcut: $\mathrm{tr}=4$ and $\det=2\cdot2-1\cdot1=3$, so $\lambda^2-4\lambda+3=(\lambda-3)(\lambda-1)=0$. For $\lambda=3$: $`A-3I=\begin{bmatrix}-1&1\cr 1&-1\end{bmatrix}`$ gives $x=y$, direction $[1,1]$. For $\lambda=1$: $`A-I=\begin{bmatrix}1&1\cr 1&1\end{bmatrix}`$ gives $x=-y$, direction $[1,-1]$. The two directions are perpendicular, as expected for a symmetric matrix.

</details>

### Exercise C: Covariance by hand

Use $X=[1,2,3]$, $Y=[2,4,6]$. Calculate means, sample variances, sample covariance, and the `2 × 2` covariance matrix. Then find its eigenvalues and explain what the zero eigenvalue means.

<details>
<summary>Solution</summary>

Means are $2$ and $4$; sample variances are $1$ and $4$; sample covariance is $2$, so $`C=\begin{bmatrix}1&2\cr 2&4\end{bmatrix}`$ (worked through in Sections 10 and 11). The eigenvalues are $5$ and $0$ (Section 12). The zero eigenvalue means there is **no spread at all** in the direction $[-2,1]$: the points lie exactly on a line, so one number per point is enough.

</details>

### Exercise D: PCA

Use the NumPy PCA script above and verify that the leading component captures 100% of the variance for this idealized dataset.

### Exercise E: Engineering judgment

If PCA preserves 95% of embedding variance, can you conclude DICE semantic search retains 95% retrieval accuracy? **No.** Define a retrieval evaluation with labeled queries and compare Recall@K/nDCG@K before and after compression.

## 27. Quick-reference table

| Concept | Plain-English meaning |
|---|---|
| Vector | Arrow / ordered numeric features |
| Matrix | Rule transforming vectors |
| Eigenvector | Direction remaining on its line under the transformation |
| Eigenvalue | Scaling factor along that direction |
| Variance | Spread of one variable |
| Covariance | How two variables vary together |
| Covariance matrix | Table of all variances and pairwise covariances |
| Principal component | Eigenvector direction of the covariance matrix, ordered by variance |
| PCA | Project data onto leading principal components |
| Explained variance ratio | Share of total variance captured by a component |
| SVD | General-purpose matrix decomposition |
| Determinant | Product of eigenvalues; signed volume scaling |
| Trace | Sum of eigenvalues |
| Diagonalization | $A=PDP^{-1}$: switch to eigenvector axes, stretch, switch back |
| Spectral theorem | A symmetric matrix can be written $A=QDQ^T$ with orthonormal $Q$ |
| Explained variance | The eigenvalue divided by the sum of all eigenvalues |

## 28. Final takeaway

> **An eigenvector is a special direction that stays on the same line after a matrix transformation; its eigenvalue tells you how much that direction is stretched, shrunk, reversed, or collapsed.**

$$
\boxed{Av=\lambda v}
$$

For **data analysis**, the covariance matrix connects that idea to the shape of a data cloud:

> **Covariance-matrix eigenvectors point along the principal axes of variation; their eigenvalues measure variance along those axes.**

That is the foundation of PCA and one of the clearest practical links between engineering linear algebra and machine learning.

**Recommended next hands-on step:** Implement PCA from scratch with NumPy, plot the centered data cloud and principal axes using Matplotlib, and compare against `sklearn.decomposition.PCA`.
