# Eigenvalues, Eigenvectors, and Covariance Matrices: From Engineering Mathematics to AI/ML

**Audience:** Software engineers refreshing linear algebra for AI and machine learning  
**Tools:** NumPy, SciPy, scikit-learn, PyTorch  
**Goal:** Understand the intuition, calculations, and practical applications, especially PCA and embeddings.

---

## 1. The intuition: special directions in a cloud of data

> **An eigenvector is a special direction that stays on the same line when a matrix transforms it. Its eigenvalue tells you how much that direction stretches or shrinks.**

Think of data as a **cloud of points on a grid**. A matrix $A$ is a rule that pushes, pulls, shears, reflects, or rotates the grid and its points. Most arrows drawn from the origin change angle after the transformation. An **eigenvector** $v$ does not move off its original *line*: the transformed arrow is a scalar multiple of itself.

$$\boxed{Av=\lambda v}$$

- $A$: square matrix representing a linear transformation.
- $v\ne0$: eigenvector, a special direction.
- $\lambda$: eigenvalue, its scaling factor.
- $Av$: transformed vector.

**Precision:** A negative eigenvalue reverses the arrow, but it remains on the same line. A zero eigenvalue collapses it to the origin. The data-cloud picture is particularly useful for a **covariance matrix**, whose eigenvectors identify the principal axes of the cloud.

### A physical analogy

Imagine drawing several arrows on a rubber sheet and stretching the sheet horizontally twice as much and vertically three times as much. Most diagonal arrows change angle. But arrows exactly along the horizontal or vertical axes remain on their respective lines. Those axes are eigenvector directions.

---

## 2. Refresh: vectors, matrices, and transformations

A vector is an ordered list of numbers:

$$v=\begin{bmatrix}1\\1\end{bmatrix}$$

A matrix is a rectangular arrangement of numbers. A square matrix can transform vectors of the matching dimension:

$$A=\begin{bmatrix}2&0\\0&3\end{bmatrix}$$

$$Av=\begin{bmatrix}2&0\\0&3\end{bmatrix}\begin{bmatrix}1\\1\end{bmatrix}=\begin{bmatrix}2\\3\end{bmatrix}$$

The vector `[1,1]` changes direction, so it is **not** an eigenvector of this matrix.

But:

$$A\begin{bmatrix}1\\0\end{bmatrix}=2\begin{bmatrix}1\\0\end{bmatrix}$$

$$A\begin{bmatrix}0\\1\end{bmatrix}=3\begin{bmatrix}0\\1\end{bmatrix}$$

Thus:

| Eigenvector direction | Eigenvalue | Effect |
|---|---:|---|
| $[1,0]^T$ | 2 | Horizontal direction doubles |
| $[0,1]^T$ | 3 | Vertical direction triples |

Any nonzero multiple of an eigenvector is also an eigenvector with the same eigenvalue. The numerical representation is therefore not unique.

## 3. Meaning of positive, negative, zero, and complex eigenvalues

| Eigenvalue | Interpretation along an eigenvector |
|---|---|
| $1$ | Unchanged |
| $2$ | Twice as long |
| $0.5$ | Half as long |
| $-1$ | Same length, reversed direction |
| $-2$ | Twice as long, reversed direction |
| $0$ | Collapses to zero |

General real matrices can also have **complex eigenvalues**. For example, a 90-degree planar rotation has no nonzero real eigenvector: every nonzero real arrow changes direction. Its eigenvalues are $i$ and $-i$ over the complex numbers.

---

# Part I: Calculating Eigenvalues and Eigenvectors

## 4. Where does the characteristic equation come from?

Start with:

$$Av=\lambda v$$

Using identity matrix $I$:

$$Av-\lambda Iv=0$$

$$\boxed{(A-\lambda I)v=0}$$

To have a **nonzero** solution $v$, the matrix $A-\lambda I$ must be singular. Thus:

$$\boxed{\det(A-\lambda I)=0}$$

This is the **characteristic equation**. Solve it for eigenvalues, then solve $(A-\lambda I)v=0$ for each eigenvector.

## 5. Complete manual calculation for a 2 × 2 matrix

Take:

$$A=\begin{bmatrix}4&2\\1&3\end{bmatrix}$$

### Step 1: Form $A-\lambda I$

$$A-\lambda I=\begin{bmatrix}4-\lambda&2\\1&3-\lambda\end{bmatrix}$$

### Step 2: Set its determinant to zero

Recall $\det\begin{bmatrix}a&b\\c&d\end{bmatrix}=ad-bc$.

$$(4-\lambda)(3-\lambda)-2=0$$

$$\lambda^2-7\lambda+10=0$$

### Step 3: Factor the polynomial

$$(\lambda-5)(\lambda-2)=0$$

$$\boxed{\lambda_1=5,\quad\lambda_2=2}$$

### Step 4: Eigenvector for $\lambda=5$

$$A-5I=\begin{bmatrix}-1&2\\1&-2\end{bmatrix}$$

Let $v=[x,y]^T$. Then $-x+2y=0$, so $x=2y$. Choosing $y=1$:

$$\boxed{v_1=\begin{bmatrix}2\\1\end{bmatrix}}$$

Verify:

$$Av_1=\begin{bmatrix}10\\5\end{bmatrix}=5v_1$$

### Step 5: Eigenvector for $\lambda=2$

$$A-2I=\begin{bmatrix}2&2\\1&1\end{bmatrix}$$

Then $x+y=0$, so $x=-y$. Choosing $y=1$:

$$\boxed{v_2=\begin{bmatrix}-1\\1\end{bmatrix}}$$

Verify:

$$Av_2=\begin{bmatrix}-2\\2\end{bmatrix}=2v_2$$

### Result

| Eigenvalue | One corresponding eigenvector |
|---:|---|
| 5 | $[2,1]^T$ |
| 2 | $[-1,1]^T$ |

## 6. Useful shortcuts: trace and determinant

For a 2 × 2 matrix:

$$\boxed{\lambda^2-\operatorname{tr}(A)\lambda+\det(A)=0}$$

- Trace: sum of diagonal elements.
- Determinant: product of eigenvalues (counting multiplicity).

For our example:

$$\operatorname{tr}(A)=4+3=7=5+2$$

$$\det(A)=4(3)-2(1)=10=5(2)$$

In general, for an $n\times n$ matrix:

$$\operatorname{tr}(A)=\sum_i\lambda_i,\qquad\det(A)=\prod_i\lambda_i$$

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

---

# Part II: Covariance Matrices Explained from Scratch

## 8. What is variance?

Variance measures how much values spread around their mean.

For sample data $x_1,\ldots,x_n$:

$$\bar x=\frac1n\sum_{i=1}^n x_i$$

$$\boxed{s_x^2=\frac{1}{n-1}\sum_{i=1}^n(x_i-\bar x)^2}$$

This is **sample variance**. For a complete population, the corresponding population variance divides by $n$ instead of $n-1$.

Example: $x=[1,2,3]$.

- Mean: $\bar x=2$.
- Deviations: $[-1,0,1]$.
- Sum of squared deviations: $1+0+1=2$.
- Sample variance: $2/(3-1)=1$.

Higher variance means more spread in that variable, in its squared units.

## 9. What is covariance?

**Covariance measures whether two variables tend to move together.**

For sample observations $(x_i,y_i)$:

$$\boxed{\operatorname{Cov}(X,Y)=\frac{1}{n-1}\sum_{i=1}^n(x_i-\bar x)(y_i-\bar y)}$$

Interpretation:

- **Positive covariance:** higher X tends to occur with higher Y.
- **Negative covariance:** higher X tends to occur with lower Y.
- **Near-zero covariance:** little *linear* co-variation; nonlinear relationships may still exist.

Covariance depends on measurement units and scale. **Correlation** standardizes it:

$$\rho_{XY}=\frac{\operatorname{Cov}(X,Y)}{\sigma_X\sigma_Y}$$

Correlation lies between -1 and 1 when both standard deviations are nonzero.

## 10. Manual covariance example

Suppose three simplified programme observations have two features:

| Programme | Feature X | Feature Y |
|---|---:|---:|
| P1 | 1 | 2 |
| P2 | 2 | 4 |
| P3 | 3 | 6 |

Means:

$$\bar x=2,\qquad\bar y=4$$

Centered data:

| Programme | $x_i-\bar x$ | $y_i-\bar y$ |
|---|---:|---:|
| P1 | -1 | -2 |
| P2 | 0 | 0 |
| P3 | 1 | 2 |

Sample variances:

$$s_x^2=\frac{1+0+1}{2}=1$$

$$s_y^2=\frac{4+0+4}{2}=4$$

Sample covariance:

$$\operatorname{Cov}(X,Y)=\frac{(-1)(-2)+0+(1)(2)}{2}=2$$

The positive covariance indicates the features rise together in this small dataset.

## 11. What is a covariance matrix?

> **A covariance matrix is a square table that records the variance of each feature and the covariance between every pair of features.**

For two variables:

$$\boxed{C=\begin{bmatrix}\operatorname{Var}(X)&\operatorname{Cov}(X,Y)\\\operatorname{Cov}(Y,X)&\operatorname{Var}(Y)\end{bmatrix}}$$

Because $\operatorname{Cov}(X,Y)=\operatorname{Cov}(Y,X)$, covariance matrices are symmetric.

For our example:

$$\boxed{C=\begin{bmatrix}1&2\\2&4\end{bmatrix}}$$

**Read it like this:**

- Top-left `1`: variance of X.
- Bottom-right `4`: variance of Y.
- Off-diagonal `2`: X and Y co-vary positively.

### Matrix form for many features

If $X_c$ is the **mean-centered data matrix** with $n$ rows (samples) and $d$ columns (features), then:

$$\boxed{C=\frac{X_c^T X_c}{n-1}}$$

The covariance matrix has shape $d\times d$, regardless of the number of samples.

For 10,000 programme embeddings with 384 features, the covariance matrix is `384 × 384`.

## 12. Why covariance matrices have special eigenvalues

Every covariance matrix is **symmetric positive semidefinite**. This means:

- Its eigenvalues are real and nonnegative (apart from tiny numerical rounding errors).
- Its eigenvectors can be chosen orthonormal.
- Each eigenvector defines a principal axis of variation.
- Each eigenvalue gives the variance along its corresponding **unit** eigenvector.

For the covariance matrix:

$$C=\begin{bmatrix}1&2\\2&4\end{bmatrix}$$

The eigenvalues are $5$ and $0$, with unit eigenvectors:

$$u_1=\frac{1}{\sqrt5}\begin{bmatrix}1\\2\end{bmatrix},\qquad u_2=\frac{1}{\sqrt5}\begin{bmatrix}-2\\1\end{bmatrix}$$

Interpretation:

- Along $u_1$, variance is **5**.
- Along $u_2$, variance is **0**.
- The data cloud lies exactly on a line in this idealized example.

This is the bridge between **eigenvectors** and **PCA**.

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

## 14. PCA calculation: step by step

For a dataset with rows as samples:

1. Compute each feature mean.
2. Subtract each mean from its feature column.
3. Compute covariance $C=X_c^TX_c/(n-1)$.
4. Find eigenvalues/eigenvectors of $C$.
5. Sort eigenvalues descending and reorder eigenvectors accordingly.
6. Choose the top $k$ unit eigenvectors as columns of $W$.
7. Project centered data: $Z=X_cW$.

### Explained variance ratio

$$\boxed{r_i=\frac{\lambda_i}{\sum_j\lambda_j}}$$

For eigenvalues `[4, 1]`, the first component explains $4/(4+1)=80\%$ of total variance.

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

$$x_{t+1}=Wx_t\quad\Rightarrow\quad x_t=W^t x_0$$

Along an eigenvector $v$:

$$W^t v=\lambda^t v$$

- $|\lambda|>1$: growth along that eigenvector.
- $|\lambda|<1$: decay.
- $|\lambda|=1$: unchanged magnitude along that eigenvector.

For a general matrix, stability is more nuanced, especially with non-normal matrices and defective eigenvalues. Modern nonlinear networks cannot be understood solely from weight eigenvalues.

## 19. Spectral clustering

Represent items as a graph: nodes are programmes, weighted edges indicate similarity. Form a graph Laplacian from the adjacency and degree matrices. Eigenvectors of the Laplacian provide coordinates that reveal graph structure and can be clustered using algorithms such as k-means.

Graph construction and choice of normalized versus unnormalized Laplacian strongly affect results.

## 20. Computer vision

Image-gradient structure matrices have eigenvalues that describe local directional intensity variation:

- Two small eigenvalues: flat region.
- One large and one small: edge-like region.
- Two large: corner-like region.

This intuition is used in feature and corner detection.

## 21. Eigendecomposition and diagonalization

If $A$ has enough independent eigenvectors:

$$\boxed{A=PDP^{-1}}$$

- $P$: eigenvectors as columns.
- $D$: eigenvalues on the diagonal.

Then:

$$A^m=PD^mP^{-1}$$

This makes repeated transformations easier to analyze. **Not every square matrix is diagonalizable.**

For a real symmetric matrix, the spectral theorem gives:

$$\boxed{A=QDQ^T},\qquad Q^TQ=I$$

This is why symmetric covariance matrices are particularly convenient.

## 22. Eigenvalues versus singular values

| Property | Eigenvalues | Singular values |
|---|---|---|
| Matrix type | Square | Square or rectangular |
| Sign | Can be negative or complex | Always nonnegative real |
| Core meaning | Scaling along invariant directions | Stretching along orthogonal input/output directions |
| Common AI use | PCA theory, spectral methods | PCA computation, compression, low-rank approximation |

Singular values satisfy:

$$\sigma_i=\sqrt{\lambda_i(A^TA)}$$

For general rectangular matrices in ML, SVD is often the more useful tool.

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

$$A=\begin{bmatrix}3&0\\0&5\end{bmatrix}$$

**Check:** eigenvalues 3 and 5, directions `[1,0]` and `[0,1]`.

### Exercise B: Symmetric matrix

$$A=\begin{bmatrix}2&1\\1&2\end{bmatrix}$$

**Check:** eigenvalues 3 and 1; directions `[1,1]` and `[1,-1]`.

### Exercise C: Covariance by hand

Use $X=[1,2,3]$, $Y=[2,4,6]$. Calculate means, sample variances, sample covariance, and the `2 × 2` covariance matrix. Then find its eigenvalues and explain what the zero eigenvalue means.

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

## 28. Final takeaway

> **An eigenvector is a special direction that stays on the same line after a matrix transformation; its eigenvalue tells you how much that direction is stretched, shrunk, reversed, or collapsed.**

$$\boxed{Av=\lambda v}$$

For **data analysis**, the covariance matrix connects that idea to the shape of a data cloud:

> **Covariance-matrix eigenvectors point along the principal axes of variation; their eigenvalues measure variance along those axes.**

That is the foundation of PCA and one of the clearest practical links between engineering linear algebra and machine learning.

**Recommended next hands-on step:** Implement PCA from scratch with NumPy, plot the centered data cloud and principal axes using Matplotlib, and compare against `sklearn.decomposition.PCA`.
