# Understanding Vector Projection in Linear Algebra and Artificial Intelligence

## 1. Introduction

Vector projection is an important mathematical concept used in:

- Linear algebra
- Machine learning
- Artificial intelligence
- Computer graphics
- Physics
- Dimensionality reduction
- Principal Component Analysis (PCA)
- Vector embeddings

Before understanding the mathematical formula, we should understand what the word **projection** actually means.

---

# 2. What Does "Projection" Mean?

In simple English:

**Projection means finding how much of one vector lies along the direction of another vector.**

Imagine two vectors:

- Vector A represents movement in a particular direction.
- Vector B represents another direction.

When we say:

**"Project vector A onto vector B"**

We are asking:

> How much of vector A is pointing along the direction defined by vector B?

### Real-World Example

Imagine walking diagonally toward the northeast.

Your movement is:

- 3 meters toward the east.
- 4 meters toward the north.

Your total movement is represented by:

$$
A =
\begin{bmatrix}
3\\
4
\end{bmatrix}
$$

Now suppose we want to know:

**How much of this movement was toward the east?**

The east direction can be represented by:

$$
B =
\begin{bmatrix}
1\\
0
\end{bmatrix}
$$

We calculate the projection of A onto B.

The result is:

$$
\boxed{
\operatorname{proj}_B(A)=
\begin{bmatrix}
3\\
0
\end{bmatrix}
}
$$

This tells us that 3 meters of the movement was along the east direction.

The northward component is excluded because we are measuring only the eastward contribution.

---

# 3. Understanding Projection as a Shadow

A useful way to understand projection is to imagine a shadow.

Consider:

1. A pencil held diagonally.
2. A light shining perpendicular to the floor.
3. The pencil casting a shadow on the floor.

The shadow represents the component of the pencil along the floor.

Similarly:

- Vector A is the original vector.
- Vector B defines the direction onto which we project.
- The projected vector is the shadow of A along B.

### Important Concept

Projection does not change the original vector.

Instead, it calculates a new vector representing the component of A along B.

---

# 4. Mathematical Definition of Vector Projection

Suppose we have two vectors:

$$
A =
\begin{bmatrix}
a_1\\
a_2
\end{bmatrix}
$$

$$
B =
\begin{bmatrix}
b_1\\
b_2
\end{bmatrix}
$$

The projection of A onto B is:

$$
\boxed{
\operatorname{proj}_B(A)=
\frac{A\cdot B}{B\cdot B}B
}
$$

Where:

- A is the vector being projected.
- B is the vector defining the projection direction.
- A · B is the dot product of A and B.
- B · B is the dot product of B with itself.

**Important:** B must be a nonzero vector.

---

# 5. Step-by-Step Projection Calculation

Consider:

$$
A =
\begin{bmatrix}
3\\
4
\end{bmatrix}
$$

$$
B =
\begin{bmatrix}
1\\
0
\end{bmatrix}
$$

We want to calculate:

$$
\operatorname{proj}_B(A)
$$

## Step 1: Calculate the Dot Product

The dot product formula is:

$$
A\cdot B=a_1b_1+a_2b_2
$$

Substitute the values:

$$
A\cdot B=(3\times1)+(4\times0)
$$

Therefore:

$$
\boxed{A\cdot B=3}
$$

## Step 2: Calculate B · B

$$
B\cdot B=(1\times1)+(0\times0)
$$

Therefore:

$$
\boxed{B\cdot B=1}
$$

## Step 3: Apply the Projection Formula

$$
\operatorname{proj}_B(A)=
\frac{A\cdot B}{B\cdot B}B
$$

Substitute:

$$
\operatorname{proj}_B(A)=
\frac{3}{1}
\begin{bmatrix}
1\\
0
\end{bmatrix}
$$

Multiply:

$$
\boxed{
\operatorname{proj}_B(A)=
\begin{bmatrix}
3\\
0
\end{bmatrix}
}
$$

### Interpretation

Original vector:

$$
A=[3,4]
$$

Projected vector:

$$
[3,0]
$$

The original vector contains both horizontal and vertical components.

The projection retains only the horizontal component because B points horizontally.

---

# 6. Scalar Projection vs Vector Projection

There are two related concepts:

1. Scalar projection
2. Vector projection

## 6.1 Scalar Projection

Scalar projection tells us the signed length of vector A along the direction of B.

Formula:

$$
\boxed{
\operatorname{comp}_B(A)=
\frac{A\cdot B}{\|B\|}
}
$$

Where:

$$
\|B\|=\sqrt{b_1^2+b_2^2}
$$

For our example:

$$
A=[3,4]
$$

$$
B=[1,0]
$$

Magnitude of B:

$$
\|B\|=\sqrt{1^2+0^2}=1
$$

Therefore:

$$
\operatorname{comp}_B(A)=\frac{3}{1}
$$

$$
\boxed{\operatorname{comp}_B(A)=3}
$$

The result is a single number.

## 6.2 Vector Projection

Vector projection provides both magnitude and direction.

Formula:

$$
\boxed{
\operatorname{proj}_B(A)=
\frac{A\cdot B}{B\cdot B}B
}
$$

Result:

$$
\boxed{
\operatorname{proj}_B(A)=[3,0]
}
$$

## 6.3 Comparison

| Property | Scalar Projection | Vector Projection |
|---|---|---|
| Output | Single number | Vector |
| Meaning | Signed length along B | Component of A along B |
| Includes direction? | Through positive/negative sign | Yes, as a vector |
| Example | 3 | [3,0] |
| Common use | Measuring directional contribution | Vector decomposition and geometric calculations |

---

# 7. Projection When Vectors Are Not Horizontal

So far, vector B pointed along the X-axis.

But projection works for any nonzero direction.

Consider:

$$
A =
\begin{bmatrix}
3\\
4
\end{bmatrix}
$$

$$
B =
\begin{bmatrix}
1\\
1
\end{bmatrix}
$$

Now B points diagonally.

We want to project A onto B.

## Step 1: Calculate A · B

$$
A\cdot B=(3\times1)+(4\times1)
$$

$$
A\cdot B=7
$$

## Step 2: Calculate B · B

$$
B\cdot B=(1\times1)+(1\times1)
$$

$$
B\cdot B=2
$$

## Step 3: Calculate Projection

$$
\operatorname{proj}_B(A)=
\frac{7}{2}
\begin{bmatrix}
1\\
1
\end{bmatrix}
$$

Therefore:

$$
\boxed{
\operatorname{proj}_B(A)=
\begin{bmatrix}
3.5\\
3.5
\end{bmatrix}
}
$$

### What Does This Mean?

The original vector is:

$$
A=[3,4]
$$

The projected vector is:

$$
[3.5,3.5]
$$

Notice that the projected vector points in the same direction as B.

This is a fundamental property of vector projection.

**The projection of A onto B always lies along the line defined by B.**

It may point in the same direction as B, the opposite direction, or be the zero vector.

---

# 8. What Happens When Vectors Are Perpendicular?

Consider:

$$
A =
\begin{bmatrix}
3\\
0
\end{bmatrix}
$$

$$
B =
\begin{bmatrix}
0\\
4
\end{bmatrix}
$$

Vector A points horizontally.

Vector B points vertically.

The vectors are perpendicular.

Calculate the dot product:

$$
A\cdot B=(3\times0)+(0\times4)
$$

$$
A\cdot B=0
$$

Therefore:

$$
\operatorname{proj}_B(A)=
\frac{0}{16}B
$$

$$
\boxed{
\operatorname{proj}_B(A)=[0,0]
}
$$

### Interpretation

Vector A has no component in the direction of B.

Therefore, its projection onto B is zero.

This gives us an important relationship:

**When two nonzero vectors are perpendicular, their dot product and scalar projection are zero.**

---

# 9. What Happens When Vectors Point in Opposite Directions?

Consider:

$$
A =
\begin{bmatrix}
-3\\
0
\end{bmatrix}
$$

$$
B =
\begin{bmatrix}
1\\
0
\end{bmatrix}
$$

Calculate:

$$
A\cdot B=-3
$$

$$
B\cdot B=1
$$

Therefore:

$$
\operatorname{proj}_B(A)=
-3
\begin{bmatrix}
1\\
0
\end{bmatrix}
$$

$$
\boxed{
\operatorname{proj}_B(A)=[-3,0]
}
$$

The scalar projection is:

$$
\boxed{-3}
$$

### Interpretation

A negative scalar projection means that A points in the opposite direction to B.

The vector projection still lies along the line defined by B.

---

# 10. Relationship Between Projection and Dot Product

The dot product is:

$$
\boxed{
A\cdot B=\|A\|\|B\|\cos(\theta)
}
$$

Where:

- ||A|| is the magnitude of A.
- ||B|| is the magnitude of B.
- θ is the angle between the vectors.

The scalar projection formula is:

$$
\operatorname{comp}_B(A)=
\frac{A\cdot B}{\|B\|}
$$

Substitute the dot product formula:

$$
\operatorname{comp}_B(A)=
\frac{\|A\|\|B\|\cos(\theta)}{\|B\|}
$$

Cancel ||B||:

$$
\boxed{
\operatorname{comp}_B(A)=\|A\|\cos(\theta)
}
$$

### Important Understanding

Scalar projection depends on:

1. The magnitude of vector A.
2. The angle between A and B.

It does not depend on the magnitude of B.

Only the direction of B matters.

---

# 11. Relationship Between Projection and Cosine Similarity

Cosine similarity measures how closely two vectors align.

Formula:

$$
\boxed{
\cos(\theta)=
\frac{A\cdot B}{\|A\|\|B\|}
}
$$

Projection and cosine similarity are related, but they answer different questions.

### Example

Consider:

$$
A=[3,4]
$$

$$
B=[1,0]
$$

Magnitude of A:

$$
\|A\|=\sqrt{3^2+4^2}=5
$$

Magnitude of B:

$$
\|B\|=1
$$

Dot product:

$$
A\cdot B=3
$$

Cosine similarity:

$$
\cos(\theta)=\frac{3}{5\times1}
$$

$$
\boxed{\cos(\theta)=0.6}
$$

Scalar projection:

$$
\boxed{\operatorname{comp}_B(A)=3}
$$

Vector projection:

$$
\boxed{\operatorname{proj}_B(A)=[3,0]}
$$

### Comparison

| Operation | Result | Meaning |
|---|---|---|
| Dot product | 3 | Alignment weighted by magnitudes |
| Cosine similarity | 0.6 | Directional alignment |
| Scalar projection | 3 | Signed length along B |
| Vector projection | [3,0] | Component of A along B |

---

# 12. Why Is Projection Important in AI?

Vector projection is useful in several AI and machine-learning techniques.

## 12.1 Principal Component Analysis (PCA)

PCA is a dimensionality-reduction technique.

Imagine a dataset containing 100 features.

PCA identifies directions that capture the largest amount of variation in the data.

These directions are called principal components.

The data can then be projected onto a smaller number of principal components.

For example:

```text
Original dataset:
100 features per sample

PCA transformation:
Select 10 principal components

Projected dataset:
10 features per sample
```

The objective is to preserve as much useful variation as possible while reducing dimensionality.

### Important Point

PCA does not simply select 10 existing features.

It constructs new directions from combinations of the original features and projects the data onto those directions.

---

# 13. Projection in AI Embeddings

In AI systems, text, images, and other content can be represented as vectors called embeddings.

For example, a simplified television programme embedding might be:

$$
A=[0.8,0.6]
$$

Suppose we define a reference direction:

$$
B=[1,0]
$$

Project A onto B:

$$
\operatorname{proj}_B(A)=
\frac{0.8}{1}[1,0]
$$

Therefore:

$$
\boxed{
\operatorname{proj}_B(A)=[0.8,0]
}
$$

This tells us how much of A lies along the selected direction.

### Important AI Consideration

In real embedding models, individual dimensions do not necessarily correspond to human-readable concepts such as:

- Action
- Comedy
- Drama
- Sports

The example above is simplified to explain the mathematics.

In production AI systems, meaningful directions may need to be learned or identified through additional analysis.

---

# 14. Practical Example in DICE Programme Discovery

Consider a simplified programme-discovery application.

Suppose DICE generates embeddings for television programmes.

Example:

```python
programme_A = [0.8, 0.6]
programme_B = [0.4, 0.3]
```

We want to compare the programme embeddings.

## Step 1: Calculate Dot Product

$$
A\cdot B=(0.8\times0.4)+(0.6\times0.3)
$$

$$
A\cdot B=0.5
$$

## Step 2: Calculate Magnitudes

$$
\|A\|=\sqrt{0.8^2+0.6^2}=1
$$

$$
\|B\|=\sqrt{0.4^2+0.3^2}=0.5
$$

## Step 3: Calculate Cosine Similarity

$$
\cos(\theta)=\frac{0.5}{1\times0.5}
$$

$$
\boxed{\cos(\theta)=1}
$$

The vectors point in exactly the same direction.

## Step 4: Project A onto B

$$
\operatorname{proj}_B(A)=
\frac{A\cdot B}{B\cdot B}B
$$

$$
B\cdot B=0.4^2+0.3^2=0.25
$$

Therefore:

$$
\operatorname{proj}_B(A)=
\frac{0.5}{0.25}[0.4,0.3]
$$

$$
=2[0.4,0.3]
$$

$$
\boxed{
\operatorname{proj}_B(A)=[0.8,0.6]
}
$$

The projection equals A because A and B point in the same direction.

### Practical AI Lesson

For programme similarity search, cosine similarity or dot products are generally more appropriate than explicitly calculating vector projections.

Projection is more useful when we want to isolate the component of an embedding along a specific direction.

---

# 15. Python Example: Vector Projection Using NumPy

Install NumPy if necessary:

```bash
uv pip install numpy
```

Create a Python file:

```bash
nano vector_projection.py
```

Add the following code:

```python
import numpy as np

# =====================================================
# Step 1: Define two vectors
# =====================================================

# Vector A is the vector we want to project.
A = np.array([3.0, 4.0])

# Vector B defines the projection direction.
B = np.array([1.0, 0.0])

# =====================================================
# Step 2: Calculate dot products
# =====================================================

# Dot product of A and B.
dot_AB = np.dot(A, B)

# Dot product of B with itself.
dot_BB = np.dot(B, B)

# =====================================================
# Step 3: Validate the direction vector
# =====================================================

# Projection is undefined if B is a zero vector.
if dot_BB == 0:
    raise ValueError("Cannot project onto a zero vector")

# =====================================================
# Step 4: Calculate vector projection
# =====================================================

projection = (dot_AB / dot_BB) * B

# =====================================================
# Step 5: Calculate scalar projection
# =====================================================

scalar_projection = dot_AB / np.linalg.norm(B)

# =====================================================
# Step 6: Calculate cosine similarity
# =====================================================

magnitude_A = np.linalg.norm(A)
magnitude_B = np.linalg.norm(B)

if magnitude_A == 0:
    raise ValueError("Cosine similarity is undefined for A=0")

cosine_similarity = dot_AB / (magnitude_A * magnitude_B)

# =====================================================
# Step 7: Display results
# =====================================================

print("Original vector A:", A)
print("Direction vector B:", B)

print("Dot product:", dot_AB)

print("Scalar projection:", scalar_projection)

print("Vector projection:", projection)

print("Cosine similarity:", cosine_similarity)
```

Run:

```bash
python vector_projection.py
```

Expected output:

```text
Original vector A: [3. 4.]
Direction vector B: [1. 0.]

Dot product: 3.0

Scalar projection: 3.0

Vector projection: [3. 0.]

Cosine similarity: 0.6
```

---

# 16. Understanding Vector Decomposition

Projection also helps us split a vector into two components:

1. A component parallel to B.
2. A component perpendicular to B.

Mathematically:

$$
\boxed{
A=A_{\parallel}+A_{\perp}
}
$$

Where:

$$
A_{\parallel}=\operatorname{proj}_B(A)
$$

And:

$$
A_{\perp}=A-\operatorname{proj}_B(A)
$$

### Example

Consider:

$$
A=[3,4]
$$

$$
B=[1,0]
$$

Parallel component:

$$
A_{\parallel}=[3,0]
$$

Perpendicular component:

$$
A_{\perp}=[3,4]-[3,0]
$$

$$
\boxed{
A_{\perp}=[0,4]
}
$$

Therefore:

$$
\boxed{
[3,4]=[3,0]+[0,4]
}
$$

### Why Is This Useful?

Vector decomposition is useful in:

- Geometry
- Physics
- Signal processing
- Numerical optimization
- Orthogonal projections
- Least-squares problems
- Machine learning

---

# 17. Python Example: Vector Decomposition

```python
import numpy as np

# Original vector.
A = np.array([3.0, 4.0])

# Reference direction.
B = np.array([1.0, 0.0])

# Calculate projection.
parallel = (np.dot(A, B) / np.dot(B, B)) * B

# Calculate perpendicular component.
perpendicular = A - parallel

print("Original vector:", A)

print("Parallel component:", parallel)

print("Perpendicular component:", perpendicular)

# Verify that both components reconstruct A.
reconstructed = parallel + perpendicular

print("Reconstructed vector:", reconstructed)

# Verify perpendicularity.
print(
    "Dot product of perpendicular component and B:",
    np.dot(perpendicular, B)
)
```

Expected output:

```text
Original vector: [3. 4.]

Parallel component: [3. 0.]

Perpendicular component: [0. 4.]

Reconstructed vector: [3. 4.]

Dot product of perpendicular component and B: 0.0
```

The zero dot product confirms that the remaining component is perpendicular to B.

---

# 18. Common Misconceptions

## Misconception 1: Projection Changes the Original Vector

Incorrect.

Projection calculates a new vector representing the component along a selected direction.

The original vector remains unchanged.

## Misconception 2: Projection and Dot Product Are the Same

Incorrect.

The dot product produces a scalar.

Vector projection produces a vector.

The projection formula uses the dot product.

## Misconception 3: Projection and Cosine Similarity Are the Same

Incorrect.

Cosine similarity measures directional alignment.

Projection measures the component along a direction.

## Misconception 4: Projection Always Produces a Smaller Number

Incorrect.

The scalar projection can be negative.

Also, a vector projection may have coordinate values larger than individual coordinates of the original vector.

However, for ordinary Euclidean orthogonal projection:

$$
\|\operatorname{proj}_B(A)\|\leq\|A\|
$$

The projected vector's magnitude cannot exceed the original vector's magnitude.

## Misconception 5: Projection Requires B to Be a Unit Vector

Incorrect.

B can have any nonzero magnitude.

The general formula automatically handles this:

$$
\operatorname{proj}_B(A)=
\frac{A\cdot B}{B\cdot B}B
$$

If B is a unit vector, the formula simplifies to:

$$
\boxed{
\operatorname{proj}_B(A)=(A\cdot B)B
}
$$

---

# 19. Summary Table

| Concept | Meaning |
|---|---|
| Vector | Quantity with magnitude and direction |
| Vector magnitude | Length of a vector |
| Dot product | Measures alignment weighted by magnitudes |
| Cosine similarity | Measures directional similarity |
| Scalar projection | Signed length of A along B |
| Vector projection | Component of A along B |
| Perpendicular vectors | Dot product equals zero |
| Parallel vectors | Projection lies along the same line |
| Vector decomposition | Splitting a vector into parallel and perpendicular components |
| PCA | Projects data onto principal-component directions |
| AI embeddings | Numerical representations of content |
| Projection in AI | Measures components along selected directions |

---

# 20. Final Takeaway

The most important concept is:

> **Projecting vector A onto vector B means finding how much of A lies along the direction defined by B.**

Remember the following relationships:

### Dot Product

$$
\boxed{
A\cdot B=\|A\|\|B\|\cos(\theta)
}
$$

### Scalar Projection

$$
\boxed{
\operatorname{comp}_B(A)=
\frac{A\cdot B}{\|B\|}
}
$$

### Vector Projection

$$
\boxed{
\operatorname{proj}_B(A)=
\frac{A\cdot B}{B\cdot B}B
}
$$

### Cosine Similarity

$$
\boxed{
\cos(\theta)=
\frac{A\cdot B}{\|A\|\|B\|}
}
$$

### Vector Decomposition

$$
\boxed{
A=\operatorname{proj}_B(A)
+\left(A-\operatorname{proj}_B(A)\right)
}
$$

## Key Learning for AI Engineers

Understanding vector projection provides a foundation for:

1. Dot products
2. Cosine similarity
3. Orthogonal vectors
4. Matrix transformations
5. Principal Component Analysis (PCA)
6. Dimensionality reduction
7. Embedding analysis
8. Least-squares optimization

For applications such as DICE programme discovery, cosine similarity is usually more directly useful for comparing embeddings.

However, projection is an important mathematical concept for understanding how information can be represented along selected directions in a vector space.

---

**Document:** Understanding Vector Projection in Linear Algebra and AI

**Audience:** Software Engineers Learning Artificial Intelligence

**Prerequisites:** Basic mathematics, vectors, and Python

**Recommended Libraries:** NumPy, SciPy, Matplotlib, PyTorch