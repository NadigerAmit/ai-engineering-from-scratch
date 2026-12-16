# Understanding Vector Projection in Linear Algebra and Artificial Intelligence

*A step-by-step guide, from the first picture to PCA, least squares, and embeddings.*

**Audience:** Software engineers learning artificial intelligence  
**Prerequisites:** Basic mathematics, vectors, and Python

> **In one sentence:** To *project* vector A onto vector B means to find the part of A that points along B. Everything else in this guide is a way of seeing, calculating, or using that one idea.

## How to Use This Guide

### The learning path

| Stage | Sections | You will learn |
|---|---|---|
| **See it** | 1–3 | What projection means, using a walk and a shadow |
| **Calculate it** | 4–9 | The formula, where it comes from, and worked examples (positive, zero, negative) |
| **Understand it** | 10–16 | The three cases, the link to the dot product and cosine, decomposition, the closest-point idea, the projection matrix, 3D |
| **Run it** | 17–18 | NumPy code that you can copy and change |
| **Use it in AI** | 19–21 | PCA, removing a direction from an embedding, least squares, attention, embeddings, DICE |
| **Check yourself** | 22–25 | Misconceptions, practice problems with answers, formula sheet, takeaway |

### How to study each section

1. Read the **"In plain words"** box first.
2. Look at the **picture** before reading the formulas.
3. Work the small example **by hand**.
4. Run the **code** and change the numbers.
5. Try the **practice problems** in Section 23.

### Notation used in this guide

| Symbol | Say it as | Meaning |
|---|---|---|
| $A,\ B$ | "A", "B" | Vectors (lists of numbers). $A$ is the vector being projected; $B$ is the direction |
| $A\cdot B$ | "A dot B" | Multiply matching entries and add |
| $\Vert A\Vert$ | "length of A" | $\sqrt{a_1^2+a_2^2+\dots}$ |
| $\mathrm{proj}_B(A)$ | "projection of A onto B" | The vector part of A along B |
| $\mathrm{comp}_B(A)$ | "component of A along B" | The signed length of that part (a single number) |
| $\theta$ | "theta" | The angle between $A$ and $B$ |
| $A_{\parallel},\ A_{\perp}$ | "A parallel", "A perpendicular" | The parts of A along B and at a right angle to B |

### Colours used in the pictures

| Colour | Meaning |
|---|---|
| Blue | The vector $A$ being projected |
| Violet | The direction $B$ (and the line through it) |
| Green | The projection of $A$ onto $B$ |
| Rose | The leftover part, perpendicular to $B$ |
| Indigo | Angles and right-angle marks |

All pictures are drawn on coordinate axes (x to the right, y up) by a script, so the numbers in them are computed from the examples in the text. To regenerate them, run `node vector-projection-figures/src/figs.mjs` from this folder.

---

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

## 2. What Does "Projection" Mean?

> **In plain words:** Projection answers the question *"how much of this arrow goes in that direction?"*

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
3\cr
4
\end{bmatrix}
$$

Now suppose we want to know:

**How much of this movement was toward the east?**

The east direction can be represented by:

$$
B =
\begin{bmatrix}
1\cr
0
\end{bmatrix}
$$

We calculate the projection of A onto B.

The result is:

$$
\boxed{
\mathrm{proj}_B(A)=
\begin{bmatrix}
3\cr
0
\end{bmatrix}
}
$$

This tells us that 3 meters of the movement was along the east direction.

The northward component is excluded because we are measuring only the eastward contribution.

![Projecting A = (3,4) onto B = (1,0): the green arrow is the part of A that points east](vector-projection-figures/fig-vp-shadow.svg)

**Projecting A = (3,4) onto B = (1,0) keeps the 3 units that point east and drops the 4 units that point north.** Read from the origin: the blue arrow is A, the dashed rose line drops straight down to the line through B, and the green arrow is the projection. Computed by `vector-projection-figures/src/figs.mjs`.

---

## 3. Understanding Projection as a Shadow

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

In the picture above, B is the "floor" (a line), the light shines straight down onto it (at a right angle), and the green arrow is the shadow.

### Important Concept

Projection does not change the original vector.

Instead, it calculates a new vector representing the component of A along B.

---

## 4. Mathematical Definition of Vector Projection

> **In plain words:** Scale B by the right amount so that it lands exactly where the shadow of A falls. The formula below computes that amount.

Suppose we have two vectors:

$$
A =
\begin{bmatrix}
a_1\cr
a_2
\end{bmatrix}
$$

$$
B =
\begin{bmatrix}
b_1\cr
b_2
\end{bmatrix}
$$

The projection of A onto B is:

$$
\boxed{
\mathrm{proj}_B(A)=
\frac{A\cdot B}{B\cdot B}B
}
$$

Where:

- A is the vector being projected.
- B is the vector defining the projection direction.
- $A\cdot B$ is the dot product of A and B.
- $B\cdot B$ is the dot product of B with itself.

**Important:** B must be a nonzero vector.

### 4.1 Reading the formula in words

The formula has two pieces:

| Piece | Name | What it does |
|---|---|---|
| $\dfrac{A\cdot B}{B\cdot B}$ | A single number (a scalar) | *How many copies of B* we need |
| $B$ | The direction vector | The direction that those copies point in |

So the projection is always **"some number times B"**. That is why it must lie on the line through B.

### 4.2 Where the formula comes from

We want the projection to be some multiple of B, say $cB$, and we want the leftover part $A-cB$ to be **perpendicular** to B (a light shining straight down). Perpendicular means the dot product is zero:

$$
(A-cB)\cdot B=0
$$

Expand:

$$
A\cdot B-c\ (B\cdot B)=0
$$

Solve for $c$:

$$
c=\frac{A\cdot B}{B\cdot B}
$$

Therefore $\mathrm{proj}_B(A)=cB=\dfrac{A\cdot B}{B\cdot B}B$, which is the formula above. The formula is just "pick the multiple of B that leaves a perpendicular leftover".

---

## 5. Step-by-Step Projection Calculation

Consider:

$$
A =
\begin{bmatrix}
3\cr
4
\end{bmatrix}
$$

$$
B =
\begin{bmatrix}
1\cr
0
\end{bmatrix}
$$

We want to calculate:

$$
\mathrm{proj}_B(A)
$$

### Step 1: Calculate the Dot Product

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

### Step 2: Calculate B · B

$$
B\cdot B=(1\times1)+(0\times0)
$$

Therefore:

$$
\boxed{B\cdot B=1}
$$

### Step 3: Apply the Projection Formula

$$
\mathrm{proj}_B(A)=
\frac{A\cdot B}{B\cdot B}B
$$

Substitute:

$$
\mathrm{proj}_B(A)=
\frac{3}{1}
\begin{bmatrix}
1\cr
0
\end{bmatrix}
$$

Multiply:

$$
\boxed{
\mathrm{proj}_B(A)=
\begin{bmatrix}
3\cr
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

### Quick recipe

1. Compute $A\cdot B$.
2. Compute $B\cdot B$.
3. Divide the first by the second to get a number $c$.
4. Multiply B by $c$.

---

## 6. Scalar Projection vs Vector Projection

> **In plain words:** The *scalar* projection is a single number: how far along B the shadow reaches (negative if it points backwards). The *vector* projection is that distance turned into an arrow lying on B.

There are two related concepts:

1. Scalar projection
2. Vector projection

### 6.1 Scalar Projection

Scalar projection tells us the signed length of vector A along the direction of B.

Formula:

$$
\boxed{
\mathrm{comp}_B(A)=
\frac{A\cdot B}{\Vert B\Vert}
}
$$

Where:

$$
\Vert B\Vert=\sqrt{b_1^2+b_2^2}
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
\Vert B\Vert=\sqrt{1^2+0^2}=1
$$

Therefore:

$$
\mathrm{comp}_B(A)=\frac{3}{1}
$$

$$
\boxed{\mathrm{comp}_B(A)=3}
$$

The result is a single number.

### 6.2 Vector Projection

Vector projection provides both magnitude and direction.

Formula:

$$
\boxed{
\mathrm{proj}_B(A)=
\frac{A\cdot B}{B\cdot B}B
}
$$

Result:

$$
\boxed{
\mathrm{proj}_B(A)=[3,0]
}
$$

### 6.3 Comparison

| Property | Scalar Projection | Vector Projection |
|---|---|---|
| Output | Single number | Vector |
| Meaning | Signed length along B | Component of A along B |
| Includes direction? | Through positive/negative sign | Yes, as a vector |
| Example | 3 | [3,0] |
| Common use | Measuring directional contribution | Vector decomposition and geometric calculations |

### 6.4 How the two are connected

The vector projection is the scalar projection placed on a **unit vector** (a vector of length 1) pointing along B:

$$
\boxed{
\mathrm{proj}_B(A)=\mathrm{comp}_B(A)\ \hat B,
\qquad
\hat B=\frac{B}{\Vert B\Vert}
}
$$

Check with $A=[3,4]$ and $B=[2,1]$:

- $\Vert B\Vert=\sqrt5\approx2.236$ and $A\cdot B=10$, so $\mathrm{comp}_B(A)=10/\sqrt5\approx4.472$.
- $\hat B=[2,1]/\sqrt5\approx[0.894,0.447]$.
- $\mathrm{proj}_B(A)\approx4.472\times[0.894,0.447]=[4,2]$.

The direct formula gives the same result: $\dfrac{10}{5}[2,1]=[4,2]$. The length of the projection is $|\mathrm{comp}_B(A)|$.

---

## 7. Projection When Vectors Are Not Horizontal

So far, vector B pointed along the X-axis.

But projection works for any nonzero direction.

Consider:

$$
A =
\begin{bmatrix}
3\cr
4
\end{bmatrix}
$$

$$
B =
\begin{bmatrix}
1\cr
1
\end{bmatrix}
$$

Now B points diagonally.

We want to project A onto B.

### Step 1: Calculate A · B

$$
A\cdot B=(3\times1)+(4\times1)
$$

$$
A\cdot B=7
$$

### Step 2: Calculate B · B

$$
B\cdot B=(1\times1)+(1\times1)
$$

$$
B\cdot B=2
$$

### Step 3: Calculate Projection

$$
\mathrm{proj}_B(A)=
\frac{7}{2}
\begin{bmatrix}
1\cr
1
\end{bmatrix}
$$

Therefore:

$$
\boxed{
\mathrm{proj}_B(A)=
\begin{bmatrix}
3.5\cr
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

![Projecting A = (3,4) onto B = (1,1) gives (3.5,3.5)](vector-projection-figures/fig-vp-diagonal.svg)

**Projecting A = (3,4) onto the diagonal B = (1,1) gives (3.5,3.5), and the leftover (-0.5,0.5) meets the diagonal at a right angle.** Read from the origin: the green arrow lies on the violet line through B, and the short rose segment joins it to the tip of A. Computed by `vector-projection-figures/src/figs.mjs`.

### 7.1 Does the length of B matter?

No. Only the **direction** of B matters. Take $A=[3,4]$ and three vectors on the same line:

| B | $A\cdot B$ | $B\cdot B$ | Multiplier | $\mathrm{proj}_B(A)$ |
|---|---|---|---|---|
| $[1,\ 0.5]$ | 5 | 1.25 | 4 | $[4,\ 2]$ |
| $[2,\ 1]$ | 10 | 5 | 2 | $[4,\ 2]$ |
| $[4,\ 2]$ | 20 | 20 | 1 | $[4,\ 2]$ |

A longer B needs a smaller multiplier, and a shorter B needs a larger one; the ratio $\dfrac{A\cdot B}{B\cdot B}$ makes the two effects cancel.

![Three vectors B of different lengths on one line give the same projection](vector-projection-figures/fig-vp-scale.svg)

**Changing the length of B does not change the projection of A onto it, because only the line that B defines matters.** Read the table on the right: each row uses a different B and ends at the same green point (4,2). Computed by `vector-projection-figures/src/figs.mjs`.

---

## 8. What Happens When Vectors Are Perpendicular?

Consider:

$$
A =
\begin{bmatrix}
3\cr
0
\end{bmatrix}
$$

$$
B =
\begin{bmatrix}
0\cr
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
\mathrm{proj}_B(A)=
\frac{0}{16}B
$$

$$
\boxed{
\mathrm{proj}_B(A)=[0,0]
}
$$

### Interpretation

Vector A has no component in the direction of B.

Therefore, its projection onto B is zero.

This gives us an important relationship:

**When two nonzero vectors are perpendicular, their dot product and scalar projection are zero.**

---

## 9. What Happens When Vectors Point in Opposite Directions?

Consider:

$$
A =
\begin{bmatrix}
-3\cr
0
\end{bmatrix}
$$

$$
B =
\begin{bmatrix}
1\cr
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
\mathrm{proj}_B(A)=
-3
\begin{bmatrix}
1\cr
0
\end{bmatrix}
$$

$$
\boxed{
\mathrm{proj}_B(A)=[-3,0]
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

## 10. The Three Cases at a Glance

> **In plain words:** The sign of $A\cdot B$ tells you the story. Positive: A leans toward B. Zero: A and B are at a right angle and A casts no shadow. Negative: A leans away from B, so the shadow points backwards.

| $A\cdot B$ | Angle between A and B | Scalar projection | Vector projection |
|---|---|---|---|
| Positive | Less than 90 degrees | Positive | Points the **same way** as B |
| Zero | Exactly 90 degrees | Zero | The **zero vector** |
| Negative | More than 90 degrees | Negative | Points the **opposite way** to B |

![Positive, zero and negative projection](vector-projection-figures/fig-vp-cases.svg)

**The sign of the dot product decides whether the projection points with B, vanishes, or points against B.** Read left to right: the examples are the ones from Sections 5, 8 and 9, and the green arrow is shifted down a little so it does not hide the violet arrow. Computed by `vector-projection-figures/src/figs.mjs`.

In every case the projection lies **on the line through B**; only its direction along that line and its length change.

---

## 11. Relationship Between Projection and Dot Product

> **In plain words:** The dot product contains the projection. Dividing the dot product by the length of B leaves the projection length.

The dot product is:

$$
\boxed{
A\cdot B=\Vert A\Vert\Vert B\Vert\cos(\theta)
}
$$

Where:

- $\Vert A\Vert$ is the magnitude of A.
- $\Vert B\Vert$ is the magnitude of B.
- $\theta$ is the angle between the vectors.

The scalar projection formula is:

$$
\mathrm{comp}_B(A)=
\frac{A\cdot B}{\Vert B\Vert}
$$

Substitute the dot product formula:

$$
\mathrm{comp}_B(A)=
\frac{\Vert A\Vert\Vert B\Vert\cos(\theta)}{\Vert B\Vert}
$$

Cancel $\Vert B\Vert$:

$$
\boxed{
\mathrm{comp}_B(A)=\Vert A\Vert\cos(\theta)
}
$$

### Important Understanding

Scalar projection depends on:

1. The magnitude of vector A.
2. The angle between A and B.

It does not depend on the magnitude of B.

Only the direction of B matters.

### 11.1 The right-triangle picture

This is ordinary school trigonometry. Drop the perpendicular from the tip of A onto the line through B. You get a right triangle whose longest side is A, and the side lying along B has length $\Vert A\Vert\cos\theta$ ("adjacent over hypotenuse").

![The right triangle formed by A, its projection, and the leftover](vector-projection-figures/fig-vp-angle.svg)

**The scalar projection of A onto B equals the length of A times the cosine of the angle between them.** Read from the origin: A = (3,4) has length 5, the angle is 53.13 degrees, cos is 0.6, and the side along B has length 5 x 0.6 = 3. Computed by `vector-projection-figures/src/figs.mjs`.

---

## 12. Relationship Between Projection and Cosine Similarity

> **In plain words:** Cosine similarity ignores length and only asks "do they point the same way?" (a number from -1 to 1). Projection keeps the length and asks "how far along B does A reach?".

Cosine similarity measures how closely two vectors align.

Formula:

$$
\boxed{
\cos(\theta)=
\frac{A\cdot B}{\Vert A\Vert\Vert B\Vert}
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
\Vert A\Vert=\sqrt{3^2+4^2}=5
$$

Magnitude of B:

$$
\Vert B\Vert=1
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
\boxed{\mathrm{comp}_B(A)=3}
$$

Vector projection:

$$
\boxed{\mathrm{proj}_B(A)=[3,0]}
$$

### Comparison

| Operation | Result | Meaning |
|---|---|---|
| Dot product | 3 | Alignment weighted by magnitudes |
| Cosine similarity | 0.6 | Directional alignment |
| Scalar projection | 3 | Signed length along B |
| Vector projection | [3,0] | Component of A along B |

### 12.1 How they relate in one line

$$
\mathrm{comp}_B(A)=\Vert A\Vert\cos(\theta)
\qquad\Longrightarrow\qquad
\cos(\theta)=\frac{\mathrm{comp}_B(A)}{\Vert A\Vert}
$$

Cosine similarity is the scalar projection **divided by the length of A**. If you first scale both vectors to length 1, the cosine, the dot product, and the scalar projection are all the same number. This is why vector databases normalise embeddings and then use fast dot products.

---

## 13. Understanding Vector Decomposition

> **In plain words:** Projection lets you cut any vector into two pieces at a right angle to each other: the piece along B and the piece left over. Add the pieces and you get A back.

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
A_{\parallel}=\mathrm{proj}_B(A)
$$

And:

$$
A_{\perp}=A-\mathrm{proj}_B(A)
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

### A tilted example

The same idea works when B is not along an axis. Take $A=[3,4]$ and $B=[2,1]$:

$$
\frac{A\cdot B}{B\cdot B}=\frac{10}{5}=2,
\qquad
A_{\parallel}=2[2,1]=[4,2],
\qquad
A_{\perp}=[3,4]-[4,2]=[-1,2]
$$

Check that the pieces are perpendicular: $[4,2]\cdot[-1,2]=-4+4=0$.

![A splits into a part along B and a part perpendicular to B](vector-projection-figures/fig-vp-decomposition.svg)

**A vector splits into a part along B and a part perpendicular to B, and the two parts add back to A.** Read from the origin: the green arrow (4,2) lies on the line through B, the rose arrow (-1,2) is perpendicular to it, and together they form a rectangle whose diagonal is A. Computed by `vector-projection-figures/src/figs.mjs`.

### The Pythagorean check

Because the two parts are perpendicular, their squared lengths add up to the squared length of A:

$$
\Vert A\Vert^2=\Vert A_{\parallel}\Vert^2+\Vert A_{\perp}\Vert^2
\qquad\Rightarrow\qquad
25=20+5
$$

This also shows why projection can never be longer than the original vector.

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

## 14. Why Perpendicular? The Closest-Point Property

> **In plain words:** Among all points on the line through B, the projection is the one **nearest** to A. That is the real reason projection is so useful: it is the best approximation of A that can be written as a multiple of B.

Take $A=[3,4]$ and the line through $B=[2,1]$. Compare the distance from A to three points of that line:

| Point on the line | Distance from A |
|---|---|
| $[2,1]$ | $\sqrt{1^2+3^2}\approx3.16$ |
| $[4,2]$ (the projection) | $\sqrt{(-1)^2+2^2}\approx\mathbf{2.24}$ |
| $[6,3]$ | $\sqrt{3^2+1^2}\approx3.16$ |

The projection wins. The segment from A to it is the perpendicular leftover.

![The projection is the closest point on the line to A](vector-projection-figures/fig-vp-closest.svg)

**The projection is the point on the line closest to A, and the segment joining them is perpendicular to the line.** Read from A: the two grey dashed segments are longer than the rose one, which ends at the green projection. Computed by `vector-projection-figures/src/figs.mjs`.

**Why this matters:**

- **Least squares:** fitting a line or a model to data means finding the closest point the model can reach, which is a projection.
- **Compression and PCA:** projecting onto a few directions keeps the closest possible approximation.
- **Error:** the length of the leftover, $\Vert A_{\perp}\Vert$, is exactly the error of the approximation.

---

## 15. Projection as a Matrix

> **In plain words:** Projecting onto B is a linear operation, so it can be written as a matrix $P$. Multiply any vector by $P$ and you get its shadow on B. In code you build $P$ once and reuse it for many vectors.

Because $\mathrm{proj}_B(A)=\dfrac{B\ (B\cdot A)}{B\cdot B}$ and $B\cdot A=B^TA$, we can write:

$$
\boxed{
P=\frac{BB^T}{B^TB},
\qquad
\mathrm{proj}_B(A)=P\ A
}
$$

For $B=[2,1]$ (as a column), $BB^T$ is the outer product and $B^TB=5$:

$$
BB^T=\begin{bmatrix}2\cr 1\end{bmatrix}\begin{bmatrix}2&1\end{bmatrix}=\begin{bmatrix}4&2\cr 2&1\end{bmatrix},
\qquad
P=\frac15\begin{bmatrix}4&2\cr 2&1\end{bmatrix}=\begin{bmatrix}0.8&0.4\cr 0.4&0.2\end{bmatrix}
$$

Apply it to $A=[3,4]$:

$$
PA=\begin{bmatrix}0.8&0.4\cr 0.4&0.2\end{bmatrix}\begin{bmatrix}3\cr 4\end{bmatrix}=\begin{bmatrix}4\cr 2\end{bmatrix}
$$

This matches Section 13. The matrix $I-P$ projects onto the perpendicular part: $(I-P)A=[-1,2]$.

### Properties of a projection matrix

| Property | Meaning |
|---|---|
| $P^2=P$ | Projecting twice changes nothing: the shadow of a shadow is the same shadow |
| $P^T=P$ | $P$ is symmetric (this is what makes it an *orthogonal* projection) |
| Rank 1 | It maps the whole plane onto one line |
| Determinant 0 | It collapses area to zero, so it cannot be undone (information is lost) |
| Eigenvalues 1 and 0 | Vectors along B stay put (eigenvalue 1); vectors perpendicular to B vanish (eigenvalue 0) |
| Trace = 1 | The sum of the eigenvalues equals the rank |

You can verify the eigenvalue claim by hand: $P[2,1]^T=[2,1]^T$ (stays) and $P[-1,2]^T=[0,0]^T$ (vanishes).

These ideas are developed in the companion guide *Matrix Guide for AI and ML* (`matrix-guide-from-basics-to-advanced.md`): determinants and collapse in Section 11 onward, rank in Section 24, and orthogonal projections in Section 28.

---

## 16. Projection in 3D and Higher Dimensions

> **In plain words:** Nothing changes in more dimensions. The formula uses only dot products, which work for lists of any length. You can also project onto a whole **plane** instead of a line.

### 16.1 Onto a line in 3D

Take $A=[2,3,4]$ and $B=[1,2,2]$:

$$
A\cdot B=2+6+8=16,
\qquad
B\cdot B=1+4+4=9,
\qquad
\mathrm{proj}_B(A)=\frac{16}{9}[1,2,2]\approx[1.78,\ 3.56,\ 3.56]
$$

The leftover is $A_{\perp}\approx[0.22,\ -0.56,\ 0.44]$, and $A_{\perp}\cdot B=0.22-1.11+0.89=0$, so it is perpendicular. The Pythagorean check holds too: $\Vert A\Vert^2=29$ and $5.33^2+0.745^2\approx28.44+0.56=29$.

### 16.2 Onto a plane

To project onto the **floor** (the xy-plane), keep x and y and set the height to zero. For $A=[2,3,4]$ the projection is $[2,3,0]$ and the leftover is $[0,0,4]$, perpendicular to everything on the floor.

![Projecting a 3D vector onto the xy-plane](vector-projection-figures/fig-vp-plane-3d.svg)

**In 3D, projecting A = (2,3,4) onto the floor plane keeps (2,3,0) and drops the height.** Read from the origin: the blue arrow is A, the dashed rose line drops straight down, and the green arrow is the shadow on the violet floor. The x axis points toward the viewer. Computed by `vector-projection-figures/src/figs.mjs`.

For a general plane spanned by the columns of a matrix $M$, the projection matrix is:

$$
\boxed{
P=M\ (M^TM)^{-1}M^T
}
$$

With a single column $M=B$ this reduces to $\dfrac{BB^T}{B^TB}$ from Section 15. This formula is the heart of **least squares** (Section 19.3).

### 16.3 Embeddings with many dimensions

Real embeddings have hundreds or thousands of numbers, but the calculation is identical. A 4-dimensional toy example:

$$
A=[0.2,\ 0.9,\ 0.1,\ 0.4],\qquad B=[0.1,\ 0.8,\ 0.0,\ 0.3]
$$

$$
A\cdot B=0.86,\qquad B\cdot B=0.74,\qquad
\mathrm{proj}_B(A)=\frac{0.86}{0.74}B\approx[0.116,\ 0.930,\ 0,\ 0.349]
$$

The cosine similarity is $0.86/(1.01\times0.860)\approx0.99$, so A and B are nearly parallel and the projection is close to A itself.

---

## 17. Python Example: Vector Projection Using NumPy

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

### 17.1 A reusable function

Once you understand the steps, wrap them in a function that works for vectors of any length:

```python
import numpy as np


def project(a, b):
    """Return (vector projection, scalar projection) of a onto b."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    dot_bb = b @ b
    if dot_bb == 0:
        raise ValueError("Cannot project onto a zero vector")
    vector = (a @ b) / dot_bb * b
    scalar = (a @ b) / np.sqrt(dot_bb)
    return vector, scalar


print(project([3, 4], [1, 0]))              # (array([3., 0.]), 3.0)
print(project([3, 4], [1, 1]))              # (array([3.5, 3.5]), 4.949...)
print(project([2, 3, 4], [1, 2, 2]))        # 3D example from Section 16
```

---

## 18. Python Example: Vector Decomposition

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

### 18.1 The tilted example and the Pythagorean check

```python
import numpy as np

A = np.array([3.0, 4.0])
B = np.array([2.0, 1.0])

parallel = (A @ B) / (B @ B) * B
perpendicular = A - parallel

print(parallel)                         # [4. 2.]
print(perpendicular)                    # [-1.  2.]
print(perpendicular @ B)                # 0.0
print(A @ A, parallel @ parallel + perpendicular @ perpendicular)   # 25.0 25.0
```

### 18.2 The projection matrix in code

```python
import numpy as np

A = np.array([3.0, 4.0])
B = np.array([2.0, 1.0])

P = np.outer(B, B) / (B @ B)        # P = B B^T / (B^T B)
print(P)                            # [[0.8 0.4]
                                    #  [0.4 0.2]]
print(P @ A)                        # [4. 2.]       the projection
print((np.eye(2) - P) @ A)          # [-1.  2.]     the perpendicular part

print(np.allclose(P @ P, P))        # True: projecting twice changes nothing
print(np.allclose(P, P.T))          # True: symmetric
print(np.linalg.matrix_rank(P))     # 1
print(np.linalg.eigvalsh(P))        # [0. 1.]
```

### 18.3 Projecting onto a plane in code

```python
import numpy as np

A = np.array([2.0, 3.0, 4.0])

# Columns of M span the xy-plane (the floor).
M = np.array([[1.0, 0.0],
              [0.0, 1.0],
              [0.0, 0.0]])

P = M @ np.linalg.inv(M.T @ M) @ M.T
print(P @ A)                         # [2. 3. 0.]

# A tilted plane spanned by (1,1,0) and (0,1,1).
M2 = np.array([[1.0, 0.0],
               [1.0, 1.0],
               [0.0, 1.0]])
P2 = M2 @ np.linalg.inv(M2.T @ M2) @ M2.T
q = P2 @ A
print(q)                             # [1. 4. 3.]
print(A - q)                         # [ 1. -1.  1.]
print(M2.T @ (A - q))                # approximately [0. 0.]: leftover is perpendicular to the plane
```

In real code prefer `np.linalg.lstsq` over `np.linalg.inv` for plane projections; it is more stable for nearly dependent columns.

---

## 19. Why Is Projection Important in AI?

> **In plain words:** Whenever an AI method says "keep the important directions and drop the rest", "remove this unwanted direction", or "find the best fit", it is using projection.

Vector projection is useful in several AI and machine-learning techniques.

### 19.1 Principal Component Analysis (PCA)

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

#### Important Point

PCA does not simply select 10 existing features.

It constructs new directions from combinations of the original features and projects the data onto those directions.

#### Picture: one direction

With one unit vector $u$, each data point $x$ becomes a single number $x\cdot u$ (its scalar projection). The point is then summarised by that number, or drawn back on the line as $(x\cdot u)\ u$.

![Projecting 2D data onto one direction](vector-projection-figures/fig-vp-pca.svg)

**Projecting data onto one direction turns each 2D point into a single number while keeping most of its spread.** Read from the plum points: each dashed rose segment goes to its green projection on the violet line, and the segment length is what is thrown away. Computed by `vector-projection-figures/src/figs.mjs`.

#### Mini example in code

```python
import numpy as np

X = np.array([[ 2.0,  1.2],
              [-1.0, -0.4],
              [ 3.0,  1.5],
              [-4.0, -2.4],
              [ 0.5,  0.4],
              [-0.5,  0.1]])
X = X - X.mean(axis=0)                  # centre the data first

u = np.array([2.0, 1.0])
u = u / np.linalg.norm(u)               # a unit vector

scores = X @ u                          # 6 numbers: one per sample (2D -> 1D)
back = np.outer(scores, u)              # the points drawn back on the line

print(np.round(scores, 3))              # [ 2.296 -1.103  3.324 -4.681  0.596 -0.432]
print(np.sum(scores**2) / np.sum(X**2)) # about 0.993: 99% of the spread is kept
```

Real PCA also *chooses* the best $u$, as the top eigenvector of the covariance matrix; see Section 35 of the companion matrix guide.

### 19.2 Removing a direction from an embedding

Decomposition (Section 13) lets us delete the part of a vector that lies along an unwanted direction $d$:

$$
A_{\text{clean}}=A-\mathrm{proj}_d(A)
$$

The result is perpendicular to $d$, so it carries no information along $d$. This idea is used, for example, to remove a known bias direction from word embeddings or to remove a common "average" direction from a set of embeddings.

```python
import numpy as np

a = np.array([0.2, 0.9, 0.1, 0.4])
d = np.array([1.0, 0.0, 0.0, 0.0])      # the direction to remove

a_clean = a - (a @ d) / (d @ d) * d
print(a_clean)                          # [0.  0.9 0.1 0.4]
print(a_clean @ d)                      # 0.0
```

### 19.3 Least squares and regression

Fitting a line $y=\beta_0+\beta_1t$ to data means finding the point in the span of the model's columns that is closest to the data vector $y$. That point is the projection of $y$ onto the column space, and the **residual** (the errors) is the perpendicular leftover. The matrix form is the plane projection of Section 16.2:

$$
\hat y=X(X^TX)^{-1}X^Ty
$$

The residual $y-\hat y$ is perpendicular to every feature column. See Sections 23 and 28 of the companion matrix guide for a worked example with a picture.

### 19.4 Attention in transformers

Attention scores are dot products between a query $q$ and keys $k$. Because $q\cdot k=\mathrm{comp}_k(q)\ \Vert k\Vert$, each score is the scalar projection of the query onto the key, multiplied by the key's length. A large score means the query points strongly along that key.

---

## 20. Projection in AI Embeddings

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
\mathrm{proj}_B(A)=
\frac{0.8}{1}[1,0]
$$

Therefore:

$$
\boxed{
\mathrm{proj}_B(A)=[0.8,0]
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

## 21. Practical Example in DICE Programme Discovery

Consider a simplified programme-discovery application.

Suppose DICE generates embeddings for television programmes.

Example:

```python
programme_A = [0.8, 0.6]
programme_B = [0.4, 0.3]
```

We want to compare the programme embeddings.

### Step 1: Calculate Dot Product

$$
A\cdot B=(0.8\times0.4)+(0.6\times0.3)
$$

$$
A\cdot B=0.5
$$

### Step 2: Calculate Magnitudes

$$
\Vert A\Vert=\sqrt{0.8^2+0.6^2}=1
$$

$$
\Vert B\Vert=\sqrt{0.4^2+0.3^2}=0.5
$$

### Step 3: Calculate Cosine Similarity

$$
\cos(\theta)=\frac{0.5}{1\times0.5}
$$

$$
\boxed{\cos(\theta)=1}
$$

The vectors point in exactly the same direction.

### Step 4: Project A onto B

$$
\mathrm{proj}_B(A)=
\frac{A\cdot B}{B\cdot B}B
$$

$$
B\cdot B=0.4^2+0.3^2=0.25
$$

Therefore:

$$
\mathrm{proj}_B(A)=
\frac{0.5}{0.25}[0.4,0.3]
$$

$$
=2[0.4,0.3]
$$

$$
\boxed{
\mathrm{proj}_B(A)=[0.8,0.6]
}
$$

The projection equals A because A and B point in the same direction.

![Two embedding examples: a reference axis, and a parallel vector](vector-projection-figures/fig-vp-embedding.svg)

**Projecting the embedding A = (0.8,0.6) onto a reference axis keeps only (0.8,0), while projecting onto a parallel vector returns A itself.** Read left to right: the left plot is the example of Section 20 and the right plot is this section; in both, green marks the projection. Computed by `vector-projection-figures/src/figs.mjs`.

### Practical AI Lesson

For programme similarity search, cosine similarity or dot products are generally more appropriate than explicitly calculating vector projections.

Projection is more useful when we want to isolate the component of an embedding along a specific direction.

---

## 22. Common Misconceptions

### Misconception 1: Projection Changes the Original Vector

Incorrect.

Projection calculates a new vector representing the component along a selected direction.

The original vector remains unchanged.

### Misconception 2: Projection and Dot Product Are the Same

Incorrect.

The dot product produces a scalar.

Vector projection produces a vector.

The projection formula uses the dot product.

### Misconception 3: Projection and Cosine Similarity Are the Same

Incorrect.

Cosine similarity measures directional alignment.

Projection measures the component along a direction.

### Misconception 4: Projection Always Produces a Smaller Number

Incorrect.

The scalar projection can be negative.

Also, a vector projection may have coordinate values larger than individual coordinates of the original vector.

However, for ordinary Euclidean orthogonal projection:

$$
\Vert\mathrm{proj}_B(A)\Vert\leq\Vert A\Vert
$$

The projected vector's magnitude cannot exceed the original vector's magnitude.

For example, projecting $[3,4]$ onto $[1,1]$ gives $[3.5,3.5]$: the coordinate 3.5 is larger than the original 3, yet the length $4.95$ is smaller than $\Vert A\Vert=5$.

### Misconception 5: Projection Requires B to Be a Unit Vector

Incorrect.

B can have any nonzero magnitude.

The general formula automatically handles this:

$$
\mathrm{proj}_B(A)=
\frac{A\cdot B}{B\cdot B}B
$$

If B is a unit vector, the formula simplifies to:

$$
\boxed{
\mathrm{proj}_B(A)=(A\cdot B)B
}
$$

Section 7.1 shows three different lengths of B giving the same projection.

### Misconception 6: Projecting A onto B Is the Same as Projecting B onto A

Incorrect.

The two answers lie on different lines. With $A=[3,4]$ and $B=[1,0]$:

$$
\mathrm{proj}_B(A)=\frac{3}{1}[1,0]=[3,0],
\qquad
\mathrm{proj}_A(B)=\frac{3}{25}[3,4]=[0.36,0.48]
$$

The numerator $A\cdot B$ is the same, but the direction vector and the denominator differ.

### Misconception 7: Projection Is Only a 2D Idea

Incorrect.

The formula uses only dot products, so it works for vectors of any length. Real embeddings have hundreds or thousands of dimensions, and you can project onto lines, planes, and higher-dimensional subspaces (Section 16).

### Misconception 8: Projection Can Be Undone

Incorrect.

Projection throws information away: the leftover part is lost. Different vectors can have the same projection, so you cannot recover A from $\mathrm{proj}_B(A)$ alone. (This is why a projection matrix has determinant 0, Section 15.)

---

## 23. Practice Problems

Try each problem by hand first. Answers follow, then a code check.

1. Project $A=[2,5]$ onto $B=[0,3]$. What is the scalar projection?
2. Project $A=[4,2]$ onto $B=[1,1]$. Give the vector projection and the scalar projection.
3. Project $A=[1,2,3]$ onto $B=[0,0,2]$.
4. Are $A=[-2,1]$ and $B=[1,2]$ perpendicular? What is $\mathrm{proj}_B(A)$?
5. Project $A=[5,0]$ onto $B=[3,4]$. Then check that the leftover is perpendicular to $B$.
6. Decompose $A=[6,2]$ into parts parallel and perpendicular to $B=[1,3]$.
7. Does the answer to Problem 1 change if $B=[0,30]$ instead?
8. Is $\mathrm{proj}_B(A)$ always shorter than $A$? Give the one case where they have equal length.

### Answers

1. $A\cdot B=15$, $B\cdot B=9$, so $\mathrm{proj}_B(A)=\frac{15}{9}[0,3]=[0,5]$. Scalar projection $=15/3=5$.
2. $A\cdot B=6$, $B\cdot B=2$, so $\mathrm{proj}_B(A)=3[1,1]=[3,3]$. Scalar projection $=6/\sqrt2\approx4.243$.
3. $A\cdot B=6$, $B\cdot B=4$, so $\mathrm{proj}_B(A)=1.5[0,0,2]=[0,0,3]$.
4. $A\cdot B=(-2)(1)+(1)(2)=0$, so yes, they are perpendicular and $\mathrm{proj}_B(A)=[0,0]$.
5. $A\cdot B=15$, $B\cdot B=25$, so $\mathrm{proj}_B(A)=0.6[3,4]=[1.8,2.4]$. The leftover is $[5,0]-[1.8,2.4]=[3.2,-2.4]$, and $[3.2,-2.4]\cdot[3,4]=9.6-9.6=0$.
6. $A\cdot B=12$, $B\cdot B=10$, so $A_{\parallel}=1.2[1,3]=[1.2,3.6]$ and $A_{\perp}=[6,2]-[1.2,3.6]=[4.8,-1.6]$. Check: $[4.8,-1.6]\cdot[1,3]=4.8-4.8=0$.
7. No. Only the direction of B matters. Now $A\cdot B=150$ and $B\cdot B=900$, so $\mathrm{proj}_B(A)=\frac{150}{900}[0,30]=[0,5]$, the same answer.
8. It is never longer (Misconception 4). It has equal length exactly when A already lies on the line through B (then the leftover is zero).

```python
import numpy as np


def proj(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return (a @ b) / (b @ b) * b


print(proj([2, 5], [0, 3]))             # [0. 5.]
print(proj([4, 2], [1, 1]), 6 / np.sqrt(2))   # [3. 3.]  4.2426...
print(proj([1, 2, 3], [0, 0, 2]))       # [0. 0. 3.]
print(np.dot([-2, 1], [1, 2]))          # 0
print(proj([5, 0], [3, 4]))             # [1.8 2.4]
a = np.array([6.0, 2.0]); b = np.array([1.0, 3.0])
print(proj(a, b), a - proj(a, b))       # [1.2 3.6] [ 4.8 -1.6]
print(proj([2, 5], [0, 30]))            # [0. 5.]
```

---

## 24. Summary Table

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
| Closest-point property | The projection is the nearest point on the line to A |
| Projection matrix | $P=BB^T/(B^TB)$; satisfies $P^2=P$ and $P^T=P$ |
| Projection onto a plane | $P=M(M^TM)^{-1}M^T$; the basis of least squares |

### Formula sheet

| Quantity | Formula | Example ($A=[3,4]$, $B=[2,1]$) |
|---|---|---|
| Dot product | $A\cdot B=a_1b_1+a_2b_2$ | 10 |
| Length | $\Vert B\Vert=\sqrt{B\cdot B}$ | $\sqrt5\approx2.236$ |
| Scalar projection | $\dfrac{A\cdot B}{\Vert B\Vert}$ | 4.472 |
| Vector projection | $\dfrac{A\cdot B}{B\cdot B}B$ | $[4,2]$ |
| Perpendicular part | $A-\mathrm{proj}_B(A)$ | $[-1,2]$ |
| Cosine similarity | $\dfrac{A\cdot B}{\Vert A\Vert\Vert B\Vert}$ | 0.894 |
| Projection matrix | $\dfrac{BB^T}{B^TB}$ | $\begin{bmatrix}0.8&0.4\cr 0.4&0.2\end{bmatrix}$ |

---

## 25. Final Takeaway

The most important concept is:

> **Projecting vector A onto vector B means finding how much of A lies along the direction defined by B.**

Remember the following relationships:

### Dot Product

$$
\boxed{
A\cdot B=\Vert A\Vert\Vert B\Vert\cos(\theta)
}
$$

### Scalar Projection

$$
\boxed{
\mathrm{comp}_B(A)=
\frac{A\cdot B}{\Vert B\Vert}
}
$$

### Vector Projection

$$
\boxed{
\mathrm{proj}_B(A)=
\frac{A\cdot B}{B\cdot B}B
}
$$

### Cosine Similarity

$$
\boxed{
\cos(\theta)=
\frac{A\cdot B}{\Vert A\Vert\Vert B\Vert}
}
$$

### Vector Decomposition

$$
\boxed{
A=\mathrm{proj}_B(A)
+\left(A-\mathrm{proj}_B(A)\right)
}
$$

### Projection Matrix

$$
\boxed{
P=\frac{BB^T}{B^TB},
\qquad
\mathrm{proj}_B(A)=PA
}
$$

### Five things to remember

1. Projection is "some number times B", so it always lies on the line through B.
2. The leftover is perpendicular to B, and the projection is the closest point on the line to A.
3. The sign of $A\cdot B$ gives the sign of the projection; zero means no shadow.
4. Only the direction of B matters, not its length.
5. Projection throws information away, so it cannot be undone.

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
