# Engineering Math Refresher for AI & Machine Learning — The Complete Edition

> **Audience:** an engineer who studied maths 20+ years ago and wants to rebuild everything needed for modern AI/ML — fast, intuitively, with worked numbers.
> **Maths rendering:** formulas use LaTeX (`$...$` inline, `$$...$$` block). Open in VS Code Markdown Preview (or GitHub) to see them properly.
> **All numeric examples in this document were checked with Python/NumPy.**

Today's AI does not invent new mathematics. It combines first- and second-year engineering topics — **algebra, trigonometry, vectors & matrices, calculus, differential equations, signals & systems, probability** — at enormous scale. If you remember the *ideas*, the rest is just notation.

---

## Table of Contents

0. [How to use this guide, notation & Greek alphabet](#0-how-to-use-this-guide-notation--greek-alphabet)
1. [Algebra & Basic Operations](#1-algebra--basic-operations)
2. [Trigonometry (sin, cos, tan, identities, waves)](#2-trigonometry)
3. [Complex Numbers & Euler's Formula](#3-complex-numbers--eulers-formula)
4. [Vectors & Coordinate Geometry](#4-vectors--coordinate-geometry)
5. [Linear Algebra (Matrices, Eigenvalues, SVD, PCA)](#5-linear-algebra)
6. [Differential Calculus (Derivative, Gradient, Chain Rule)](#6-differential-calculus)
7. [Integral Calculus](#7-integral-calculus)
8. [Differential Equations](#8-differential-equations)
9. [Signals & Systems: Convolution, Fourier, Laplace, Z-transform](#9-signals--systems)
10. [Probability & Statistics](#10-probability--statistics)
11. [Information Theory (Entropy, Cross-Entropy, KL)](#11-information-theory)
12. [Optimization (Gradient Descent, Adam, Regularization)](#12-optimization)
13. [AI Building Blocks: Activations, Losses, Attention](#13-ai-building-blocks)
14. [Full Worked Example: One Neuron, Forward + Backward, With Numbers](#14-full-worked-example-one-neuron-forward--backward)
15. [Master Cheat Sheet](#15-master-cheat-sheet)
16. [Practice Problems (with answers)](#16-practice-problems-with-answers)
17. [Suggested 4-Week Revision Plan & Resources](#17-suggested-4-week-revision-plan--resources)
18. [Glossary](#18-glossary)

---

## 0. How to use this guide, notation & Greek alphabet

**Reading strategy:** each section has (a) *what it is*, (b) *formulas*, (c) *a worked example*, (d) *where AI uses it*. If a section is familiar, jump to (d).

**Look for the 🧠 boxes.** Under most headings you will find a box called **"Why does this exist?"**. It explains, in everyday words, *what problem people were trying to solve* when they invented that formula, so the equation stops being a rule to memorise and becomes common sense. Read the 🧠 box first, then the formulas.

### Priority map — what matters most for AI

| Priority | Topics |
|---|---|
| ⭐⭐⭐ Must know | Vectors, dot product, matrices, derivative, partial derivative, chain rule, gradient, exp/log, probability basics, mean/variance |
| ⭐⭐ Very useful | Cos similarity, eigenvalues/SVD, Gaussian distribution, Bayes, entropy/cross-entropy, Taylor series, convolution |
| ⭐ Good to know | Fourier, Laplace, Z-transform, ODEs, Lagrange multipliers, complex numbers |

### Greek alphabet you will see everywhere

| Symbol | Name | Typical use in AI / engineering |
|---|---|---|
| $\alpha$ | alpha | learning rate, significance level |
| $\beta$ | beta | momentum / Adam decay rates |
| $\gamma$ | gamma | discount factor (RL), scale in normalisation |
| $\delta$ | delta | small change, error signal in backprop |
| $\epsilon, \varepsilon$ | epsilon | tiny number (e.g. $10^{-8}$), noise |
| $\eta$ | eta | learning rate |
| $\theta$ | theta | angle **or** the set of model parameters |
| $\lambda$ | lambda | regularisation strength, eigenvalue, wavelength |
| $\mu$ | mu | mean |
| $\nu$ | nu | degrees of freedom |
| $\pi$ | pi | 3.14159…, also a policy in RL |
| $\rho$ | rho | correlation |
| $\sigma$ | sigma | standard deviation **or** sigmoid function |
| $\Sigma$ | Sigma (capital) | summation **or** covariance matrix |
| $\tau$ | tau | time constant, temperature, dummy time variable |
| $\phi, \varphi$ | phi | phase angle, feature map |
| $\omega$ | omega | angular frequency ($2\pi f$) |
| $\nabla$ | nabla / del | gradient operator |
| $\partial$ | partial | partial derivative |
| $\Delta$ | Delta (capital) | finite change |
| $\in$ | "belongs to" | $x \in \mathbb{R}$: x is a real number |
| $\mathbb{R}$ | real numbers | $\mathbb{R}^n$ = space of n-dimensional real vectors |
| $\forall$ | for all | |
| $\propto$ | proportional to | |
| $\approx$ | approximately | |
| $\arg\min$ / $\arg\max$ | argument of min / max | "the input that makes f smallest / largest" |

### Common shorthand

- $x_i$ = the i-th element of vector $x$; $W_{ij}$ = row i, column j of matrix $W$.
- $\hat{y}$ ("y-hat") = the *predicted* value; $y$ = the *true* value.
- $\mathbf{x}$ (bold) = vector, $\mathbf{W}$ or $W$ (capital) = matrix.
- $\mathbb{E}[X]$ = expected value (average) of $X$.
- $f: A \to B$ = function mapping inputs from set A to outputs in set B.

---

## 1. Algebra & Basic Operations

### 1.1 Number systems

| Set | Symbol | Examples |
|---|---|---|
| Natural | $\mathbb{N}$ | 1, 2, 3, … |
| Integers | $\mathbb{Z}$ | …, −2, −1, 0, 1, 2, … |
| Rational | $\mathbb{Q}$ | 1/2, −3/7 |
| Real | $\mathbb{R}$ | $\pi$, $\sqrt2$, 0.333… |
| Complex | $\mathbb{C}$ | $3 + 4i$ (see §3) |

AI uses **floating-point real numbers** (float32, float16, bfloat16). Computers store only an approximation — this is why you see tiny values such as $10^{-8}$ added for numerical safety.

### 1.2 Order of operations (BODMAS / PEMDAS)

Brackets → Orders (powers/roots) → Division/Multiplication → Addition/Subtraction.
Example: $2 + 3 \times 4^2 = 2 + 3 \times 16 = 50$.

### 1.3 Fractions, percentages, ratios

$$\frac{a}{b} + \frac{c}{d} = \frac{ad + bc}{bd}, \qquad \frac{a}{b}\cdot\frac{c}{d} = \frac{ac}{bd}, \qquad \frac{a/b}{c/d} = \frac{ad}{bc}$$

### 1.4 The straight line $y = mx + c$ → the artificial neuron $y = wx + b$

> **🧠 Why does this exist? (plain words)**
> A straight line is the simplest possible relationship: **every extra unit of $x$ adds the same amount to $y$**.
> Think of a taxi fare: you pay a fixed **starting charge** ($b$) plus a **rate per kilometre** ($w$) times the **distance** ($x$). Total fare $= w\,x + b$.
> - $w$ (the slope / weight) answers: *"how much does the answer move when the input moves by 1?"* A big $w$ means the input matters a lot; a negative $w$ means "more input → less output".
> - $b$ (the intercept / bias) answers: *"what do I get when the input is zero?"* It is the baseline, the starting charge.
>
> **Why AI starts here:** when you know nothing about how things are related, the simplest sensible guess is a straight line. "Training" is nothing more than turning two knobs ($w$ and $b$) until the line passes as close as possible to all the data points. Everything more complicated (deep networks) is many such lines glued together with bends in between.

| Algebra | AI name | Meaning |
|---|---|---|
| $x$ | input / feature | pixel value, word ID, sensor reading |
| $m$ (slope) | **weight** $w$ | how strongly the input matters |
| $c$ (intercept) | **bias** $b$ | baseline shift |
| $y$ | output / prediction $\hat y$ | the model's answer |

#### What is slope? (explained from scratch)

> **🧠 Slope in one sentence:** *slope tells you how steep a line is, i.e. **how much $y$ goes up (or down) when $x$ moves 1 step to the right**.*
>
> **Everyday picture — a road or a staircase.** A road that rises 10 m for every 100 m you travel horizontally has a "10% gradient". A staircase where each step is 20 cm high and 30 cm deep has slope $\frac{20}{30}\approx0.67$. Steeper road ⇒ bigger slope; flat road ⇒ slope 0.
>
> $$\text{slope}\;m=\frac{\text{rise}}{\text{run}}=\frac{\text{change in }y}{\text{change in }x}=\frac{y_2-y_1}{x_2-x_1}$$
>
> **Worked example.** Take two points on a line: $(x_1,y_1)=(1,3)$ and $(x_2,y_2)=(3,7)$.
> - Rise $=7-3=4$, run $=3-1=2$ ⇒ slope $=\frac42=\mathbf2$.
> - Meaning: **every time $x$ increases by 1, $y$ increases by 2.** Check: at $x=2$, $y=5$; at $x=4$, $y=9$. ✓ (The line is $y=2x+1$.)
>
> **Reading the sign and size of the slope:**
>
> | Slope | What the line does | Everyday picture |
> |---|---|---|
> | $m>0$ (e.g. $+2$) | goes **up** to the right | walking uphill |
> | $m<0$ (e.g. $-0.5$) | goes **down** to the right | walking downhill |
> | $m=0$ | perfectly **flat** | level ground — $y$ doesn't react to $x$ at all |
> | large $\lvert m\rvert$ (e.g. $50$) | **very steep** | a cliff — a tiny step in $x$ changes $y$ a lot |
> | small $\lvert m\rvert$ (e.g. $0.01$) | **very gentle** | almost flat — $x$ barely affects $y$ |
> | vertical line | run $=0$, so $\frac{\text{rise}}{0}$ is **undefined** | a wall — can't be written as $y=mx+c$ |
>
> **Slope and angle.** Slope is exactly the tangent of the angle the line makes with the horizontal: $m=\tan\theta$ (rise ÷ run = opposite ÷ adjacent, §2.2). Slope $1$ ⇒ $45^\circ$; slope $0.5$ ⇒ $\arctan0.5\approx26.6^\circ$.
>
> **Slope has units — it is a "rate".** Distance vs time: slope $=$ **speed** (km/h). Speed vs time: slope $=$ **acceleration**. Price vs quantity: slope $=$ price per item. Loss vs weight: slope $=$ "how much the error changes per unit change in the weight". Whenever you see "per", you're looking at a slope.
>
> **Why it matters in AI (the three steps from line to learning):**
> 1. **Straight line:** the slope is the same everywhere — that's the weight $w$ in $y=wx+b$ ("how strongly does the input push the output?").
> 2. **Curved line:** the steepness **changes from place to place**, so we ask for the slope *at one particular point* — the slope of the line that just touches the curve there (the **tangent**). That point-wise slope is the **derivative** (§6).
> 3. **Many inputs:** on a hilly surface, the slope depends on the direction you face. Collect the slope along each axis into one arrow pointing uphill — the **gradient** (§6.9). Training walks *against* that arrow to reduce the error.
>
> **Common mix-ups:** (a) slope is *not* the same as the intercept — slope is the tilt, intercept $c$ (or bias $b$) is where the line crosses the $y$-axis; (b) slope $=0$ does **not** mean the line is at $y=0$, only that it is flat; (c) a *steep negative* slope is just as steep as a steep positive one — only the direction differs.

Slope between two points: $m = \dfrac{y_2 - y_1}{x_2 - x_1}$. This *is* the idea of a derivative (§6) before we shrink the gap to zero.

**Linear regression** is exactly "find the $w$ and $b$ so the line passes as close as possible to all data points."

### 1.5 Laws of exponents

> **🧠 Why does this exist? (plain words)**
> An exponent is just **shorthand for "multiply by itself this many times"**: $2^3 = 2\times2\times2 = 8$. Every law is simply *counting copies*:
> - $a^m\cdot a^n = a^{m+n}$ — $m$ copies multiplied by $n$ more copies gives $m+n$ copies in total. ($2^3\cdot2^2 = 8\cdot4 = 32 = 2^5$.)
> - $(a^m)^n = a^{mn}$ — $n$ groups of $m$ copies is $m\times n$ copies.
> - $a^0 = 1$ — because $\frac{a^n}{a^n}=1$, and by the subtraction law that is also $a^{n-n}=a^0$.
> - $a^{-n}=\frac1{a^n}$ — keep the pattern going downwards: $8,\,4,\,2,\,1,\,\tfrac12,\,\tfrac14,\dots$ Each step down in the exponent **divides by 2**, so after $2^0=1$ the next one must be $\tfrac12 = 2^{-1}$.
> - $a^{1/2}=\sqrt a$ — "half a multiplication" must be something that, done twice, gives one full multiplication: $(a^{1/2})^2 = a^1$. That is exactly the square root.

$$a^m \cdot a^n = a^{m+n}, \quad \frac{a^m}{a^n} = a^{m-n}, \quad (a^m)^n = a^{mn}, \quad a^0 = 1, \quad a^{-n} = \frac{1}{a^n}, \quad a^{1/2} = \sqrt{a}$$

### 1.6 The number $e$ and the exponential function

> **🧠 Why does this exist? (plain words — the bank-interest story)**
> Suppose a bank gives **100% interest per year** on ₹1.
> - Paid once at year-end: $1\times2 = 2.00$.
> - Paid twice (50% each half-year, interest earns interest): $(1+\tfrac12)^2 = 2.25$.
> - Paid monthly: $(1+\tfrac1{12})^{12} = 2.613$.
> - Paid daily: $2.7146$.
> - Paid **every instant** (continuously): $2.71828\ldots = e$.
>
> So **$e$ is what you get when growth happens continuously, with every bit of growth immediately growing too.** It is *nature's* growth rate: population growth, radioactive decay, a capacitor discharging, a cooling cup of tea — anything whose speed of change is proportional to how much of it there currently is.
>
> **Why $e^x$ is the star:** its slope equals its own height ($\frac{d}{dx}e^x=e^x$), which makes calculus super clean.
> **Why AI loves it:** (1) $e^x$ is **always positive**, so it can turn *any* score (even negative) into a valid positive weight; (2) it **exaggerates differences** ($e^3\approx20$ vs $e^1\approx2.7$), which is exactly what "pick the most likely answer, but stay soft" needs — this is the heart of **softmax**.

$$e = \lim_{n\to\infty}\left(1 + \frac1n\right)^n \approx 2.71828$$

**Why $e$ is special:** $\dfrac{d}{dx}e^x = e^x$ — the only function equal to its own slope. Anything that grows or decays at a rate proportional to its current size (compound interest, capacitor discharge, radioactive decay, **probabilities in softmax**) is $e^{kx}$.

| $x$ | $e^x$ |
|---|---|
| −5 | 0.0067 |
| −1 | 0.368 |
| 0 | 1 |
| 1 | 2.718 |
| 5 | 148.4 |
| 10 | 22026 |

Key property: $e^x > 0$ **always**, so it converts any real number into a positive number — perfect for building probabilities.

### 1.7 Logarithms

> **🧠 Why does this exist? (plain words)**
> A logarithm answers one question: **"How many times do I have to multiply to reach this number?"** $\log_{10}1000 = 3$ because $10\times10\times10 = 1000$ — it simply *counts the zeros*.
>
> **The original trigger (1614, John Napier):** astronomers had to multiply enormous numbers by hand for navigation — slow and error-prone. Logs turn **multiplication into addition**: $10^3\times10^4 = 10^{3+4} = 10^7$. Look up the logs in a table, add, look up the answer. The slide rule an engineer used 21 years ago is just this idea made of wood.
>
> **Second reason:** logs **squash huge ranges** into friendly numbers. That's why earthquakes (Richter), sound (decibels) and acidity (pH) are measured on log scales — a quantity going from 1 to 1,000,000 becomes 0 to 6.
>
> **Why AI uses them:**
> - A model gives a sentence probability by multiplying thousands of numbers below 1 — the result is so tiny the computer rounds it to 0. Taking logs turns that product into a **sum**, which is stable.
> - $-\ln p$ is a natural **"surprise meter"**: if the model was sure ($p\approx1$) and right, surprise $\approx0$; if it gave the true answer only $p=0.01$, surprise is large. That is the cross-entropy loss.

$\log_a x = y \iff a^y = x$. The **natural log** $\ln x = \log_e x$.

| Rule | Formula |
|---|---|
| Product → sum | $\ln(ab) = \ln a + \ln b$ |
| Quotient → difference | $\ln(a/b) = \ln a - \ln b$ |
| Power → multiplication | $\ln(a^k) = k\ln a$ |
| Inverse | $\ln(e^x) = x$, $\;e^{\ln x} = x$ |
| Change of base | $\log_a x = \dfrac{\ln x}{\ln a}$ |
| Special values | $\ln 1 = 0$, $\ln e = 1$, $\ln 0 \to -\infty$ |

**Why AI loves logs:**
1. *Multiplying thousands of small probabilities underflows to 0.* Taking logs turns the product into a sum — stable and fast to differentiate (**log-likelihood**).
2. *Cross-entropy loss* $-\ln(p)$: $p=0.9 \Rightarrow 0.105$ (small penalty); $p=0.01 \Rightarrow 4.605$ (huge penalty); $p\to 0 \Rightarrow \infty$.
3. Decibels (dB) in signal processing are logs: $\text{dB} = 20\log_{10}(V_2/V_1)$.

### 1.8 Solving equations

> **🧠 Why does this exist? (plain words)**
> Solving an equation means **working backwards**: you know the result and want the input that produced it. "I need a ₹500 total; the fare is $3x+5$ — how many km?"
> - **Quadratic formula:** it is not magic — it is just "completing the square" done once for all cases. Rewrite $ax^2+bx+c=0$ as $\left(x+\frac b{2a}\right)^2=\frac{b^2-4ac}{4a^2}$ and take the square root. The part under the root, $b^2-4ac$ (the *discriminant*), tells you whether an answer exists: if it is negative the parabola never touches the x-axis, so there is no real solution.
> - **Simultaneous equations:** each equation is a line (a "clue"); the solution is **where the lines cross**. With millions of clues and unknowns this becomes the matrix equation $A\mathbf x=\mathbf b$ — the language of machine learning.

**Linear equation:** $3x + 5 = 20 \Rightarrow x = 5$.

**Quadratic:** $ax^2 + bx + c = 0$

$$x = \frac{-b \pm \sqrt{b^2 - 4ac}}{2a}$$

The discriminant $D = b^2 - 4ac$: $D>0$ two real roots; $D=0$ one repeated root; $D<0$ complex roots. Quadratics matter in AI because the simplest loss surface (MSE of linear model) is a quadratic "bowl".

**Simultaneous equations:**
$$2x + y = 5,\quad x + 3y = 10 \;\Rightarrow\; x = 1,\; y = 3$$
In AI this is written as a matrix equation $A\mathbf{x} = \mathbf{b}$ (§5.9).

### 1.9 Inequalities & absolute value

$|x|$ = distance from zero. $|x| < a \iff -a < x < a$. Used in L1 norms, L1 regularisation, MAE loss, and **ReLU** ($\max(0,x) = (x+|x|)/2$).

### 1.10 Summation $\Sigma$ and product $\Pi$ notation

> **🧠 Why does this exist? (plain words)**
> Writing $x_1+x_2+x_3+\dots+x_{1000}$ is tiresome, so mathematicians invented a one-letter shortcut: Greek capital **S**igma ($\Sigma$ = "sum"). It is literally a **`for` loop with `total += ...`**. $\Pi$ is the same loop with `total *= ...`.
> In a neuron, $\sum w_ix_i$ means: *"every input casts a vote ($x_i$) weighted by how much I trust it ($w_i$); add up all the votes."*

$$\sum_{i=1}^{n} x_i = x_1 + x_2 + \dots + x_n, \qquad \prod_{i=1}^{n} x_i = x_1 \cdot x_2 \cdots x_n$$

Handy results: $\sum_{i=1}^n i = \frac{n(n+1)}{2}$, $\sum_{i=1}^n i^2 = \frac{n(n+1)(2n+1)}{6}$, geometric series $\sum_{k=0}^{\infty} r^k = \frac{1}{1-r}$ for $|r|<1$.

A neuron: $z = \sum_{i=1}^{n} w_i x_i + b$. Think of $\Sigma$ as a `for` loop with `+=`.

### 1.11 Functions

> **🧠 Why does this exist? (plain words)**
> A function is a **machine**: put something in, get exactly one thing out (a vending machine: press B4, get a specific snack). Composition $f(g(x))$ is an **assembly line** — the output of station $g$ feeds station $f$. A neural network is an assembly line with dozens of stations.
>
> **Why we must add "bends" (non-linearity):** two straight-line machines in a row are still just one straight-line machine: $w_2(w_1x)=(w_2w_1)x$. No matter how many linear layers you stack, you can never draw a curve. Inserting a bend after each layer (like ReLU) is what lets the network learn curved, complicated patterns such as "a cat's ear".

A function maps each input to exactly one output: $y = f(x)$.

- **Composition:** $(f \circ g)(x) = f(g(x))$. A deep network is a composition of dozens of simple functions: $\hat y = f_L(\dots f_2(f_1(x)))$. The **chain rule** (§6.6) differentiates such compositions.
- **Inverse:** $f^{-1}(f(x)) = x$ (e.g. $\ln$ and $\exp$).
- **Even / odd:** even $f(-x) = f(x)$ (cos, $x^2$); odd $f(-x) = -f(x)$ (sin, $x^3$, tanh).
- **Monotonic:** always increasing or always decreasing (sigmoid, tanh, ReLU are monotonic — good for stable training).
- **Linear vs non-linear:** $f(ax+by) = af(x)+bf(y)$ means linear. *Stack linear layers only and you still have one linear function* — hence **activation functions** are added to bring non-linearity.

### 1.12 Polynomials & curve fitting

$y = a_0 + a_1x + a_2x^2 + \dots + a_nx^n$. A high-degree polynomial can pass through every training point but wiggles wildly in between = **overfitting**. This is the classic picture of the bias–variance trade-off (§12.7).

### 1.13 Averages, min/max, argmax

- Mean $\bar{x} = \frac1n\sum x_i$; median; mode.
- $\max$, $\min$; $\arg\max_i x_i$ = *index* of the biggest value. A classifier's final answer is `argmax` of its output scores.

### 1.14 Where AI uses all this (summary)

| Operation | AI usage |
|---|---|
| $wx+b$ | every neuron |
| $\Sigma$ | weighted sums, losses, averages over a batch |
| $e^x$ | softmax, sigmoid, Gaussian |
| $\ln x$ | cross-entropy, log-likelihood, perplexity |
| powers | squared error, L2 norm, variance |
| $\max$ | ReLU, max-pooling |

---

## 2. Trigonometry

### 2.1 Angles: degrees and radians

> **🧠 Why does this exist? (plain words)**
> **Degrees are a human convention** (the Babylonians liked 360 because it divides evenly by many numbers and is close to the days in a year). Nothing in nature says a circle "is" 360 of anything.
> **The radian is the natural unit:** walk along the edge of a circle a distance equal to its radius — the angle you have turned through is **1 radian**. So angle $=\dfrac{\text{arc length}}{\text{radius}}$, and a full circle (circumference $2\pi r$) is $2\pi$ radians.
> **Why calculus insists on radians:** the clean rule $\frac{d}{d\theta}\sin\theta=\cos\theta$ is only true in radians. In degrees an ugly factor $\frac{\pi}{180}$ would appear in every formula. That is why NumPy, PyTorch and every programming language use radians.

A full circle = $360^\circ = 2\pi$ radians. Hence

$$\pi \text{ rad} = 180^\circ, \qquad 1 \text{ rad} = \frac{180^\circ}{\pi} \approx 57.296^\circ$$

Radian = arc length ÷ radius. **All calculus and all programming languages use radians.** $\theta_{\text{rad}} = \theta_{\text{deg}}\times\frac{\pi}{180}$.

### 2.2 The right-angled triangle — SOH-CAH-TOA

> **🧠 Why does this exist? (plain words)**
> **We define $\sin\theta$ and $\cos\theta$ as *ratios* of sides because in any right-angled triangle, if the angle $\theta$ stays the same, the ratio between any two sides never changes — no matter how big or small you scale the triangle.**
> Ancient astronomers, surveyors and builders needed a reliable way to measure **unreachable distances** (the height of a pyramid, the distance to a star) using only an **angle** and one **known ground measurement**.
>
> **1. The trigger: similar triangles & scale invariance.** Imagine walking up a straight ramp inclined at $30^\circ$:
> - Walk **10 m** along the ramp (hypotenuse) → you rise **5 m** (opposite). Ratio $\frac{5}{10}=\mathbf{0.5}$.
> - Walk **100 m** along the same ramp → you rise **50 m**. Ratio $\frac{50}{100}=\mathbf{0.5}$.
> - Walk **1,000 m** → you rise **500 m**. Ratio still $\mathbf{0.5}$.
>
> Even though the triangle grew 100× bigger, $\frac{\text{Opposite}}{\text{Hypotenuse}}$ stayed locked to the angle $30^\circ$. So someone could measure a *small* triangle once, write the ratios in a **lookup table** (the first sine tables, Hipparchus, ~150 BC), and then find the height of a mountain or the orbit of a planet **without ever climbing it**. Stand 100 m from a tower, measure the angle to its top as $60^\circ$: $\tan60^\circ\approx1.732$ ⇒ height $\approx173$ m. No ladder needed.
>
> **2. Why divide by the hypotenuse?** Comparing to the hypotenuse ("how far I actually travelled") splits any diagonal movement into two independent, perpendicular parts:
> - Tie a rock to a rope of length $H=1$ and spin it. When the rope is at angle $\theta$, the rock is at horizontal distance $x$ (adjacent) and height $y$ (opposite).
> - Because $H=1$: $\sin\theta=\frac{\text{Opp}}{1}=y$ (exact height) and $\cos\theta=\frac{\text{Adj}}{1}=x$ (exact horizontal position).
> - Dividing by the hypotenuse "normalises" every triangle to a standard circle of radius 1 (the **unit circle**, §2.3). Any diagonal force or movement $H$ cleanly splits into a pure-vertical part ($H\sin\theta$) and a pure-horizontal part ($H\cos\theta$) — exactly how engineers resolve forces on an inclined plane.
>
> **3. Why tangent is Opposite ÷ Adjacent:** it is **"rise over run"** — the slope. A road with a 10% gradient rises 10 m for every 100 m of horizontal run, i.e. $\tan\theta=0.1$. That is why the *derivative* (slope, §6) of a curve is literally the tangent of the angle of its tangent line, and why $\tan\theta=\frac{\sin\theta}{\cos\theta}$ (rise ÷ run $=\frac{\text{rise}/H}{\text{run}/H}$).

For angle $\theta$ (theta) in a right-angled triangle with sides *Opposite* (to θ), *Adjacent* (next to θ) and *Hypotenuse* (longest side):

$$\sin\theta = \frac{\text{Opposite}}{\text{Hypotenuse}}, \qquad \cos\theta = \frac{\text{Adjacent}}{\text{Hypotenuse}}, \qquad \tan\theta = \frac{\text{Opposite}}{\text{Adjacent}} = \frac{\sin\theta}{\cos\theta}$$

```
          /|
         / |
     H  /  |  O  (opposite)
       /   |
      /θ___|
        A (adjacent)
```

Reciprocals: $\csc\theta = \frac1{\sin\theta}$, $\sec\theta = \frac1{\cos\theta}$, $\cot\theta = \frac1{\tan\theta}$.

**Pythagoras:** $O^2 + A^2 = H^2$.

### 2.3 The unit circle (the better, general definition)

> **🧠 Why does this exist? (plain words)**
> The triangle definition only works for angles below $90^\circ$ (a triangle can't have a $200^\circ$ corner!). Yet wheels, waves and rotating things go round and round. The unit circle fixes this: **draw a circle of radius 1 and let a point travel round it.**
> - **$\cos\theta$ = the point's shadow on the ground** (its x-coordinate) when the sun is directly overhead.
> - **$\sin\theta$ = the point's shadow on a wall** (its y-coordinate) when the light comes from the side.
> - Past $90^\circ$ the shadows simply become negative (the point is left of / below the centre), and after $360^\circ$ it repeats — so we get a definition that works for **any angle**, and the repeating (periodic) behaviour that describes every wave.
> - It also explains why $\sin$ and $\cos$ never exceed $\pm1$: they are shadows of a rope of length 1.

Draw a circle of radius 1. A point at angle $\theta$ measured anticlockwise from the +x axis has coordinates

$$(x, y) = (\cos\theta,\ \sin\theta)$$

- $\cos\theta$ = the x-coordinate (horizontal shadow), $\sin\theta$ = the y-coordinate (vertical shadow).
- $\tan\theta$ = slope of the line from the origin to that point.
- Since the radius is 1, **$x^2 + y^2 = 1$ becomes $\cos^2\theta + \sin^2\theta = 1$** — the Pythagorean identity *is* the circle equation.
- Because the point stays on a circle, $\sin$ and $\cos$ are always between $-1$ and $+1$.
- Angles beyond $360^\circ$ just keep going round: **periodic**, period $2\pi$.

### 2.4 Standard angle table (memorise this!)

> **🧠 Why are these values so "nice"? (plain words)**
> They come from just **two special triangles** you can draw with a ruler:
> - **45°–45°–90°:** cut a square of side 1 along its diagonal. Sides are $1,\,1,\,\sqrt2$ (Pythagoras) ⇒ $\sin45^\circ=\cos45^\circ=\frac1{\sqrt2}=0.707$, $\tan45^\circ=1$.
> - **30°–60°–90°:** cut an equilateral triangle of side 2 in half. Sides are $1,\,\sqrt3,\,2$ ⇒ $\sin30^\circ=\frac12$, $\cos30^\circ=\frac{\sqrt3}2$, $\sin60^\circ=\frac{\sqrt3}2$, $\cos60^\circ=\frac12$.
>
> Everything else in the table follows from the unit circle (the $0^\circ$ point is $(1,0)$, the $90^\circ$ point is $(0,1)$, …).

| $\theta$ (deg) | $\theta$ (rad) | $\sin\theta$ | $\cos\theta$ | $\tan\theta$ |
|---|---|---|---|---|
| 0° | 0 | 0 | 1 | 0 |
| 30° | $\pi/6$ | $1/2$ | $\sqrt3/2 \approx 0.866$ | $1/\sqrt3 \approx 0.577$ |
| 45° | $\pi/4$ | $\sqrt2/2 \approx 0.707$ | $\sqrt2/2 \approx 0.707$ | 1 |
| 60° | $\pi/3$ | $\sqrt3/2 \approx 0.866$ | $1/2$ | $\sqrt3 \approx 1.732$ |
| 90° | $\pi/2$ | 1 | 0 | undefined ($\infty$) |
| 180° | $\pi$ | 0 | −1 | 0 |
| 270° | $3\pi/2$ | −1 | 0 | undefined |
| 360° | $2\pi$ | 0 | 1 | 0 |

*Memory trick:* sin goes $\sqrt0/2, \sqrt1/2, \sqrt2/2, \sqrt3/2, \sqrt4/2$ for 0°, 30°, 45°, 60°, 90°; cos is the same list backwards.

**Signs by quadrant — "ASTC / All Students Take Coffee":** Q1 All positive; Q2 only **S**in (+); Q3 only **T**an (+); Q4 only **C**os (+).

### 2.5 The identities

> **🧠 Why do these identities exist? (plain words)**
> Identities are not extra facts to memorise — each one is a **consequence of the unit circle** and tells you something practical.
>
> **1. $\sin^2\theta+\cos^2\theta=1$ — the circle's own equation.** A point on the unit circle is at $(x,y)=(\cos\theta,\sin\theta)$ and sits exactly 1 away from the centre. Pythagoras says $x^2+y^2=1^2$. Substitute and you get the identity. In words: **the two shadows can't both be large — if one grows the other must shrink, so their squares always add up to the full length of the rope.** Practical use: if you know $\sin\theta$, you instantly know $|\cos\theta|=\sqrt{1-\sin^2\theta}$. In AI: it guarantees waves stay bounded in $[-1,1]$, and a rotation never changes a vector's length.
>
> **2. $1+\tan^2\theta=\sec^2\theta$:** just divide the first identity by $\cos^2\theta$ (same fact, rewritten for slopes).
>
> **3. Sum formulas $\sin(A+B)$, $\cos(A+B)$ — "turn by A, then turn by B".** Rotating by $A$ and then by $B$ must equal rotating by $A+B$. Write each rotation as a matrix (§2.9), multiply the two matrices, and compare with the single rotation matrix by $A+B$: the entries of the product are exactly $\cos A\cos B-\sin A\sin B$ and $\sin A\cos B+\cos A\sin B$. **That's the proof** — the formulas are "two successive rotations = one combined rotation". Practical use: adding two shifted waves, phase shifts in AC circuits, relative positions in RoPE.
>
> **4. Double-angle formulas:** just the sum formula with $A=B$ (rotate by $\theta$ twice). Practical use: simplifying $\sin^2$ and $\cos^2$ in integrals; power-reduction $\sin^2\theta=\frac{1-\cos2\theta}{2}$ tells you the *average* of $\sin^2$ over a cycle is $\tfrac12$ (why AC power is $\frac{V_{peak}^2}{2R}$).
>
> **5. Product-to-sum:** multiplying two waves creates waves at the **sum and difference** of the frequencies. That is how AM radio works, how beats form when two guitar strings are slightly out of tune, and why multiplying signals in time shifts their frequency.
>
> **6. Cosine rule $c^2=a^2+b^2-2ab\cos C$:** Pythagoras for *non-right* triangles. If $C=90^\circ$, $\cos C=0$ and you get plain Pythagoras back. The $-2ab\cos C$ is a correction for the corner being "open" or "tight". Rearranged for vectors it becomes the dot-product formula (§4.3).
>
> **7. Sine rule:** in any triangle a longer side always faces a bigger angle, and the *ratio* of side to the sine of its opposite angle is constant — used in surveying/triangulation when you can't make a right angle.

**Fundamental (Pythagorean) identities** — derived from $x^2+y^2=1$:

$$\boxed{\sin^2\theta + \cos^2\theta = 1}$$
$$1 + \tan^2\theta = \sec^2\theta, \qquad 1 + \cot^2\theta = \csc^2\theta$$

(Notation: $\sin^2\theta = (\sin\theta)^2$, **not** $\sin(\theta^2)$.)

Proof of the second: divide the first by $\cos^2\theta$.

**Symmetry / shift:**

$$\sin(-\theta) = -\sin\theta,\quad \cos(-\theta) = \cos\theta,\quad \tan(-\theta) = -\tan\theta$$
$$\sin(\tfrac\pi2 - \theta) = \cos\theta,\quad \cos(\tfrac\pi2 - \theta) = \sin\theta$$
$$\sin(\theta + \pi) = -\sin\theta,\quad \cos(\theta+\pi) = -\cos\theta,\quad \sin(\theta + 2\pi) = \sin\theta$$
So cos is just sin shifted by $90^\circ$: $\cos\theta = \sin(\theta + \tfrac\pi2)$.

**Sum and difference (compound-angle) formulas:**

$$\sin(A \pm B) = \sin A\cos B \pm \cos A\sin B$$
$$\cos(A \pm B) = \cos A\cos B \mp \sin A\sin B$$
$$\tan(A \pm B) = \frac{\tan A \pm \tan B}{1 \mp \tan A\tan B}$$

**Double-angle:**

$$\sin 2\theta = 2\sin\theta\cos\theta$$
$$\cos 2\theta = \cos^2\theta - \sin^2\theta = 2\cos^2\theta - 1 = 1 - 2\sin^2\theta$$
$$\tan 2\theta = \frac{2\tan\theta}{1-\tan^2\theta}$$

**Half-angle / power-reduction:**

$$\sin^2\theta = \frac{1 - \cos2\theta}{2}, \qquad \cos^2\theta = \frac{1 + \cos 2\theta}{2}$$

**Product-to-sum** (the basis of amplitude modulation and of why multiplying two frequencies creates sum and difference frequencies):

$$\sin A\cos B = \tfrac12[\sin(A+B) + \sin(A-B)]$$
$$\cos A\cos B = \tfrac12[\cos(A-B) + \cos(A+B)]$$
$$\sin A\sin B = \tfrac12[\cos(A-B) - \cos(A+B)]$$

**Triangle rules (any triangle, sides $a,b,c$ opposite angles $A,B,C$):**

$$\text{Sine rule: } \frac{a}{\sin A} = \frac{b}{\sin B} = \frac{c}{\sin C}, \qquad \text{Cosine rule: } c^2 = a^2 + b^2 - 2ab\cos C$$

The cosine rule is Pythagoras plus a correction term. Rearranged for vectors it gives the **dot-product formula** (§4.3).

### 2.6 Graphs, amplitude, frequency, phase

> **🧠 Why does sine describe waves? (plain words)**
> Take a point on a wheel rotating at a constant speed and watch only its **height** as time passes. Plot it: that is a sine curve. So **a sine wave is the "shadow" of circular motion**. Anything that goes round or swings back and forth smoothly — an AC generator, a pendulum, a spring, a planet seen edge-on, a sound tone — traces a sine.
> - **Amplitude $A$** = the wheel's radius (how big the swing is).
> - **Frequency $f$** = rotations per second. **Period $T=1/f$** = time for one rotation.
> - **Angular frequency $\omega=2\pi f$** = radians per second. The $2\pi$ appears because one full rotation is $2\pi$ radians.
> - **Phase $\varphi$** = where on the wheel the point *started* (a head start, which shifts the wave left/right).
>
> **Why springs and circuits give sines:** a spring pulls back harder the further it is stretched ($F=-kx$), which gives $x''=-\frac kmx$. The function whose second derivative is minus itself is $\sin$ (differentiate sine twice and you get $-\sin$). So any "restoring force" system naturally swings as a sine.

$$y(t) = A\sin(\omega t + \varphi) = A\sin(2\pi f t + \varphi)$$

| Parameter | Name | Meaning |
|---|---|---|
| $A$ | amplitude | peak height |
| $\omega$ | angular frequency (rad/s) | $\omega = 2\pi f$ |
| $f$ | frequency (Hz) | cycles per second; $f = 1/T$ |
| $T$ | period | time for one cycle |
| $\varphi$ | phase | horizontal shift |

Handy: $a\sin\omega t + b\cos\omega t = R\sin(\omega t + \varphi)$ with $R = \sqrt{a^2+b^2}$, $\tan\varphi = b/a$. (AC circuits phasors!)

### 2.7 Inverse trig functions

> **🧠 Why does this exist? (plain words)**
> $\sin$ goes *angle → ratio*. Often you measured the ratio and need the angle: "the ramp rises 1 m per 2 m of run — what angle is it?" → $\arctan(0.5)\approx26.6^\circ$. Inverse trig runs the machine backwards (like $\ln$ undoes $e^x$).

$\arcsin$, $\arccos$, $\arctan$ (a.k.a. $\sin^{-1}$ etc.) recover the angle: $\theta = \arccos(0.5) = 60^\circ$. `atan2(y, x)` gives the full-quadrant angle of a point $(x,y)$.

### 2.8 Hyperbolic functions (the cousin that appears in AI)

> **🧠 Why does this exist? (plain words)**
> $\cos$ and $\sin$ trace a **circle**; $\cosh$ and $\sinh$ trace a **hyperbola**. They are built only from $e^x$ and $e^{-x}$ (growth and decay mixed together), and appear whenever something both grows and decays — a hanging chain (catenary), relativity, heat flow.
> **Why AI uses $\tanh$:** its graph is a smooth "S" that squashes any input into $(-1,+1)$ — a **soft on/off switch** whose "off" is $-1$ and "on" is $+1$, centred on zero. That's handy inside RNNs/LSTMs where signals need to be able to go both up and down.

$$\sinh x = \frac{e^x - e^{-x}}{2},\quad \cosh x = \frac{e^x + e^{-x}}{2},\quad \tanh x = \frac{\sinh x}{\cosh x} = \frac{e^x - e^{-x}}{e^x + e^{-x}}$$

Identity: $\cosh^2x - \sinh^2x = 1$ (minus sign — hyperbola instead of circle).
**$\tanh$** squashes any input into $(-1, 1)$ and is used as an activation function in RNNs/LSTMs. It equals $2\sigma(2x) - 1$ where $\sigma$ is the sigmoid.

### 2.9 Rotation — trigonometry in matrix form

> **🧠 Why is the rotation matrix built this way? (plain words)**
> Ask: *"After rotating the whole plane by $\theta$, where do the two basic arrows end up?"*
> - The arrow $(1,0)$ (pointing east) swings to $(\cos\theta,\ \sin\theta)$ — that is the unit circle definition.
> - The arrow $(0,1)$ (pointing north) swings to $(-\sin\theta,\ \cos\theta)$.
>
> A matrix's **columns are exactly where the basic arrows land**, so those two results *are* the columns: $\begin{bmatrix}\cos\theta&-\sin\theta\\\sin\theta&\cos\theta\end{bmatrix}$. Every other point is a mix of east and north, so it rotates correspondingly. Rotation preserves lengths, so $\sin^2\theta+\cos^2\theta=1$ is hiding in the matrix too.

Rotating a 2-D vector $(x,y)$ by angle $\theta$:

$$\begin{bmatrix}x'\\y'\end{bmatrix} = \begin{bmatrix}\cos\theta & -\sin\theta\\ \sin\theta & \cos\theta\end{bmatrix}\begin{bmatrix}x\\y\end{bmatrix}$$

The rotation matrix $R(\theta)$ has $R^T R = I$ (orthogonal) and determinant 1 — it preserves lengths. This is the heart of **RoPE (Rotary Position Embedding)** used in LLaMA, Mistral, Gemma, etc.

### 2.10 How AI uses trigonometry

> **🧠 Why does AI use angles and waves? (plain words)**
> **Cosine similarity — why angle instead of distance?** Imagine a document about cricket, and another that is the *same text pasted 10 times*. Their arrows are very far apart in length, but they point in **exactly the same direction**. In embedding space, **direction carries the meaning (topic); length just carries "how much / how long / how loud"**. Comparing the angle ignores size and asks only *"are these two pointing at the same idea?"* — that is why $\cos\theta$ is the standard measure for search, recommendations and RAG.
>
> **Why sine *and* cosine for word position?** Think of a **clock**. The hour hand alone repeats every 12 hours, the minute hand repeats every hour, the second hand every minute — but looking at all three hands together gives a time that is unique. Positional encoding gives every word position a set of "clock hands" turning at *different speeds* (low frequencies = coarse position, high frequencies = fine position). Why sin/cos specifically?
> - they are **bounded** between $-1$ and $1$ (never explode, however long the sentence);
> - they work for **any** length, even positions never seen in training;
> - because of the sum formula, "move $k$ steps forward" is just a **rotation** of the clock hands, so the network can easily learn *relative* distance ("the word 3 places back") — the basis of RoPE.
>
> **Why RoPE rotates query/key vectors:** the dot product of two rotated arrows depends only on the **difference of their angles** ($\cos(A-B)$) — i.e. on how far apart the words are, not on where in the document they sit.

**(a) Cosine similarity — "how alike are two things?"**

For two vectors $\mathbf{a},\mathbf{b}$:

$$\cos\theta = \frac{\mathbf{a}\cdot\mathbf{b}}{\|\mathbf{a}\|\,\|\mathbf{b}\|}$$

| Angle | cos | Meaning |
|---|---|---|
| 0° | +1 | same direction (very similar) |
| 90° | 0 | orthogonal (unrelated) |
| 180° | −1 | opposite |

*Worked example:* $\mathbf a = (1,2,3)$, $\mathbf b = (2,4,6.5)$.
$\mathbf a\cdot\mathbf b = 2+8+19.5 = 29.5$; $\|\mathbf a\| = \sqrt{14} = 3.742$; $\|\mathbf b\| = \sqrt{4+16+42.25} = 7.890$.
$\cos\theta = 29.5/(3.742\times7.890) = 0.9993$ → $\theta \approx 2.1^\circ$ → nearly identical direction. Used in: semantic search, RAG (retrieval-augmented generation), recommender systems, vector databases, face-matching, CLIP image–text matching.

**(b) Sinusoidal positional encoding (original Transformer):**

$$PE(pos, 2i) = \sin\!\left(\frac{pos}{10000^{2i/d}}\right),\qquad PE(pos, 2i+1) = \cos\!\left(\frac{pos}{10000^{2i/d}}\right)$$

Each position gets a unique "fingerprint" made of waves of many frequencies (like a binary counter but smooth). Why sin **and** cos? Because of the sum formula, $PE(pos+k)$ is a *linear* (rotation) function of $PE(pos)$ — so the network can easily learn "the word 3 places back". Example with $d=4$, $pos = 1$: $PE_0 = \sin(1) = 0.841$, $PE_2 = \sin(1/100) = 0.0100$.

**(c) RoPE:** rotates each pair of query/key dimensions by angle $pos\cdot\theta_i$ using the matrix in §2.9. The dot product between rotated vectors then depends only on the *relative* distance — a direct use of $\cos(A-B)$.

**(d) Other uses:** Fourier features, audio/speech, robotics (joint angles, forward kinematics), computer-vision geometry (camera rotation), spherical embeddings, angular-margin losses (ArcFace, CosFace).

---

## 3. Complex Numbers & Euler's Formula

### 3.1 Basics

> **🧠 Why were complex numbers invented? (plain words)**
> The equation $x^2=-1$ has no answer on the ordinary number line — squaring never gives a negative. Instead of declaring it "impossible", mathematicians **invented** a new number $i$ with $i^2=-1$ (people argued about it for centuries and even called it "imaginary").
> **The surprise:** $i$ turned out to be the **"turn left by 90°" instruction.** Multiply by $i$ once: rotate $90^\circ$. Multiply by $i$ again: rotate another $90^\circ$ — now you face backwards, which is the same as multiplying by $-1$. So $i\times i=-1$ is just *"two quarter-turns make a half-turn"*.
> So a complex number is simply **a 2-D arrow where multiplication means "rotate and stretch"**. Electrical engineers love this: an AC voltage with a phase shift is one complex number (a **phasor**), and adding/shifting waves becomes simple arithmetic.

$i = \sqrt{-1},\; i^2 = -1$. A complex number $z = a + bi$ (real part $a$, imaginary part $b$) is a point/arrow on a 2-D plane.

| Quantity | Formula |
|---|---|
| Conjugate | $\bar z = a - bi$ |
| Modulus (magnitude) | $\lvert z\rvert = \sqrt{a^2+b^2}$ |
| Argument (angle) | $\arg z = \operatorname{atan2}(b,a)$ |
| Polar form | $z = r(\cos\theta + i\sin\theta)$, $r = \lvert z\rvert$ |
| Product | $(a+bi)(c+di) = (ac - bd) + (ad+bc)i$ |
| $z\bar z$ | $= \lvert z\rvert^2$ |

### 3.2 Euler's formula — the bridge between exponentials and trigonometry

> **🧠 Why is $e^{i\theta}=\cos\theta+i\sin\theta$ true? (plain words)**
> Recall: $e^{kt}$ is a quantity whose speed of change is $k$ times its current value. Now let $k=i$ — remember $i$ means "turn 90°". Then **"the speed of change of $z$ is $i\times z$"** means *the velocity is always a quarter-turn away from the position* — velocity perpendicular to position.
> And an object whose velocity is always perpendicular to its position **moves in a circle at constant speed**. So $e^{i\theta}$ doesn't grow or shrink — it **goes around the unit circle**, and its coordinates are $(\cos\theta,\sin\theta)$.
> **Why engineers use it:** messy trig identities become simple exponent rules ($e^{i(A+B)}=e^{iA}e^{iB}$), and *"rotation by $\theta$"* becomes *"multiply by $e^{i\theta}$"*. This is why Fourier and Laplace transforms are written with $e^{-j\omega t}$, and why RoPE can be written as complex multiplication.

$$\boxed{e^{i\theta} = \cos\theta + i\sin\theta}$$

Special case $\theta=\pi$: $e^{i\pi} + 1 = 0$.

Consequences:
$$\cos\theta = \frac{e^{i\theta}+e^{-i\theta}}{2},\qquad \sin\theta = \frac{e^{i\theta}-e^{-i\theta}}{2i}$$

- Multiplying by $e^{i\theta}$ **rotates** a complex number by $\theta$. So complex multiplication = rotation + scaling.
- All the messy trig identities become simple exponent rules: $e^{i(A+B)} = e^{iA}e^{iB}$ ⇒ expand both sides ⇒ the sum formulas for sin and cos pop out.
- De Moivre: $(\cos\theta + i\sin\theta)^n = \cos n\theta + i\sin n\theta$.

### 3.3 Why it matters for AI

- **Fourier & Laplace transforms** (§9) are written with $e^{-i\omega t}$ and $e^{-st}$.
- **Eigenvalues** of rotation-like matrices are complex; their phase = rotation, magnitude = growth/decay (stability of RNNs and state-space models like S4/Mamba).
- **RoPE** is literally multiplication of complex numbers $q\,e^{i m\theta}$.
- Signal processing for audio, radar, wireless channels uses complex-valued neural networks.

---

## 4. Vectors & Coordinate Geometry

### 4.1 What is a vector?

An ordered list of numbers: $\mathbf{x} = (x_1, x_2, \dots, x_n) \in \mathbb{R}^n$. Geometrically an arrow with direction and length; in AI, simply **a data point**: an image with 784 pixels is a vector in $\mathbb{R}^{784}$; a word embedding might be in $\mathbb{R}^{768}$ or $\mathbb{R}^{4096}$.

### 4.2 Basic operations

> **🧠 Why does the length formula look like that? (plain words)**
> The norm $\sqrt{x_1^2+x_2^2+\dots}$ is **Pythagoras extended to many dimensions**: walk $x_1$ east and $x_2$ north; the straight-line distance is $\sqrt{x_1^2+x_2^2}$. Add a third direction and repeat.
> - **L2 norm** = "as the crow flies" (straight line). **L1 norm** $\sum|x_i|$ = "taxi-cab distance" (only along city blocks). L1 punishes many small values less harshly and tends to give sparse answers; L2 punishes one large value more.
> - **Normalising** (dividing by the length) keeps the direction but sets the length to 1, so you can compare *directions* fairly.

- Add: $(a_1,a_2) + (b_1,b_2) = (a_1+b_1,\, a_2+b_2)$
- Scale: $k\,(a_1,a_2) = (ka_1, ka_2)$
- **Norm (length):** $\|\mathbf{x}\|_2 = \sqrt{x_1^2 + \dots + x_n^2}$ (Euclidean / L2).
  L1 norm $\|\mathbf x\|_1 = \sum|x_i|$; $L_\infty$ norm $= \max|x_i|$.
- Unit vector: $\hat{\mathbf{x}} = \mathbf{x}/\|\mathbf{x}\|$ (length 1; "normalising").
- **Distance** between points: $\|\mathbf a - \mathbf b\|_2$.

### 4.3 Dot product (inner product) — the most important operation in ML

> **🧠 Why "multiply matching numbers and add" measures similarity (plain words)**
> **Physics trigger — work done.** Pull a sled with a rope at an angle. Only the part of your force **pointing along the direction of motion** actually moves the sled; the sideways part is wasted. Work $=|\mathbf F|\,|\mathbf d|\cos\theta$. That is the dot product: **"how much of one arrow lies along the other, times the other's length."**
> **The shadow picture:** shine light perpendicular to $\mathbf b$. The shadow of $\mathbf a$ on $\mathbf b$ has length $|\mathbf a|\cos\theta$; multiply by $|\mathbf b|$ and you have $\mathbf a\cdot\mathbf b$.
> **Why the "multiply and add" formula equals the geometric one:** apply the cosine rule (§2.5) to the triangle formed by $\mathbf a$, $\mathbf b$ and $\mathbf a-\mathbf b$: $|\mathbf a-\mathbf b|^2=|\mathbf a|^2+|\mathbf b|^2-2|\mathbf a||\mathbf b|\cos\theta$. Expanding the left side in coordinates, the squares cancel and what remains is $-2\sum a_ib_i$. Hence $\sum a_ib_i=|\mathbf a||\mathbf b|\cos\theta$.
> **What it tells you:** big positive = pointing the same way (agree), zero = perpendicular (unrelated), negative = opposed.
> **In a neuron:** the weight vector $\mathbf w$ is a **template** of what the neuron is looking for; $\mathbf w\cdot\mathbf x$ is large when the input looks like the template. **In attention:** query·key = "how well does what I'm looking for match what this word offers?"

$$\mathbf{a}\cdot\mathbf{b} = \sum_i a_ib_i = \|\mathbf a\|\|\mathbf b\|\cos\theta$$

*Example:* $(1,2,3)\cdot(4,5,6) = 4+10+18 = 32$.

Interpretations:
1. **Algebraic:** multiply matching entries, add.
2. **Geometric:** length of $\mathbf a$ × length of $\mathbf b$ × cos of angle between them.
3. **Similarity:** large positive ⇒ aligned, 0 ⇒ perpendicular, negative ⇒ opposing.
4. **A neuron computes** $z = \mathbf{w}\cdot\mathbf{x} + b$ — "how well does the input match the pattern stored in the weights?"
5. **Attention** scores are dot products of query and key vectors.

Two vectors are **orthogonal** if $\mathbf a\cdot\mathbf b = 0$.

**Scalar projection** of $\mathbf a$ on $\mathbf b$: $\dfrac{\mathbf a\cdot\mathbf b}{\|\mathbf b\|}$. Vector projection: $\dfrac{\mathbf a\cdot\mathbf b}{\mathbf b\cdot\mathbf b}\mathbf b$.

### 4.4 Cross product (3-D only)

$\mathbf a\times\mathbf b$ is a vector perpendicular to both, of magnitude $\|\mathbf a\|\|\mathbf b\|\sin\theta$ (the area of the parallelogram). Used in graphics, robotics, physics; far less in mainstream ML.

### 4.5 Lines, planes and hyperplanes

> **🧠 Why does this exist? (plain words)**
> A line on paper splits the page into **two sides**; a wall splits a room into two sides; in 100 dimensions a "hyperplane" splits the whole space into two sides. A **classifier's job is just to decide which side of a wall a data point is on** — "spam / not spam", "cat / dog". The equation $\mathbf w\cdot\mathbf x+b=0$ is the wall; the sign of $\mathbf w\cdot\mathbf x+b$ tells you the side; and $\mathbf w$ points straight out of the wall (perpendicular to it).

- 2-D line: $w_1x_1 + w_2x_2 + b = 0$. 3-D plane: same with 3 terms.
- In n dimensions: a **hyperplane** $\mathbf w\cdot\mathbf x + b = 0$. $\mathbf w$ is the normal (perpendicular) direction.
- **A linear classifier / perceptron / SVM** simply asks which *side* of the hyperplane a point lies on: sign of $\mathbf w\cdot\mathbf x+b$.
- Distance of point $\mathbf x_0$ from the hyperplane: $\dfrac{|\mathbf w\cdot\mathbf x_0 + b|}{\|\mathbf w\|}$ (the SVM "margin").

### 4.6 Other coordinate systems

- Polar: $x = r\cos\theta,\ y = r\sin\theta$; $r = \sqrt{x^2+y^2}$.
- Spherical, cylindrical in 3-D (robotics, 3-D vision).

### 4.7 The "curse of dimensionality" (intuition)

In very high dimensions almost all points are far from each other and almost all random vectors are nearly orthogonal (cos ≈ 0). That's why embeddings in 4096-D can store enormous numbers of "directions" that don't interfere — and why distance metrics need care.

---

## 5. Linear Algebra

> *"Deep learning is mostly matrix multiplication."* GPUs exist to multiply matrices fast.

### 5.1 Matrices

A matrix is a rectangular grid with $m$ rows and $n$ columns (an $m\times n$ matrix):

$$A = \begin{bmatrix} a_{11} & a_{12} & a_{13}\\ a_{21} & a_{22} & a_{23}\end{bmatrix} \quad (2\times 3)$$

A **tensor** generalises this to 3+ dimensions (e.g. a batch of colour images: `[batch, height, width, channels]`). A scalar is 0-D, a vector 1-D, a matrix 2-D.

### 5.2 Basic operations

- **Add/subtract:** element-wise, same shape.
- **Scalar multiplication:** multiply every entry.
- **Transpose** $A^T$: swap rows and columns. $(AB)^T = B^TA^T$.
- **Element-wise (Hadamard) product** $A\odot B$: multiply matching entries (used in gating, e.g. LSTM).
- **Broadcasting:** adding a vector to every row of a matrix (the bias $b$ added to every sample in a batch).

### 5.3 Matrix multiplication

> **🧠 Why is matrix multiplication defined this strange way? (plain words)**
> A matrix is a **machine that transforms space** (rotates, stretches, shears). Multiplying matrices $AB$ means **"do $B$ first, then do $A$"** — chaining two machines into one. The weird "row × column" rule is simply what you *must* do so that the single combined matrix gives the same answer as running the two machines one after the other.
> - **Why not just multiply entry-by-entry?** That is a different operation (Hadamard) and doesn't chain transformations.
> - **Why the shape rule $(m\times n)(n\times p)$?** The first machine outputs $n$ numbers; the second machine must accept exactly $n$ numbers.
> - **Why a neural layer is a matrix:** if each of $m$ neurons looks at all $n$ inputs, neuron $j$ computes a dot product of the input with its own weight row. Stack all those rows into a matrix and *one* multiplication does every neuron at once — which is why GPUs (built to multiply matrices) trained modern AI.
> - **Why $AB\ne BA$:** rotating then stretching is not the same as stretching then rotating (put on socks, then shoes ≠ shoes, then socks).

If $A$ is $m\times n$ and $B$ is $n\times p$, then $C = AB$ is $m\times p$ with

$$C_{ij} = \sum_{k=1}^{n} A_{ik}B_{kj} \quad(\text{row } i \text{ of } A \;\cdot\; \text{column } j \text{ of } B)$$

**Shape rule:** inner dimensions must match: $(m\times\mathbf n)(\mathbf n\times p) \to (m\times p)$.

*Example:*
$$\begin{bmatrix}1&2\\3&4\end{bmatrix}\begin{bmatrix}5&6\\7&8\end{bmatrix} = \begin{bmatrix}1\cdot5+2\cdot7 & 1\cdot6+2\cdot8\\ 3\cdot5+4\cdot7 & 3\cdot6+4\cdot8\end{bmatrix} = \begin{bmatrix}19&22\\43&50\end{bmatrix}$$

Properties: associative $(AB)C = A(BC)$, distributive, **but NOT commutative** ($AB \ne BA$ in general).

**A whole neural layer in one line:**

$$Y = XW + \mathbf b$$

where $X$ is `[batch × n_in]`, $W$ is `[n_in × n_out]`, $\mathbf b$ is `[n_out]` (broadcast). One matrix multiply computes *every* neuron for *every* sample at once.

### 5.4 Special matrices

| Matrix | Definition | Note |
|---|---|---|
| Identity $I$ | 1 on the diagonal, 0 elsewhere | $AI = IA = A$ |
| Diagonal | non-zero only on the diagonal | cheap to multiply/invert |
| Symmetric | $A = A^T$ | covariance matrices, Hessians; real eigenvalues |
| Orthogonal | $Q^TQ = I$ | rotations/reflections; preserve length |
| Positive definite | $\mathbf x^TA\mathbf x>0$ for $\mathbf x\ne0$ | bowl-shaped; guarantees a unique minimum |
| Sparse | mostly zeros | efficient storage |

### 5.5 Determinant and inverse

> **🧠 Why does this exist? (plain words)**
> - **Determinant = the area-scaling factor.** Take the unit square (area 1) and push it through the matrix: it becomes a parallelogram of area $ad-bc$. If $\det=2$ the machine doubles areas; if $\det=0$ it **squashes the square flat onto a line**.
> - **Why $\det=0$ means "no inverse":** flattening loses information (many different inputs land on the same output), so there is no way to undo it — like trying to recover a 3-D object from its shadow.
> - **Inverse = the "undo" button:** $A^{-1}$ reverses what $A$ did, so $A^{-1}A\mathbf x=\mathbf x$. Solving $A\mathbf x=\mathbf b$ means "find the input that the machine turned into $\mathbf b$" — apply undo: $\mathbf x=A^{-1}\mathbf b$.

For 2×2: $\det\begin{bmatrix}a&b\\c&d\end{bmatrix} = ad - bc$, and

$$A^{-1} = \frac{1}{ad-bc}\begin{bmatrix}d&-b\\-c&a\end{bmatrix}, \qquad AA^{-1} = I$$

- $\det A$ = factor by which $A$ scales **area/volume**. $\det=0$ ⇒ squashes space flat ⇒ **singular** (no inverse).
- Example: $A = \begin{bmatrix}2&1\\1&2\end{bmatrix}$, $\det = 3$, $A^{-1} = \frac13\begin{bmatrix}2&-1\\-1&2\end{bmatrix}$.
- Direct inversion is rarely done in practice for large matrices (cost $O(n^3)$ and unstable); we solve systems instead.

### 5.6 Solving linear systems $A\mathbf x = \mathbf b$

Example: $\begin{bmatrix}2&1\\1&3\end{bmatrix}\mathbf x = \begin{bmatrix}5\\10\end{bmatrix}$ → $\mathbf x = (1, 3)$.

Methods: Gaussian elimination, LU/QR/Cholesky decomposition. **Linear regression's closed-form solution** (the *normal equation*):

$$\mathbf w = (X^TX)^{-1}X^T\mathbf y$$

### 5.7 Linear independence, basis, span, rank

> **🧠 Why does this exist? (plain words)**
> "Independent" means **each vector adds a genuinely new direction**. East and North are independent; East and "East-and-a-bit-more-East" are not (the second adds nothing new). A **basis** is the smallest set of directions that lets you reach every point. **Rank** counts how many *really new* directions a data table contains. If 1000 columns have rank 20, the data secretly lives in 20 dimensions — so it can be **compressed** without losing anything (the idea behind LoRA and PCA).

- Vectors are **linearly independent** if none can be built from the others.
- **Span:** all combinations $c_1\mathbf v_1 + c_2\mathbf v_2+\dots$
- **Basis:** a minimal set of independent vectors that spans the space (e.g. $\hat{\mathbf i},\hat{\mathbf j},\hat{\mathbf k}$).
- **Rank:** the number of independent rows (or columns) = "true dimensionality" of the data. Low rank ⇒ data (or weight update) is compressible — the idea behind **LoRA** fine-tuning.

### 5.8 Linear transformations — what a matrix *does*

A matrix is a machine that **stretches, rotates, shears, reflects or projects** space. Each column of $A$ shows where a basis vector lands. A neural-network layer first transforms space linearly ($W\mathbf x$), then bends it with the non-linear activation.

### 5.9 Eigenvalues and eigenvectors

> **🧠 Why does this exist? (plain words)**
> Feed a stream of arrows into a matrix machine: **most get both rotated and stretched**, which is messy. But a few special arrows come out pointing the *same way* — only longer or shorter. Those are the **eigenvectors** (German *eigen* = "own, characteristic"), and the stretch factor is the **eigenvalue**. They are the machine's **natural axes**.
> - **Everyday pictures:** the natural vibration modes of a bridge or a guitar string; the axes about which a spinning object rotates stably; the "grain" in wood.
> - **Why knowing them is a superpower:** if you describe an arbitrary input along the eigen-axes, the matrix acts on each axis as *plain multiplication*. Then applying the matrix 100 times is just $\lambda^{100}$ — the largest $|\lambda|$ wins. That tells you immediately whether a repeated process **explodes** ($|\lambda|>1$), **fades** ($|\lambda|<1$) or stays stable — exactly the stability question for RNNs, state-space models and control systems.
> - **Why the equation $\det(A-\lambda I)=0$:** we want a non-zero $\mathbf v$ with $(A-\lambda I)\mathbf v=\mathbf 0$. That is only possible if the matrix $A-\lambda I$ squashes space flat, i.e. has determinant zero (§5.5).
> - **In data science:** the eigenvectors of the covariance matrix are the directions along which the data varies most (PCA).

An **eigenvector** $\mathbf v$ of $A$ is a direction that is only *scaled*, not turned:

$$A\mathbf v = \lambda\mathbf v$$

$\lambda$ is the **eigenvalue** (the scale factor). Find them by solving the characteristic equation $\det(A - \lambda I) = 0$.

*Example:* $A = \begin{bmatrix}2&1\\1&2\end{bmatrix}$:
$\det\begin{bmatrix}2-\lambda&1\\1&2-\lambda\end{bmatrix} = (2-\lambda)^2 - 1 = 0 \Rightarrow \lambda = 3,\ 1$.
For $\lambda=3$: eigenvector $\propto(1,1)$; for $\lambda=1$: $\propto(1,-1)$. (Check: $A(1,1)^T = (3,3)^T = 3\,(1,1)^T$ ✓.)

Useful facts: sum of eigenvalues = trace (sum of diagonal); product = determinant (here $3+1 = 4 = 2+2$, $3\times1 = 3 = \det$). For symmetric matrices eigenvectors are orthogonal and eigenvalues are real.

**Diagonalisation:** $A = Q\Lambda Q^{-1}$ ⇒ $A^n = Q\Lambda^nQ^{-1}$. Powers become trivial — this explains why repeated multiplication (RNN over many time steps) **explodes** if $|\lambda|>1$ and **vanishes** if $|\lambda|<1$.

Relation to ODEs/Laplace: eigenvalues of a system matrix = **poles** of the transfer function (§9.6), same stability test.

### 5.10 Singular Value Decomposition (SVD)

> **🧠 Why does this exist? (plain words)**
> Eigenvectors only work nicely for square, well-behaved matrices. SVD says something stronger: **any** matrix, however ugly, is just *three simple moves* — **rotate, stretch along the axes, rotate again** ($U\Sigma V^T$). The stretch amounts (singular values) rank the "importance" of each direction. Keep only the big ones and throw away the small ones, and you get the best possible compressed approximation — like a JPEG keeping the important details and dropping the barely visible ones. That's why SVD is behind image compression, noise removal, recommendation engines and LoRA.

*Any* $m\times n$ matrix factors as

$$A = U\,\Sigma\,V^T$$

$U,V$ orthogonal (rotations), $\Sigma$ diagonal with **singular values** $\sigma_1\ge\sigma_2\ge\dots\ge0$ (stretches). Keep only the top $k$ singular values ⇒ the best rank-$k$ approximation of $A$. Uses: image/data compression, noise removal, recommender systems, embedding analysis, LoRA ($W + \Delta W$, with $\Delta W = BA$ low-rank), pseudo-inverse.

### 5.11 PCA — Principal Component Analysis

> **🧠 Why does this exist? (plain words)**
> Data often has hundreds of columns, but many are redundant (height in cm and in inches). PCA finds **the best "camera angle"** to photograph the data cloud: look along the direction where the cloud is **most spread out**, because spread = information. Imagine a cigar-shaped cloud of points in 3-D — one number (position along the cigar) captures most of it. The covariance matrix records how features vary together; its eigenvectors are the cloud's natural axes, and the eigenvalues say how much spread lies along each. Keep the top few axes, drop the rest.

Goal: reduce dimension while keeping as much variance as possible.
1. Centre the data (subtract the mean).
2. Compute the covariance matrix $C = \frac1{n-1}X^TX$.
3. Find its eigenvectors/eigenvalues (or do SVD of $X$).
4. Sort by eigenvalue; the eigenvectors with biggest eigenvalues are the **principal components** (directions of greatest spread).
5. Project onto the top $k$.

### 5.12 Norms of matrices & useful identities

- Frobenius norm: $\|A\|_F = \sqrt{\sum_{ij}A_{ij}^2}$ (used in weight-decay of matrices).
- Trace: $\operatorname{tr}(A) = \sum A_{ii}$.
- $\mathbf x^TA\mathbf x$ is a **quadratic form** — the multi-dimensional "$ax^2$".
- Derivatives: $\nabla_{\mathbf x}(\mathbf a^T\mathbf x) = \mathbf a$, $\nabla_{\mathbf x}(\mathbf x^TA\mathbf x) = (A+A^T)\mathbf x$.

### 5.13 Where AI uses linear algebra

| Concept | AI use |
|---|---|
| Vector | data point, embedding, weights |
| Matrix multiply | every dense / attention / convolution (as im2col) layer |
| Transpose | backprop: $\nabla_X = \nabla_Y W^T$, $\nabla_W = X^T\nabla_Y$ |
| Inverse / solve | linear regression, Gaussian processes, Kalman filters |
| Eigen / SVD | PCA, LoRA, spectral clustering, stability analysis |
| Orthogonality | decorrelated features, orthogonal initialisation |

---

## 6. Differential Calculus

> **Calculus is the engine of learning.** Training a model = repeatedly asking "which way should I nudge each weight to reduce the error?" That question is answered by derivatives.

### 6.1 Intuition: rate of change

> **🧠 Why does calculus exist? (plain words — the car trip)**
> A car's **odometer** tells you where you are; its **speedometer** tells you how fast the odometer is changing *right now*. The derivative is the speedometer.
> - *Average* speed over a trip is easy: distance ÷ time.
> - But "speed at this exact instant" seems impossible — at one instant no time passes and no distance is covered ($\frac00$!). Newton and Leibniz's trick: measure the average speed over a **tiny** interval $h$, then ask what that number *approaches* as $h$ shrinks towards zero. That "approaches" is a **limit**, and the result is the derivative.
> - **Why AI needs it:** training asks *"if I nudge this one weight by a tiny amount, does the error go up or down, and by how much?"* That is exactly a derivative.

- **Average rate of change** between two points: $\dfrac{f(x+h) - f(x)}{h}$ = slope of the *secant* line (like average speed).
- **Instantaneous rate of change:** shrink the gap $h\to0$ → slope of the *tangent* line (like the speedometer reading).

### 6.2 Limits and the formal definition of derivative

> **🧠 Why does the formula look like that? (plain words)**
> $\dfrac{f(x+h)-f(x)}{h}$ is "(how much the output changed) ÷ (how much I nudged the input)" — a rise over a run, the slope of a short chord between two nearby points. Let $h\to0$ and the chord becomes the **tangent line** touching the curve at one point; its slope is the derivative.
> **Why "slope = 0" means a minimum or maximum:** picture a ball at the bottom of a bowl — it is neither going up nor down, the ground is flat for an instant. That is why *to find the best value, set the derivative to zero* — the basis of all training.
> **Why large derivative = sensitive:** a steep road means a small step forward changes your height a lot; a large derivative means a small change in the input changes the output a lot.

$$\boxed{f'(x) = \frac{dy}{dx} = \lim_{h\to0}\frac{f(x+h) - f(x)}{h}}$$

**Differentiation** = the process of computing $f'(x)$. **Derivative** = the resulting function (slope at every $x$). Notations: $f'(x),\ \dfrac{dy}{dx},\ \dot y,\ Df$.

*Worked from first principles:* $f(x) = x^2$.
$$\frac{(x+h)^2 - x^2}{h} = \frac{2xh + h^2}{h} = 2x + h \xrightarrow{h\to0} 2x$$

At $x=3$ the slope is 6: if you nudge $x$ by a tiny $0.001$, $f$ changes by about $0.006$.

**Reading the derivative:**

| $f'(x)$ | Meaning |
|---|---|
| $>0$ | function increasing (uphill) |
| $<0$ | function decreasing (downhill) |
| $=0$ | flat: stationary point — a minimum, maximum or saddle |
| large $\lvert f'\rvert$ | very steep; output highly sensitive to $x$ |

**Continuity & differentiability:** differentiable ⇒ continuous, not vice versa (ReLU has a sharp corner at 0 — not differentiable there; frameworks just pick 0 or 1).

### 6.3 Derivative table (memorise!)

> **🧠 Why do these results look the way they do? (plain words)**
> - **Constant → 0:** a number that never changes has zero speed of change.
> - **Power rule $x^2\to2x$ — the square picture:** $x^2$ is the *area of a square of side $x$*. Grow the side by a tiny $h$: the area gains two thin strips (each $x\times h$) plus a microscopic corner $h^2$. Change $\approx 2xh$, so the rate is $2x$. For $x^3$ (a cube) you gain **three** faces, giving $3x^2$. In general $n$ faces' worth ⇒ $nx^{n-1}$.
> - **$e^x\to e^x$:** $e^x$ is *the* function whose growth rate always equals its current size (the bank-interest story, §1.6).
> - **$\ln x\to\frac1x$:** the log grows very fast near 0 and very slowly for large $x$ — its slope is big for small $x$ and tiny for big $x$, which is $\frac1x$. (Each extra unit matters less when you already have a lot.)
> - **$\sin x\to\cos x$:** the point on the circle moves at constant speed, and its *velocity arrow is perpendicular to its position arrow*. The height's rate of change is therefore the horizontal coordinate: $\cos$. Likewise $\cos x\to-\sin x$ (the minus sign because moving to the right makes you slide back towards the middle).

| $f(x)$ | $f'(x)$ |
|---|---|
| constant $c$ | $0$ |
| $x$ | $1$ |
| $x^n$ | $n\,x^{n-1}$ |
| $\sqrt x = x^{1/2}$ | $\dfrac{1}{2\sqrt x}$ |
| $\dfrac1x = x^{-1}$ | $-\dfrac1{x^2}$ |
| $e^x$ | $e^x$ |
| $e^{kx}$ | $k\,e^{kx}$ |
| $a^x$ | $a^x\ln a$ |
| $\ln x$ | $\dfrac1x$ |
| $\sin x$ | $\cos x$ |
| $\cos x$ | $-\sin x$ |
| $\tan x$ | $\sec^2x$ |
| $\sinh x$ | $\cosh x$ |
| $\cosh x$ | $\sinh x$ |
| $\tanh x$ | $1-\tanh^2x$ |
| $\arctan x$ | $\dfrac{1}{1+x^2}$ |
| $\arcsin x$ | $\dfrac1{\sqrt{1-x^2}}$ |

### 6.4 Rules of differentiation

> **🧠 Why do the rules look like that? (plain words)**
> - **Sum rule:** if two things grow separately, their combined growth is the sum of the two growths.
> - **Product rule $(fg)'=f'g+fg'$ — the rectangle picture:** a rectangle has area $f\times g$. If both sides grow slightly, the area gains **two thin strips**: one of size $f'\!\cdot g$ (the width grows) and one of size $f\cdot g'$ (the height grows) — plus a microscopic corner that is negligible. Hence $f'g+fg'$.
> - **Quotient rule:** divide = multiply by the reciprocal; apply product and chain rules to $f\cdot\frac1g$.
> - **Chain rule:** see §6.6 — the "gears" story.

| Rule | Formula |
|---|---|
| Constant multiple | $(cf)' = cf'$ |
| Sum / difference | $(f\pm g)' = f'\pm g'$ |
| **Product** | $(fg)' = f'g + fg'$ |
| **Quotient** | $\left(\dfrac fg\right)' = \dfrac{f'g - fg'}{g^2}$ |
| **Chain** | $\dfrac{d}{dx}f(g(x)) = f'(g(x))\cdot g'(x)$ |

### 6.5 Examples

1. $f = 3x^4 - 5x^2 + 7x - 2 \Rightarrow f' = 12x^3 - 10x + 7$.
2. Product: $f = x^2\sin x \Rightarrow f' = 2x\sin x + x^2\cos x$.
3. Quotient: $f = \dfrac{\sin x}{x} \Rightarrow f' = \dfrac{x\cos x - \sin x}{x^2}$.
4. Chain: $f = \sin(3x^2)$. Outer $=\sin(u)$, inner $u=3x^2$ → $f' = \cos(3x^2)\cdot6x$.
5. Chain: $f = e^{-x^2} \Rightarrow f' = -2x\,e^{-x^2}$ (the Gaussian).
6. Chain: $f = \ln(1+e^x)$ ("softplus") $\Rightarrow f' = \dfrac{e^x}{1+e^x} = \sigma(x)$, the sigmoid!

### 6.6 The chain rule — the single most important rule in deep learning

> **🧠 Why does the chain rule work? (plain words)**
> **Units cancel like fractions:** if petrol costs ₹100 per litre and your car uses 0.1 litre per km, the cost per km is $100\times0.1=10$ rupees per km:
> $$\frac{\text{Rs}}{\text{km}}=\frac{\text{Rs}}{\text{litre}}\times\frac{\text{litre}}{\text{km}}$$
> The chain rule $\frac{dy}{dx}=\frac{dy}{du}\cdot\frac{du}{dx}$ is the same: "how fast $y$ changes per $u$" times "how fast $u$ changes per $x$" gives "how fast $y$ changes per $x$". The $du$ "cancels".
> **Gear picture:** gear A turns 3× faster than gear B, B turns 2× faster than C ⇒ A turns $3\times2=6\times$ faster than C. **Rates multiply along a chain.**
> **Why this is the engine of deep learning:** a network is a long chain *weight → layer 1 → layer 2 → … → loss*. To learn how a weight in layer 1 affects the final loss, **multiply the sensitivities along the chain**. That multiplication, done backwards from the loss, is backpropagation.

If $y = f(u)$ and $u = g(x)$ then

$$\frac{dy}{dx} = \frac{dy}{du}\cdot\frac{du}{dx}$$

*Think of gears:* if gear A turns 3× faster than B, and B turns 2× faster than C, then A turns $3\times2=6\times$ faster than C — **rates multiply along a chain**.

For a longer chain $y = f(g(h(x)))$: $\;\dfrac{dy}{dx} = \dfrac{dy}{dg}\dfrac{dg}{dh}\dfrac{dh}{dx}$.

A neural net is a long chain: input → layer 1 → layer 2 → … → loss. **Backpropagation is simply the chain rule applied from the loss backwards**, reusing intermediate results so all gradients cost about the same as one forward pass.

### 6.7 Higher derivatives and curvature

> **🧠 Why look at a second derivative? (plain words)**
> If position → speed is the first derivative, then speed → **acceleration** is the second. It tells you whether the slope itself is increasing or decreasing — the **bend** of the curve. Curving upward like a smile ($f''>0$) means you're at the bottom of a valley (a minimum); curving downward like a frown ($f''<0$) means the top of a hill (a maximum). In AI, large curvature means the loss landscape is steep and twisty, so big steps overshoot — which is why the learning rate must be small enough.

$f''(x) = \dfrac{d^2y}{dx^2}$ = rate of change of the slope = **curvature** (acceleration vs. velocity).

**Finding maxima/minima:** solve $f'(x) = 0$, then test:
- $f''>0$ → **minimum** (bowl, curving up)
- $f''<0$ → **maximum** (hill)
- $f''=0$ → inconclusive (maybe an inflection / saddle)

*Example:* $f = x^2 - 4x + 5$. $f' = 2x-4 = 0 \Rightarrow x=2$; $f''=2>0$ ⇒ minimum, $f(2)=1$.
This is "training" in one dimension: *find the $x$ where the slope is zero*.

### 6.8 Partial derivatives — many variables

> **🧠 Why does this exist? (plain words)**
> A real model's loss depends on **millions of weights at once**. A partial derivative asks about **one weight at a time while freezing all the others** — like a mixing desk with many knobs: turn one knob slightly, keep the others fixed, and listen to how the sound changes. Do this for every knob and you know how each one should be adjusted.

When $f$ depends on several variables, e.g. loss $L(w_1, w_2, b)$, a **partial derivative** $\dfrac{\partial L}{\partial w_1}$ is the slope with respect to $w_1$ **holding all others constant**.

*Example:* $f(x,y) = x^2y + 3y^3$.
$\dfrac{\partial f}{\partial x} = 2xy,\quad \dfrac{\partial f}{\partial y} = x^2 + 9y^2.$

### 6.9 Gradient, Jacobian, Hessian

> **🧠 Why does the gradient point uphill? (plain words)**
> Stand on a foggy hillside. You can feel the slope in the east–west direction ($\partial f/\partial x$) and the north–south direction ($\partial f/\partial y$). Combine the two into one arrow — that is the **gradient** — and it points **straight up the steepest slope**.
> **Why *steepest*, mathematically:** the slope in any direction $\mathbf u$ (a unit arrow) is $\nabla f\cdot\mathbf u=|\nabla f|\cos\theta$ (dot product, §4.3). This is biggest when $\cos\theta=1$, i.e. when you walk *exactly along* the gradient — and most negative when you walk exactly against it. So **$-\nabla f$ is the fastest way downhill**.
> **Jacobian:** when a function has many outputs, the Jacobian is the table of "how each output reacts to each input" (a gradient for every output).
> **Hessian:** the table of *curvatures* in every direction — tells you whether you're in a round bowl (steps work well), a long narrow valley (zig-zag), or on a saddle (a mountain pass: down in one direction, up in another).

**Gradient** — stack all partials into a vector:

$$\nabla f = \begin{bmatrix}\dfrac{\partial f}{\partial x_1}\\ \vdots\\ \dfrac{\partial f}{\partial x_n}\end{bmatrix}$$

- Points in the direction of **steepest ascent**; its length is the steepness.
- $-\nabla f$ points to **steepest descent** — the direction we follow in training.
- $\nabla f=\mathbf0$ at stationary points.
- Perpendicular to contour lines (level sets) of $f$.

**Jacobian** — for a vector-valued function $\mathbf f:\mathbb R^n\to\mathbb R^m$, the $m\times n$ matrix $J_{ij} = \dfrac{\partial f_i}{\partial x_j}$. Backprop through a layer is multiplication by Jacobians.

**Hessian** — the $n\times n$ matrix of second derivatives $H_{ij} = \dfrac{\partial^2 f}{\partial x_i\partial x_j}$ (curvature in all directions). If $H$ is positive definite at a stationary point ⇒ local minimum. Its eigenvalues tell how "stretched" the loss valley is — the reason plain gradient descent zig-zags and why Adam/momentum/second-order methods help.

**Directional derivative:** slope in direction $\mathbf u$ (unit vector) $= \nabla f\cdot\mathbf u$ — largest when $\mathbf u$ is along $\nabla f$ (dot product again!).

### 6.10 Taylor series — approximating any function by polynomials

> **🧠 Why does this exist? (plain words)**
> Computers can only add and multiply, so how do they compute $\sin$, $e^x$ or $\ln$? By approximating them with **polynomials**. Taylor's idea: knowing a function's value *and all its derivatives at one point* lets you rebuild it nearby.
> **The moving-car picture:** where will the car be after a short time $h$?
> - Crudest guess: *where it is now* ($f$).
> - Better: add *speed × time* ($f'h$).
> - Better still: add *acceleration* correction ($\tfrac12f''h^2$) …
> Each extra derivative adds one more level of detail. That is the Taylor series.
> **Zoom-in picture:** zoom far enough into any smooth curve and it looks like a straight line (the tangent). **Gradient descent trusts exactly this straight-line view** (a first-order Taylor approximation) to decide which way is downhill — which is *why only small steps are safe*: the straight-line view is only valid close by.
> **Handy consequence:** for small $x$, $\sin x\approx x$ and $e^x\approx1+x$ — engineers use these "small-angle" shortcuts constantly.

$$f(x+h) \approx f(x) + f'(x)h + \frac{f''(x)}{2!}h^2 + \frac{f'''(x)}{3!}h^3 + \cdots$$

Famous expansions (about 0):

$$e^x = 1 + x + \frac{x^2}{2!} + \frac{x^3}{3!} + \cdots$$
$$\sin x = x - \frac{x^3}{3!} + \frac{x^5}{5!} - \cdots,\qquad \cos x = 1 - \frac{x^2}{2!} + \frac{x^4}{4!} - \cdots$$
$$\ln(1+x) = x - \frac{x^2}{2} + \frac{x^3}{3} - \cdots,\qquad \frac1{1-x} = 1 + x + x^2 + \cdots$$

**Why it matters:**
- Near $x=0$: $\sin x\approx x$, $\cos x\approx1-\tfrac{x^2}{2}$, $e^x\approx1+x$, $\ln(1+x)\approx x$ — constantly used to simplify.
- **Gradient descent = first-order Taylor approximation:** the loss near $\mathbf w$ is $L(\mathbf w+\Delta)\approx L(\mathbf w) + \nabla L\cdot\Delta$. Choosing $\Delta=-\eta\nabla L$ makes it decrease.
- **Newton's method** uses the second-order term: $\Delta = -H^{-1}\nabla L$.
- You can *verify* Euler's formula by adding the series of cos and $i\sin$ — you get the series of $e^{i\theta}$.

### 6.11 Derivatives of the key AI functions

> **🧠 What do these derivatives tell us? (plain words)**
> - **Sigmoid $\sigma'=\sigma(1-\sigma)$:** the slope is greatest in the middle (when the neuron is unsure, $\sigma=0.5$, slope $=0.25$) and almost flat at both ends (when it is very sure of 0 or 1). Flat means "nudging the weight changes nothing", so a saturated sigmoid **stops learning** — the *vanishing gradient*. Also, $\sigma(1-\sigma)$ is neat because it reuses the already-computed output $\sigma$, so backprop is cheap.
> - **ReLU:** slope is exactly 1 for positive inputs (the signal passes through untouched) and 0 for negative ones (the neuron is "off"). Super cheap and never saturates on the positive side.
> - **Squared error $\tfrac12(\hat y-y)^2\to\hat y-y$:** the push on the prediction equals **how wrong it is**. Bigger mistake ⇒ stronger correction.
> - **Softmax + cross-entropy $\to p_i-y_i$:** the gradient is simply "what I predicted minus what was true" — like a teacher writing exactly how far off you were on each option. This clean result is why classification trains so smoothly.

**Sigmoid** $\sigma(z) = \dfrac1{1+e^{-z}}$:
$$\sigma'(z) = \sigma(z)\bigl(1-\sigma(z)\bigr)$$
Maximum value $0.25$ at $z=0$; tends to 0 for large $|z|$ ⇒ **vanishing gradient** problem when stacked in deep nets.

**Tanh:** $\tanh'(z) = 1 - \tanh^2(z)$, max 1 at $z=0$.

**ReLU** $f(z)=\max(0,z)$: $f'(z) = 1$ if $z>0$, else $0$. Gradients pass through unchanged — very cheap and avoids vanishing for positive inputs (but "dead ReLU" when always negative).

**Leaky ReLU / GELU / SiLU** smooth or non-zero-slope variants (§13).

**Squared error** $L = \tfrac12(\hat y - y)^2 \Rightarrow \dfrac{\partial L}{\partial\hat y} = \hat y - y$ (just the error!). *(With plain MSE $(\hat y-y)^2$ it is $2(\hat y-y)$.)*

**Softmax + cross-entropy** (very elegant): with $p=\text{softmax}(\mathbf z)$ and one-hot target $\mathbf y$,
$$\frac{\partial L}{\partial z_i} = p_i - y_i$$
"prediction minus truth" again — why classification training is stable and fast.

**Linear layer** $z = \mathbf w\cdot\mathbf x + b$: $\dfrac{\partial z}{\partial w_i} = x_i$, $\dfrac{\partial z}{\partial b} = 1$, $\dfrac{\partial z}{\partial x_i} = w_i$.

### 6.12 Gradient descent — how AI learns

> **🧠 Why walk downhill in small steps instead of just solving it? (plain words)**
> - **Why not solve "gradient = 0" directly?** For a straight-line fit you can (the normal equation). For a network with billions of weights and curved layers, the equations are impossibly tangled. But **checking the local slope is always easy** — so we *walk* to the answer.
> - **Why the minus sign:** the gradient points uphill, we want to go down, so we subtract it.
> - **Why small steps (learning rate $\eta$):** the slope you measure is only true *right where you stand* (like a tangent). Take too big a stride and you leap over the valley and land higher up the other side, or even bounce out of control. Too tiny a stride and you reach the bottom after a century.
> - **Why steps shrink on their own:** near the bottom the slope flattens, so $\eta\times\text{slope}$ becomes small automatically — a natural brake.
> - **Everyday picture:** descending a foggy mountain by feeling the ground with your feet: feel the slope, step down, repeat.

Define a **loss** $L(\mathbf w)$ measuring error. Repeat:

$$\boxed{\mathbf w \leftarrow \mathbf w - \eta\,\nabla_{\mathbf w}L}$$

- $\eta$ = **learning rate** (step size).
- Minus sign: go *downhill*.

**Blindfolded hiker analogy:** feel the slope under your feet (gradient), take a small step downhill (learning rate), repeat until the ground is flat.

*1-D worked example:* minimise $L(w) = w^2$ (gradient $2w$), start $w_0 = 5$, $\eta = 0.1$:

| Step | $w$ | gradient $2w$ | new $w = w - 0.1\cdot2w = 0.8w$ |
|---|---|---|---|
| 0 | 5.00 | 10.0 | 4.00 |
| 1 | 4.00 | 8.0 | 3.20 |
| 2 | 3.20 | 6.4 | 2.56 |
| … | → | → | → 0 |

Effect of $\eta$: too small ⇒ painfully slow; $\eta=1$ ⇒ $w$ flips $5\to-5\to5$ forever; $\eta>1$ ⇒ diverges to infinity. **Learning-rate tuning is the #1 practical skill.**

**Problems:** local minima, saddle points, plateaus, narrow valleys (ill-conditioned Hessian), noisy gradients. See §12.

### 6.13 Backpropagation in plain words

> **🧠 Why backwards? (plain words — the blame game)**
> A factory has 50 stations in a row and the final product is defective. Who is to blame, and by how much? Start at the end and work backwards: *"the last station contributed this much of the error; given that, the station before it contributed that much…"* — each step multiplies by the local sensitivity (chain rule).
> **Why one backward sweep is magical:** it hands you the blame for **every** weight at once, at about the cost of one forward pass. The alternative — wiggle each of a billion weights separately and re-run the network — would need a billion forward passes. Backprop made training deep networks feasible.

1. **Forward pass:** compute outputs layer by layer and the loss; *save* intermediate values.
2. **Backward pass:** start with $\partial L/\partial L=1$; for each layer going backwards multiply by its local derivative (chain rule) to get the gradient for that layer's inputs and weights.
3. **Update:** gradient-descent step on every weight.

For layer $\ell$ with $\mathbf z^{(\ell)} = W^{(\ell)}\mathbf a^{(\ell-1)} + \mathbf b^{(\ell)}$, $\mathbf a^{(\ell)} = \phi(\mathbf z^{(\ell)})$:

$$\boldsymbol\delta^{(\ell)} = \bigl(W^{(\ell+1)T}\boldsymbol\delta^{(\ell+1)}\bigr)\odot\phi'(\mathbf z^{(\ell)}),\quad \frac{\partial L}{\partial W^{(\ell)}} = \boldsymbol\delta^{(\ell)}\mathbf a^{(\ell-1)T},\quad \frac{\partial L}{\partial\mathbf b^{(\ell)}} = \boldsymbol\delta^{(\ell)}$$

A full numeric example is in **§14**.

**Automatic differentiation (autograd):** PyTorch/TensorFlow/JAX record the computation graph and apply the chain rule for you — you never code derivatives by hand. Contrast: *numerical differentiation* $\frac{f(x+h)-f(x-h)}{2h}$ (slow, approximate, used to *check* gradients) and *symbolic differentiation* (expression swell).

### 6.14 Vanishing and exploding gradients (chain rule consequence)

> **🧠 Why does this happen? (plain words)**
> The chain rule *multiplies* many numbers. Multiply ten numbers that are each 0.25 (the maximum slope of a sigmoid): $0.25^{10}\approx0.000001$ — the learning signal reaching the first layers is a whisper. Multiply ten numbers that are each 3: $3^{10}=59{,}049$ — the signal screams. It is like the **telephone game** (message fades or distorts down a long chain) or **compound interest** (a tiny rate over many periods gives a huge change). The fixes (ReLU, residual connections, normalisation, good initialisation) all try to keep each multiplier close to 1.

Backprop multiplies many local derivatives. If they are mostly $<1$ (sigmoid: ≤0.25) the product shrinks exponentially ⇒ early layers learn nothing. If mostly $>1$ it explodes. Remedies: ReLU/GELU, residual connections ($y=x+f(x)$ gives derivative $1+f'$), normalisation layers, careful initialisation (Xavier/He), gradient clipping.

### 6.15 Where AI uses differential calculus (summary)

| Concept | AI use |
|---|---|
| Derivative | sensitivity of output to a parameter |
| Gradient | direction to update all weights |
| Chain rule | backpropagation |
| Hessian / 2nd derivative | curvature, Newton / second-order optimisers |
| Taylor series | justification of gradient descent, activation approximations (GELU tanh-approx) |
| Maxima/minima | training objective & MLE |

---

## 7. Integral Calculus

*(You mostly need the **ideas** — AI frameworks rarely integrate symbolically — but integrals underlie all of probability.)*

### 7.1 Two views of an integral

> **🧠 Why does this exist? (plain words)**
> Reverse the car trip: you only have the **speedometer log** and want the distance travelled. Chop time into tiny slices; in each slice distance $\approx$ speed × slice-width (a thin rectangle). **Add up all the thin rectangles** and you get the area under the speed curve = total distance. Make the slices infinitely thin and that sum is the **integral**.
> **Why integrals and derivatives are opposites (Fundamental Theorem):** the speedometer is the *rate of change* of the odometer; the odometer is the *accumulation* of the speedometer. So to compute an area, find a function whose slope is your curve (an antiderivative) and subtract its values at the two ends. In short: **derivative = "rate of change", integral = "total accumulated".**

1. **Anti-derivative (reverse of differentiation):** $\int f(x)\,dx = F(x) + C$ where $F' = f$.
2. **Area under a curve:** $\displaystyle\int_a^b f(x)\,dx$ = the signed area between the curve and the x-axis from $a$ to $b$ — the limit of a Riemann sum $\sum f(x_i)\Delta x$ as $\Delta x\to0$.

**Fundamental Theorem of Calculus** ties them together:

$$\int_a^b f(x)\,dx = F(b) - F(a)$$

*Example:* $\displaystyle\int_0^2 x^2\,dx = \left[\frac{x^3}{3}\right]_0^2 = \frac83$.

### 7.2 Standard integrals

| $f(x)$ | $\int f\,dx$ |
|---|---|
| $x^n\ (n\neq-1)$ | $\dfrac{x^{n+1}}{n+1}+C$ |
| $\dfrac1x$ | $\ln\lvert x\rvert + C$ |
| $e^{x}$ | $e^x + C$ |
| $e^{kx}$ | $\dfrac{e^{kx}}{k}+C$ |
| $\sin x$ | $-\cos x + C$ |
| $\cos x$ | $\sin x + C$ |
| $\sec^2x$ | $\tan x + C$ |
| $\dfrac1{1+x^2}$ | $\arctan x + C$ |

### 7.3 Techniques

> **🧠 Why these techniques? (plain words)**
> - **Substitution** is the chain rule run backwards: if you spot a function and (a multiple of) its inner derivative, rename the inner part $u$ to simplify.
> - **Integration by parts** is the product rule run backwards.
> - **Why $\int e^{-x^2}dx=\sqrt\pi$ matters:** probability must add up to 100%, so the area under a bell curve has to equal exactly 1. The constant $\frac{1}{\sqrt{2\pi}\,\sigma}$ in the Gaussian formula is there only to *make the total area exactly 1*.
> - **Why sines are "orthogonal":** over a whole cycle, $\sin(mx)\sin(nx)$ spends as much time positive as negative, so its average (integral) is zero — exactly like two perpendicular arrows having zero dot product. This is why Fourier analysis can pull out each frequency separately.

- **Substitution** (reverse chain rule): $\int 2x\,e^{x^2}dx$, let $u=x^2$, $du=2x\,dx$ ⇒ $e^{x^2}+C$.
- **Integration by parts** (reverse product rule): $\int u\,dv = uv - \int v\,du$.
- **Partial fractions** — essential for inverse Laplace transforms (§9.5).
- Linearity: $\int(af+bg) = a\int f + b\int g$.
- Useful: $\displaystyle\int_{-\infty}^{\infty}e^{-x^2}dx = \sqrt\pi$ — this is why the Gaussian pdf has the constant $\frac1{\sqrt{2\pi}\sigma}$ in front.
- Over a full period $\displaystyle\int_0^{2\pi}\sin(mx)\sin(nx)\,dx = 0$ for $m\ne n$ — **orthogonality** of sines, the foundation of Fourier analysis.

### 7.4 Multiple integrals

$\iint f(x,y)\,dx\,dy$ — volume under a surface. Used for joint probability distributions and 2-D images/kernels in the continuous setting.

### 7.5 Where AI uses integrals

| Concept | AI use |
|---|---|
| Probability density | $P(a\le X\le b) = \int_a^bp(x)dx$, and $\int p(x)dx = 1$ |
| Expected value | $\mathbb E[X] = \int x\,p(x)\,dx$ (the continuous version of $\sum xP(x)$) |
| Marginalisation | $p(x) = \int p(x,z)\,dz$ (VAEs, Bayesian methods) |
| Convolution | $\int f(\tau)g(t-\tau)d\tau$ (§9.1) |
| Fourier / Laplace transforms | integrals against $e^{-i\omega t}$ or $e^{-st}$ |
| Diffusion models | solve stochastic differential equations (integrating noise in time) |
| Normalising constants | integrals that are often intractable ⇒ approximations (Monte-Carlo, variational inference) |
| Cumulative sums | discrete integral; $\sum$ is the digital twin of $\int$ |

---

## 8. Differential Equations

### 8.1 Idea

> **🧠 Why do differential equations exist? (plain words)**
> Many laws of nature don't tell you the value directly — they tell you **how fast something changes depending on its current state**:
> - A hot cup of tea cools *faster* when it is hotter (Newton's cooling).
> - A capacitor discharges *faster* when it holds more charge.
> - A population grows *faster* when it is larger.
> - A spring pulls *harder* the more it is stretched.
>
> "Rate of change depends on the current value" **is** a differential equation. Solving it means predicting the whole future from the rule. Their solutions are exactly the exponentials and sines you met earlier, which is why $e^x$ and $\sin x$ are everywhere in engineering.

An equation involving a function and its derivatives. You know these from RC/RL circuits and spring–mass systems.

### 8.2 First-order linear (decay / growth)

$$\frac{dy}{dt} = -ky \;\Rightarrow\; y(t) = y_0e^{-kt}$$

Capacitor discharge $v(t) = V_0e^{-t/RC}$; time constant $\tau = RC$ (after one $\tau$, 36.8% remains). In AI: **weight decay** and **exponential moving averages** (momentum, Adam, EMA of weights) are discrete versions.

### 8.3 Second-order: spring–mass–damper / RLC circuit

$$m\ddot x + c\dot x + kx = F(t)$$

Characteristic equation $ms^2 + cs + k=0$ with roots $s=\sigma\pm j\omega$:
- real negative roots → overdamped; repeated → critically damped; complex with negative real part → **oscillating decay**; positive real part → unstable. (Exactly the pole analysis of §9.6.)

### 8.4 Numerical solution — Euler's method

> **🧠 Why does this exist? (plain words)**
> Most real differential equations can't be solved with a neat formula. So **simulate**: stand where you are, look at the current slope (the equation tells you), take one small step in that direction, look at the new slope, repeat — like navigating by compass, correcting course every few steps. That is Euler's method. It is the *same idea* as gradient descent (follow the local slope in small steps) and as a residual network layer ($\mathbf h\leftarrow\mathbf h+f(\mathbf h)$: "current state plus a small update").

$$y_{n+1} = y_n + \Delta t\cdot f(y_n, t_n)$$

Compare with a **residual block** in a ResNet: $\mathbf h_{t+1} = \mathbf h_t + f(\mathbf h_t)$ — it *is* Euler's method with $\Delta t=1$! This observation led to **Neural ODEs** ($\frac{d\mathbf h}{dt} = f_\theta(\mathbf h,t)$) where a network defines the derivative and an ODE solver does the forward pass.
Better solvers: Runge–Kutta (RK4), adaptive step.

### 8.5 PDEs (brief)

Partial differential equations (heat, wave, Navier–Stokes) govern physics. **Physics-Informed Neural Networks (PINNs)** add the PDE residual into the loss. **Diffusion models** (Stable Diffusion, DALL·E) are trained to reverse a noising process described by an SDE/ODE.

### 8.6 Where AI uses ODEs

| Use | Detail |
|---|---|
| Neural ODEs, continuous-depth networks | $d\mathbf h/dt = f_\theta$ |
| State-space models (S4, Mamba) | $\dot{\mathbf x}=A\mathbf x+B u$ (§9.8) |
| Diffusion / flow-matching models | generate images by integrating an ODE/SDE |
| Optimisers as dynamical systems | "gradient flow" $\dot{\mathbf w}=-\nabla L$; momentum = mass-spring with friction |
| Control & RL | system dynamics, robotics |

---

## 9. Signals & Systems

### 9.1 Signals and systems — vocabulary

> **🧠 Why "linear time-invariant" matters (plain words)**
> Two promises make a system easy to understand: **linear** (double the input → double the output; two inputs together → the sum of their separate outputs) and **time-invariant** (clap in a hall today or tomorrow, the echo is identical). If both hold, you only need to **clap once** (the impulse) and record the echo ($h$). *Every* other input is just a pile of claps, so you can predict the response to anything. That one recording is the system's complete fingerprint — which leads directly to convolution.

- **Signal:** a function of time (or space): audio $x(t)$, a stock price, an image $I(x,y)$, a token sequence $x[n]$.
- **Continuous-time** $x(t)$ vs **discrete-time** $x[n]$ (sampled; all digital data is discrete).
- **System:** something that maps an input signal to an output signal (a filter, an amplifier, a neural-network layer).
- **LTI = Linear Time-Invariant:** linear (superposition holds) and time-invariant (delaying the input just delays the output). **Everything about an LTI system is captured by its impulse response $h(t)$** (output when the input is a unit spike $\delta(t)$).
- **Unit impulse** $\delta[n]$: 1 at $n=0$, 0 elsewhere. **Unit step** $u[n]$: 0 before 0, 1 from 0 onwards.

### 9.2 Convolution — the sliding, weighted sum

> **🧠 Why does convolution exist? (plain words — the echo story)**
> Clap once in a big hall: you hear the clap followed by a decaying echo pattern — call it $h$ (the **impulse response**). Now someone *speaks*. Speech is just a rapid series of tiny claps of different loudness. Each tiny clap produces its **own echo, delayed to when it happened and scaled to how loud it was**. What you actually hear is **all those delayed, scaled echoes added together**. That addition *is* convolution.
> **Why the formula has "flip" ($h[n-k]$):** an input that arrived $k$ moments ago is now in the $(n-k)$-th step of its echo. So today's output uses the *latest* input with the *start* of the echo and the *oldest* input with the *late* part of the echo — which looks like the echo laid backwards (flipped) against the input. The flip is just bookkeeping for "how long ago".
> **Everyday examples:**
> - **Moving average / smoothing:** convolve with $[\tfrac13,\tfrac13,\tfrac13]$ — each output is the average of a point and its two neighbours.
> - **Blur in photos:** each pixel becomes a weighted mix of its neighbours.
> - **Reverb / echo effects** in audio.
> **Why AI uses it:** to recognise a pattern (an edge, a letter, a beat) *wherever it appears*, slide a small detector across the data and score every position. That is a convolutional layer.
> **Why the convolution theorem is so useful:** convolution is a lot of work ($N^2$), but in the frequency world it becomes simple multiplication (§9.4) — so you can do it quickly with the FFT.

**Continuous:**

$$(f * g)(t) = \int_{-\infty}^{\infty}f(\tau)\,g(t-\tau)\,d\tau$$

**Discrete:**

$$y[n] = (x*h)[n] = \sum_{k=-\infty}^{\infty}x[k]\,h[n-k]$$

**Why?** An LTI system's output is the input broken into tiny impulses, each producing a scaled+shifted copy of $h$, all added together. Convolution = *"output of an LTI system"*.

**Mechanics — Flip, Shift, Multiply, Sum:**
1. Flip $h$ ($h[k]\to h[-k]$);
2. Slide (shift) it by $n$;
3. Multiply overlapping values point-by-point;
4. Add them up → one output sample. Repeat for every $n$.

*Worked example:* $x = [1,2,3]$, $h = [0,1,0.5]$.

| $n$ | calculation | $y[n]$ |
|---|---|---|
| 0 | $1\cdot0$ | 0 |
| 1 | $1\cdot1 + 2\cdot0$ | 1 |
| 2 | $1\cdot0.5 + 2\cdot1 + 3\cdot0$ | 2.5 |
| 3 | $2\cdot0.5 + 3\cdot1$ | 4 |
| 4 | $3\cdot0.5$ | 1.5 |

Result $y=[0,\,1,\,2.5,\,4,\,1.5]$; length $=\text{len}(x)+\text{len}(h)-1 = 5$. (Checked with `numpy.convolve`.) This particular $h$ = "delay by one sample, plus an echo of half amplitude".

**Properties:** commutative $f*g = g*f$; associative; distributive; $f*\delta = f$ (identity); shifting either input shifts the output.

**Convolution theorem (huge):** convolution in time ⇔ **multiplication** in frequency:

$$\mathcal F\{f*g\} = F(\omega)\,G(\omega)$$

So big convolutions are computed fast via FFT: FFT both, multiply, inverse FFT — $O(N\log N)$ instead of $O(N^2)$. Also Laplace: $\mathcal L\{f*g\} = F(s)G(s)$ — why block diagrams multiply transfer functions.

**Correlation** (no flip): $\sum_k x[k]h[n+k]$ — a *similarity/matching* measure. **Deep-learning libraries' "convolution" layers actually compute cross-correlation** (no flip) — since kernels are learned, the flip is irrelevant.

### 9.3 2-D convolution & Convolutional Neural Networks (CNNs)

> **🧠 Why does a CNN look the way it does? (plain words)**
> Three common-sense observations about pictures:
> 1. **Meaning is local.** An eye is made of nearby pixels; you don't need pixel #1 and pixel #50,000 together to see an edge. → look through a **small window**.
> 2. **The same pattern can appear anywhere.** A cat's ear in the top-left is the same ear as in the bottom-right. → use the **same detector everywhere** (weight sharing), which also slashes the number of parameters.
> 3. **Simple things build complex things.** Edges → corners → eyes → faces. → **stack layers**.
>
> **Why an edge detector works:** an edge is a place where brightness changes quickly — *a derivative*. The Sobel kernel is just "right pixel minus left pixel" (a difference ≈ a slope). So calculus and convolution join hands.
> **Why the output-size formula $\frac{W-K+2P}{S}+1$:** a $K$-wide window can start in $W-K+1$ positions along a row of width $W$; padding adds extra room, stride skips positions.

Slide a small **kernel/filter** over an image; at each position take the dot product of the kernel with the patch underneath:

$$(I * K)[i,j] = \sum_{m}\sum_{n}I[i+m,\,j+n]\;K[m,n]$$

*Example (valid, no padding, no flip):* image $I = \begin{bmatrix}1&2&0\\0&1&3\\4&0&1\end{bmatrix}$, kernel $K=\begin{bmatrix}1&0\\0&-1\end{bmatrix}$ → $\begin{bmatrix}0&-1\\0&0\end{bmatrix}$ (e.g. top-left: $1\cdot1 + 2\cdot0 + 0\cdot0 + 1\cdot(-1) = 0$).

**Classic hand-designed kernels:**
| Kernel | Effect |
|---|---|
| $\tfrac19\begin{bmatrix}1&1&1\\1&1&1\\1&1&1\end{bmatrix}$ | blur (average) |
| $\begin{bmatrix}-1&0&1\\-2&0&2\\-1&0&1\end{bmatrix}$ (Sobel) | vertical edge detector ≈ horizontal derivative |
| $\begin{bmatrix}0&-1&0\\-1&5&-1\\0&-1&0\end{bmatrix}$ | sharpen |

Edge detection is differentiation — calculus meets convolution! In a CNN **the kernel values are *learned* weights**, so the network invents its own edge/texture/shape detectors; deeper layers combine them into eyes, faces, cars.

**Key ideas:**
- **Weight sharing:** same kernel everywhere ⇒ few parameters; **translation equivariance** (cat in any corner is detected).
- **Output size:** $\;O = \left\lfloor\dfrac{W - K + 2P}{S}\right\rfloor + 1$ ($W$ input size, $K$ kernel, $P$ padding, $S$ stride). Example: $W=32,K=3,P=1,S=1\to32$ ("same"); $W=224,K=7,P=3,S=2\to112$.
- **Parameters** of a conv layer: $K\times K\times C_{in}\times C_{out} + C_{out}$ (e.g. $3\times3\times64\times128+128 = 73{,}856$).
- **Pooling:** max/average over small windows to downsample.
- **1-D convolutions** are used for audio, time series, text (TCN, WaveNet); **depthwise-separable** & **dilated** convolutions for efficiency/long reach.
- **Transposed convolution** upsamples (U-Net, GAN generators, diffusion UNets).

### 9.4 Fourier analysis — time ↔ frequency

> **🧠 Why does Fourier analysis exist? (plain words)**
> **A prism splits white light into its pure colours. A Fourier transform splits a signal into its pure tones.** Press a piano chord: the sound wave is a messy squiggle, yet your ear hears three separate notes. Fourier is the maths that does what your ear does — it tells you *which frequencies are present and how strongly*.
> **Why sines and cosines?** They are the only wave shapes that pass through any linear time-invariant system unchanged in *shape* — they just come out scaled and shifted. So you can analyse a complicated signal by (1) splitting it into pure tones, (2) seeing what the system does to each tone (a simple multiplication), (3) adding them back. Heavy calculus becomes simple arithmetic.
> **Why "multiply by $e^{-j\omega t}$ and integrate" extracts a frequency:** it's a **similarity test** (a dot product, §4.3) between the signal and a pure tone of frequency $\omega$. If the signal contains that tone, the product keeps the same sign and the integral grows large; if not, positive and negative parts cancel and the integral is near zero (the orthogonality of §7.3).
> **Why Nyquist ($f_s>2f_{max}$):** you need at least two snapshots per wave cycle to know it's a wave. Film cameras sample at ~24 frames/s, so a fast-spinning wagon wheel appears to rotate *backwards* — that illusion is **aliasing**.
> **Why the FFT:** the plain DFT redoes the same sub-calculations over and over; the FFT reuses them (divide-and-conquer), dropping the cost from $N^2$ to $N\log N$ — what makes real-time audio and spectrograms possible.

**Fourier series** (periodic signals): any periodic function = sum of harmonics

$$x(t) = a_0 + \sum_{n=1}^{\infty}\bigl[a_n\cos(n\omega_0t) + b_n\sin(n\omega_0t)\bigr] = \sum_{n=-\infty}^{\infty}c_ne^{jn\omega_0t}$$

Square wave $=\frac4\pi\bigl(\sin\omega_0t + \tfrac13\sin3\omega_0t + \tfrac15\sin5\omega_0t+\cdots\bigr)$. It works because sines/cosines of different frequencies are **orthogonal** (§7.3).

**Fourier transform** (non-periodic signals):

$$X(\omega) = \int_{-\infty}^{\infty}x(t)\,e^{-j\omega t}\,dt,\qquad x(t) = \frac1{2\pi}\int_{-\infty}^{\infty}X(\omega)e^{j\omega t}d\omega$$

$X(\omega)$ says *how much of frequency $\omega$ the signal contains* (magnitude = strength, angle = phase). Interpretation: take the dot product of the signal with $\cos$ and $\sin$ of each frequency — "similarity with a pure tone", i.e. cosine similarity again!

**Discrete Fourier Transform (DFT) & FFT:**

$$X[k] = \sum_{n=0}^{N-1}x[n]\,e^{-j2\pi kn/N},\qquad k=0,\dots,N-1$$

The **FFT** computes it in $O(N\log N)$ instead of $O(N^2)$.
*Example:* $x=[1,0,-1,0]$ (a cosine at 1 cycle per 4 samples) ⇒ $X = [0,\,2,\,0,\,2]$: energy only in bins 1 and 3 (the positive/negative frequency pair). ✓ (`numpy.fft.fft`)

**Properties:** linearity, time shift ⇒ phase shift, **differentiation ⇒ multiply by $j\omega$**, convolution ⇒ multiplication, Parseval (energy is the same in both domains).

**Sampling theorem (Nyquist):** to capture frequency $f_{max}$ you must sample at $f_s > 2f_{max}$, otherwise **aliasing**. CD audio: 44.1 kHz for 20 kHz hearing. Speech models: 16 kHz.

**STFT / spectrogram:** chop the signal into short overlapping windows, FFT each, stack → image with time on x-axis, frequency on y. **Mel-spectrogram** (frequencies warped to human hearing) is the input of Whisper, wav2vec, speech/music models.

**Where AI uses Fourier:** speech recognition & TTS, music generation, radar/ECG/vibration analysis, **FFT-based fast convolution**, spectral normalisation, Fourier features for coordinate networks / NeRF ($\sin,\cos$ of positions), FNet (replace attention by FFT), Fourier Neural Operators for PDEs, positional encodings (§2.10).

### 9.5 Laplace transform — your old friend from circuit analysis

> **🧠 Why does the Laplace transform exist? (plain words)**
> **Problem:** engineers had to solve differential equations for circuits and machines (derivatives and integrals everywhere) — painful.
> **Trick:** pick a "language" in which calculus becomes **algebra**. Exponentials $e^{st}$ have a magical property: differentiating them just multiplies by $s$ ($\frac{d}{dt}e^{st}=s\,e^{st}$). So in the "$s$-world", **differentiate = multiply by $s$** and **integrate = divide by $s$**. A differential equation turns into an ordinary algebra equation; solve it, then translate back with the table.
> **Why $e^{-st}$ with a complex $s=\sigma+j\omega$ (and not just Fourier's $j\omega$)?** Fourier needs signals that eventually settle; a growing signal like $e^{2t}$ never settles, so its integral blows up. The extra factor $e^{-\sigma t}$ acts as a **damping brake** that tames growing signals so the integral converges. Think of $s$ as a 2-D dial: $\sigma$ = how fast things grow/decay, $\omega$ = how fast they oscillate. It also neatly includes **initial conditions** (the $-f(0)$ term).
> **Why convolution becomes multiplication:** the transform of an "echo-sum" is the product of transforms — so chained systems in a block diagram simply multiply their transfer functions.
> **Why the transform table is useful:** you rarely do the integral yourself — you recognise patterns ($\frac1{s+a}\leftrightarrow e^{-at}$), like using a dictionary.

$$F(s) = \mathcal L\{f(t)\} = \int_{0}^{\infty}f(t)\,e^{-st}\,dt,\qquad s=\sigma+j\omega\ \text{(complex)}$$

Fourier is the special case $s=j\omega$ (vertical axis). The extra $e^{-\sigma t}$ lets Laplace handle growing signals and **initial conditions**.

**Why we use it:** it converts **differentiation → multiplication by $s$** and **convolution → multiplication**, so differential equations become algebra.

| $f(t)$ ($t\ge0$) | $F(s)$ |
|---|---|
| $\delta(t)$ | $1$ |
| $u(t)$ (unit step) | $\dfrac1s$ |
| $t$ | $\dfrac1{s^2}$ |
| $e^{-at}$ | $\dfrac1{s+a}$ |
| $t\,e^{-at}$ | $\dfrac1{(s+a)^2}$ |
| $\sin\omega t$ | $\dfrac{\omega}{s^2+\omega^2}$ |
| $\cos\omega t$ | $\dfrac{s}{s^2+\omega^2}$ |
| $e^{-at}\sin\omega t$ | $\dfrac{\omega}{(s+a)^2+\omega^2}$ |

| Property | Rule |
|---|---|
| Linearity | $af+bg\to aF+bG$ |
| Derivative | $f'(t)\to sF(s) - f(0)$ |
| 2nd derivative | $f''(t)\to s^2F(s) - sf(0) - f'(0)$ |
| Integral | $\int_0^tf\to F(s)/s$ |
| Time shift | $f(t-T)u(t-T)\to e^{-sT}F(s)$ |
| Frequency shift | $e^{-at}f(t)\to F(s+a)$ |
| Convolution | $f*g\to F(s)G(s)$ |
| Final value | $\lim_{t\to\infty}f(t) = \lim_{s\to0}sF(s)$ |

**Solving an ODE with Laplace — 4 steps:** (1) transform the equation, (2) solve algebraically for $Y(s)$, (3) partial-fraction expand, (4) inverse-transform with the table.

*Example:* $\dfrac{dy}{dt} + 2y = 1$ (step input), $y(0)=0$.
1. $sY + 2Y = \dfrac1s$
2. $Y(s) = \dfrac{1}{s(s+2)}$
3. $=\dfrac12\left(\dfrac1s - \dfrac1{s+2}\right)$
4. $y(t) = \dfrac12\bigl(1 - e^{-2t}\bigr)$ — rises exponentially to $0.5$ with time constant $\tau = 1/2$. (Same shape as an RC charging curve.)

### 9.6 Transfer function, poles & zeros, stability

> **🧠 Why poles? (plain words — tapping a wine glass)**
> Tap a wine glass: it *rings* at a particular pitch for a particular time, then fades. That ringing behaviour is the glass's **natural response**, and it is determined by the system itself, not by how you tapped it. **Poles are the mathematical description of that natural ringing:**
> - the **imaginary part** of a pole = the pitch (oscillation frequency);
> - the **real part** = how fast the ringing dies (negative) or grows (positive).
>
> **Why left half-plane = stable:** a pole at $s=-a$ gives a response $e^{-at}$, which decays. A pole at $s=+a$ gives $e^{+at}$, which explodes. So "all poles on the left" = "every natural response dies out" = stable.
> **Why the transfer function $H(s)$ is handy:** it is the system's fingerprint in one fraction. Multiply by the input's transform to get the output's transform — no differential equation needed. Zeros are frequencies the system blocks; poles are frequencies it "resonates" at.
> **Link to AI:** the same stability test applies to the eigenvalues of an RNN or state-space model's matrix.

$$H(s) = \frac{Y(s)}{X(s)} = \mathcal L\{h(t)\}$$

- **Poles:** roots of the denominator; **zeros:** roots of the numerator.
- Pole location in the $s$-plane decides behaviour:
  - Left half-plane ($\text{Re}\,s<0$) → decaying → **stable**.
  - Right half-plane → growing → **unstable**.
  - Imaginary-axis → sustained oscillation (marginal).
  - Imaginary part of the pole = oscillation frequency; real part = decay rate.
- *Example:* RC low-pass $H(s) = \dfrac1{RCs+1}$ has a pole at $s=-1/RC$ (stable), cutoff $\omega_c = 1/RC$.
- $H(j\omega)$ gives the **frequency response** (Bode plot: magnitude and phase vs frequency).
- Eigenvalues of the state matrix $A$ in $\dot{\mathbf x} = A\mathbf x$ are exactly the poles (§5.9).

**Filters:** low-pass (keeps slow changes, smooths), high-pass (keeps fast changes/edges), band-pass, notch.
CNN blur ≈ low-pass; CNN edge detector ≈ high-pass.

### 9.7 Z-transform (discrete-time Laplace)

> **🧠 Why does this exist? (plain words)**
> Computers don't see continuous time; they see **ticks** (samples). The Z-transform is Laplace for data that arrives tick by tick. In it, **$z^{-1}$ means "one tick ago"** (a delay), so a rule like "today's output = $a\times$ yesterday's output + today's input" becomes a neat fraction. Stability changes from "poles in the left half-plane" to "poles **inside the unit circle**" (i.e. $|a|<1$, so the old value shrinks each tick instead of growing). Running averages in optimisers (momentum, Adam) are exactly this one-tick-memory filter.

$$X(z) = \sum_{n=-\infty}^{\infty}x[n]z^{-n},\qquad z = e^{sT}$$

- A delay by one sample is multiplication by $z^{-1}$.
- Difference equation $y[n] = a\,y[n-1] + x[n]$ ⇒ $H(z) = \dfrac{1}{1 - az^{-1}}$, **stable if the pole $|a|<1$ (inside the unit circle)**.
- That very recurrence is an RNN with scalar state and an **exponential moving average**: $m_t = \beta m_{t-1} + (1-\beta)g_t$ (momentum/Adam) — a one-pole low-pass IIR filter!
- FIR filter ⇔ convolution with a finite kernel (CNN); IIR filter ⇔ recurrence (RNN).

### 9.8 State-space models — how modern signal theory is back in LLMs

> **🧠 Why does this exist? (plain words)**
> A **state** $\mathbf h$ is a *notebook of everything the system remembers about the past*. At each step: (1) the notebook is updated — old notes fade according to $A$ and the new input is written in via $B$; (2) the answer is read from the notebook via $C$. This compact "memory + update rule" lets control engineers handle multi-input, multi-output systems that single transfer functions struggle with.
> **Why it is back in AI:** Transformers compare every word with every other word, so cost grows with the *square* of the text length. A state-space model carries a fixed-size notebook along, so cost grows **linearly** — long documents, audio and DNA become affordable. It can be computed as a step-by-step recurrence (cheap when generating) or unrolled into one big convolution (fast when training in parallel). Mamba additionally lets the model decide *what to write in and what to forget* depending on the input.

Control engineers' standard form:

$$\dot{\mathbf h}(t) = A\mathbf h(t) + B\,x(t),\qquad y(t) = C\mathbf h(t) + D\,x(t)$$

Discretise with step $\Delta$ (zero-order hold): $\bar A = e^{\Delta A}$, $\bar B = (\Delta A)^{-1}(e^{\Delta A}-I)\Delta B$, giving

$$\mathbf h_t = \bar A\mathbf h_{t-1} + \bar Bx_t,\qquad y_t = C\mathbf h_t$$

- Run as a **recurrence** (cheap inference, constant memory) **or** unroll into a **long convolution** with kernel $K = (C\bar B,\ C\bar A\bar B,\ C\bar A^2\bar B,\dots)$ computed via FFT (fast parallel training). Convolution ⇔ recurrence — the central trick of **S4**.
- **Mamba** makes $\Delta, B, C$ depend on the input (*selective* SSM), so the model can choose what to remember; trained with a hardware-efficient parallel scan.
- Stability requires eigenvalues of $A$ in the left half-plane — the same pole criterion as above.

### 9.9 Summary: signals ↔ AI

| Signals concept | AI incarnation |
|---|---|
| Convolution / FIR filter | CNN layers, 1-D conv, TCN, WaveNet |
| Correlation | template matching, attention-like similarity |
| Fourier / FFT | spectrograms, fast convolution, FNet, Fourier features |
| Laplace / poles | stability of recurrent & state-space models, control/RL |
| IIR / recurrence | RNN, LSTM, EMA in optimisers |
| Sampling theory | audio/vision resolution, aliasing in downsampling |
| Filters | image blur/edge, denoising, smoothing |

---

## 10. Probability & Statistics

AI is about **uncertainty**: models output probabilities, are trained on noisy data, and are judged statistically.

### 10.1 Basics

- **Experiment / sample space $\Omega$ / event $A$ / probability $P(A)\in[0,1]$.**
- Axioms: $P(A)\ge0$; $P(\Omega)=1$; for mutually exclusive events $P(A\cup B) = P(A)+P(B)$.
- Complement $P(\bar A) = 1-P(A)$. General union: $P(A\cup B) = P(A)+P(B)-P(A\cap B)$.
- **Counting:** permutations $n!$; combinations $\binom nk = \dfrac{n!}{k!(n-k)!}$.

### 10.2 Conditional probability, independence, Bayes' theorem

> **🧠 Why does Bayes' theorem exist? (plain words — "update your belief")**
> Probability starts as a *belief*. When new evidence arrives, a rational person **updates** the belief. Bayes' theorem says exactly how.
> **Use plain counts, not formulas.** Take 10,000 people: 1% are sick → **100 sick, 9,900 healthy**. The test catches 90% of sick people → **90** sick people test positive. It wrongly flags 5% of healthy people → $0.05\times9{,}900=$ **495** healthy people test positive. Among all **585** positives only 90 are really sick: $90/585=15.4\%$. That's the same answer as the formula, but now it makes sense: *there are so many healthy people that even a small false-alarm rate produces more false alarms than true cases.*
> **Why conditional probability $P(A|B)$ is a ratio:** once you know $B$ happened, the *universe shrinks* to just the $B$ cases, and you ask what fraction of them also have $A$.
> **Why AI cares:** a model's output is "probability of the answer given the input". Spam filters, medical models, and Kalman filters (GPS tracking) are all repeated belief-updating.

$$P(A\mid B) = \frac{P(A\cap B)}{P(B)},\qquad A,B\ \text{independent}\iff P(A\cap B)=P(A)P(B)$$

$$\boxed{P(A\mid B) = \frac{P(B\mid A)\,P(A)}{P(B)}}\qquad\text{(Bayes)}$$

Names: $P(A)$ = **prior**, $P(B\mid A)$ = **likelihood**, $P(A\mid B)$ = **posterior**, $P(B)$ = evidence $=\sum_A P(B\mid A)P(A)$ (law of total probability).

*Worked example — medical test:* disease prevalence 1%; test detects 90% of sick people (sensitivity); false-positive rate 5%.
$$P(\text{sick}\mid +) = \frac{0.9\times0.01}{0.9\times0.01 + 0.05\times0.99} = \frac{0.009}{0.0585} \approx 0.154$$
Only **15.4%**, despite the "90% accurate" test! (Rare events + imperfect tests.) Bayes underlies Naïve Bayes spam filters, Bayesian inference, Kalman filters, and the MAP view of regularisation.

### 10.3 Random variables & distributions

> **🧠 Why these definitions? (plain words)**
> - **Expected value** = the **long-run average**: roll a die a million times and the average approaches 3.5. Each outcome is weighted by how often it occurs (it is the "centre of mass" of the probabilities).
> - **Variance** = the average *squared* distance from the mean — a measure of **spread**. *Why squared and not just the distance?* (1) Plain distances above and below the mean cancel to zero; squaring makes everything positive. (2) It punishes big deviations more than small ones. (3) It is smooth and easy to differentiate (the absolute value has a sharp corner). (4) For independent quantities variances simply **add** — it's Pythagoras for randomness.
> - **Standard deviation** = square root of variance, so it's back in the *same units* as the data (metres, not metres²).
> - **Covariance / correlation:** do two things move together? Correlation is just cosine similarity of the mean-centred data, scaled to $[-1,1]$.

- **Discrete** r.v. → PMF $P(X=x)$. **Continuous** r.v. → PDF $p(x)$ (area under it = probability). CDF $F(x) = P(X\le x)$.
- **Expected value:** $\mathbb E[X] = \sum xP(x)$ or $\int x\,p(x)dx$. Linear: $\mathbb E[aX+bY] = a\mathbb E[X]+b\mathbb E[Y]$.
- **Variance:** $\operatorname{Var}(X) = \mathbb E[(X-\mu)^2] = \mathbb E[X^2]-\mu^2$; **standard deviation** $\sigma=\sqrt{\operatorname{Var}}$.
  *Example:* data $\{2,4,4,4,5,5,7,9\}$: $\mu=5$, $\operatorname{Var}=4$, $\sigma=2$. (Sample variance divides by $n-1$.)
- **Covariance** $\operatorname{Cov}(X,Y)=\mathbb E[(X-\mu_X)(Y-\mu_Y)]$; **correlation** $\rho = \dfrac{\operatorname{Cov}(X,Y)}{\sigma_X\sigma_Y}\in[-1,1]$ — note: this is literally the *cosine similarity of the mean-centred data*.
- Useful: $\operatorname{Var}(aX+b) = a^2\operatorname{Var}(X)$; for independent $X,Y$: $\operatorname{Var}(X+Y)=\operatorname{Var}X+\operatorname{Var}Y$.

### 10.4 Important distributions

> **🧠 Why is the Gaussian (bell curve) everywhere? (plain words)**
> Picture a **bean machine** (Galton board): each bean bounces left or right at every peg. One bounce is random, but after many bounces the beans pile up in a **bell shape**. That is the **Central Limit Theorem**: *whenever many small, independent random effects add up, the total is bell-shaped* — regardless of the individual effects. Measurement errors, noise in a sensor, heights of people: all are sums of countless tiny causes, so they look Gaussian.
> **Why $e^{-x^2/2}$?** It is smooth, symmetric, falls off very fast, and is the *least-assuming* distribution you can pick when all you know is a mean and a spread. The $\frac1{\sqrt{2\pi}\sigma}$ is only a scaling so the total area is 1 (§7.3).
> **Other distributions in one line:** Bernoulli = one coin flip; Binomial = number of heads in $n$ flips; Categorical = a loaded die (an LLM's next-word probabilities); Poisson = number of rare events per hour (calls to a helpdesk); Uniform = "every outcome equally likely".

| Distribution | Formula | AI use |
|---|---|---|
| **Bernoulli**($p$) | $P(1)=p,\ P(0)=1-p$ | binary classification output |
| **Binomial**($n,p$) | $\binom nkp^k(1-p)^{n-k}$ | counting successes |
| **Categorical** | probabilities $p_1..p_K$, sum 1 | multi-class output (softmax), next-token distribution |
| **Poisson**($\lambda$) | $\dfrac{\lambda^ke^{-\lambda}}{k!}$ | event counts |
| **Uniform**$(a,b)$ | $\frac1{b-a}$ | random init, sampling |
| **Gaussian / Normal** $\mathcal N(\mu,\sigma^2)$ | $\dfrac1{\sqrt{2\pi}\sigma}e^{-\frac{(x-\mu)^2}{2\sigma^2}}$ | weight init, noise, VAE latent, diffusion |
| **Multivariate Gaussian** | $\propto\exp\!\left(-\tfrac12(\mathbf x-\boldsymbol\mu)^T\Sigma^{-1}(\mathbf x-\boldsymbol\mu)\right)$ | GMM, Kalman, Gaussian processes |
| **Exponential** | $\lambda e^{-\lambda x}$ | waiting times |

**Gaussian rule of thumb (68–95–99.7):** ±1σ holds 68.3% of data, ±2σ 95.4%, ±3σ 99.7%. The bell $e^{-x^2/2}$ is the function whose derivative we computed in §6.5.

**Central Limit Theorem:** the average of many independent random variables tends to a Gaussian regardless of the original distribution. **Law of Large Numbers:** sample mean → true mean. Together they justify mini-batch averaging and why the Gaussian is everywhere.

### 10.5 Maximum Likelihood Estimation (MLE) — where loss functions come from

> **🧠 Why does this exist? (plain words — the detective)**
> You see the data; you must guess which model settings produced it. Detective logic: *pick the settings under which the observed data would have been **least surprising***. That is maximum likelihood.
> **Why we take the log:** the probability of the whole dataset is a product of thousands of small numbers (it would underflow to 0). The log turns the product into a sum, and since log is increasing, the best settings don't change.
> **Where MSE comes from (the big reveal):** assume each measurement = truth + Gaussian noise. The Gaussian probability is $\propto e^{-(\text{error})^2/2\sigma^2}$; its negative log is $\propto(\text{error})^2$. So *maximising likelihood = minimising squared error*. MSE isn't arbitrary — it is the right loss **if noise is bell-shaped**.
> **Where cross-entropy comes from:** for yes/no or multi-class outputs the likelihood is the probability the model assigned to the true class; its negative log is $-\ln p$ — cross-entropy.
> **Where regularisation comes from:** add a prior belief that weights are probably small (Gaussian prior ⇒ L2 penalty; "most are exactly zero" Laplace prior ⇒ L1).

Choose parameters $\theta$ that make the observed data most probable:

$$\theta^* = \arg\max_\theta\prod_i p(y_i\mid x_i;\theta) = \arg\max_\theta\sum_i\ln p(y_i\mid x_i;\theta)\quad(\text{log turns product to sum})$$

Equivalent to **minimising the negative log-likelihood**:

- Assume Gaussian noise $y = f(x)+\varepsilon$ → NLL $\propto\sum(y_i - \hat y_i)^2$ ⇒ **MSE loss**.
- Assume Bernoulli/categorical output → NLL $=-\sum y\ln\hat y$ ⇒ **cross-entropy loss**.
- **MAP estimation** = MLE + prior: Gaussian prior on weights ⇒ **L2 regularisation (weight decay)**; Laplace prior ⇒ **L1**.

### 10.6 Statistics you will use daily

- Mean, median, variance, percentiles, histogram; **z-score** $z = \dfrac{x-\mu}{\sigma}$ (standardisation; basis of BatchNorm/LayerNorm).
- **Train / validation / test split**, cross-validation, confidence intervals, hypothesis tests (A/B testing).
- **Metrics:** accuracy; precision $=\frac{TP}{TP+FP}$; recall $=\frac{TP}{TP+FN}$; F1 $=\frac{2PR}{P+R}$; ROC-AUC; confusion matrix.
- **Sampling & Monte-Carlo:** approximate $\mathbb E[f(X)]\approx\frac1N\sum f(x_i)$ with random $x_i$ — how to evaluate integrals that cannot be solved analytically (SGD itself is a Monte-Carlo estimate of the full gradient).

---

## 11. Information Theory

### 11.1 Entropy — average surprise

> **🧠 Why does this exist? (plain words — Twenty Questions)**
> Entropy measures **how many yes/no questions, on average, you need to ask to learn the outcome.** A fair coin: 1 question (1 bit). A coin that always lands heads: 0 questions — no surprise. A fair 8-sided die: 3 questions (heads/tails-style halving: $\log_28=3$).
> **Why a logarithm?** Information from two *independent* events should **add** (learning two separate facts = both amounts of information), but their probabilities **multiply**. The only function that turns multiplication into addition is the log. And rare events are more informative (surprising), hence $-\log p$.
> **So entropy = the average surprise.** Maximum when everything is equally likely (you know nothing), minimum when the outcome is certain.

Surprise of an event: $-\log_2P(x)$ bits (rare ⇒ more surprising).

$$H(P) = -\sum_xP(x)\log P(x)$$

- Fair coin: $H = -2\cdot0.5\log_20.5 = 1$ bit (maximum uncertainty). Certain outcome: $H=0$.
- Uniform over $K$ classes: $H=\log K$ (the maximum).

### 11.2 Cross-entropy

> **🧠 Why does this exist? (plain words)**
> Suppose reality follows distribution $P$ but you *believe* it follows $Q$. Cross-entropy is **your average surprise when reality (P) keeps producing events and you judge them with your beliefs (Q)**. If your beliefs match reality, you are surprised only as much as is unavoidable (the entropy). If your beliefs are wrong, you are surprised **more**. For classification the truth is "this is a cat" (probability 1 for cat). Your surprise is then just $-\ln(\text{probability you gave to "cat"})$. Confident and right → almost no surprise; confident and wrong → huge surprise. Training = **teaching the model to be less surprised by reality**.

$$H(P,Q) = -\sum_xP(x)\ln Q(x)$$

$P$ = true distribution (one-hot label), $Q$ = model's predicted distribution. For one-hot $P$ this collapses to $-\ln Q(\text{correct class})$.

| Model's probability for the correct class | Loss $-\ln p$ |
|---|---|
| 0.99 | 0.010 |
| 0.90 | 0.105 |
| 0.50 | 0.693 |
| 0.10 | 2.303 |
| 0.01 | 4.605 |
| $\to0$ | $\to\infty$ |

Confident-and-wrong is punished brutally. For an LLM, *training = minimising the average $-\ln P(\text{next token})$*.

**Perplexity** $=e^{\text{cross-entropy}}$ ≈ "the effective number of equally likely choices the model is hesitating between". Perplexity 1 = perfect; perplexity 50 = like picking among ~50 words.

### 11.3 KL divergence — "distance" between distributions

> **🧠 Why does this exist? (plain words)**
> KL divergence $=$ cross-entropy $-$ entropy $=$ **the extra surprise you suffer purely because your beliefs ($Q$) differ from reality ($P$)** — the "price of being wrong". It is never negative and is zero only when you are exactly right. It's not symmetric (so not a true distance): being sure of something that is actually rare costs more than the reverse. Used wherever we want one distribution kept close to another (VAEs, RLHF "don't drift too far from the original model", distillation).

$$D_{KL}(P\|Q) = \sum_xP(x)\ln\frac{P(x)}{Q(x)} = H(P,Q) - H(P)\ \ge 0$$

Zero only if $P=Q$; not symmetric. *Example:* $P=(0.5,0.5)$, $Q=(0.9,0.1)$ ⇒ $D_{KL}=0.5\ln\frac{0.5}{0.9}+0.5\ln\frac{0.5}{0.1}=0.511$ nats.
Used in: VAEs (regulariser), RLHF/PPO (stay close to the reference model), knowledge distillation, and as the reason minimising cross-entropy = minimising KL to the data distribution.

**Mutual information** $I(X;Y)$ = how much knowing $X$ tells you about $Y$ (feature selection, contrastive learning/InfoNCE).

### 11.4 Softmax — turning scores into probabilities

> **🧠 Why is softmax built with $e^{z}$? (plain words)**
> A network ends with raw scores (**logits**) like $(2,\,1,\,0.1)$ — they can be negative and don't add up to 1. We need **probabilities: positive and summing to 1**. Recipe, step by step:
> 1. **Make everything positive** — apply $e^{z}$ (always $>0$, keeps the ordering: bigger score ⇒ bigger value, and amplifies the gap).
> 2. **Normalise** — divide each by the total so they sum to 1.
>
> *Why not just divide scores by their sum?* Negative scores would break it, and it wouldn't exaggerate the winner. *Why "soft"max?* A hard max would give 100% to the top score and 0% to the rest (not differentiable, no gradient to learn from); softmax is a smooth version: the leader gets the most probability but others keep a share.
> **Temperature $T$:** dividing scores by $T$ before softmax is like a thermostat. Low $T$ → the favourite dominates (focused, predictable). High $T$ → probabilities even out (creative, random). It comes from physics: the Boltzmann distribution, where hot particles spread over many energy levels and cold ones sit in the lowest.

$$\text{softmax}(\mathbf z)_i = \frac{e^{z_i}}{\sum_je^{z_j}}$$

*Example:* logits $\mathbf z=(2,\,1,\,0.1)$ ⇒ $e^z=(7.389,\,2.718,\,1.105)$, sum $=11.212$ ⇒ $p=(0.659,\ 0.242,\ 0.099)$.

- Outputs are positive and sum to 1 ⇒ valid probability distribution.
- Shifting all logits by a constant changes nothing ⇒ for numerical stability compute $e^{z_i - \max z}$.
- **Temperature** $T$: $\text{softmax}(\mathbf z/T)$. $T\to0$ ⇒ near argmax (deterministic); $T=1$ normal; $T\to\infty$ ⇒ uniform (random). This is the "temperature" slider in LLM sampling.
- Derivative (with cross-entropy): $p_i - y_i$ (§6.11).

---

## 12. Optimization

### 12.1 The problem

Find parameters $\theta^*=\arg\min_\theta J(\theta)$ where $J$ = average loss + regularisation. ML is *applied optimisation*.

### 12.2 Convexity

> **🧠 Why does this matter? (plain words)**
> A **convex** landscape is a smooth **bowl**: wherever you start, going downhill ends at *the* bottom. A **non-convex** landscape is a mountain range with many valleys: going downhill may land you in a small local dip, not the deepest valley. Linear/logistic regression are bowls (guaranteed answer); deep networks are mountain ranges — yet in practice gradient descent finds good-enough valleys.

A function is **convex** if the line segment between any two points on its graph lies above the graph (bowl shape; $f''\ge0$, Hessian positive semidefinite). Convex ⇒ every local minimum is the global minimum (linear regression, logistic regression, SVM). Deep networks are **non-convex** (many saddle points and flat regions) yet gradient methods work remarkably well.

### 12.3 Gradient descent variants

| Variant | Gradient computed on | Notes |
|---|---|---|
| Batch GD | whole dataset | exact but slow |
| **Stochastic GD (SGD)** | 1 sample | noisy, cheap |
| **Mini-batch SGD** | 32–4096 samples | the standard: good GPU use + helpful noise |

An **epoch** = one pass over the data; **iteration** = one weight update.

### 12.4 Momentum, RMSProp, Adam

> **🧠 Why were these invented? (plain words)**
> Plain gradient descent has two annoying habits: it **zig-zags** across narrow valleys and it uses **one step size for every weight**.
> - **Momentum — a heavy ball rolling downhill.** A ball doesn't change direction every time the ground wiggles; it builds speed along a consistent slope and averages out the side-to-side jitters. The velocity $\mathbf v$ is a running average of past gradients (a low-pass filter, §9.7), so steady directions accelerate and zig-zags cancel.
> - **RMSProp — a custom stride for each weight.** A weight with huge, noisy gradients should take careful small steps; a weight with tiny gradients can afford bigger steps. So divide each step by the recent typical size (RMS) of that weight's gradient.
> - **Adam = momentum + RMSProp together.** The $\hat m,\hat v$ "hats" are a **bias correction**: both averages start at zero, so early on they under-estimate the truth; dividing by $1-\beta^t$ fixes this.
> - **Warm-up & decay schedules:** start with small steps while estimates are unreliable, then shrink the step later to settle gently into the valley (like parking a car: fast on the highway, slow at the end).
> - **Gradient clipping:** if the slope is absurdly steep, cap the step so one bad batch can't fling the weights away.

**Momentum** (heavy-ball physics, a low-pass filter on gradients):

$$\mathbf v\leftarrow\beta\mathbf v + \nabla L,\qquad \mathbf w\leftarrow\mathbf w - \eta\mathbf v$$

**RMSProp:** divide each weight's step by a running RMS of its recent gradients (adaptive step per parameter).

**Adam** (default for transformers; AdamW adds decoupled weight decay):

$$m_t = \beta_1m_{t-1} + (1-\beta_1)g_t,\qquad v_t = \beta_2v_{t-1} + (1-\beta_2)g_t^2$$
$$\hat m_t = \frac{m_t}{1-\beta_1^t},\quad \hat v_t=\frac{v_t}{1-\beta_2^t},\qquad w_t = w_{t-1} - \eta\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}$$

Defaults: $\beta_1=0.9,\ \beta_2=0.999,\ \epsilon=10^{-8}$. Note both $m$ and $v$ are *exponential moving averages* — one-pole IIR low-pass filters (§9.7).

**Learning-rate schedules:** warm-up, step decay, cosine decay, one-cycle. **Gradient clipping:** rescale if $\|\mathbf g\|$ too big (taming explosions).

### 12.5 Second-order and other methods

Newton: $\mathbf w\leftarrow\mathbf w - H^{-1}\nabla L$ (fast convergence near a minimum, but $H$ costs $O(n^2)$ memory). Approximations: L-BFGS, K-FAC, Shampoo. Derivative-free: evolutionary strategies, Bayesian optimisation (hyper-parameters).

### 12.6 Constrained optimisation — Lagrange multipliers

> **🧠 Why does this exist? (plain words — the hiking trail)**
> You want the **lowest point**, but you must stay **on a given trail** (the constraint). On the trail, you've reached the lowest point when the trail runs **parallel to the contour lines** — if it crossed a contour you could slide a bit further along the trail and go lower. Contour lines are perpendicular to the gradient of $f$, and the trail is perpendicular to the gradient of $g$; "trail parallel to contour" means *the two gradients point the same way*: $\nabla f=-\lambda\nabla g$. The multiplier $\lambda$ is just the proportionality constant — and it also tells you the "price" of the constraint (how much better you could do if the rules were relaxed a little).

Minimise $f(\mathbf x)$ subject to $g(\mathbf x)=0$: form $\mathcal L = f + \lambda g$ and set all $\partial\mathcal L/\partial x_i = 0,\ \partial\mathcal L/\partial\lambda=0$. At the optimum $\nabla f\parallel\nabla g$. Used in SVM derivation, PCA derivation (maximise variance subject to $\|\mathbf w\|=1$ ⇒ eigenvalue problem!), maximum-entropy, and constrained RL.

### 12.7 Over-fitting, bias–variance and regularisation

> **🧠 Why does this exist? (plain words)**
> **Over-fitting = a student who memorises last year's exam answers** instead of understanding the subject: perfect on the practice paper, hopeless on a new one. A model with too much freedom memorises the noise in the training data.
> - **Bias–variance:** a too-simple model is consistently wrong in the same way (*bias*); a too-flexible model changes wildly with each new sample (*variance*). The goal is the sweet spot between them.
> - **Regularisation = a penalty for complexity (Occam's razor: prefer the simpler explanation).**
>   - **L2 / weight decay** adds $\lambda\sum w^2$ — large weights make a model wiggle wildly (steep slopes), so keeping them small keeps the curve smooth. Each step also nudges every weight slightly toward 0 (hence "decay").
>   - **L1** adds $\lambda\sum|w|$ — its "diamond" shape has pointy corners on the axes, so the optimum often lands exactly on an axis, making many weights **exactly zero** (automatic feature selection).
> - **Dropout** randomly switches neurons off during training so no single neuron can be relied upon. **Early stopping** simply stops training when validation error starts rising. **Data augmentation** gives the student more varied practice problems.

- **Under-fit** (high bias): model too simple. **Over-fit** (high variance): memorises noise.
- $\text{Error} = \text{Bias}^2 + \text{Variance} + \text{Irreducible noise}$.
- **L2 (ridge / weight decay):** $J = L + \lambda\sum w_i^2$ ⇒ gradient gets $+2\lambda w$ ⇒ each step shrinks weights ($w\leftarrow w(1-2\eta\lambda)-\dots$), prefers small smooth weights.
- **L1 (lasso):** $J = L+\lambda\sum|w_i|$ ⇒ drives many weights exactly to zero (sparsity/feature selection).
- **Dropout**, **early stopping**, **data augmentation**, **more data**, **batch/layer normalisation** (z-score of activations).

### 12.8 Initialisation

> **🧠 Why does the starting point matter? (plain words)**
> If every layer slightly *amplifies* the signal (say ×2), after 50 layers it is $2^{50}\approx10^{15}$ times bigger — it blows up. If every layer slightly shrinks it (×0.5), it fades to nothing. Initialisation picks starting weights whose **variance keeps the signal roughly the same size from layer to layer** (using the variance rules of §10.3: adding $n$ independent terms multiplies variance by $n$, so scale each weight's variance by $\frac1n$ or $\frac2n$). Also, starting weights must be **random and different**; if all were identical, all neurons would learn the same thing forever.

Choose initial weights with variance $\sim\frac{2}{n_{in}}$ (He, for ReLU) or $\frac{2}{n_{in}+n_{out}}$ (Xavier, for tanh/sigmoid) so signals and gradients neither vanish nor explode — direct consequence of the variance rules in §10.3.

---

## 13. AI Building Blocks

### 13.1 One neuron

$$z = \mathbf w\cdot\mathbf x + b = \sum_iw_ix_i + b,\qquad a = \phi(z)$$

A layer = many neurons = a matrix multiply (§5.3). A deep network = composition of layers.

### 13.2 Activation functions

> **🧠 Why each one exists? (plain words)**
> An activation is a **gate** deciding how much of a neuron's signal to let through — and (crucially) it adds the *bend* that makes depth useful (§1.11).
> - **Sigmoid:** a smooth switch from 0 to 1 — "how likely?". Natural for yes/no probabilities; weak for deep hidden layers because it saturates (flat ends ⇒ vanishing gradient).
> - **Tanh:** the same S-shape but centred on 0 (from −1 to +1), so signals can be positive or negative.
> - **ReLU = max(0, z):** "if the evidence is negative, stay silent; otherwise pass it on unchanged." Dirt-cheap, doesn't saturate for positive values — that's why deep nets became trainable.
> - **Leaky ReLU:** lets a *trickle* through when negative so a neuron can't die permanently.
> - **GELU / SiLU:** smooth versions of ReLU: instead of a hard cut-off at 0, the signal is multiplied by "how likely is this value to be significant" ($z\cdot\Phi(z)$ or $z\cdot\sigma(z)$). The smooth curve gives nicer gradients, which large Transformers like.

| Name | Formula | Range | Derivative | Notes |
|---|---|---|---|---|
| **Sigmoid** | $\dfrac1{1+e^{-z}}$ | (0,1) | $\sigma(1-\sigma)$ | probabilities; vanishing gradient |
| **Tanh** | $\dfrac{e^z-e^{-z}}{e^z+e^{-z}}$ | (−1,1) | $1-\tanh^2$ | zero-centred; RNN/LSTM |
| **ReLU** | $\max(0,z)$ | $[0,\infty)$ | 0 or 1 | fast, default in CNNs |
| **Leaky ReLU** | $\max(\alpha z,z)$, $\alpha\approx0.01$ | $\mathbb R$ | $\alpha$ or 1 | avoids dead neurons |
| **GELU** | $z\,\Phi(z)\approx 0.5z\bigl(1+\tanh[\sqrt{2/\pi}(z+0.044715z^3)]\bigr)$ | $\approx[-0.17,\infty)$ | smooth | BERT, GPT, ViT |
| **SiLU / Swish** | $z\,\sigma(z)$ | $\approx[-0.28,\infty)$ | smooth | EfficientNet; LLaMA's SwiGLU |
| **Softmax** | $\dfrac{e^{z_i}}{\sum e^{z_j}}$ | simplex | $p_i(\delta_{ij}-p_j)$ | multi-class output |

($\Phi$ = standard-normal CDF, an integral of the Gaussian — §7.5.) GELU values: $\text{GELU}(-1) = -0.159$, $\text{GELU}(0)=0$, $\text{GELU}(1)=0.841$, $\text{GELU}(2)=1.954$ — like ReLU but smoothly curved near 0.

### 13.3 Loss functions

> **🧠 Why these shapes? (plain words)**
> A loss is a **report card**: one number saying how badly the model did, which training tries to reduce.
> - **MSE (squared error):** squaring makes every error positive, punishes big misses much more than small ones (error 10 costs 100; error 1 costs 1), and gives a smooth bowl whose slope is simply proportional to the error — easy to descend. It is the right choice if noise is bell-shaped (§10.5). Downside: a single wild outlier dominates ⇒ MAE or Huber when data has outliers.
> - **Cross-entropy:** for classification; "−ln(probability given to the right answer)". Being confidently wrong is punished brutally; being right costs almost nothing.
> - **Binary cross-entropy:** the same, for two classes ($y\ln\hat y+(1-y)\ln(1-\hat y)$ picks the right term automatically).
> - **Hinge:** "I only care that the correct class wins by a safe margin; after that, no more reward."
> - **Contrastive / triplet:** "pull similar things together, push different things apart" (using cosine similarity).

| Task | Loss | Formula |
|---|---|---|
| Regression | **MSE** | $\frac1n\sum(y-\hat y)^2$ |
| Regression (robust) | MAE | $\frac1n\sum\lvert y-\hat y\rvert$ |
| Regression (hybrid) | Huber | quadratic for small errors, linear for large |
| Binary classification | **Binary cross-entropy** | $-[y\ln\hat y + (1-y)\ln(1-\hat y)]$ |
| Multi-class / LLM | **Categorical cross-entropy** | $-\sum_ky_k\ln\hat y_k$ |
| Distribution matching | KL divergence | §11.3 |
| Embeddings | contrastive / triplet / InfoNCE | based on cosine similarity |
| SVM | hinge | $\max(0,1-y\hat y)$ |

### 13.4 Attention — the Transformer's core formula

> **🧠 Why does attention look like this? (plain words — the library)**
> Imagine looking for books in a library:
> - **Query $Q$** = what you are looking for ("books about cooking").
> - **Key $K$** = the label on each book's spine.
> - **Value $V$** = the actual content of each book.
>
> **Step 1 — match:** compare your query with every label using a **dot product** ($QK^T$): high score = good match (§4.3).
> **Step 2 — decide how much attention each gets:** **softmax** turns the scores into percentages that add to 100% (§11.4).
> **Step 3 — read:** take a **weighted average of the contents** ($\times V$) — mostly the best-matching books, a little of the others.
>
> So a word "asks a question", every other word "advertises what it contains", and the word blends information from the most relevant ones — that's how "it" in *"The cat sat because **it** was tired"* learns to look at "cat".
> **Why divide by $\sqrt{d_k}$?** A dot product adds up $d_k$ products, so its typical size grows like $\sqrt{d_k}$ (variances add, §10.3). Huge scores push softmax to an almost "all-or-nothing" answer, where gradients vanish (flat tails). Dividing by $\sqrt{d_k}$ keeps the scores at a comfortable size so softmax stays smooth and learnable.

$$\text{Attention}(Q,K,V) = \text{softmax}\!\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$

Every piece is something you already know:
- $QK^T$: matrix of **dot products** (similarity) between every query and every key (§4.3, §5.3).
- $\div\sqrt{d_k}$: if entries have variance 1, a dot product of $d_k$ terms has variance $d_k$ (§10.3) — dividing by $\sqrt{d_k}$ restores variance 1 so softmax doesn't saturate (and gradients don't vanish).
- softmax: rows → probabilities (§11.4).
- $\times V$: weighted average of value vectors (matrix multiply again).
- Plus positional information from $\sin/\cos$ (§2.10).

### 13.5 Normalisation

> **🧠 Why does this exist? (plain words)**
> Each layer's output feeds the next layer. If those numbers drift to huge or tiny values, learning becomes unstable — like trying to read a graph whose scale keeps changing. Normalisation applies the **z-score** (subtract the mean, divide by the standard deviation): "re-centre at 0 and re-scale to spread 1" before passing on. The learnable $\gamma,\beta$ then let the network undo this if a different scale is actually better. It makes training faster and allows larger learning rates.

$$\hat x = \frac{x-\mu}{\sqrt{\sigma^2+\epsilon}},\qquad y = \gamma\hat x+\beta$$

BatchNorm computes $\mu,\sigma$ over the batch; LayerNorm over features (used in transformers); RMSNorm skips the mean.

### 13.6 Whole-model picture

```
input x ──► [linear Wx+b] ──► [activation] ──► … ──► logits z
                                                      │ softmax
                                                      ▼
                                           probabilities p ──► loss L(p, y)
                                                      ▲
 gradient ∇L (chain rule / backprop) ◄────────────────┘
 weights ← weights − η·∇L  (gradient descent / Adam)
```

---

## 14. Full Worked Example: One Neuron, Forward + Backward

Setup: input $x=2$, weight $w=0.5$, bias $b=0.1$, target $y=1$. Neuron: $z=wx+b$, $a=\sigma(z)$. Loss $L=(a-y)^2$. Learning rate $\eta=0.1$. *(All values verified by code.)*

**Forward pass**
1. $z = 0.5\times2 + 0.1 = 1.1$
2. $a = \sigma(1.1) = \dfrac{1}{1+e^{-1.1}} = 0.75026$
3. $L = (0.75026-1)^2 = 0.06237$

**Backward pass (chain rule):**
$$\frac{\partial L}{\partial w} = \underbrace{\frac{\partial L}{\partial a}}_{2(a-y)}\cdot\underbrace{\frac{\partial a}{\partial z}}_{a(1-a)}\cdot\underbrace{\frac{\partial z}{\partial w}}_{x}$$

1. $\dfrac{\partial L}{\partial a} = 2(0.75026-1) = -0.49948$
2. $\dfrac{\partial a}{\partial z} = 0.75026\times(1-0.75026) = 0.18737$
3. $\dfrac{\partial L}{\partial z} = -0.49948\times0.18737 = -0.09359$
4. $\dfrac{\partial L}{\partial w} = -0.09359\times x = -0.18717$
5. $\dfrac{\partial L}{\partial b} = -0.09359\times1 = -0.09359$

**Update:**
- $w \leftarrow 0.5 - 0.1\times(-0.18717) = 0.51872$
- $b \leftarrow 0.1 - 0.1\times(-0.09359) = 0.10936$

**Check:** new $z = 0.51872\times2+0.10936 = 1.14680$, new $a = 0.75892$, new $L = 0.05812$ — loss dropped from $0.06237$ to $0.05812$ ✓. Repeating this thousands of times on millions of weights *is* deep-learning training.

**Same idea in PyTorch (for reference):**
```python
import torch
w = torch.tensor(0.5, requires_grad=True); b = torch.tensor(0.1, requires_grad=True)
x, y = 2.0, 1.0
a = torch.sigmoid(w * x + b)
loss = (a - y) ** 2
loss.backward()          # chain rule, automatically
print(w.grad, b.grad)    # -0.1872, -0.0936
with torch.no_grad():
    w -= 0.1 * w.grad; b -= 0.1 * b.grad
```

---

## 15. Master Cheat Sheet

| Math concept | What you learned in college | How AI / ML uses it |
|---|---|---|
| **Algebra, $y=mx+c$** | straight lines, equations | neuron $wx+b$, linear regression |
| **Exp & log** | growth/decay, dB | softmax, sigmoid, cross-entropy, log-likelihood |
| **Summation Σ** | series | weighted sums, losses over batches |
| **Trigonometry** | triangles, AC waves | cosine similarity, positional encoding, RoPE, rotations |
| **sin²θ+cos²θ=1** | circle identity | keeps encodings bounded; rotation matrices stay length-preserving |
| **Complex numbers / Euler** | phasors | Fourier/Laplace, RoPE, eigenvalues |
| **Vectors, dot product** | force, work | embeddings, attention scores, neuron pre-activation |
| **Matrices** | simultaneous equations, transformations | every layer $Y=XW+b$, GPUs |
| **Eigen / SVD** | modes, vibration analysis | PCA, LoRA, stability, compression |
| **Derivative** | slope, velocity | sensitivity of loss to a weight |
| **Partial derivative / gradient** | multivariable calculus | direction of steepest ascent over all weights |
| **Chain rule** | derivative of nested functions | **backpropagation** |
| **Taylor series** | approximations | justifies gradient descent, activation approximations |
| **Integral** | area, work | probability, expectation, convolution, transforms |
| **ODE** | RC/RLC circuits, mechanics | Neural ODEs, ResNets, diffusion, state-space models |
| **Convolution** | LTI system output | CNNs, 1-D audio models, SSM kernels |
| **Fourier / FFT** | spectrum analysis | spectrograms, fast convolution, Fourier features |
| **Laplace / poles** | circuit & control analysis | stability of RNN/SSM, transfer-function view of filters |
| **Probability / Bayes** | reliability, noise | uncertainty, classification, Bayesian methods |
| **Gaussian, mean, variance** | measurement errors | init, noise, normalisation, MSE |
| **MLE** | curve fitting | derives MSE & cross-entropy |
| **Entropy / KL** | (new) | loss functions, VAEs, RLHF |
| **Optimisation** | maxima/minima, Lagrange | SGD, Adam, regularisation |

### Formula quick-reference

$$
\begin{aligned}
&\sin^2\theta+\cos^2\theta=1 &&\cos\theta=\tfrac{\mathbf a\cdot\mathbf b}{\|\mathbf a\|\|\mathbf b\|}\\
&e^{i\theta}=\cos\theta+i\sin\theta &&\tfrac{d}{dx}x^n=nx^{n-1}\\
&\tfrac{dy}{dx}=\tfrac{dy}{du}\tfrac{du}{dx} &&\mathbf w\leftarrow\mathbf w-\eta\nabla L\\
&\sigma'=\sigma(1-\sigma) &&\text{softmax}_i=\tfrac{e^{z_i}}{\sum_je^{z_j}}\\
&(f*g)(t)=\int f(\tau)g(t-\tau)d\tau &&\mathcal F\{f*g\}=FG\\
&\mathcal L\{f'\}=sF-f(0) &&P(A|B)=\tfrac{P(B|A)P(A)}{P(B)}\\
&H(P,Q)=-\sum P\ln Q &&\text{Attn}=\text{softmax}(QK^T/\sqrt{d_k})V
\end{aligned}
$$

---

## 16. Practice Problems (with answers)

Try each by hand first.

**Trigonometry**
1. Convert $135^\circ$ to radians. → $\dfrac{3\pi}4$.
2. $\sin\theta = 3/5$, $\theta$ acute. Find $\cos\theta,\tan\theta$. → $4/5,\ 3/4$.
3. Simplify $\sin^2\theta+\cos^2\theta+\tan^2\theta-\sec^2\theta$. → $1 + (\tan^2-\sec^2) = 1-1 = 0$.
4. If $\sin\theta=0.6$, find $\cos2\theta$. → $1-2(0.36)=0.28$.
5. Cosine similarity of $(1,0)$ and $(1,1)$; what angle? → $1/\sqrt2=0.707$, $45^\circ$.

**Algebra / exp / log**
6. Solve $x^2-5x+6=0$. → $x=2,3$.
7. Simplify $\ln(e^3)+\ln(1)-\ln(e)$. → $3+0-1=2$.
8. Cross-entropy loss if the model gives the correct class probability $0.25$. → $-\ln0.25=1.386$.
9. Softmax of $(0,0)$. → $(0.5,0.5)$.

**Calculus**
10. Differentiate $x^3e^{2x}$. → $3x^2e^{2x}+2x^3e^{2x}=x^2e^{2x}(3+2x)$.
11. Differentiate $\sigma(2x+1)$. → $2\sigma(2x+1)\bigl(1-\sigma(2x+1)\bigr)$.
12. Gradient of $f(x,y)=x^2+3xy+y^2$ at $(1,2)$. → $(2x+3y,\ 3x+2y)=(8,\,7)$.
13. One gradient-descent step on $f(w)=(w-3)^2$ from $w=0$, $\eta=0.25$. → grad $=-6$, $w=1.5$.
14. Find the minimum of $f(x)=x^2-4x+5$. → $x=2$, $f=1$.
15. $\displaystyle\int_0^\pi\sin x\,dx$. → $2$.

**Linear algebra**
16. $\begin{bmatrix}1&2\\0&1\end{bmatrix}\begin{bmatrix}3\\4\end{bmatrix}$. → $\begin{bmatrix}11\\4\end{bmatrix}$.
17. Eigenvalues of $\begin{bmatrix}4&1\\2&3\end{bmatrix}$. → $\lambda^2-7\lambda+10=0\Rightarrow\lambda=5,2$ (trace 7 ✓, det 10 ✓).
18. Shape of $XW$ if $X$ is $64\times784$ and $W$ is $784\times128$. → $64\times128$.

**Signals**
19. Convolve $[1,1,1]$ with $[1,2]$. → $[1,3,3,2]$.
20. Laplace transform of $e^{-3t}$; inverse of $\dfrac5{s+2}$. → $\dfrac1{s+3}$; $5e^{-2t}$.
21. Is $H(s)=\dfrac1{s^2+3s+2}$ stable? → poles $-1,-2$ both in left half-plane ⇒ stable.
22. A signal contains 50 Hz; minimum sampling rate? → $>100$ Hz.
23. Output size of a conv layer: input 28, kernel 5, padding 0, stride 1. → $24$.

**Probability**
24. $P(A)=0.3$, $P(B|A)=0.8$, $P(B|\bar A)=0.1$. Find $P(A|B)$. → $\dfrac{0.24}{0.24+0.07}=0.774$.
25. Mean/variance of $\{2,4,4,4,5,5,7,9\}$. → $5,\ 4$ ($\sigma=2$).

---

## 17. Suggested 4-Week Revision Plan & Resources

| Week | Focus | Sections | Daily time |
|---|---|---|---|
| **1** | Algebra, exp/log, trigonometry, complex numbers, vectors | 1–4 | 1 h |
| **2** | Linear algebra + differential calculus (do the gradient-descent & backprop examples by hand!) | 5, 6, 14 | 1–1.5 h |
| **3** | Integrals, ODEs, signals (convolution, Fourier, Laplace) | 7–9 | 1 h |
| **4** | Probability, information theory, optimisation, building blocks, practice problems | 10–13, 16 | 1–1.5 h |

**Hands-on tip:** after each section, spend 10 minutes in Python (`numpy`, `matplotlib`, `scipy.signal`, `torch`) reproducing one example — e.g. plot $\sin$ waves, run `np.convolve`, `np.fft.fft`, `np.linalg.eig`, and a 10-line gradient descent.

**Free resources**
- 3Blue1Brown: *Essence of Linear Algebra*, *Essence of Calculus*, *Neural Networks* (YouTube).
- Khan Academy: Trigonometry, Calculus, Linear Algebra, Statistics.
- MIT OCW: Gilbert Strang 18.06 (Linear Algebra); 18.S096 *Matrix Calculus for ML*; Oppenheim *Signals & Systems* 6.003.
- Book (free PDF): *Mathematics for Machine Learning* — Deisenroth, Faisal, Ong.
- Book: *Deep Learning* — Goodfellow, Bengio, Courville (Part I = the maths).
- Andrej Karpathy: *Neural Networks: Zero to Hero* (build backprop from scratch — "micrograd").
- StatQuest (Josh Starmer) for probability/statistics intuition.

---

## 18. Glossary

| Term | Meaning |
|---|---|
| **Activation function** | non-linear function applied to a neuron's output |
| **Backpropagation** | efficient computation of gradients by the chain rule, output → input |
| **Basis** | minimal set of vectors spanning a space |
| **Bias** | constant offset $b$ in $wx+b$ (also: systematic error in bias–variance) |
| **Convolution** | sliding weighted sum of two signals; LTI system output |
| **Cosine similarity** | cosine of the angle between two vectors |
| **Cross-entropy** | loss comparing true and predicted distributions |
| **Derivative** | instantaneous rate of change / slope |
| **Eigenvalue / eigenvector** | scale factor / direction preserved by a matrix |
| **Embedding** | vector representation of a word/image/item |
| **Epoch** | one full pass through the training set |
| **Gradient** | vector of partial derivatives; direction of steepest ascent |
| **Gradient descent** | iterative minimisation by stepping against the gradient |
| **Hessian** | matrix of second derivatives |
| **Jacobian** | matrix of first derivatives of a vector function |
| **Kernel / filter** | small weight grid used in convolution |
| **Laplace transform** | integral transform turning ODEs into algebra in the $s$-domain |
| **Learning rate** | step size $\eta$ in gradient descent |
| **Logit** | raw (pre-softmax) score |
| **Loss function** | scalar measuring model error |
| **LTI system** | linear, time-invariant system |
| **MLE** | choose parameters maximising data likelihood |
| **Norm** | measure of a vector's/matrix's size |
| **Overfitting** | model memorises training data and fails on new data |
| **PCA** | projection onto directions of greatest variance |
| **Pole / zero** | root of transfer-function denominator / numerator |
| **Regularisation** | penalty or technique preventing overfitting |
| **Softmax** | maps scores to a probability distribution |
| **SVD** | factorisation $A=U\Sigma V^T$ |
| **Tensor** | n-dimensional array of numbers |
| **Transfer function** | $H(s)=Y(s)/X(s)$ of an LTI system |
| **Vanishing / exploding gradient** | gradients shrinking to 0 / growing unbounded through many layers |
| **Weight** | learnable multiplier $w$ on an input |

---

*End of document. Tip: re-derive §6.6 (chain rule), §6.12 (gradient descent) and §14 (worked neuron) by hand once — if those three feel natural, you understand how neural networks learn.*
