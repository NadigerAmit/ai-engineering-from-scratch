# Softmax, Probability Fundamentals, and Applications in AI/ML

**Audience:** Software engineers learning AI and ML  
**Prerequisites:** Basic Python, vectors, dot products  
**Practical stack:** NumPy, SciPy, PyTorch

## 1. Learning objectives

By the end, you should understand probability, conditional probability, distributions, logits, Softmax, numerical stability, cross-entropy, gradients, Transformer attention, LLM token sampling, calibration, and the difference between multiclass and multilabel prediction.

### Roadmap

```mermaid
flowchart LR
    P1["Part I<br/>Probability<br/>(events, Bayes, distributions, entropy)"]
    P2["Part II<br/>Softmax basics<br/>(formula, stability, code)"]
    P3["Part III<br/>Learning<br/>(cross-entropy, gradients, sigmoid)"]
    P4["Part IV<br/>Transformers and LLMs<br/>(attention, sampling, temperature)"]
    P5["Part V<br/>Engineering<br/>(calibration, mistakes, practice)"]
    P1 --> P2 --> P3 --> P4 --> P5
```

Each part uses ideas from the one before it. If you already know probability, skim Part I and start closely at Part II.

The plots in this guide are computed from the numbers in the text and live in `softmax-guide-figures/`. To regenerate them, run `python3 softmax-guide-figures/src/build.py` from this folder (requires NumPy, SciPy and Matplotlib). Diagrams are Mermaid blocks that render on GitHub and in VS Code's Markdown preview.

### Notation used in this guide

| Symbol | Meaning |
|---|---|
| $z$, $z_i$ | Logit vector and its $i$-th entry (raw, unnormalized scores) |
| $p$, $p_i$ | Predicted probability vector and its $i$-th entry |
| $y$, $y_i$ | Target (true) distribution; one-hot when exactly one class is correct |
| $n$ | Number of classes (or tokens, or keys) |
| $T$ | Temperature, always $T>0$ |
| $L$ | Loss value for one example |
| $\log$ | Natural logarithm ($\ln$), so information is measured in nats |

---

# Part I: Probability from First Principles

## 2. What is probability?

Probability describes how likely an event is, under a particular model or set of assumptions. It ranges from 0 (impossible) to 1 (certain).

For equally likely outcomes:

$$P(A)=\frac{\text{number of outcomes favorable to }A}{\text{total number of possible outcomes}}$$

For a fair six-sided die:

$$P(\text{rolling 4})=\frac16\approx0.1667$$

The equally likely formula does **not** apply automatically to biased dice or unequal outcomes.

### Probability versus percentage

- Probability `0.7` means `70%`.
- Probability `0.02` means `2%`.
- Probabilities are not guarantees about individual outcomes.

## 3. Events and sample spaces

A **sample space** is the set of possible outcomes. An **event** is a subset of those outcomes.

For one die roll:

$$\Omega=\{1,2,3,4,5,6\}$$

Let $`A=\{2,4,6\}`$ mean “even number.” Then:

$$P(A)=\frac36=0.5$$

### Complement

The probability of *not A* is:

$$P(\neg A)=1-P(A)$$

If a classifier estimates $P(\text{spam})=0.8$ in a binary setting, it estimates $P(\text{not spam})=0.2$.

### Union and intersection

- $A\cup B$: A **or** B (or both).
- $A\cap B$: A **and** B.

$$P(A\cup B)=P(A)+P(B)-P(A\cap B)$$

For mutually exclusive events, $P(A\cap B)=0$.

## 4. Conditional probability

Conditional probability asks: **How likely is A given that B has occurred?**

$$\boxed{P(A\mid B)=\frac{P(A\cap B)}{P(B)}}\quad\text{when }P(B)>0$$

Example: Among 100 programmes, 40 are sports, and 10 of those sports programmes are live. Then:

$$P(\text{live}\mid\text{sports})=\frac{10}{40}=0.25$$

This differs from $P(\text{sports}\mid\text{live})$.

### Independence

A and B are independent if:

$$P(A\cap B)=P(A)P(B)$$

Equivalently, when defined, $P(A\mid B)=P(A)$.

## 5. Bayes' theorem

Bayes' theorem reverses a conditional probability:

$$\boxed{P(A\mid B)=\frac{P(B\mid A)P(A)}{P(B)}}$$

Suppose 1% of items have a particular issue. A test detects 90% of problematic items and falsely flags 5% of normal items.

- Prior: $P(I)=0.01$.
- Sensitivity: $P(+\mid I)=0.90$.
- False-positive rate: $P(+\mid\neg I)=0.05$.

$$P(+)=0.90(0.01)+0.05(0.99)=0.0585$$

$$P(I\mid +)=\frac{0.90(0.01)}{0.0585}\approx0.1538$$

Even after a positive result, the probability of an issue is only about **15.4%** under these assumptions. The low base rate matters.

### The same result with natural frequencies

Imagine 10,000 items. Counting people instead of probabilities often makes Bayes' theorem easier to see:

```mermaid
flowchart TD
    A["10,000 items"] --> B["100 with the issue (1%)"]
    A --> C["9,900 normal (99%)"]
    B --> D["90 flagged (+)<br/>true positives"]
    B --> E["10 missed (-)<br/>false negatives"]
    C --> F["495 flagged (+)<br/>false positives"]
    C --> G["9,405 clear (-)<br/>true negatives"]
```

Everything flagged positive is $90+495=585$ items, and only $90$ of them truly have the issue:

$$P(I\mid +)=\frac{90}{585}\approx0.1538$$

This is the same 15.4%. The many normal items produce more false alarms than the few problematic items produce true detections.

> **ML connection:** a classifier's probability should be read together with the base rate (prior) of each class. Rare classes with a decent detector can still yield mostly false alarms.

## 6. Random variables and distributions

A **random variable** assigns a number or category to an uncertain outcome.

A **probability distribution** describes probabilities across its possible outcomes.

### Discrete distribution

For a three-class genre classifier:

| Class | Probability |
|---|---:|
| Action | 0.6 |
| Comedy | 0.3 |
| Drama | 0.1 |
| **Total** | **1.0** |

A valid discrete distribution has nonnegative probabilities summing to 1.

### Continuous distribution

For continuous quantities (such as programme duration), a **probability density** is not itself the probability at a single exact point. Probabilities come from integrating the density over an interval.

### Bernoulli and categorical distributions

- **Bernoulli:** one yes/no outcome, e.g., “is this programme live?”
- **Categorical:** exactly one of several categories, e.g., one primary genre.

Softmax is commonly used to parameterize a **categorical distribution**.

## 7. Expected value, variance, and entropy

The expected value is a probability-weighted average:

$$E[X]=\sum_i x_iP(X=x_i)$$

Variance measures spread around the mean:

$$\mathrm{Var}(X)=E[(X-E[X])^2]$$

The **standard deviation** $\sigma=\sqrt{\mathrm{Var}(X)}$ is in the same units as $X$.

Example: a fair die has $E[X]=3.5$ and $\mathrm{Var}(X)=\frac{35}{12}\approx2.917$.

**Entropy** measures uncertainty in a discrete distribution:

$$\boxed{H(P)=-\sum_i p_i\log p_i}$$

Using natural logarithms gives units of **nats**. The convention is $0\log0=0$.

- `[1, 0, 0]`: entropy 0, no uncertainty in the distribution.
- `[1/3, 1/3, 1/3]`: maximum entropy among three classes, $\log3\approx1.099$ nats.
- `[0.6, 0.3, 0.1]` (the genre example above): $H\approx0.898$ nats, between the two extremes.

Entropy will reappear when discussing cross-entropy and temperature. A sharper distribution has lower entropy; a flatter one has higher entropy.

## 8. Probability versus model confidence

A model output of `0.95` is a **model-assigned probability**, not proof that the prediction is correct 95% of the time. Calibration must be checked against held-out data. High Softmax probability can coexist with an incorrect prediction.

---

# Part II: Softmax Basics

## 9. What is Softmax?

**Softmax converts a vector of raw scores (logits) into a normalized probability distribution across competing alternatives.**

Example model scores:

| Genre | Logit |
|---|---:|
| Action | 2.0 |
| Comedy | 1.0 |
| Drama | 0.1 |

These are not probabilities: they need not be positive or sum to 1.

Softmax gives approximately:

| Genre | Probability |
|---|---:|
| Action | 0.6590 |
| Comedy | 0.2424 |
| Drama | 0.0986 |
| **Total** | **1.0000** |

Softmax preserves ranking: the highest logit still has the highest probability.

![Bar charts of logits 2.0, 1.0, 0.1 and the resulting Softmax probabilities 0.6590, 0.2424, 0.0986](softmax-guide-figures/fig-sm-logits-to-probs.svg)

**Softmax keeps the order of the scores but turns them into a distribution that sums to 1.** Read left to right: the raw logits on the left can be any real numbers, and the probabilities on the right are positive and total 1. Computed by `softmax-guide-figures/src/build.py`.

```mermaid
flowchart LR
    X["Features x"] --> M["Model<br/>(e.g. z = Wx + b)"]
    M --> Z["Logits z<br/>any real numbers"]
    Z --> S["Softmax"]
    S --> P["Probabilities p<br/>positive, sum to 1"]
    P --> D["Decision or sampling<br/>(argmax, top-p, ...)"]
```

## 10. Softmax formula

For $z=[z_1,\ldots,z_n]$:

$$\boxed{p_i=\mathrm{softmax}(z)_i=\frac{e^{z_i}}{\sum_{j=1}^n e^{z_j}}}$$

- $z_i$: logit for option $i$.
- $e\approx2.71828$: base of natural logarithms.
- $\sum$: sum across competing options.
- $p_i$: resulting probability.

For finite logits in exact arithmetic, $0<p_i<1$ when there are at least two options, and $\sum_i p_i=1$. Tiny values may round to zero on a computer.

## 11. Manual calculation, step by step

Take:

$$z=[2,1,0.1]$$

**Step 1: Exponentiate**

$$e^2\approx7.3891,\quad e^1\approx2.7183,\quad e^{0.1}\approx1.1052$$

**Step 2: Sum**

$$S\approx7.3891+2.7183+1.1052=11.2126$$

**Step 3: Divide each exponential by the sum**

$$p_1\approx7.3891/S=0.6590$$

$$p_2\approx2.7183/S=0.2424$$

$$p_3\approx1.1052/S=0.0986$$

**Step 4: Check**

$$0.6590+0.2424+0.0986\approx1$$

### Why exponentials?

They make all terms positive and turn differences in logits into ratios:

$$\boxed{\frac{p_i}{p_j}=e^{z_i-z_j}}$$

A one-unit logit advantage means an odds ratio of $e\approx2.718$ between those two alternatives, regardless of other classes.

Exponentials are also smooth and differentiable everywhere, which matters for gradient-based training, and they are monotonic, which is why the ranking is preserved.

**Check with the ratio rule:** $p_1/p_2=0.6590/0.2424\approx2.718=e^{2-1}$.

## 12. Softmax versus Argmax

For logits `[2, 1, 0.1]`:

- `argmax` returns index `0`, the highest-scoring class.
- `softmax` returns probabilities `[0.6590, 0.2424, 0.0986]`.

Argmax is a hard choice; Softmax is a smooth differentiable mapping. They do not return the same kind of output.

## 13. NumPy implementation

```python
import numpy as np

logits = np.array([2.0, 1.0, 0.1])
exp_values = np.exp(logits)
probabilities = exp_values / exp_values.sum()

print("Exponentials:", exp_values)
print("Probabilities:", probabilities)
print("Sum:", probabilities.sum())
```

Expected probabilities: approximately `[0.65900114, 0.24243297, 0.09856589]`.

## 14. Numerical stability: subtract the maximum

Naively calculating `exp(1000)` overflows typical floating-point types.

```python
import numpy as np

z = np.array([1000.0, 2000.0, 3000.0])
exp_values = np.exp(z)  # RuntimeWarning: overflow -> [inf inf inf]
print(exp_values / exp_values.sum())  # [nan nan nan]  (inf / inf)
```

The naive version returns `nan`, which silently poisons any later computation, including the loss and gradients.

Softmax has **shift invariance**, because the common factor $e^{-c}$ cancels between numerator and denominator:

$$\frac{e^{z_i-c}}{\sum_j e^{z_j-c}}=\frac{e^{-c}e^{z_i}}{e^{-c}\sum_j e^{z_j}}=\frac{e^{z_i}}{\sum_j e^{z_j}}$$

In short:

$$\mathrm{softmax}(z)=\mathrm{softmax}(z-c)$$

Choose $c=\max(z)$:

$$\boxed{p_i=\frac{e^{z_i-m}}{\sum_j e^{z_j-m}}},\qquad m=\max_j z_j$$

```python
import numpy as np

def stable_softmax(logits):
    z = np.asarray(logits, dtype=np.float64)
    if z.ndim != 1 or z.size == 0 or not np.all(np.isfinite(z)):
        raise ValueError("Expected a nonempty 1D vector of finite logits")
    shifted = z - z.max()
    exp_values = np.exp(shifted)
    return exp_values / exp_values.sum()

print(stable_softmax([1000, 2000, 3000]))  # [0. 0. 1.]
```

The exact probabilities of the first two entries are extraordinarily small; they underflow to zero numerically.

## 15. SciPy and PyTorch implementations

```python
import numpy as np
from scipy.special import softmax

logits = np.array([2.0, 1.0, 0.1])
print(softmax(logits))

batch = np.array([[2.0, 1.0, 0.1], [0.5, 3.0, 1.0]])
print(softmax(batch, axis=1))  # Each row sums to 1
```

```python
import torch

logits = torch.tensor([2.0, 1.0, 0.1])
print(torch.softmax(logits, dim=0))

batch = torch.tensor([[2.0, 1.0, 0.1], [0.5, 3.0, 1.0]])
print(torch.softmax(batch, dim=1))  # Classes along dimension 1
```

For `[batch_size, num_classes]`, the usual class dimension is `dim=1`. Choosing the wrong dimension produces the wrong normalization.

Both `scipy.special.softmax` and `torch.softmax` handle large logits stably (internally they subtract the maximum), so prefer them over hand-written versions in real code.

```python
import torch

batch = torch.tensor([[2.0, 1.0, 0.1], [0.5, 3.0, 1.0]])
print(torch.softmax(batch, dim=1).sum(dim=1))  # tensor([1., 1.])  -> correct axis
print(torch.softmax(batch, dim=0).sum(dim=1))  # rows do NOT sum to 1 -> wrong axis
```

---

# Part III: Classification and Learning

## 16. Softmax in a neural-network classifier

A simple linear classification head computes:

$$z=Wx+b$$

where $x$ is a feature vector, $W$ a weight matrix, $b$ a bias vector, and $z$ the logits.

Then:

$$p=\mathrm{softmax}(z)$$

```python
import torch
from torch import nn

model = nn.Linear(in_features=3, out_features=3)
programme = torch.tensor([[0.8, 0.3, 0.9]])
logits = model(programme)
probabilities = torch.softmax(logits, dim=1)
print("Logits:", logits)
print("Probabilities:", probabilities)
```

**This model is untrained.** Its output is only a demonstration of the pipeline, not meaningful genre recognition.

## 17. Cross-entropy: measuring prediction error

For a categorical target distribution $y$ and predicted distribution $p$:

$$\boxed{L=-\sum_i y_i\log p_i}$$

With a one-hot target, this becomes:

$$\boxed{L=-\log p_{\text{correct}}}$$

For the Action example, $p_{\text{correct}}\approx0.659$:

$$L\approx-\log(0.659)=0.417$$

| Probability of correct class | Loss (nats) |
|---|---:|
| 0.99 | 0.010 |
| 0.90 | 0.105 |
| 0.50 | 0.693 |
| 0.10 | 2.303 |
| 0.01 | 4.605 |

Higher probability assigned to the true class means lower loss.

![Curve of loss equal to minus log p with marked points at p equal 0.99, 0.9, 0.5, 0.1 and 0.01](softmax-guide-figures/fig-sm-cross-entropy.svg)

**The loss falls to 0 as the correct-class probability approaches 1, and it grows without bound as that probability approaches 0.** Read left to right: the marked points are exactly the rows of the table above. This steep growth is why confident wrong predictions are punished so heavily. Computed by `softmax-guide-figures/src/build.py`.

### Cross-entropy versus entropy

- Entropy $H(P)$ measures uncertainty in a distribution $P$.
- Cross-entropy $H(P,Q)=-\sum_i P_i\log Q_i$ measures how well predictions $Q$ encode targets $P$.
- $`H(P,Q)=H(P)+D_{KL}(P\|Q)`$ when defined, so minimizing cross-entropy also minimizes KL divergence for a fixed target distribution.

## 18. Correct PyTorch training pattern

**Pass raw logits to `nn.CrossEntropyLoss`, not Softmax probabilities.** The loss internally performs a stable log-Softmax-related computation.

```mermaid
sequenceDiagram
    participant X as Input x
    participant M as Model
    participant L as CrossEntropyLoss
    participant O as Optimizer
    X->>M: forward pass
    M->>L: raw logits z (no Softmax)
    L->>L: log-softmax + negative log-likelihood
    L->>M: loss.backward() gives dL/dz = p - y
    M->>O: gradients for W and b
    O->>M: update weights
```

```python
import torch
from torch import nn

logits = torch.tensor([[2.0, 1.0, 0.1]], requires_grad=True)
target = torch.tensor([0])  # Action

criterion = nn.CrossEntropyLoss()
loss = criterion(logits, target)
loss.backward()

print("Loss:", loss.item())  # About 0.417
print("Gradient:", logits.grad)
```

Avoid:

```python
# Incorrect usage for nn.CrossEntropyLoss:
# criterion(torch.softmax(logits, dim=1), target)
```

For reporting probabilities during inference, applying Softmax to logits is appropriate.

## 19. Why gradients work: Softmax derivative

Let $p_i=\mathrm{softmax}(z)_i$. Then:

$$\boxed{\frac{\partial p_i}{\partial z_j}=p_i(\delta_{ij}-p_j)}$$

where $\delta_{ij}=1$ when $i=j$, otherwise 0.

- Same index: $\partial p_i/\partial z_i=p_i(1-p_i)$.
- Different indices: $\partial p_i/\partial z_j=-p_ip_j$.

Increasing one logit increases its probability and reduces competing probabilities.

<details>
<summary>Short derivation</summary>

Write $S=\sum_k e^{z_k}$, so $p_i=e^{z_i}/S$ and $\partial S/\partial z_j=e^{z_j}$. By the quotient rule:

$$\frac{\partial p_i}{\partial z_j}=\frac{\delta_{ij}e^{z_i}S-e^{z_i}e^{z_j}}{S^2}=p_i\delta_{ij}-p_ip_j=p_i(\delta_{ij}-p_j)$$

</details>

### Jacobian matrix

$$\boxed{J=\mathrm{diag}(p)-pp^T}$$

The Jacobian's rows sum to zero, reflecting Softmax shift invariance. It is also symmetric, so its columns sum to zero too.

For $p=[0.659,0.242,0.099]$ the diagonal entries are $p_i(1-p_i)$ and the off-diagonal entries are $-p_ip_j$, for example $-0.659\times0.242\approx-0.159$.

## 20. Elegant gradient of Softmax plus cross-entropy

For one-hot target $y$:

$$\boxed{\frac{\partial L}{\partial z_i}=p_i-y_i}$$

If $p=[0.659,0.242,0.099]$ and $y=[1,0,0]$:

$$\frac{\partial L}{\partial z}\approx[-0.341,0.242,0.099]$$

Under gradient descent, this encourages the correct class logit to increase and the incorrect class logits to decrease, through the model's weight updates.

<details>
<summary>Short derivation</summary>

For a one-hot target with correct class $c$, $L=-\log p_c=-z_c+\log\sum_k e^{z_k}$. Then:

$$\frac{\partial L}{\partial z_i}=-\delta_{ic}+\frac{e^{z_i}}{\sum_k e^{z_k}}=p_i-y_i$$

The Softmax Jacobian and the logarithm's derivative combine into this simple difference between prediction and target.

</details>

This matches the PyTorch output in Section 18: `logits.grad` is approximately `[[-0.3410, 0.2424, 0.0986]]`. It also makes every gradient entry sum to zero, since $\sum_i p_i=\sum_i y_i=1$.

## 21. Softmax versus Sigmoid

Sigmoid acts on individual logits:

$$\sigma(x)=\frac{1}{1+e^{-x}}$$

![Sigmoid curve passing through 0.5 at x equal 0 and 0.731 at x equal 1](softmax-guide-figures/fig-sm-sigmoid.svg)

**Sigmoid squeezes any real logit into the open interval (0, 1), with 0 mapping to 0.5.** Read left to right: very negative logits give probabilities near 0 and very positive logits give probabilities near 1. Computed by `softmax-guide-figures/src/build.py`.

**Link to Softmax:** with two classes, Softmax reduces to Sigmoid of the logit difference:

$$\mathrm{softmax}([z_1,z_2])_1=\frac{e^{z_1}}{e^{z_1}+e^{z_2}}=\sigma(z_1-z_2)$$

For example, `softmax([2, 1])[0]` equals $\sigma(1)\approx0.731$.

| Question | Typical output layer | Typical loss |
|---|---|---|
| Is this programme live? (yes/no) | Sigmoid | Binary cross-entropy |
| Exactly one primary genre? | Softmax | Categorical cross-entropy |
| Multiple genres may apply? | Independent Sigmoids | Binary cross-entropy per label |

In DICE, a programme can be **both action and drama**. For multilabel tagging, Sigmoid is generally a better starting point than Softmax. If exactly one primary genre is required, Softmax fits.

For PyTorch multilabel training, prefer `nn.BCEWithLogitsLoss` on raw logits, not manually applying Sigmoid first.

```mermaid
flowchart TD
    Q["What does one example have?"] --> A{"How many labels<br/>can be true at once?"}
    A -->|"Exactly one of n classes"| S["Softmax output<br/>+ CrossEntropyLoss"]
    A -->|"Any subset of n labels"| M["n independent Sigmoids<br/>+ BCEWithLogitsLoss"]
    A -->|"One yes/no question"| B["One Sigmoid<br/>+ BCEWithLogitsLoss"]
```

---

# Part IV: Transformers, LLMs, and Generative AI

## 22. Softmax in Transformer attention

Scaled dot-product attention is:

$$\boxed{\mathrm{Attention}(Q,K,V)=\mathrm{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V}$$

- **Q**: queries.
- **K**: keys.
- **V**: values.
- **$QK^T$**: query-key dot-product scores.
- **$d_k$**: key dimension.
- **Softmax**: normalizes scores into attention weights along the key/token dimension.
- **Multiplication by V**: produces weighted sums of value vectors.

For causal LLM attention, disallowed future-token positions are masked before Softmax.

```mermaid
flowchart LR
    Q["Q"] --> D["QK^T<br/>dot-product scores"]
    K["K"] --> D
    D --> SC["divide by sqrt(d_k)"]
    SC --> MK["add mask<br/>(causal or padding)"]
    MK --> SM["Softmax<br/>along the key dimension"]
    SM --> W["attention weights<br/>each row sums to 1"]
    W --> O["weights x V"]
    V["V"] --> O
    O --> R["output"]
```

Masking sets disallowed scores to $-\infty$ so that their weights become exactly 0 after Softmax. For example, with a causal mask on scores `[[2, 1, 0.1], [0.5, 3, 1], [1, 1, 1]]`, each row can only see itself and earlier positions:

```python
import numpy as np
from scipy.special import softmax

scores = np.array([[2.0, 1.0, 0.1], [0.5, 3.0, 1.0], [1.0, 1.0, 1.0]])
future = np.triu(np.ones_like(scores, dtype=bool), k=1)  # positions after the current token
weights = softmax(np.where(future, -np.inf, scores), axis=1)
print(weights.round(3))
# [[1.    0.    0.   ]
#  [0.076 0.924 0.   ]
#  [0.333 0.333 0.333]]
```

### Worked attention example

Suppose scores after scaling are `[2, 1, 0.1]`. Their weights are approximately `[0.659, 0.242, 0.099]`.

Let:

$$V_1=[1,0],\quad V_2=[0,1],\quad V_3=[1,1]$$

Then:

$$\text{output}=0.659V_1+0.242V_2+0.099V_3$$

$$\boxed{\text{output}\approx[0.758,0.341]}$$

Attention weights describe computational contributions; they are **not automatically a faithful explanation** of a model's reasoning.

```python
import numpy as np
from scipy.special import softmax

scores = np.array([2.0, 1.0, 0.1])          # already scaled by sqrt(d_k)
V = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
weights = softmax(scores)
print(weights @ V)  # [0.75756703 0.34099886]
```

The output is $[0.758, 0.341]$ when the weights are not rounded first. Using the rounded weights above gives the same values to three decimals.

## 23. Why divide by $\sqrt{d_k}$?

As key/query dimensionality grows, raw dot products can become large. Under the simplifying assumption of independent zero-mean unit-variance components, dot-product variance grows approximately as $d_k$. Dividing by $\sqrt{d_k}$ keeps the variance near 1, helping avoid excessively sharp Softmax distributions and small gradients.

**Intuition:** when Softmax inputs are very large, one entry dominates and the output is nearly one-hot. In that saturated region $p_i(1-p_i)\approx0$ (Section 19), so the gradients almost vanish and learning stalls. Scaling keeps the scores in a range where Softmax still has useful gradients.

## 24. Softmax in next-token prediction

An LLM outputs a logit for each vocabulary token. Softmax converts these into a probability distribution for the next token.

Hypothetical example after “The capital of France is”:

| Token | Logit | Probability ($T=1$) |
|---|---:|---:|
| Paris | 5.0 | 0.9266 |
| London | 2.0 | 0.0461 |
| Berlin | 1.0 | 0.0170 |
| Rome | 0.5 | 0.0103 |

These are illustrative scores, not measured outputs from a particular model. A real vocabulary has tens of thousands of tokens, and this table lists only four for readability, so the probabilities shown are those of this four-token toy example.

A **decoding strategy** then chooses the next token:

- **Greedy:** choose highest-probability token.
- **Temperature sampling:** reshape distribution, then sample.
- **Top-k:** restrict to k highest-scoring tokens and renormalize.
- **Top-p (nucleus):** retain a smallest high-probability set reaching the probability-mass threshold, then renormalize.

Softmax creates probabilities; it does not itself select or generate text.

```mermaid
flowchart LR
    H["Final hidden state"] --> LG["Logits<br/>one per vocabulary token"]
    LG --> TS["Divide by temperature T"]
    TS --> SF["Softmax"]
    SF --> FL["Optional filters<br/>top-k, top-p"]
    FL --> RN["Renormalize"]
    RN --> PK["Pick next token<br/>(greedy or sample)"]
    PK --> AP["Append token, repeat"]
```

![Grouped bars showing next-token probabilities for Paris, London, Berlin and Rome at temperatures 0.5, 1 and 2](softmax-guide-figures/fig-sm-next-token.svg)

**Lower temperature concentrates probability on the top token, and higher temperature moves mass to the alternatives.** Read left to right: the Paris bars shrink from 0.997 to 0.683 as $T$ grows, while the other tokens gain. Computed by `softmax-guide-figures/src/build.py`.

### Top-k and top-p on the example

With the $T=1$ probabilities above, sorted from largest to smallest:

- **Top-k with $k=2$:** keep Paris and London, then renormalize: $0.9266/(0.9266+0.0461)\approx0.953$ and $0.0461/0.9727\approx0.047$.
- **Top-p with $p=0.95$:** the cumulative probability is $0.927$ after Paris, $0.973$ after London. The smallest set reaching $0.95$ is therefore {Paris, London}, renormalized to the same $0.953$ and $0.047$.

Unlike top-k, the size of the top-p set adapts: a confident distribution keeps few tokens, and a flat one keeps many.

## 25. Temperature

$$\boxed{p_i(T)=\frac{e^{z_i/T}}{\sum_j e^{z_j/T}}},\qquad T>0$$

- $T=1$: ordinary Softmax.
- $T<1$: sharper distribution.
- $T>1$: flatter distribution.
- $T\to0^+$: concentrates on the highest-scoring option(s).

For logits `[2, 1, 0]`:

| Temperature | Class 1 | Class 2 | Class 3 |
|---|---:|---:|---:|
| 0.5 | 0.867 | 0.117 | 0.016 |
| 1.0 | 0.665 | 0.245 | 0.090 |
| 2.0 | 0.506 | 0.307 | 0.186 |

Temperature changes probabilities but does not change logit ranking for positive $T$.

![Grouped bars of Softmax probabilities for logits 2, 1, 0 at temperatures 0.5, 1 and 2](softmax-guide-figures/fig-sm-temperature.svg)

**Temperature rescales the logits before Softmax: dividing by a small $T$ widens the gaps, and dividing by a large $T$ shrinks them.** Read left to right: Class 1 gets 0.867, 0.665 and 0.506 as $T$ goes from 0.5 to 2. Computed by `softmax-guide-figures/src/build.py`.

The entropy (Section 7) of the same logits `[2, 1, 0]` rises as $T$ grows, up to the maximum $\log3\approx1.099$ nats:

| Temperature | Probabilities | Entropy (nats) |
|---|---|---:|
| 0.1 | [1.000, 0.000, 0.000] | 0.000 |
| 0.5 | [0.867, 0.117, 0.016] | 0.441 |
| 1.0 | [0.665, 0.245, 0.090] | 0.832 |
| 2.0 | [0.506, 0.307, 0.186] | 1.020 |
| 5.0 | [0.402, 0.329, 0.269] | 1.085 |

In LLM sampling, low temperature gives more deterministic, repeatable text, and high temperature gives more varied but riskier text. $T=0$ is not allowed in the formula; implementations treat it as greedy decoding.

```python
import numpy as np
from scipy.special import softmax

logits = np.array([2.0, 1.0, 0.0])
for temperature in [0.1, 0.5, 1.0, 2.0, 5.0]:
    print(temperature, softmax(logits / temperature))
```

## 26. LogSoftmax and LogSumExp

Taking the logarithm of Softmax:

$$\boxed{\log p_i=z_i-\log\left(\sum_j e^{z_j}\right)}$$

The term $\log\sum_j e^{z_j}$ is called **LogSumExp**. Stable implementations subtract the maximum internally.

```python
import torch

logits = torch.tensor([2.0, 1.0, 0.1])
print(torch.log_softmax(logits, dim=0))
```

Expected output: `tensor([-0.4170, -1.4170, -2.3170])`. The first value is $\log(0.659)$, the loss from Section 17 with its sign flipped.

Log probabilities are useful for sequence log-likelihoods, classification losses, and numerical stability.

Stable LogSumExp subtracts the maximum $m$ first, using the identity $\log\sum_j e^{z_j}=m+\log\sum_j e^{z_j-m}$:

```python
from scipy.special import logsumexp

print(logsumexp([1000.0, 2000.0, 3000.0]))  # 3000.0, no overflow
```

---

# Part V: Engineering Considerations

## 27. Calibration: why high probability is not guaranteed accuracy

Suppose a model says `0.95` for 100 predictions. If it is calibrated, roughly 95 of those predictions should be correct on comparable held-out data. Softmax **alone** does not ensure this.

Useful tools:

- **Reliability diagram:** compare confidence bins against observed accuracy.
- **Expected Calibration Error (ECE):** summarize discrepancies across bins; depends on binning choices.
- **Brier score:** squared error of predicted probabilities.
- **Negative log-likelihood:** penalizes confident mistakes.
- **Temperature scaling:** fit a temperature on held-out validation logits to improve calibration; evaluate on a separate test set.

![Reliability diagram with an overconfident model curve below the diagonal of perfect calibration](softmax-guide-figures/fig-sm-calibration.svg)

**A calibrated model lies on the diagonal; a curve below it means the model is overconfident.** Read left to right: in the illustrative curve, predictions made with 95% confidence are right only about 78% of the time. The numbers are made up to show the shape, not measured from a model. Computed by `softmax-guide-figures/src/build.py`.

ECE groups predictions into $M$ confidence bins $B_m$ and averages the gap between accuracy and confidence, weighted by bin size:

$$\mathrm{ECE}=\sum_{m=1}^{M}\frac{|B_m|}{N}\,\bigl|\mathrm{acc}(B_m)-\mathrm{conf}(B_m)\bigr|$$

Temperature scaling usually fits a single $T$ by minimizing negative log-likelihood on validation logits. It changes confidence but not the argmax, so accuracy stays the same.

In DICE, distinguish model ranking scores from trustworthy confidence before automatically publishing AI-generated metadata.

## 28. Common mistakes

1. **Applying Softmax twice:** the second application unnecessarily changes the distribution.
2. **Passing probabilities to `CrossEntropyLoss`:** pass raw logits instead.
3. **Wrong axis:** normalize across classes or keys, not across unrelated batch items.
4. **Using Softmax for multilabel tags:** independent Sigmoids are generally better.
5. **Naive exponentials on huge logits:** use stable implementations.
6. **Treating probabilities as calibrated certainty:** validate on real labeled data.
7. **Treating attention weights as explanations:** they are computational weights, not complete causal explanations.
8. **Ignoring masks in attention:** future or padding positions must be excluded appropriately.

## 29. End-to-end PyTorch demonstration

```python
import torch
from torch import nn

torch.manual_seed(7)

# Simplified features for one programme.
programme = torch.tensor([[0.8, 0.3, 0.9]], dtype=torch.float32)
labels = ["Action", "Comedy", "Drama"]

# Untrained three-class classifier: demonstration only.
model = nn.Linear(3, 3)
logits = model(programme)

# Inference: normalized probabilities.
probabilities = torch.softmax(logits, dim=1)
predicted_index = probabilities.argmax(dim=1).item()

print("Logits:", logits)
print("Probabilities:", probabilities)
print("Sum:", probabilities.sum(dim=1))
print("Predicted label:", labels[predicted_index])

# Training: pass raw logits directly to cross-entropy.
target = torch.tensor([0])
criterion = nn.CrossEntropyLoss()
loss = criterion(logits, target)
loss.backward()

print("Loss:", loss.item())
print("Weight gradient shape:", model.weight.grad.shape)
```

## 30. Practice exercises

1. **Probability:** For a fair die, calculate $P(\text{even})$, $P(\text{greater than 4})$, and $P(\text{even or greater than 4})$.
2. **Conditional probability:** Given 40 sports programmes and 10 live sports programmes, calculate $P(\text{live}\mid\text{sports})$.
3. **Manual Softmax:** Calculate Softmax for `[1, 2, 3]`, then verify with SciPy.
4. **Stability:** Compare naive and stable Softmax for `[1000, 2000, 3000]`.
5. **Temperature:** Try `T=0.1, 0.5, 1, 2, 5` and inspect entropy.
6. **Cross-entropy:** Compute $-\log(0.7)$ manually and verify with PyTorch logits that yield the same correct-class probability.
7. **Gradients:** Check that `logits.grad` agrees with `softmax(logits)-one_hot(target)` for one sample.
8. **Attention:** Form one query, three keys, and three values; calculate dot products, scaling, Softmax, and weighted sum.
9. **DICE classification:** Compare exactly-one-primary-genre Softmax against multi-genre Sigmoid and choose the correct loss for each.

<details>
<summary>Answers to selected exercises</summary>

1. $P(\text{even})=\frac36=\frac12$, $P(\text{greater than 4})=\frac26=\frac13$, and $P(\text{even or greater than 4})=\frac46=\frac23$, because $`\{2,4,6\}\cup\{5,6\}=\{2,4,5,6\}`$. Check: $\frac12+\frac13-\frac16=\frac23$.
2. $P(\text{live}\mid\text{sports})=\frac{10}{40}=0.25$.
3. Softmax of `[1, 2, 3]` is approximately `[0.0900, 0.2447, 0.6652]`.
4. Stable Softmax of `[1000, 2000, 3000]` gives `[0, 0, 1]` (to floating-point precision); the naive version returns `[nan, nan, nan]`.
5. Entropy of the Section 25 logits `[2, 1, 0]` rises with temperature: 0.000, 0.441, 0.832, 1.020 and 1.085 nats for $T=0.1, 0.5, 1, 2, 5$ (see the table in Section 25).
6. $-\log(0.7)\approx0.357$ nats. Logits `[log 0.7, log 0.2, log 0.1]` give Softmax probabilities `[0.7, 0.2, 0.1]` and the same loss.
7. For logits `[2, 1, 0.1]` and target `0`, both give approximately `[-0.341, 0.242, 0.099]`.
8. Use the worked example in Section 22 as a template, replacing the scores with $q\cdot k_i/\sqrt{d_k}$.
9. Exactly one primary genre: Softmax with `nn.CrossEntropyLoss`. Several genres possible: one Sigmoid per genre with `nn.BCEWithLogitsLoss`.

</details>

## 31. Summary reference

| Term | Meaning | Where used |
|---|---|---|
| Probability | Likelihood under a model | Statistics, predictions |
| Conditional probability | Probability given evidence | Bayesian reasoning |
| Distribution | Probabilities over outcomes | Classification, sampling |
| Entropy | Uncertainty of a distribution | Information theory, ML |
| Logit | Raw unnormalized score | Classifiers, LLMs |
| Softmax | Normalize competing logits | Multiclass classification, attention |
| Argmax | Select highest-scoring index | Greedy decisions |
| Temperature | Adjust distribution sharpness | LLM sampling, calibration |
| Cross-entropy | Penalize wrong probability assignments | Training classifiers |
| LogSoftmax | Stable log probabilities | Losses, sequence models |
| Sigmoid | Map individual logits to probabilities | Binary/multilabel tasks |
| Jacobian | Matrix of partial derivatives | Backpropagation |
| Calibration | Agreement between confidence and accuracy | Model evaluation |
| LogSumExp | $\log\sum_j e^{z_j}$, computed stably | Log-Softmax, losses |
| Top-k / top-p | Restrict sampling to likely tokens | LLM decoding |
| Causal mask | Blocks attention to future positions | Decoder-only Transformers |

## 32. Final takeaway

$$\boxed{\text{Features}\rightarrow\text{Model}\rightarrow\text{Logits}\rightarrow\text{Softmax}\rightarrow\text{Probabilities}}$$

During standard multiclass **training**, use:

$$\boxed{\text{Logits}\rightarrow\text{CrossEntropyLoss}\rightarrow\text{Gradients}\rightarrow\text{Weight updates}}$$

Softmax is not “intelligence” or a guarantee of correctness. It is a mathematically precise way to convert **competing scores** into a distribution. Its most important uses are multiclass prediction, Transformer attention, and LLM next-token probabilities.

**Suggested next topic:** Cross-entropy, gradients, and backpropagation, with a complete manually calculated neural-network example.
