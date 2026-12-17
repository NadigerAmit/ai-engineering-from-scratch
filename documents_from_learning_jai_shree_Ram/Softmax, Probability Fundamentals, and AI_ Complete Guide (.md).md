# Softmax, Probability Fundamentals, and Applications in AI/ML

**Audience:** Software engineers learning AI and ML  
**Prerequisites:** Basic Python, vectors, dot products  
**Practical stack:** NumPy, SciPy, PyTorch

## 1. Learning objectives

By the end, you should understand probability, conditional probability, distributions, logits, Softmax, numerical stability, cross-entropy, gradients, Transformer attention, LLM token sampling, calibration, and the difference between multiclass and multilabel prediction.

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

Let $A=\{2,4,6\}$ mean “even number.” Then:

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

$$\operatorname{Var}(X)=E[(X-E[X])^2]$$

**Entropy** measures uncertainty in a discrete distribution:

$$\boxed{H(P)=-\sum_i p_i\log p_i}$$

Using natural logarithms gives units of **nats**. The convention is $0\log0=0$.

- `[1, 0, 0]`: entropy 0, no uncertainty in the distribution.
- `[1/3, 1/3, 1/3]`: maximum entropy among three classes, $\log3\approx1.099$ nats.

Entropy will reappear when discussing cross-entropy and temperature.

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

## 10. Softmax formula

For $z=[z_1,\ldots,z_n]$:

$$\boxed{p_i=\operatorname{softmax}(z)_i=\frac{e^{z_i}}{\sum_{j=1}^n e^{z_j}}}$$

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

Softmax has **shift invariance**:

$$\operatorname{softmax}(z)=\operatorname{softmax}(z-c)$$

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

---

# Part III: Classification and Learning

## 16. Softmax in a neural-network classifier

A simple linear classification head computes:

$$z=Wx+b$$

where $x$ is a feature vector, $W$ a weight matrix, $b$ a bias vector, and $z$ the logits.

Then:

$$p=\operatorname{softmax}(z)$$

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

### Cross-entropy versus entropy

- Entropy $H(P)$ measures uncertainty in a distribution $P$.
- Cross-entropy $H(P,Q)=-\sum_i P_i\log Q_i$ measures how well predictions $Q$ encode targets $P$.
- $H(P,Q)=H(P)+D_{KL}(P\|Q)$ when defined, so minimizing cross-entropy also minimizes KL divergence for a fixed target distribution.

## 18. Correct PyTorch training pattern

**Pass raw logits to `nn.CrossEntropyLoss`, not Softmax probabilities.** The loss internally performs a stable log-Softmax-related computation.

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

Let $p_i=\operatorname{softmax}(z)_i$. Then:

$$\boxed{\frac{\partial p_i}{\partial z_j}=p_i(\delta_{ij}-p_j)}$$

where $\delta_{ij}=1$ when $i=j$, otherwise 0.

- Same index: $\partial p_i/\partial z_i=p_i(1-p_i)$.
- Different indices: $\partial p_i/\partial z_j=-p_ip_j$.

Increasing one logit increases its probability and reduces competing probabilities.

### Jacobian matrix

$$\boxed{J=\operatorname{diag}(p)-pp^T}$$

The Jacobian's rows sum to zero, reflecting Softmax shift invariance.

## 20. Elegant gradient of Softmax plus cross-entropy

For one-hot target $y$:

$$\boxed{\frac{\partial L}{\partial z_i}=p_i-y_i}$$

If $p=[0.659,0.242,0.099]$ and $y=[1,0,0]$:

$$\frac{\partial L}{\partial z}\approx[-0.341,0.242,0.099]$$

Under gradient descent, this encourages the correct class logit to increase and the incorrect class logits to decrease, through the model's weight updates.

## 21. Softmax versus Sigmoid

Sigmoid acts on individual logits:

$$\sigma(x)=\frac{1}{1+e^{-x}}$$

| Question | Typical output layer | Typical loss |
|---|---|---|
| Is this programme live? (yes/no) | Sigmoid | Binary cross-entropy |
| Exactly one primary genre? | Softmax | Categorical cross-entropy |
| Multiple genres may apply? | Independent Sigmoids | Binary cross-entropy per label |

In DICE, a programme can be **both action and drama**. For multilabel tagging, Sigmoid is generally a better starting point than Softmax. If exactly one primary genre is required, Softmax fits.

For PyTorch multilabel training, prefer `nn.BCEWithLogitsLoss` on raw logits, not manually applying Sigmoid first.

---

# Part IV: Transformers, LLMs, and Generative AI

## 22. Softmax in Transformer attention

Scaled dot-product attention is:

$$\boxed{\operatorname{Attention}(Q,K,V)=\operatorname{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V}$$

- **Q**: queries.
- **K**: keys.
- **V**: values.
- **$QK^T$**: query-key dot-product scores.
- **$d_k$**: key dimension.
- **Softmax**: normalizes scores into attention weights along the key/token dimension.
- **Multiplication by V**: produces weighted sums of value vectors.

For causal LLM attention, disallowed future-token positions are masked before Softmax.

### Worked attention example

Suppose scores after scaling are `[2, 1, 0.1]`. Their weights are approximately `[0.659, 0.242, 0.099]`.

Let:

$$V_1=[1,0],\quad V_2=[0,1],\quad V_3=[1,1]$$

Then:

$$\text{output}=0.659V_1+0.242V_2+0.099V_3$$

$$\boxed{\text{output}\approx[0.758,0.341]}$$

Attention weights describe computational contributions; they are **not automatically a faithful explanation** of a model's reasoning.

## 23. Why divide by $\sqrt{d_k}$?

As key/query dimensionality grows, raw dot products can become large. Under the simplifying assumption of independent zero-mean unit-variance components, dot-product variance grows approximately as $d_k$. Dividing by $\sqrt{d_k}$ keeps the variance near 1, helping avoid excessively sharp Softmax distributions and small gradients.

## 24. Softmax in next-token prediction

An LLM outputs a logit for each vocabulary token. Softmax converts these into a probability distribution for the next token.

Hypothetical example after “The capital of France is”:

| Token | Logit |
|---|---:|
| Paris | 5.0 |
| London | 2.0 |
| Berlin | 1.0 |
| Rome | 0.5 |

These are illustrative scores, not measured outputs from a particular model.

A **decoding strategy** then chooses the next token:

- **Greedy:** choose highest-probability token.
- **Temperature sampling:** reshape distribution, then sample.
- **Top-k:** restrict to k highest-scoring tokens and renormalize.
- **Top-p (nucleus):** retain a smallest high-probability set reaching the probability-mass threshold, then renormalize.

Softmax creates probabilities; it does not itself select or generate text.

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

Log probabilities are useful for sequence log-likelihoods, classification losses, and numerical stability.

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

## 32. Final takeaway

$$\boxed{\text{Features}\rightarrow\text{Model}\rightarrow\text{Logits}\rightarrow\text{Softmax}\rightarrow\text{Probabilities}}$$

During standard multiclass **training**, use:

$$\boxed{\text{Logits}\rightarrow\text{CrossEntropyLoss}\rightarrow\text{Gradients}\rightarrow\text{Weight updates}}$$

Softmax is not “intelligence” or a guarantee of correctness. It is a mathematically precise way to convert **competing scores** into a distribution. Its most important uses are multiclass prediction, Transformer attention, and LLM next-token probabilities.

**Suggested next topic:** Cross-entropy, gradients, and backpropagation, with a complete manually calculated neural-network example.
