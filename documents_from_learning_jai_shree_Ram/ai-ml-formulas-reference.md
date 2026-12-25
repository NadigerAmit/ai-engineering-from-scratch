# AI / ML Formula Reference: Every Formula, Its Meaning and Where It Is Used

A single lookup table of the formulas used across this repository (`phases/01` to `phases/19`) and in modern AI/ML in general: linear algebra, calculus and partial derivatives, probability, information theory, optimization, loss functions, classical ML, deep learning, NLP, Transformers and attention, LLM training and alignment, reinforcement learning, vision, generative models, audio and serving.

**How to read the tables**

- **Formula** is written in LaTeX and renders on GitHub and in the VS Code Markdown preview.
- **Meaning** explains it in plain words.
- **Where used** names the idea in practice. A tag such as `07/02` means `phases/07-transformers-deep-dive/02-self-attention-from-scratch`, so you can open the lesson that implements it. `Phase 07` means the whole phase.
- Related repo cheat sheets live in [`cheatsheets/`](../cheatsheets/) (for example `math-for-ml.md`, `transformers-attention.md`, `optimizers-schedules.md`).

**Contents**

0. [Notation](#0-notation)
1. [Linear algebra](#1-linear-algebra)
2. [Norms and distances](#2-norms-and-distances)
3. [Calculus, partial derivatives and backpropagation](#3-calculus-partial-derivatives-and-backpropagation)
4. [Probability and statistics](#4-probability-and-statistics)
5. [Sampling, Markov chains and stochastic processes](#5-sampling-markov-chains-and-stochastic-processes)
6. [Information theory and numerical stability](#6-information-theory-and-numerical-stability)
7. [Activation functions](#7-activation-functions)
8. [Loss functions](#8-loss-functions)
9. [Optimizers, schedules, regularization and normalization](#9-optimizers-schedules-regularization-and-normalization)
10. [Deep learning building blocks](#10-deep-learning-building-blocks)
11. [Classical machine learning](#11-classical-machine-learning)
12. [Evaluation metrics](#12-evaluation-metrics)
13. [NLP, embeddings and retrieval](#13-nlp-embeddings-and-retrieval)
14. [Transformers and attention](#14-transformers-and-attention)
15. [Mixture of Experts](#15-mixture-of-experts)
16. [Scaling laws, compute, memory and serving](#16-scaling-laws-compute-memory-and-serving)
17. [Decoding and sampling](#17-decoding-and-sampling)
18. [Quantization and LoRA](#18-quantization-and-lora)
19. [Alignment: RLHF, DPO and friends](#19-alignment-rlhf-dpo-and-friends)
20. [Reinforcement learning](#20-reinforcement-learning)
21. [Computer vision](#21-computer-vision)
22. [Generative models: VAE, GAN, diffusion, flow matching](#22-generative-models-vae-gan-diffusion-flow-matching)
23. [Audio and signal processing](#23-audio-and-signal-processing)
24. [Graphs](#24-graphs)
25. [Quick finder: "I want to ..."](#25-quick-finder-i-want-to-)

---

## 0. Notation

| Symbol | Meaning |
|---|---|
| $`\mathbf{x}`$, $`X`$ | A vector (bold lower case) and a matrix (upper case). |
| $`\hat y`$, $`y`$ | The model prediction and the true target. |
| $`\theta`$, $`W`$, $`\mathbf{b}`$ | Learnable parameters: all of them, a weight matrix, a bias vector. |
| $`\eta`$ | Learning rate. |
| $`\mathcal{L}`$ | A loss. (Plain $`L`$ is used for the number of layers.) |
| $`n`$, $`N`$ | Number of samples or tokens, number of experts or classes depending on the row. |
| $`d`$, $`d_{model}`$, $`d_k`$, $`d_{ff}`$ | Dimension, model hidden size, key/query size per head, feed-forward width. |
| $`h`$ | Number of attention heads. |
| $`\odot`$ | Element-wise (Hadamard) product. |
| $`\mathbb{E}[\cdot]`$ | Expectation (average over a distribution). |
| $`\mathbb{1}[\cdot]`$ | Indicator: 1 if the condition is true, else 0. |
| $`\sigma`$ | The sigmoid, a standard deviation, or a singular value. The meaning is stated in the row. |
| $`\mathcal{N}(\mu,\sigma^2)`$ | Gaussian (normal) distribution. |
| $`\nabla`$, $`\partial`$ | Gradient, partial derivative. |

---

## 1. Linear algebra

| Name | Formula | Meaning | Where used |
|---|---|---|---|
| Dot product | $`\mathbf{a}\cdot\mathbf{b}=\sum_{i=1}^{n}a_ib_i=\lVert\mathbf{a}\rVert\,\lVert\mathbf{b}\rVert\cos\theta`$ | Multiply matching entries and add. Large and positive when the vectors point the same way, zero when perpendicular. | Attention scores $`q\cdot k`$, neuron pre-activation, similarity. `01/01`, `01/02` |
| Cosine similarity | $`\cos\theta=\dfrac{\mathbf{a}\cdot\mathbf{b}}{\lVert\mathbf{a}\rVert\,\lVert\mathbf{b}\rVert}`$ | Dot product with the lengths divided out. Ranges from -1 to 1. | Embedding search, RAG retrieval, CLIP. `05/22`, `11/04` |
| Linear layer | $`\mathbf{y}=W\mathbf{x}+\mathbf{b}`$ | A matrix times a vector plus a bias. Each output is a weighted sum of all inputs. | Every dense layer, Q/K/V projections, FFN up and down projections. `03/02` |
| Matrix multiplication | $`C_{ij}=\sum_{k}A_{ik}B_{kj}`$ | Entry $`(i,j)`$ is row $`i`$ of $`A`$ dotted with column $`j`$ of $`B`$. Shapes: $`(m\times n)(n\times p)=(m\times p)`$. | Batched token processing, $`QK^{\top}`$, $`XW`$. `01/02` |
| Transpose of a product | $`(AB)^{\top}=B^{\top}A^{\top}`$ | Transposing reverses the order. | Deriving gradients, $`QK^{\top}`$. `01/02` |
| Outer product | $`(\mathbf{u}\mathbf{v}^{\top})_{ij}=u_iv_j`$ | A column times a row gives a rank-1 matrix. | Gradient of a linear layer, LoRA update, attention $`\alpha v^{\top}`$. `01/02` |
| Matrix inverse | $`AA^{-1}=A^{-1}A=I`$ | The matrix that undoes $`A`$. Exists only if $`\det A\neq 0`$. | Solving linear systems, normal equation. `01/17` |
| Determinant (2x2) | $`\det(A)=ad-bc`$ for $`A=[[a,b],[c,d]]`$ | Area scaling factor of the transform. Zero means the transform squashes space (not invertible). | Invertibility, Gaussian densities, change of variables. `01/03` |
| Determinant and eigenvalues | $`\det A=\prod_i\lambda_i`$ | The determinant is the product of the eigenvalues. | Stability, volume scaling. `01/03` |
| Trace | $`\mathrm{tr}(A)=\sum_iA_{ii}=\sum_i\lambda_i`$ | Sum of the diagonal equals the sum of eigenvalues. | Total variance, FID, regularizers. `01/03` |
| Eigenvector and eigenvalue | $`A\mathbf{v}=\lambda\mathbf{v}`$ | Directions that $`A`$ only stretches (by $`\lambda`$) and never rotates. | PCA, stability analysis, PageRank. `01/03`, `01/10` |
| Characteristic equation | $`\det(A-\lambda I)=0`$ | How eigenvalues are found by hand. | Teaching eigenvalues. `01/03` |
| Eigendecomposition | $`A=Q\Lambda Q^{-1}`$ (symmetric: $`A=Q\Lambda Q^{\top}`$) | Rewrite $`A`$ in its eigen-basis. $`\Lambda`$ holds the eigenvalues. | Covariance, PCA, spectral clustering. `01/10` |
| Singular value decomposition (SVD) | $`A=U\Sigma V^{\top}`$ | Any matrix is rotate ($`V^{\top}`$), scale ($`\Sigma`$), rotate ($`U`$). | Compression, PCA, pseudo-inverse, LoRA intuition. `01/11` |
| Best rank-$`k`$ approximation | $`A_k=\sum_{i=1}^{k}\sigma_i\mathbf{u}_i\mathbf{v}_i^{\top}`$ | Keep the $`k`$ largest singular values (Eckart-Young). The optimal low-rank copy of $`A`$. | Image compression, LoRA, embedding compression. `01/11`, `11/08` |
| Pseudo-inverse | $`A^{+}=V\Sigma^{+}U^{\top}`$ | The best "inverse" for non-square or singular matrices. | Least squares. `01/11` |
| Projection onto a vector | $`\mathrm{proj}_{\mathbf{b}}\mathbf{a}=\dfrac{\mathbf{a}\cdot\mathbf{b}}{\mathbf{b}\cdot\mathbf{b}}\,\mathbf{b}`$ | The shadow of $`\mathbf{a}`$ on the line through $`\mathbf{b}`$. | Gram-Schmidt, least squares, PCA. `01/01` |
| Projection matrix | $`P=A(A^{\top}A)^{-1}A^{\top}`$ | Projects any vector onto the column space of $`A`$. | Linear regression geometry. `01/17` |
| Orthogonal matrix | $`Q^{\top}Q=I`$ | Columns are perpendicular unit vectors. Preserves lengths and angles. | Rotations, RoPE, orthogonal initialization. `01/03` |
| 2D rotation | $`x'=x\cos\theta-y\sin\theta,\;\; y'=x\sin\theta+y\cos\theta`$ | Rotate a point by angle $`\theta`$. | Rotary positional embedding (RoPE) rotates pairs of features this way. `01/03`, `07/04` |
| Covariance matrix | $`\Sigma=\dfrac{1}{n-1}\sum_{i=1}^{n}(\mathbf{x}_i-\bar{\mathbf{x}})(\mathbf{x}_i-\bar{\mathbf{x}})^{\top}`$ | How features vary together. Diagonal = variances. | PCA, Mahalanobis distance, Gaussian models. `01/10`, `01/15` |
| PCA objective | $`\max_{\lVert\mathbf{w}\rVert=1}\mathbf{w}^{\top}\Sigma\mathbf{w}`$ | The direction of maximum variance is the top eigenvector of $`\Sigma`$. | Dimensionality reduction. `01/10` |
| Explained variance ratio | $`\dfrac{\lambda_k}{\sum_j\lambda_j}`$ | Share of the total variance carried by component $`k`$. | Choosing how many components to keep. `01/10` |
| Gram matrix | $`G=XX^{\top},\;\;G_{ij}=\mathbf{x}_i\cdot\mathbf{x}_j`$ | All pairwise dot products at once. | Attention scores $`QK^{\top}`$, kernel methods, CLIP similarity matrix. `07/02` |
| Condition number | $`\kappa(A)=\dfrac{\sigma_{\max}}{\sigma_{\min}}`$ | How much errors get amplified when solving $`A\mathbf{x}=\mathbf{b}`$. Large means unstable. | Numerical stability, ill-conditioned problems. `01/13`, `01/17` |
| Linear system | $`A\mathbf{x}=\mathbf{b}\;\Rightarrow\;\mathbf{x}=A^{-1}\mathbf{b}`$ | Find the input that produces a given output. | Least squares, Gaussian elimination, LU. `01/17` |
| Batched matrix multiply | $`C_{bij}=\sum_{k}A_{bik}B_{bkj}`$ | One matmul per batch item, in parallel. | Multi-head attention, `einsum`. `01/12` |

---

## 2. Norms and distances

For the example vector $`\mathbf{x}=[3,-4]`$: L1 = 7, L2 = 5, L-infinity = 4.

| Name | Formula | Meaning | Where used |
|---|---|---|---|
| L1 norm (Manhattan) | $`\lVert\mathbf{x}\rVert_1=\sum_i\lvert x_i\rvert`$ | Total absolute size. Encourages exact zeros (sparsity). | Lasso, L1 regularization, MAE. `01/14` |
| L2 norm (Euclidean) | $`\lVert\mathbf{x}\rVert_2=\sqrt{\sum_ix_i^2}`$ | Straight-line length. | Weight decay, normalization, gradient clipping. `01/14` |
| Lp norm | $`\lVert\mathbf{x}\rVert_p=\left(\sum_i\lvert x_i\rvert^p\right)^{1/p}`$ | General family. $`p=1`$ and $`p=2`$ are the common cases. | Minkowski distance. `01/14` |
| L-infinity norm | $`\lVert\mathbf{x}\rVert_\infty=\max_i\lvert x_i\rvert`$ | The largest entry. | Adversarial robustness, Chebyshev distance. `01/14` |
| Frobenius norm | $`\lVert A\rVert_F=\sqrt{\sum_{i,j}A_{ij}^2}`$ | L2 norm of a matrix flattened into a vector. | Weight decay on matrices, LoRA analysis. `01/14` |
| Spectral norm | $`\lVert A\rVert_2=\sigma_{\max}(A)`$ | Largest stretch the matrix can apply. | Lipschitz control, spectral normalization in GANs. `01/14` |
| Euclidean distance | $`d(\mathbf{a},\mathbf{b})=\lVert\mathbf{a}-\mathbf{b}\rVert_2`$ | Straight-line distance. | k-NN, k-means. `02/06` |
| Manhattan distance | $`d(\mathbf{a},\mathbf{b})=\sum_i\lvert a_i-b_i\rvert`$ | City-block distance. | k-NN with sparse or high-dimensional data. `01/14` |
| Cosine distance | $`d=1-\cos\theta`$ | 0 when the vectors point the same way. | Text and embedding retrieval. `01/14`, `05/14` |
| Mahalanobis distance | $`d=\sqrt{(\mathbf{x}-\boldsymbol\mu)^{\top}\Sigma^{-1}(\mathbf{x}-\boldsymbol\mu)}`$ | Distance measured in units of the data's own spread and correlations. | Anomaly detection, Gaussian classifiers. `01/14`, `02/16` |
| Hamming distance | $`d=\sum_i\mathbb{1}[a_i\neq b_i]`$ | Number of positions that differ. | Binary codes, hashing. `01/14` |
| Jaccard similarity | $`J(A,B)=\dfrac{\lvert A\cap B\rvert}{\lvert A\cup B\rvert}`$ | Overlap of two sets divided by their union. | Near-duplicate detection, set overlap metrics, IoU. `01/14` |

---

## 3. Calculus, partial derivatives and backpropagation

| Name | Formula | Meaning | Where used |
|---|---|---|---|
| Derivative | $`f'(x)=\lim_{h\to0}\dfrac{f(x+h)-f(x)}{h}`$ | Slope: how fast the output changes when the input changes a tiny bit. | Everything that learns. `01/04` |
| Partial derivative | $`\dfrac{\partial f}{\partial x_i}=\lim_{h\to0}\dfrac{f(\ldots,x_i+h,\ldots)-f(\ldots,x_i,\ldots)}{h}`$ | Slope along one input while all other inputs are held fixed. | One weight's effect on the loss. `01/04` |
| Gradient | $`\nabla f=\left(\dfrac{\partial f}{\partial x_1},\dots,\dfrac{\partial f}{\partial x_n}\right)`$ | Vector of all partial derivatives. Points in the steepest-uphill direction. | Gradient descent. `01/04` |
| Directional derivative | $`D_{\mathbf{u}}f=\nabla f\cdot\mathbf{u}`$ | Slope in direction $`\mathbf{u}`$ (a unit vector). Largest when $`\mathbf{u}`$ follows the gradient. | Why steepest descent works. `01/04` |
| Jacobian | $`J_{ij}=\dfrac{\partial f_i}{\partial x_j}`$ | Matrix of all partials of a vector function. | Backprop through layers, normalizing flows. `01/05` |
| Hessian | $`H_{ij}=\dfrac{\partial^2 f}{\partial x_i\,\partial x_j}`$ | Matrix of second derivatives (curvature). | Newton's method, convexity checks, loss landscape. `01/08`, `01/18` |
| Chain rule (one variable) | $`\dfrac{dz}{dx}=\dfrac{dz}{dy}\cdot\dfrac{dy}{dx}`$ | Slopes multiply along a chain of functions. | The core of backpropagation. `01/05` |
| Chain rule (many variables) | $`\dfrac{\partial\mathcal{L}}{\partial x_i}=\sum_j\dfrac{\partial\mathcal{L}}{\partial y_j}\dfrac{\partial y_j}{\partial x_i}`$ | Sum the effect over every path from $`x_i`$ to the loss. | Autodiff, backprop. `01/05`, `03/03` |
| Vector-Jacobian product | $`\bar{\mathbf{x}}=J^{\top}\bar{\mathbf{y}}`$ | Reverse-mode autodiff: push the gradient backwards by multiplying with $`J^{\top}`$. | PyTorch `backward()`, JAX `grad`. `01/05` |
| Numerical gradient | $`\dfrac{f(x+h)-f(x-h)}{2h}`$ | Central difference. Slow but good for checking your backprop. | Gradient checking. `01/05`, `03/13` |
| Taylor expansion | $`f(\mathbf{x}+\boldsymbol\Delta)\approx f(\mathbf{x})+\nabla f^{\top}\boldsymbol\Delta+\tfrac12\boldsymbol\Delta^{\top}H\boldsymbol\Delta`$ | A function is locally a plane plus a bowl. | Why gradient descent and Newton steps work. `01/04`, `01/08` |
| Gradient descent step | $`\theta\leftarrow\theta-\eta\,\nabla_\theta\mathcal{L}`$ | Move a little downhill. | All training. `01/08`, `03/06` |
| Newton's method | $`\theta\leftarrow\theta-H^{-1}\nabla_\theta\mathcal{L}`$ | Use curvature to take a smarter step. Too expensive for big nets. | Second-order optimization, L-BFGS. `01/08` |
| Lagrangian | $`\mathcal{L}(x,\lambda)=f(x)+\lambda\,g(x)`$ | Optimize $`f`$ subject to $`g(x)=0`$. | SVM derivation, constrained optimization. `01/18`, `02/05` |
| Convexity | $`f(\lambda x+(1-\lambda)y)\le\lambda f(x)+(1-\lambda)f(y)`$ | A bowl-shaped function: any local minimum is the global one. | Linear and logistic regression, SVM. `01/18` |
| Power, exp, log | $`\dfrac{d}{dx}x^n=nx^{n-1},\;\;\dfrac{d}{dx}e^x=e^x,\;\;\dfrac{d}{dx}\ln x=\dfrac1x`$ | The three derivatives you use most. | Loss and activation derivatives. `01/04` |
| Sigmoid derivative | $`\sigma'(z)=\sigma(z)\,(1-\sigma(z))`$ | Peaks at 0.25 and vanishes for large $`\lvert z\rvert`$ (vanishing gradients). | Logistic regression, LSTM gates. `03/04` |
| Tanh derivative | $`\tanh'(z)=1-\tanh^2(z)`$ | Peaks at 1. | RNN backprop. `03/04` |
| ReLU derivative | $`\mathrm{ReLU}'(z)=\mathbb{1}[z>0]`$ | Gradient passes through where the unit is active, blocked elsewhere. | Dead-ReLU problem. `03/04` |
| Softmax Jacobian | $`\dfrac{\partial p_i}{\partial z_j}=p_i(\delta_{ij}-p_j)`$ | How each probability changes when each logit changes. ($`\delta_{ij}`$ is 1 if $`i=j`$, else 0.) | Attention backward pass. `01/05`, `07/02` |
| Softmax + cross-entropy gradient | $`\dfrac{\partial\mathcal{L}}{\partial z_i}=p_i-y_i`$ | A very clean result: prediction minus target. | Classification training. `03/03`, `03/05` |
| MSE gradient | $`\dfrac{\partial}{\partial\hat y}\dfrac1n\sum(\hat y-y)^2=\dfrac2n(\hat y-y)`$ | Gradient is proportional to the error. | Regression. `02/02` |
| Linear layer gradients | $`\dfrac{\partial\mathcal{L}}{\partial W}=\boldsymbol\delta\,\mathbf{x}^{\top},\;\;\dfrac{\partial\mathcal{L}}{\partial\mathbf{x}}=W^{\top}\boldsymbol\delta,\;\;\dfrac{\partial\mathcal{L}}{\partial\mathbf{b}}=\boldsymbol\delta`$ | With $`\boldsymbol\delta=\partial\mathcal{L}/\partial\mathbf{y}`$ the error arriving at the layer output. | Backprop for dense layers. `03/03` |
| Backprop recursion | $`\boldsymbol\delta^{(l)}=\left(W^{(l+1)\top}\boldsymbol\delta^{(l+1)}\right)\odot f'(\mathbf{z}^{(l)})`$ | Error at layer $`l`$ comes from the layer above, gated by the activation slope. | Training any feed-forward network. `03/03` |
| Gradient clipping | $`\mathbf{g}\leftarrow\mathbf{g}\cdot\min\!\left(1,\dfrac{c}{\lVert\mathbf{g}\rVert}\right)`$ | Rescale the gradient if its length exceeds $`c`$. | Stabilizing RNN and LLM training. `03/06`, `10/04` |

---

## 4. Probability and statistics

| Name | Formula | Meaning | Where used |
|---|---|---|---|
| Probability axioms | $`0\le P(A)\le1,\;\;P(\Omega)=1,\;\;P(A\cup B)=P(A)+P(B)-P(A\cap B)`$ | The rules every probability obeys. | Everything below. `01/06` |
| Conditional probability | $`P(A\mid B)=\dfrac{P(A\cap B)}{P(B)}`$ | Probability of $`A`$ once you know $`B`$ happened. | Language models: $`P(\text{next}\mid\text{context})`$. `01/06` |
| Product (chain) rule | $`P(A,B)=P(A\mid B)\,P(B)`$ | Joint = conditional x marginal. | Autoregressive factorization. `01/06`, `07/07` |
| Independence | $`P(A,B)=P(A)\,P(B)`$ | Knowing one tells you nothing about the other. | Naive Bayes assumption. `02/14` |
| Law of total probability | $`P(B)=\sum_iP(B\mid A_i)P(A_i)`$ | Add up all the ways $`B`$ can happen. | Bayes denominator. `01/07` |
| Bayes' theorem | $`P(A\mid B)=\dfrac{P(B\mid A)\,P(A)}{P(B)}`$ | Update a belief (prior) using evidence (likelihood) to get a posterior. | Spam filters, medical tests, Bayesian inference. `01/07` |
| Expectation | $`\mathbb{E}[X]=\sum_xx\,P(x)`$ (continuous: $`\int x\,p(x)\,dx`$) | The probability-weighted average. | Loss as an expected value, RL returns. `01/06` |
| Variance | $`\mathrm{Var}(X)=\mathbb{E}[(X-\mathbb{E}X)^2]=\mathbb{E}[X^2]-(\mathbb{E}X)^2`$ | How spread out a variable is. | Initialization, normalization, bias-variance. `01/06`, `01/15` |
| Standard deviation | $`\sigma=\sqrt{\mathrm{Var}(X)}`$ | Spread in the original units. | z-scores, confidence intervals. `01/15` |
| Sample variance (unbiased) | $`s^2=\dfrac{1}{n-1}\sum_i(x_i-\bar x)^2`$ | Dividing by $`n-1`$ corrects the bias of estimating the mean from the same data. | Statistics. `01/15` |
| Covariance | $`\mathrm{Cov}(X,Y)=\mathbb{E}[(X-\mu_X)(Y-\mu_Y)]`$ | Do the two move together? | Covariance matrix, PCA. `01/15` |
| Correlation | $`\rho=\dfrac{\mathrm{Cov}(X,Y)}{\sigma_X\sigma_Y}`$ | Covariance scaled to $`[-1,1]`$. | Feature selection. `02/18` |
| Gaussian density | $`p(x)=\dfrac{1}{\sigma\sqrt{2\pi}}\exp\!\left(-\dfrac{(x-\mu)^2}{2\sigma^2}\right)`$ | The bell curve. | Noise models, initialization, diffusion, VAE. `01/06` |
| Multivariate Gaussian | $`p(\mathbf{x})=\dfrac{1}{\sqrt{(2\pi)^d\det\Sigma}}\exp\!\left(-\tfrac12(\mathbf{x}-\boldsymbol\mu)^{\top}\Sigma^{-1}(\mathbf{x}-\boldsymbol\mu)\right)`$ | The bell curve in $`d`$ dimensions. | GMM, Gaussian processes, anomaly detection. `01/06`, `02/07` |
| Bernoulli | $`P(x)=p^x(1-p)^{1-x}`$ | One coin flip. | Binary classification output. `01/06` |
| Binomial | $`P(k)=\binom nkp^k(1-p)^{n-k}`$ | Number of successes in $`n`$ flips. | A/B tests, dropout statistics. `01/06` |
| Categorical | $`P(x=k)=p_k,\;\;\sum_kp_k=1`$ | One roll of a $`K`$-sided die. | Next-token distribution (softmax). `01/06` |
| Poisson | $`P(k)=\dfrac{\lambda^ke^{-\lambda}}{k!}`$ | Counts of rare events per interval. | Arrival rates, traffic. `01/06`, `01/22` |
| Exponential | $`p(x)=\lambda e^{-\lambda x}`$ | Waiting time between Poisson events. | Queues, inter-arrival times. `01/22` |
| Beta | $`p(\theta)\propto\theta^{a-1}(1-\theta)^{b-1}`$ | A distribution over probabilities. Conjugate prior of Bernoulli. | Bayesian A/B testing. `01/07` |
| Maximum likelihood (MLE) | $`\hat\theta=\arg\max_\theta\sum_i\log p(x_i\mid\theta)`$ | Choose the parameters that make the data most probable. | Why we minimize cross-entropy. `01/06`, `02/03` |
| MAP estimate | $`\hat\theta=\arg\max_\theta\left[\sum_i\log p(x_i\mid\theta)+\log p(\theta)\right]`$ | MLE plus a prior. A Gaussian prior equals L2 regularization, a Laplace prior equals L1. | Regularization view. `01/07`, `03/07` |
| MLE links | Gaussian noise $`\Rightarrow`$ MSE; Bernoulli $`\Rightarrow`$ binary cross-entropy; Categorical $`\Rightarrow`$ cross-entropy | Each common loss is a negative log-likelihood of an assumed noise model. | Choosing a loss. `03/05` |
| Law of large numbers | $`\bar X_n\to\mu`$ as $`n\to\infty`$ | Averages converge to the true mean. | Monte Carlo, mini-batch estimates. `01/15` |
| Central limit theorem | $`\bar X_n\approx\mathcal{N}\!\left(\mu,\dfrac{\sigma^2}{n}\right)`$ | Averages are approximately Gaussian whatever the data. | Confidence intervals. `01/15` |
| Standard error | $`\mathrm{SE}=\dfrac{s}{\sqrt n}`$ | The uncertainty of a sample mean. Four times the data halves it. | Comparing models on a test set. `01/15` |
| z-score | $`z=\dfrac{x-\mu}{\sigma}`$ | How many standard deviations from the mean. | Standardization, anomaly detection. `02/08`, `02/16` |
| Confidence interval | $`\bar x\pm z_{\alpha/2}\dfrac{s}{\sqrt n}`$ | A range likely to contain the true mean. | Reporting benchmark scores. `01/15` |
| t-statistic | $`t=\dfrac{\bar x-\mu_0}{s/\sqrt n}`$ | How far a sample mean is from a claimed value, in standard errors. | A/B tests. `01/15` |
| Bonferroni correction | $`\alpha_{\text{adj}}=\dfrac{\alpha}{m}`$ | Be stricter when you run $`m`$ tests at once. | Multiple comparisons. `01/15` |
| Standardization | $`x'=\dfrac{x-\mu}{\sigma}`$ | Zero mean, unit variance. | Feature scaling. `02/08` |
| Min-max scaling | $`x'=\dfrac{x-x_{\min}}{x_{\max}-x_{\min}}`$ | Squeeze into $`[0,1]`$. | Feature scaling, image pixels. `02/08` |

---

## 5. Sampling, Markov chains and stochastic processes

| Name | Formula | Meaning | Where used |
|---|---|---|---|
| Inverse transform sampling | $`x=F^{-1}(u),\;\;u\sim\mathrm{Uniform}(0,1)`$ | Turn a uniform random number into a sample of any distribution with a known CDF $`F`$. | Basic sampling. `01/16` |
| Rejection sampling | accept with probability $`\dfrac{p(x)}{M\,q(x)}`$ | Draw from an easy proposal $`q`$, keep samples in proportion to the target $`p`$. | Sampling hard distributions. `01/16` |
| Importance sampling | $`\mathbb{E}_p[f]=\mathbb{E}_q\!\left[f(x)\dfrac{p(x)}{q(x)}\right]`$ | Reweight samples from $`q`$ to estimate averages under $`p`$. | Off-policy RL, PPO ratio. `01/16`, `09/08` |
| Metropolis acceptance | $`a=\min\!\left(1,\dfrac{p(x')}{p(x)}\right)`$ | Accept a random move if it goes uphill, sometimes if it goes downhill. | MCMC. `01/16` |
| Reparameterization trick | $`z=\mu+\sigma\epsilon,\;\;\epsilon\sim\mathcal{N}(0,1)`$ | Move the randomness outside so gradients can flow through $`\mu`$ and $`\sigma`$. | VAE, diffusion. `08/02` |
| Gumbel-max trick | $`\arg\max_i(\log p_i+g_i),\;\;g_i=-\log(-\log u_i)`$ | Sample from a categorical distribution using argmax. | Differentiable sampling, token sampling. `01/16` |
| Markov property | $`P(s_{t+1}\mid s_t,s_{t-1},\dots)=P(s_{t+1}\mid s_t)`$ | The future depends only on the present. | MDPs, HMMs, MCMC. `01/22`, `09/01` |
| Transition matrix | $`\pi_{t+1}=\pi_tP`$ | Evolve a state distribution one step. Each row of $`P`$ sums to 1. | Markov chains. `01/22` |
| Stationary distribution | $`\pi=\pi P`$ | The distribution that no longer changes. | PageRank, MCMC. `01/22`, `01/21` |
| Poisson process | $`N(t)\sim\mathrm{Poisson}(\lambda t)`$ | Random arrivals at a constant average rate. | Queueing, request traffic. `01/22` |
| Brownian motion | $`W_t-W_s\sim\mathcal{N}(0,t-s)`$ | Random walk in continuous time. | Diffusion models, SDEs. `01/22`, `08/06` |

---

## 6. Information theory and numerical stability

| Name | Formula | Meaning | Where used |
|---|---|---|---|
| Information (surprise) | $`I(x)=-\log p(x)`$ | Rare events carry more information. | Basis of the losses below. `01/09` |
| Entropy | $`H(p)=-\sum_xp(x)\log p(x)`$ | Average surprise: how uncertain a distribution is. Maximum for a uniform distribution. | Decision trees, sampling temperature analysis. `01/09` |
| Cross-entropy | $`H(p,q)=-\sum_xp(x)\log q(x)`$ | Cost of describing data from $`p`$ with a model $`q`$. | The classification and language-model loss. `01/09`, `03/05` |
| KL divergence | $`D_{KL}(p\,\Vert\,q)=\sum_xp(x)\log\dfrac{p(x)}{q(x)}=H(p,q)-H(p)`$ | How different $`q`$ is from $`p`$. Not symmetric, never negative. | VAE, RLHF KL penalty, distillation. `01/09`, `08/02` |
| Jensen-Shannon divergence | $`\mathrm{JS}(p,q)=\tfrac12D_{KL}(p\Vert m)+\tfrac12D_{KL}(q\Vert m),\;\;m=\tfrac{p+q}2`$ | A symmetric, bounded version of KL. | Original GAN objective. `01/09`, `08/03` |
| Mutual information | $`I(X;Y)=H(X)-H(X\mid Y)`$ | How much knowing $`Y`$ reduces uncertainty about $`X`$. | Feature selection, InfoNCE. `01/09`, `02/18` |
| Information gain | $`\mathrm{IG}=H(\text{parent})-\sum_k\dfrac{n_k}{n}H(\text{child}_k)`$ | Entropy removed by a split. | Decision trees. `02/04` |
| Perplexity | $`\mathrm{PPL}=\exp\!\left(-\dfrac1N\sum_{t=1}^{N}\log p(x_t\mid x_{<t})\right)`$ | The effective number of equally likely next tokens. Lower is better. | Language-model evaluation. `05/27`, `10/10` |
| Bits per byte / token | $`\mathrm{bpb}=\dfrac{\text{loss in nats}}{\ln2\cdot\text{bytes per token}}`$ | Tokenizer-independent way to compare language models. | Pre-training comparison. `10/10` |
| Wasserstein-1 distance | $`W_1(p,q)=\inf_{\gamma}\mathbb{E}_{(x,y)\sim\gamma}\lVert x-y\rVert`$ | The cost of moving one distribution's mass to match the other. | WGAN. `08/03` |
| Softmax | $`\mathrm{softmax}(z)_i=\dfrac{e^{z_i}}{\sum_je^{z_j}}`$ | Turns any scores (logits) into probabilities that sum to 1. | Classification outputs, attention weights, routers. `03/04`, `07/02` |
| Softmax with temperature | $`p_i=\dfrac{e^{z_i/T}}{\sum_je^{z_j/T}}`$ | $`T<1`$ sharpens, $`T>1`$ flattens. | Sampling, distillation. `10/12` |
| Stable softmax | $`\mathrm{softmax}(z)=\mathrm{softmax}(z-\max_jz_j)`$ | Subtracting a constant does not change the result but prevents overflow. | Every real implementation. `01/13` |
| Log-sum-exp | $`\log\sum_ie^{z_i}=m+\log\sum_ie^{z_i-m},\;\;m=\max_iz_i`$ | Stable way to compute log of a sum of exponentials. | Log-softmax, cross-entropy, router z-loss. `01/13` |
| Log-softmax | $`\log\mathrm{softmax}(z)_i=z_i-\log\sum_je^{z_j}`$ | Avoids taking the log of a tiny probability. | `cross_entropy` implementations. `01/13` |
| Sigmoid | $`\sigma(z)=\dfrac{1}{1+e^{-z}}`$ | Squashes a score into $`(0,1)`$. | Binary probabilities, gates. `03/04` |
| Logit | $`\mathrm{logit}(p)=\ln\dfrac{p}{1-p}`$ | Inverse of sigmoid: the log-odds. | Logistic regression. `02/03` |
| Stable BCE with logits | $`\max(z,0)-zy+\ln\!\left(1+e^{-\lvert z\rvert}\right)`$ | Binary cross-entropy computed directly from the logit without overflow. | `BCEWithLogitsLoss`. `01/13` |
| Machine epsilon | $`\epsilon_{\text{mach}}\approx1.19\times10^{-7}`$ (float32), $`\approx 9.8\times10^{-4}`$ (float16 spacing near 1) | The smallest relative gap a float can represent. | Why `eps` appears in Adam and LayerNorm. `01/13` |

---

## 7. Activation functions

| Name | Formula | Meaning | Where used |
|---|---|---|---|
| Sigmoid | $`\sigma(z)=\dfrac{1}{1+e^{-z}}`$ | Smooth 0-to-1 squashing. Saturates at the ends. | Output of binary classifiers, LSTM gates. `03/04` |
| Tanh | $`\tanh(z)=\dfrac{e^z-e^{-z}}{e^z+e^{-z}}`$ | Smooth -1-to-1 squashing, zero-centered. | RNN hidden state. `03/04` |
| ReLU | $`\mathrm{ReLU}(z)=\max(0,z)`$ | Passes positives, kills negatives. Cheap and non-saturating. | Default in CNNs and the original Transformer FFN. `03/04` |
| Leaky ReLU | $`\max(\alpha z,z),\;\;\alpha\approx0.01`$ | A small slope for negatives avoids dead units. | GANs, CNNs. `03/04` |
| ELU | $`z`$ for $`z>0`$, $`\alpha(e^z-1)`$ for $`z\le0`$ | Smooth version of Leaky ReLU. | Some CNNs. `03/04` |
| GELU | $`z\,\Phi(z)\approx0.5z\left(1+\tanh\!\left[\sqrt{2/\pi}\,(z+0.044715z^3)\right]\right)`$ | Smooth ReLU; $`\Phi`$ is the Gaussian CDF. | BERT, GPT-2. `03/04`, `07/06` |
| SiLU / Swish | $`\mathrm{SiLU}(z)=z\,\sigma(z)`$ | Smooth, self-gated. | Llama FFN, EfficientNet. `03/04` |
| Softplus | $`\ln(1+e^z)`$ | Smooth ReLU that is always positive. | Variances, rates. `03/04` |
| GLU | $`\mathrm{GLU}(x)=(xW)\odot\sigma(xV)`$ | One branch gates the other. | Gated FFNs. `10/14` |
| SwiGLU | $`\mathrm{FFN}(x)=\big(\mathrm{SiLU}(xW_1)\odot xW_3\big)W_2`$ | Gated FFN with three matrices. | Llama, DeepSeek, Qwen. `10/14` |

---

## 8. Loss functions

| Name | Formula | Meaning | Where used |
|---|---|---|---|
| MSE | $`\mathcal{L}=\dfrac1n\sum_i(\hat y_i-y_i)^2`$ | Squared error. Punishes large errors heavily. | Regression, diffusion noise prediction. `03/05` |
| RMSE | $`\sqrt{\dfrac1n\sum_i(\hat y_i-y_i)^2}`$ | MSE in the original units. | Reporting regression error. `02/09` |
| MAE | $`\dfrac1n\sum_i\lvert\hat y_i-y_i\rvert`$ | Average absolute error. More robust to outliers. | Regression. `03/05` |
| Huber loss | $`\tfrac12e^2`$ if $`\lvert e\rvert\le\delta`$, else $`\delta(\lvert e\rvert-\tfrac12\delta)`$, with $`e=\hat y-y`$ | Quadratic for small errors, linear for big ones. | Robust regression, DQN. `03/05`, `09/05` |
| Binary cross-entropy | $`\mathcal{L}=-\big[y\log\hat p+(1-y)\log(1-\hat p)\big]`$ | Log-likelihood of a Bernoulli label. | Binary classification, multi-label. `03/05` |
| Categorical cross-entropy | $`\mathcal{L}=-\sum_{k}y_k\log\hat p_k`$ | With a one-hot label this is $`-\log\hat p_{\text{true class}}`$. | Classification. `03/05` |
| Language-model loss | $`\mathcal{L}=-\dfrac1T\sum_{t=1}^{T}\log p_\theta(x_t\mid x_{<t})`$ | Average negative log-probability of the actual next token. | GPT pre-training, SFT. `07/07`, `10/04` |
| Label smoothing | $`y'_k=(1-\epsilon)\,y_k+\dfrac{\epsilon}{K}`$ | Soften one-hot targets to reduce over-confidence. | Transformer training. `03/05` |
| Focal loss | $`\mathcal{L}=-\alpha(1-p_t)^\gamma\log p_t`$ | Down-weights easy examples so rare, hard ones dominate. | Object detection, imbalanced data. `04/06`, `02/17` |
| Hinge loss | $`\max(0,\,1-y\,f(\mathbf{x}))`$ with $`y\in\{-1,+1\}`$ | Zero once the example is correct with margin 1. | SVM. `02/05` |
| Contrastive (pair) loss | $`y\,d^2+(1-y)\max(0,m-d)^2`$ | Pull similar pairs together, push dissimilar pairs at least margin $`m`$ apart. | Siamese networks. `04/20` |
| Triplet loss | $`\max\big(0,\;d(a,p)-d(a,n)+m\big)`$ | The anchor must be closer to the positive than to the negative by margin $`m`$. | Face recognition, retrieval. `04/20` |
| InfoNCE | $`\mathcal{L}_i=-\log\dfrac{\exp(s_{ii}/\tau)}{\sum_j\exp(s_{ij}/\tau)}`$ | Pick the right partner out of a batch. $`s`$ is cosine similarity, $`\tau`$ a temperature. | CLIP, SimCLR, embedding models. `04/18`, `05/22` |
| Dice loss | $`1-\dfrac{2\lvert A\cap B\rvert}{\lvert A\rvert+\lvert B\rvert}`$ | Overlap-based loss. | Segmentation. `04/07` |
| Regularized objective | $`\mathcal{L}_{\text{total}}=\mathcal{L}_{\text{data}}+\lambda\,R(\theta)`$ | Data fit plus a penalty on complexity. | Almost every model. `03/07` |
| Multi-token prediction | $`\mathcal{L}=\sum_{k=1}^{K}-\log p(x_{t+k}\mid x_{\le t})`$ | Predict several future tokens at once. | DeepSeek-V3 style training. `10/18` |

---

## 9. Optimizers, schedules, regularization and normalization

| Name | Formula | Meaning | Where used |
|---|---|---|---|
| SGD | $`\theta\leftarrow\theta-\eta\,\mathbf{g}`$ | Step against the mini-batch gradient. | Baseline. `03/06` |
| Momentum | $`\mathbf{v}\leftarrow\beta\mathbf{v}+\mathbf{g},\;\;\theta\leftarrow\theta-\eta\mathbf{v}`$ | A rolling ball that keeps its velocity. | SGD with momentum. `03/06` |
| Nesterov momentum | $`\mathbf{g}=\nabla\mathcal{L}(\theta-\eta\beta\mathbf{v})`$ | Look ahead before computing the gradient. | Vision training. `03/06` |
| AdaGrad | $`G\leftarrow G+\mathbf{g}^2,\;\;\theta\leftarrow\theta-\dfrac{\eta}{\sqrt G+\epsilon}\mathbf{g}`$ | Per-parameter learning rates that shrink for frequently updated weights. | Sparse features. `03/06` |
| RMSProp | $`s\leftarrow\rho s+(1-\rho)\mathbf{g}^2,\;\;\theta\leftarrow\theta-\dfrac{\eta}{\sqrt s+\epsilon}\mathbf{g}`$ | AdaGrad with a moving average. | RNN training. `03/06` |
| Adam | $`m\leftarrow\beta_1m+(1-\beta_1)g,\;\;v\leftarrow\beta_2v+(1-\beta_2)g^2,\;\;\hat m=\dfrac{m}{1-\beta_1^t},\;\;\hat v=\dfrac{v}{1-\beta_2^t},\;\;\theta\leftarrow\theta-\eta\dfrac{\hat m}{\sqrt{\hat v}+\epsilon}`$ | Momentum plus per-parameter scaling, with bias correction for the first steps. Defaults $`\beta_1=0.9,\beta_2=0.999`$. | The default optimizer. `03/06` |
| AdamW | $`\theta\leftarrow\theta-\eta\left(\dfrac{\hat m}{\sqrt{\hat v}+\epsilon}+\lambda\theta\right)`$ | Adam with weight decay applied directly to the weights, not through the gradient. | LLM and ViT training. `03/06`, `10/04` |
| Step decay | $`\eta_t=\eta_0\,\gamma^{\lfloor t/s\rfloor}`$ | Cut the learning rate every $`s`$ steps. | Classic CNN training. `03/09` |
| Cosine schedule | $`\eta_t=\eta_{\min}+\tfrac12(\eta_{\max}-\eta_{\min})\left(1+\cos\dfrac{\pi t}{T}\right)`$ | Smooth decay from the maximum to the minimum. | LLM pre-training. `03/09`, `10/04` |
| Linear warmup | $`\eta_t=\eta_{\max}\dfrac{t}{T_w}`$ for $`t\le T_w`$ | Start small so early updates do not blow up. | Transformers. `03/09` |
| Inverse-sqrt schedule | $`\eta_t=d_{model}^{-0.5}\min\!\left(t^{-0.5},\;t\,T_w^{-1.5}\right)`$ | The original Transformer schedule. | "Attention Is All You Need". `03/09`, `07/05` |
| L2 regularization / weight decay | $`\mathcal{L}+\lambda\lVert\theta\rVert_2^2`$ | Punish large weights. | Almost everywhere. `03/07` |
| L1 regularization | $`\mathcal{L}+\lambda\lVert\theta\rVert_1`$ | Pushes many weights to exactly zero. | Lasso, sparse models. `03/07` |
| Elastic net | $`\mathcal{L}+\lambda_1\lVert\theta\rVert_1+\lambda_2\lVert\theta\rVert_2^2`$ | L1 and L2 together. | Regression. `02/02` |
| Dropout (inverted) | $`\tilde{\mathbf{h}}=\dfrac{\mathbf{m}\odot\mathbf{h}}{1-p},\;\;m_i\sim\mathrm{Bernoulli}(1-p)`$ | Randomly zero units in training, rescale so the average stays the same. | Regularization. `03/07` |
| Xavier (Glorot) init | $`\mathrm{Var}(w)=\dfrac{2}{n_{in}+n_{out}}`$ | Keeps signal size stable for tanh and sigmoid. | Default init. `03/08` |
| He (Kaiming) init | $`\mathrm{Var}(w)=\dfrac{2}{n_{in}}`$ | Keeps signal size stable for ReLU. | ReLU networks. `03/08` |
| Batch normalization | $`\hat x=\dfrac{x-\mu_B}{\sqrt{\sigma_B^2+\epsilon}},\;\;y=\gamma\hat x+\beta`$ | Normalize over the batch for each feature, then rescale. | CNNs. `03/07`, `04/03` |
| Layer normalization | $`\mathrm{LN}(\mathbf{x})=\gamma\odot\dfrac{\mathbf{x}-\mu}{\sqrt{\sigma^2+\epsilon}}+\beta`$ | Normalize over the features of one token, independent of batch size. | Transformers. `07/05` |
| RMSNorm | $`\mathrm{RMSNorm}(\mathbf{x})=\dfrac{\mathbf{x}}{\sqrt{\tfrac1d\sum_ix_i^2+\epsilon}}\odot\mathbf{g}`$ | Layer norm without mean subtraction. Cheaper. | Llama, DeepSeek, Qwen. `10/14` |
| Gradient accumulation | $`\mathbf{g}=\dfrac1K\sum_{k=1}^{K}\mathbf{g}_k`$, then one update | Simulate a big batch with several small ones. Effective batch = micro-batch x $`K`$ x GPUs. | Memory-limited training. `10/05` |
| Exponential moving average of weights | $`\theta_{\text{ema}}\leftarrow\beta\theta_{\text{ema}}+(1-\beta)\theta`$ | A smoothed copy of the weights. | Diffusion, GANs. `08/06` |
| Gradient checkpointing | memory $`O(L)\to O(\sqrt L)`$, compute about +33% | Recompute activations in the backward pass instead of storing them. | Large-model training. `10/34` |

---

## 10. Deep learning building blocks

| Name | Formula | Meaning | Where used |
|---|---|---|---|
| Perceptron | $`\hat y=\mathbb{1}[\mathbf{w}\cdot\mathbf{x}+b>0]`$ | A linear threshold unit. | The first neuron. `03/01` |
| Perceptron update | $`\mathbf{w}\leftarrow\mathbf{w}+\eta\,(y-\hat y)\,\mathbf{x}`$ | Nudge the weights toward each misclassified example. | `03/01` |
| Dense layer | $`\mathbf{h}=f(W\mathbf{x}+\mathbf{b})`$ | Linear map then non-linearity. | MLPs. `03/02` |
| Dense layer parameters | $`d_{in}\cdot d_{out}+d_{out}`$ | Weights plus biases. | Model size estimates. `03/02` |
| Convolution (cross-correlation) | $`(I*K)_{ij}=\sum_{m,n}I_{i+m,\,j+n}\,K_{mn}`$ | Slide a small filter over the image and take dot products. | CNNs. `04/02` |
| Convolution output size | $`n_{out}=\left\lfloor\dfrac{n+2p-k}{s}\right\rfloor+1`$ | Input size $`n`$, kernel $`k`$, padding $`p`$, stride $`s`$. | Designing CNNs. `04/02` |
| Convolution parameters | $`k^2\,C_{in}C_{out}+C_{out}`$ | A square $`k\times k`$ kernel per input-output channel pair, plus biases. | CNN size. `04/03` |
| Depthwise-separable parameters | $`k^2C_{in}+C_{in}C_{out}`$ | A per-channel spatial filter then a 1x1 mix. Much smaller. | MobileNet. `04/15` |
| Receptive field growth | $`r_l=r_{l-1}+(k_l-1)\prod_{i<l}s_i`$ | How much of the input one unit can see. | CNN design. `04/03` |
| Max pooling | $`y=\max_{(i,j)\in\text{window}}x_{ij}`$ | Keep the strongest response in each window. | CNNs. `04/03` |
| Residual connection | $`\mathbf{y}=\mathbf{x}+F(\mathbf{x})`$ | Learn a correction and keep an identity path so gradients flow. | ResNet, Transformers. `04/03`, `07/05` |
| RNN cell | $`\mathbf{h}_t=\tanh(W_h\mathbf{h}_{t-1}+W_x\mathbf{x}_t+\mathbf{b})`$ | A hidden state updated at every step. | Sequence models. `05/08` |
| LSTM gates | $`\mathbf{f},\mathbf{i},\mathbf{o}=\sigma(\cdot),\;\;\mathbf{c}_t=\mathbf{f}\odot\mathbf{c}_{t-1}+\mathbf{i}\odot\tilde{\mathbf{c}},\;\;\mathbf{h}_t=\mathbf{o}\odot\tanh(\mathbf{c}_t)`$ | Gates decide what to forget, write and output. | Long sequences. `05/08` |
| Vanishing gradient (BPTT) | $`\dfrac{\partial\mathbf{h}_T}{\partial\mathbf{h}_1}=\prod_{t=2}^{T}\dfrac{\partial\mathbf{h}_t}{\partial\mathbf{h}_{t-1}}`$ | A long product of Jacobians shrinks (or explodes) exponentially. | Why LSTM and attention exist. `05/08`, `05/10` |

---

## 11. Classical machine learning

| Name | Formula | Meaning | Where used |
|---|---|---|---|
| Linear regression | $`\hat y=\mathbf{w}^{\top}\mathbf{x}+b`$ | A weighted sum of the features. | `02/02` |
| Normal equation | $`\hat{\mathbf{w}}=(X^{\top}X)^{-1}X^{\top}\mathbf{y}`$ | The closed-form least-squares solution. | Small regression problems. `02/02`, `01/17` |
| Ridge regression | $`\hat{\mathbf{w}}=(X^{\top}X+\lambda I)^{-1}X^{\top}\mathbf{y}`$ | Least squares with an L2 penalty. Always invertible. | Collinear features. `02/02` |
| Logistic regression | $`P(y=1\mid\mathbf{x})=\sigma(\mathbf{w}^{\top}\mathbf{x}+b)`$ | A linear score turned into a probability. | Classification baseline. `02/03` |
| Gini impurity | $`G=1-\sum_kp_k^2`$ | How mixed the classes are in a node. 0 is pure. | Decision trees (CART). `02/04` |
| Entropy (tree node) | $`H=-\sum_kp_k\log_2p_k`$ | Alternative impurity measure. | Decision trees (ID3). `02/04` |
| SVM margin | $`\text{margin}=\dfrac{2}{\lVert\mathbf{w}\rVert}`$ | Width of the street between classes. Maximize it. | SVM. `02/05` |
| Soft-margin SVM | $`\min\;\tfrac12\lVert\mathbf{w}\rVert^2+C\sum_i\xi_i`$ s.t. $`y_i(\mathbf{w}\cdot\mathbf{x}_i+b)\ge1-\xi_i`$ | Wide margin vs few violations ($`\xi_i`$). $`C`$ sets the trade-off. | SVM. `02/05` |
| RBF kernel | $`K(\mathbf{x},\mathbf{x}')=\exp\!\left(-\gamma\lVert\mathbf{x}-\mathbf{x}'\rVert^2\right)`$ | Similarity that decays with distance. | Non-linear SVM. `02/05` |
| Polynomial kernel | $`K(\mathbf{x},\mathbf{x}')=(\mathbf{x}\cdot\mathbf{x}'+c)^d`$ | Implicit polynomial features. | SVM. `02/05` |
| k-NN prediction | $`\hat y=\mathrm{mode}\{y_i:i\in N_k(\mathbf{x})\}`$ (regression: mean) | Vote among the $`k`$ closest training points. | `02/06` |
| k-means objective | $`J=\sum_{k=1}^{K}\sum_{\mathbf{x}\in C_k}\lVert\mathbf{x}-\boldsymbol\mu_k\rVert^2`$ | Total squared distance to the cluster centers. | Clustering. `02/07` |
| k-means update | $`\boldsymbol\mu_k=\dfrac{1}{\lvert C_k\rvert}\sum_{\mathbf{x}\in C_k}\mathbf{x}`$ | New center = average of its points. | `02/07` |
| Gaussian mixture | $`p(\mathbf{x})=\sum_k\pi_k\,\mathcal{N}(\mathbf{x}\mid\boldsymbol\mu_k,\Sigma_k)`$ | A weighted sum of Gaussians. | Soft clustering, density. `02/07` |
| EM responsibility | $`r_{ik}=\dfrac{\pi_k\mathcal{N}(\mathbf{x}_i\mid\boldsymbol\mu_k,\Sigma_k)}{\sum_j\pi_j\mathcal{N}(\mathbf{x}_i\mid\boldsymbol\mu_j,\Sigma_j)}`$ | Probability that point $`i`$ belongs to component $`k`$. | EM E-step. `02/07` |
| Naive Bayes | $`\hat c=\arg\max_c\left[\log P(c)+\sum_i\log P(x_i\mid c)\right]`$ | Combine the prior with independent per-feature likelihoods. | Text classification. `02/14` |
| Laplace smoothing | $`P(w\mid c)=\dfrac{n_{cw}+\alpha}{n_c+\alpha V}`$ | Add a pseudo-count so unseen words are not zero. | Naive Bayes. `02/14` |
| Bias-variance decomposition | $`\mathbb{E}[(y-\hat f)^2]=\mathrm{Bias}^2+\mathrm{Var}+\sigma^2_{\text{noise}}`$ | Error = systematic error + sensitivity to the data + irreducible noise. | Overfitting analysis. `02/10` |
| Bagging variance | $`\mathrm{Var}(\bar f)=\rho\sigma^2+\dfrac{1-\rho}{B}\sigma^2`$ | Averaging $`B`$ models cuts variance unless they are correlated ($`\rho`$). | Random forests. `02/11` |
| Gradient boosting | $`F_m(\mathbf{x})=F_{m-1}(\mathbf{x})+\eta\,h_m(\mathbf{x}),\;\;h_m\approx-\dfrac{\partial\mathcal{L}}{\partial F}`$ | Each new tree fits the negative gradient (residuals) of the current model. | XGBoost, LightGBM. `02/11` |
| AdaBoost weight | $`\alpha_m=\tfrac12\ln\dfrac{1-\epsilon_m}{\epsilon_m}`$ | A weak learner's vote grows as its error $`\epsilon_m`$ shrinks. | Boosting. `02/11` |
| Class weights | $`w_c=\dfrac{N}{K\,n_c}`$ | Rare classes get larger weights. | Imbalanced data. `02/17` |
| SMOTE | $`\mathbf{x}_{\text{new}}=\mathbf{x}+\lambda(\mathbf{x}_{nn}-\mathbf{x}),\;\;\lambda\in[0,1]`$ | Create a synthetic minority sample between a point and a neighbour. | Imbalanced data. `02/17` |
| Autoregressive AR(1) | $`x_t=\phi\,x_{t-1}+\epsilon_t`$ | Today depends on yesterday plus noise. | Time series. `02/15` |
| Exponential smoothing | $`s_t=\alpha x_t+(1-\alpha)s_{t-1}`$ | A weighted average that favors recent values. | Forecasting, EMA. `02/15` |
| Population Stability Index | $`\mathrm{PSI}=\sum_i(a_i-e_i)\ln\dfrac{a_i}{e_i}`$ | How far the live distribution $`a`$ has drifted from the training one $`e`$. | Drift monitoring. `02/20` |

---

## 12. Evaluation metrics

TP, FP, TN, FN = true positives, false positives, true negatives, false negatives.

| Name | Formula | Meaning | Where used |
|---|---|---|---|
| Accuracy | $`\dfrac{TP+TN}{TP+TN+FP+FN}`$ | Share of correct predictions. Misleading on imbalanced data. | `02/09` |
| Precision | $`\dfrac{TP}{TP+FP}`$ | Of the predicted positives, how many are right. | Spam, retrieval. `02/09` |
| Recall (TPR) | $`\dfrac{TP}{TP+FN}`$ | Of the real positives, how many were found. | Medical screening. `02/09` |
| Specificity | $`\dfrac{TN}{TN+FP}`$ | Of the real negatives, how many were correctly rejected. | `02/09` |
| False-positive rate | $`\dfrac{FP}{FP+TN}`$ | The x-axis of the ROC curve. | `02/09` |
| F1 score | $`F_1=\dfrac{2PR}{P+R}`$ | Harmonic mean of precision and recall. | `02/09` |
| F-beta | $`F_\beta=(1+\beta^2)\dfrac{PR}{\beta^2P+R}`$ | $`\beta>1`$ favors recall, $`\beta<1`$ favors precision. | `02/09` |
| ROC AUC | $`\mathrm{AUC}=P(\text{score}_{\text{pos}}>\text{score}_{\text{neg}})`$ | Chance that a random positive outranks a random negative. | Ranking quality. `02/09` |
| Matthews correlation | $`\mathrm{MCC}=\dfrac{TP\cdot TN-FP\cdot FN}{\sqrt{(TP+FP)(TP+FN)(TN+FP)(TN+FN)}}`$ | A balanced single number for imbalanced data. | `02/17` |
| Balanced accuracy | $`\tfrac12\left(\mathrm{TPR}+\mathrm{TNR}\right)`$ | Average of recall on each class. | `02/17` |
| R-squared | $`R^2=1-\dfrac{\sum(y-\hat y)^2}{\sum(y-\bar y)^2}`$ | Share of the variance the model explains. | Regression. `02/09` |
| MAPE | $`\dfrac{100\%}{n}\sum\left\lvert\dfrac{y-\hat y}{y}\right\rvert`$ | Average percentage error. | Forecasting. `02/15` |
| Brier score | $`\dfrac1n\sum_i(\hat p_i-y_i)^2`$ | Squared error of predicted probabilities. | Calibration. `02/09` |
| Expected calibration error | $`\mathrm{ECE}=\sum_b\dfrac{n_b}{N}\,\lvert\mathrm{acc}_b-\mathrm{conf}_b\rvert`$ | Gap between confidence and accuracy, averaged over bins. | Calibration. `02/09` |
| Cohen's kappa | $`\kappa=\dfrac{p_o-p_e}{1-p_e}`$ | Agreement beyond chance. | Annotator agreement. `05/27` |
| Intersection over Union | $`\mathrm{IoU}=\dfrac{\lvert A\cap B\rvert}{\lvert A\cup B\rvert}`$ | Overlap of two boxes or masks. | Detection, segmentation. `04/06`, `04/07` |
| Average precision / mAP | $`\mathrm{AP}=\int_0^1p(r)\,dr,\;\;\mathrm{mAP}=\dfrac1K\sum_k\mathrm{AP}_k`$ | Area under the precision-recall curve, averaged over classes. | Object detection. `04/06` |
| Recall@k | $`\dfrac{\#\{\text{relevant items in the top }k\}}{\#\{\text{relevant items}\}}`$ | Did the top-$`k`$ results include the right ones? | Retrieval, RAG. `05/14`, `11/06` |
| Mean reciprocal rank | $`\mathrm{MRR}=\dfrac1Q\sum_q\dfrac{1}{\mathrm{rank}_q}`$ | Average of $`1/\text{rank of the first correct result}`$. | Retrieval. `05/14` |
| DCG | $`\mathrm{DCG}@k=\sum_{i=1}^{k}\dfrac{\mathrm{rel}_i}{\log_2(i+1)}`$ | Relevant results earn more credit when ranked higher. | Ranking. `05/14` |
| NDCG | $`\mathrm{NDCG}@k=\dfrac{\mathrm{DCG}@k}{\mathrm{IDCG}@k}`$ | DCG divided by the best possible DCG. | Search, RAG. `05/14`, `11/07` |
| pass@k | $`1-\dfrac{\binom{n-c}{k}}{\binom{n}{k}}`$ | Probability that at least one of $`k`$ samples is correct, from $`n`$ samples with $`c`$ correct. | Code-generation benchmarks. `10/10` |
| BLEU | $`\mathrm{BP}\cdot\exp\!\left(\sum_{n=1}^{4}w_n\log p_n\right),\;\;\mathrm{BP}=\min\!\left(1,e^{1-r/c}\right)`$ | N-gram precision with a brevity penalty. | Machine translation. `05/11` |
| ROUGE-N | $`\dfrac{\#\text{overlapping n-grams}}{\#\text{n-grams in the reference}}`$ | N-gram recall against the reference. | Summarization. `05/12` |
| Edit (Levenshtein) distance | $`d_{i,j}=\min(d_{i-1,j}+1,\;d_{i,j-1}+1,\;d_{i-1,j-1}+[a_i\neq b_j])`$ | Fewest insert, delete and substitute operations. | Spell check, WER. `05/01` |
| Word error rate | $`\mathrm{WER}=\dfrac{S+D+I}{N}`$ | Substitutions, deletions and insertions over the reference word count. | Speech recognition. `06/04`, `06/17` |
| FID | $`\lVert\boldsymbol\mu_1-\boldsymbol\mu_2\rVert^2+\mathrm{tr}\!\left(\Sigma_1+\Sigma_2-2(\Sigma_1\Sigma_2)^{1/2}\right)`$ | Distance between Gaussian fits of real and generated image features. Lower is better. | Image generation. `08/14` |
| CLIP score | $`\max\!\left(100\cdot\cos(\mathbf{e}_{\text{img}},\mathbf{e}_{\text{text}}),\,0\right)`$ | How well an image matches a prompt. | Text-to-image evaluation. `08/14` |
| PSNR | $`10\log_{10}\dfrac{\mathrm{MAX}^2}{\mathrm{MSE}}`$ | Image reconstruction quality in dB. | Compression, super-resolution. `04/01` |

---

## 13. NLP, embeddings and retrieval

| Name | Formula | Meaning | Where used |
|---|---|---|---|
| Term frequency | $`\mathrm{tf}(t,d)=\dfrac{f_{t,d}}{\sum_{t'}f_{t',d}}`$ | How often a word appears in a document. | Bag of words. `05/02` |
| Inverse document frequency | $`\mathrm{idf}(t)=\ln\dfrac{N}{1+n_t}`$ | Rare words (small $`n_t`$ out of $`N`$ documents) get more weight. | `05/02` |
| TF-IDF | $`\mathrm{tfidf}(t,d)=\mathrm{tf}(t,d)\cdot\mathrm{idf}(t)`$ | Important in this document, rare in the corpus. | Search, text features. `05/02` |
| BM25 | $`\mathrm{BM25}(q,d)=\sum_{t\in q}\mathrm{idf}(t)\dfrac{f_{t,d}(k_1+1)}{f_{t,d}+k_1\left(1-b+b\frac{\lvert d\rvert}{\mathrm{avgdl}}\right)}`$ | TF-IDF with saturation ($`k_1`$) and length normalization ($`b`$). | Keyword retrieval, hybrid RAG. `05/14`, `11/06` |
| Skip-gram softmax | $`P(w_O\mid w_I)=\dfrac{\exp(\mathbf{u}_{w_O}^{\top}\mathbf{v}_{w_I})}{\sum_{w}\exp(\mathbf{u}_w^{\top}\mathbf{v}_{w_I})}`$ | Predict a context word from the centre word. | Word2Vec. `05/03` |
| Negative sampling | $`\log\sigma(\mathbf{u}_o^{\top}\mathbf{v}_c)+\sum_{k=1}^{K}\log\sigma(-\mathbf{u}_k^{\top}\mathbf{v}_c)`$ | Pull the real pair together, push $`K`$ random pairs apart. Cheap replacement for the full softmax. | Word2Vec. `05/03` |
| GloVe objective | $`J=\sum_{i,j}f(X_{ij})\left(\mathbf{w}_i^{\top}\tilde{\mathbf{w}}_j+b_i+\tilde b_j-\log X_{ij}\right)^2`$ | Fit word vectors so dot products match log co-occurrence counts. | GloVe. `05/04` |
| Pointwise mutual information | $`\mathrm{PMI}(x,y)=\log\dfrac{P(x,y)}{P(x)P(y)}`$ | Do two words co-occur more than chance? | Co-occurrence embeddings. `05/03` |
| Word-vector analogy | $`\mathbf{v}_{\text{king}}-\mathbf{v}_{\text{man}}+\mathbf{v}_{\text{woman}}\approx\mathbf{v}_{\text{queen}}`$ | Directions in embedding space carry meaning. | Embedding intuition. `05/03` |
| Embedding lookup | $`\mathbf{e}=E[\mathrm{id}]`$, equal to $`\mathrm{onehot}(\mathrm{id})\,E`$ | A token ID selects one row of the embedding table. | Input of every LLM. `10/01`, `11/04` |
| Mean pooling | $`\mathbf{e}_{\text{sent}}=\dfrac1n\sum_{i=1}^{n}\mathbf{h}_i`$ | Average the token vectors into one sentence vector. | Sentence embeddings (MiniLM). `05/22` |
| Zipf's law | $`f(r)\propto\dfrac1r`$ | The $`r`$-th most common word is about $`1/r`$ as frequent as the top word. | Vocabulary design. `05/01` |
| Heaps' law | $`V=K\,n^{\beta}`$ | Vocabulary grows sub-linearly with text length. | Tokenizer sizing. `05/19` |
| BPE merge rule | merge $`\arg\max_{(a,b)}\mathrm{count}(a,b)`$ | Repeatedly join the most frequent adjacent pair. | Subword tokenization. `05/19`, `10/02` |
| Unigram tokenization | $`\hat{\mathbf{s}}=\arg\max_{\mathbf{s}}\sum_i\log p(s_i)`$ | Pick the segmentation with the highest total probability. | SentencePiece. `05/19` |
| Additive (Bahdanau) attention | $`e_{ij}=\mathbf{v}^{\top}\tanh(W_s\mathbf{s}_{i-1}+W_h\mathbf{h}_j),\;\;\alpha_{ij}=\mathrm{softmax}_j(e_{ij}),\;\;\mathbf{c}_i=\sum_j\alpha_{ij}\mathbf{h}_j`$ | The decoder looks back at every encoder state and mixes them by relevance. | Seq2seq, the ancestor of Transformer attention. `05/09`, `05/10` |
| CTC probability | $`P(y\mid x)=\sum_{\pi\in\mathcal{B}^{-1}(y)}\prod_tp(\pi_t\mid x)`$ | Sum over every frame-level alignment that collapses to the transcript $`y`$. | Speech recognition, OCR. `06/04` |
| Reciprocal rank fusion | $`\mathrm{RRF}(d)=\sum_i\dfrac{1}{k+\mathrm{rank}_i(d)}`$, $`k\approx60`$ | Merge several ranked lists without comparing their raw scores. | Hybrid search. `05/14`, `11/07` |
| Hybrid score | $`s=\alpha\,s_{\text{dense}}+(1-\alpha)\,s_{\text{BM25}}`$ | Blend semantic and keyword scores. | RAG. `11/07` |
| Maximal marginal relevance | $`\arg\max_d\left[\lambda\,\mathrm{sim}(d,q)-(1-\lambda)\max_{d_j\in S}\mathrm{sim}(d,d_j)\right]`$ | Pick results that are relevant and not redundant. | RAG re-ranking. `11/07` |
| RAG marginalization | $`p(y\mid x)=\sum_{z\in\text{top-}k}p(z\mid x)\,p(y\mid x,z)`$ | Answer probability averaged over retrieved passages. | RAG. `11/06` |

---

## 14. Transformers and attention

**Scaled dot-product attention** (the formula at the heart of every LLM):

$$
\mathrm{Attention}(Q,K,V)=\mathrm{softmax}\!\left(\frac{QK^{\top}}{\sqrt{d_k}}\right)V
$$

Read it in three steps: (1) $`QK^{\top}`$ scores every query against every key, (2) dividing by $`\sqrt{d_k}`$ and applying softmax turns the scores into attention weights, (3) multiplying by $`V`$ takes a weighted average of the values.

| Name | Formula | Meaning | Where used |
|---|---|---|---|
| Q, K, V projections | $`Q=XW_Q,\;\;K=XW_K,\;\;V=XW_V`$ | Each token makes a query ("what am I looking for"), a key ("what do I contain") and a value ("what I give"). | Self-attention. `07/02` |
| Attention scores | $`S=\dfrac{QK^{\top}}{\sqrt{d_k}},\;\;S_{ij}=\dfrac{\mathbf{q}_i\cdot\mathbf{k}_j}{\sqrt{d_k}}`$ | An $`n\times n`$ table: how much token $`i`$ wants token $`j`$. | `07/02` |
| Attention weights | $`\alpha_{ij}=\dfrac{\exp(S_{ij})}{\sum_{k}\exp(S_{ik})}`$ | Softmax over each row, so each token's weights sum to 1. | `07/02` |
| Attention output | $`\mathbf{o}_i=\sum_j\alpha_{ij}\mathbf{v}_j`$ | A new vector for token $`i`$: a mix of all value vectors. | `07/02` |
| Why divide by $`\sqrt{d_k}`$ | $`\mathrm{Var}(\mathbf{q}\cdot\mathbf{k})=d_k`$ for unit-variance entries | Without scaling, large $`d_k`$ gives huge scores, softmax saturates and gradients vanish. | `07/02` |
| Causal mask | $`\tilde S=S+M,\;\;M_{ij}=-\infty\text{ if }j>i,\text{ else }0`$ | A token cannot look at the future. After softmax those weights are exactly 0. | GPT, decoders. `07/07` |
| Multi-head attention | $`\mathrm{head}_h=\mathrm{Attention}(XW_Q^{h},XW_K^{h},XW_V^{h}),\;\;\mathrm{MHA}=\mathrm{Concat}(\mathrm{head}_1,\dots,\mathrm{head}_H)\,W_O`$ | Several attention "views" in parallel, then mixed by $`W_O`$. $`d_k=d_{model}/H`$. | `07/03` |
| MHA parameters | $`4\,d_{model}^2`$ | $`W_Q,W_K,W_V,W_O`$ each $`d_{model}\times d_{model}`$ (biases ignored). | Size estimates. `07/03` |
| Cross-attention | $`\mathrm{softmax}\!\left(\dfrac{Q_{\text{dec}}K_{\text{enc}}^{\top}}{\sqrt{d_k}}\right)V_{\text{enc}}`$ | Queries come from the decoder, keys and values from the encoder (or from the image in a VLM). | Encoder-decoder models, Flamingo, Stable Diffusion. `07/08`, `12/04` |
| Sinusoidal positional encoding | $`PE_{(pos,2i)}=\sin\!\left(\dfrac{pos}{10000^{2i/d}}\right),\;\;PE_{(pos,2i+1)}=\cos\!\left(\dfrac{pos}{10000^{2i/d}}\right)`$ | A fixed pattern of waves of different frequencies tells the model each token's position. | Original Transformer. `07/04` |
| Adding the position | $`\mathbf{x}_{pos}=\mathbf{e}_{token}+PE_{pos}`$ | Positions are added to the embeddings (attention itself is order-blind). | `07/04` |
| RoPE (rotary) | rotate each feature pair by angle $`m\,\theta_i`$, with $`\theta_i=10000^{-2i/d}`$ and $`m`$ the position | Position is encoded as a rotation of $`\mathbf{q}`$ and $`\mathbf{k}`$. The score then depends only on the relative distance $`m-n`$. | Llama, Qwen, DeepSeek. `07/04` |
| ALiBi | $`S_{ij}=\dfrac{\mathbf{q}_i\cdot\mathbf{k}_j}{\sqrt{d_k}}-m_h\,(i-j)`$ | A linear penalty for distance, with a different slope $`m_h`$ per head. | Length extrapolation. `07/04`, `07/15` |
| Feed-forward network | $`\mathrm{FFN}(\mathbf{x})=W_2\,\mathrm{ReLU}(W_1\mathbf{x}+\mathbf{b}_1)+\mathbf{b}_2,\;\;d_{ff}=4\,d_{model}`$ | Two linear layers with a non-linearity, applied to each token on its own. | `07/05` |
| FFN parameters | $`2\,d_{model}\,d_{ff}=8\,d_{model}^2`$ | About two thirds of a layer's weights. | `07/05` |
| Pre-norm block | $`\mathbf{x}\leftarrow\mathbf{x}+\mathrm{Attn}(\mathrm{LN}(\mathbf{x})),\;\;\mathbf{x}\leftarrow\mathbf{x}+\mathrm{FFN}(\mathrm{LN}(\mathbf{x}))`$ | Normalize before each sub-layer, add the result back. | Modern LLMs. `07/05` |
| Post-norm block | $`\mathbf{x}\leftarrow\mathrm{LN}(\mathbf{x}+\mathrm{Sublayer}(\mathbf{x}))`$ | Add, then normalize. | Original Transformer, BERT. `07/05` |
| Parameters per layer | $`\approx12\,d_{model}^2`$ | $`4d^2`$ (attention) + $`8d^2`$ (FFN). | `07/13` |
| Total parameters | $`N\approx12\,L\,d_{model}^2+V\,d_{model}`$ | $`L`$ layers plus the embedding table ($`V`$ = vocabulary). | `07/13` |
| Attention cost | time and memory $`O(n^2d)`$; FLOPs $`\approx4n^2d`$ per layer | Every token looks at every other token, so cost grows with the square of the length. | Long-context limits. `07/12` |
| KV cache size | $`2\cdot L\cdot n_{kv}\cdot d_{head}\cdot n\cdot\text{bytes}`$ (per sequence) | Keys and values of past tokens are stored so they need not be recomputed. | LLM serving. `07/12` |
| Multi-query / grouped-query attention | $`n_{kv}=1`$ (MQA), $`n_{kv}=g`$ (GQA); cache shrinks by $`H/n_{kv}`$ | Many query heads share a few key/value heads. | Llama 2/3, Mistral. `07/15` |
| Multi-head latent attention (MLA) | $`\mathbf{c}_{KV}=\mathbf{h}W_{DKV},\;\;K=\mathbf{c}_{KV}W_{UK},\;\;V=\mathbf{c}_{KV}W_{UV}`$ | Cache one small latent vector instead of full K and V. | DeepSeek-V2/V3. `07/15`, `10/20` |
| Sliding-window attention | token $`i`$ attends only to $`j\in[i-w,\,i]`$ | Cost $`O(nw)`$ instead of $`O(n^2)`$. | Mistral, long context. `07/15` |
| Differential attention | $`\big(\mathrm{softmax}(\tfrac{Q_1K_1^{\top}}{\sqrt d})-\lambda\,\mathrm{softmax}(\tfrac{Q_2K_2^{\top}}{\sqrt d})\big)V`$ | Subtract a second attention map to cancel noise. | `10/16` |
| Native sparse attention | $`\mathbf{o}=\sum_{c\in\{\text{cmp},\text{slc},\text{win}\}}g_c\,\mathrm{Attn}(\mathbf{q},\tilde K_c,\tilde V_c)`$ | A gated mix of compressed, selected and local attention branches. | `10/17` |
| Linear attention | $`\mathbf{o}_i=\dfrac{\phi(\mathbf{q}_i)^{\top}\sum_j\phi(\mathbf{k}_j)\mathbf{v}_j^{\top}}{\phi(\mathbf{q}_i)^{\top}\sum_j\phi(\mathbf{k}_j)}`$ | Re-order the matrix products so cost is linear in $`n`$. | Efficient attention. `07/15` |
| State-space model (SSM) | $`\mathbf{h}_t=\bar A\mathbf{h}_{t-1}+\bar B\mathbf{x}_t,\;\;\mathbf{y}_t=C\mathbf{h}_t`$ | A recurrence with a fixed-size state. Mamba makes $`\bar A,\bar B,C`$ depend on the input. | Mamba, Jamba. `10/21` |
| FlashAttention online softmax | $`m'=\max(m,\max_js_j),\;\;\ell'=e^{m-m'}\ell+\sum_je^{s_j-m'}`$ | Compute softmax block by block with a running max $`m`$ and running sum $`\ell`$, so the $`n\times n`$ matrix is never stored. | Fast exact attention. `07/12` |
| BERT masked-LM loss | $`\mathcal{L}=-\sum_{i\in\mathcal{M}}\log p(x_i\mid\tilde{\mathbf{x}})`$ | Hide about 15% of tokens and predict them using both sides. | BERT. `07/06` |
| GPT factorization | $`p(x_1,\dots,x_T)=\prod_{t=1}^{T}p(x_t\mid x_{<t})`$ | A sentence's probability is a product of next-token probabilities. | GPT. `07/07` |
| ViT patch tokens | $`N=\dfrac{H\,W}{P^2},\;\;\mathbf{z}_0=[\mathbf{x}_{cls};\,\mathbf{x}_p^{1}E;\dots;\mathbf{x}_p^{N}E]+E_{pos}`$ | Cut the image into $`P\times P`$ patches and treat each as a token. | Vision Transformer. `07/09`, `12/01` |

---

## 15. Mixture of Experts

A router sends each token to a few experts (small feed-forward networks). See also the friendly guide PDF `PPTs_From_YouTube/Mixture_of_Experts_Friendly_Guide.pdf`.

| Name | Formula | Meaning | Where used |
|---|---|---|---|
| Router | $`\mathbf{p}=\mathrm{softmax}(\mathbf{x}W_g)`$ | One probability per expert. | Every MoE layer. `07/11` |
| Top-$`k`$ mixture | $`\mathbf{y}=\sum_{i\in\mathrm{TopK}(\mathbf{p})}g_i\,E_i(\mathbf{x})`$ | Run only the $`k`$ best experts and blend their outputs by the gates $`g_i`$. | Mixtral ($`k=2`$), DeepSeek-V3 ($`k=8`$). `07/11`, `10/20` |
| Gate renormalization | $`g_i=\dfrac{p_i}{\sum_{j\in\mathrm{TopK}}p_j}`$ | Rescale the chosen gates so they sum to 1. | Mixtral, DeepSeek-V3. `07/11` |
| Load-balancing loss | $`\mathcal{L}_{\text{aux}}=N\sum_{i=1}^{N}f_iP_i`$ | $`f_i`$ = fraction of tokens sent to expert $`i`$, $`P_i`$ = its mean router probability. Minimum 1.0 when balanced. | Preventing expert collapse. `07/11` |
| Total MoE loss | $`\mathcal{L}=\mathcal{L}_{\text{task}}+\alpha\,\mathcal{L}_{\text{aux}}+\beta\,\mathcal{L}_z`$ | Task loss plus small balance and stability terms ($`\alpha\approx0.01`$). | `07/11` |
| Router z-loss | $`\mathcal{L}_z=\left(\log\sum_je^{x_j}\right)^2`$ | Keeps the router logits small so softmax stays stable. | ST-MoE. `07/11` |
| Expert capacity | $`C=\left\lceil\dfrac{T\cdot k}{N}\cdot\text{cf}\right\rceil`$ | Slots per expert for $`T`$ tokens, $`N`$ experts and capacity factor cf. Overflow tokens are dropped. | Switch Transformer. `07/11` |
| Expert-choice routing | $`k_e=\dfrac{T\cdot\text{cf}}{N}`$ tokens per expert | Each expert picks its top tokens, so load is balanced by design. | `07/11` |
| Aux-loss-free bias | $`s'_i=s_i+b_i,\;\;b_i\leftarrow b_i+\gamma\,(\bar F-F_i)`$ | A bias used only to choose experts. It goes down for overloaded experts and up for idle ones. | DeepSeek-V3. `10/20` |
| Quantile bias | $`b_i=-Q_{1-p}(\mathbf{s}_i),\;\;p=k/N`$ | Set the bias directly from the batch's score distribution. | Kimi-style routing. `07/11` |
| Shared + routed experts | $`\mathbf{y}=\mathrm{FFN}_{\text{shared}}(\mathbf{x})+\sum_{i\in\mathrm{TopK}}g_iE_i(\mathbf{x})`$ | An always-on expert for common knowledge plus specialist experts. | DeepSeekMoE. `10/20` |
| Expert combinations | $`\binom{N}{k}`$ | $`\binom{16}{2}=120`$ versus $`\binom{64}{8}=4{,}426{,}165{,}368`$ for fine-grained experts. | Fine-grained experts. `07/11` |
| Active parameters | $`N_{\text{active}}=N_{\text{shared}}+k\cdot N_{\text{expert}}`$ | Compute follows the active parameters, memory follows the total. | Reading model cards. `07/11` |
| Soft MoE dispatch | $`\tilde{\mathbf{x}}_s=\sum_iD_{is}\mathbf{x}_i,\;\;D=\mathrm{softmax}_{\text{over tokens}}(X\Phi)`$ | Each expert slot gets a weighted blend of all tokens. | Soft MoE (vision). `07/11` |

---

## 16. Scaling laws, compute, memory and serving

| Name | Formula | Meaning | Where used |
|---|---|---|---|
| Power-law scaling | $`L(N)=\left(\dfrac{N_c}{N}\right)^{\alpha_N}`$ | Loss falls smoothly as a power of model size (similarly for data and compute). | Kaplan scaling laws. `07/13` |
| Chinchilla loss | $`L(N,D)=E+\dfrac{A}{N^{\alpha}}+\dfrac{B}{D^{\beta}}`$ | Irreducible loss $`E`$ plus a model-size term and a data term. | Compute-optimal training. `07/13` |
| Compute-optimal data | $`D^{*}\approx20\,N`$ | About 20 training tokens per parameter. | Planning a training run. `07/13` |
| Training FLOPs | $`C\approx6\,N\,D`$ | Forward $`2ND`$ plus backward $`4ND`$. | Budgeting. `07/13`, `10/05` |
| Inference FLOPs | $`\approx2N`$ per generated token | One multiply-add per weight. | Serving cost. `10/12` |
| Model weight memory | $`\text{bytes}=N\times\dfrac{\text{bits}}{8}`$ | 7B parameters at 16 bit = 14 GB, at 4 bit = 3.5 GB. | Fitting a model on a GPU. `10/11` |
| Training memory (Adam, mixed precision) | $`\approx16`$ bytes per parameter | bf16 weights (2) + gradients (2) + fp32 master weights, $`m`$ and $`v`$ (12). Activations are extra. | `10/05`, `10/34` |
| Arithmetic intensity | $`\mathrm{AI}=\dfrac{\text{FLOPs}}{\text{bytes moved}}`$ | Work done per byte read from memory. | Roofline analysis. `07/12`, `10/12` |
| Roofline | $`\text{attainable FLOP/s}=\min\!\left(\text{peak},\;\text{BW}\times\mathrm{AI}\right)`$ | Performance is capped by either compute or memory bandwidth. | Why decoding is slow. `07/12` |
| Decode speed (memory-bound) | $`\text{time per token}\approx\dfrac{\text{bytes of weights read}}{\text{memory bandwidth}}`$ | Each token must stream the weights once. | Why quantization speeds up generation. `10/12` |
| Model FLOPs utilization | $`\mathrm{MFU}=\dfrac{\text{achieved FLOP/s}}{\text{peak FLOP/s}}`$ | How well the hardware is used. 40-55% is good. | Training efficiency. `10/05` |
| Pipeline bubble | $`\dfrac{p-1}{m+p-1}`$ | Idle fraction with $`p`$ pipeline stages and $`m`$ micro-batches. | Pipeline parallelism, DualPipe. `10/19` |
| Ring all-reduce traffic | $`2\,\dfrac{p-1}{p}\cdot\text{size}`$ bytes per GPU | Data each GPU sends to average gradients across $`p`$ GPUs. | Data parallel training. `10/05` |
| Request latency | $`\text{latency}=\mathrm{TTFT}+(n_{out}-1)\times\mathrm{TPOT}`$ | Time to first token plus time per output token. | Serving SLAs. `Phase 17` |
| Little's law | $`L=\lambda W`$ | Requests in the system = arrival rate x time in the system. | Capacity planning. `Phase 17` |
| Cost per request | $`\dfrac{n_{in}\,p_{in}+n_{out}\,p_{out}}{10^{6}}`$ | Token counts times price per million tokens. | Cost control, caching. `11/11` |
| Cache saving | $`\text{cost}=h\cdot c_{\text{hit}}+(1-h)\cdot c_{\text{miss}}`$ | Expected cost at hit rate $`h`$. | Prompt caching. `11/15` |
| Gradient checkpointing | memory $`O(\sqrt L)`$ for about 33% more compute | Trade compute for memory. | `10/34` |

---

## 17. Decoding and sampling

| Name | Formula | Meaning | Where used |
|---|---|---|---|
| Greedy decoding | $`x_t=\arg\max_ip_i`$ | Always take the most likely token. | Deterministic output. `10/12` |
| Temperature | $`p_i=\mathrm{softmax}(z_i/T)`$ | $`T\to0`$ is greedy, $`T=1`$ is the model's own distribution, $`T>1`$ is more random. | Creativity control. `10/12` |
| Top-$`k`$ sampling | sample from the $`k`$ most likely tokens, then renormalize | Cut the long tail of unlikely tokens. | Text generation. `10/12` |
| Top-$`p`$ (nucleus) | smallest set $`S`$ with $`\sum_{i\in S}p_i\ge p`$, then renormalize | Keep just enough tokens to cover probability mass $`p`$. | Text generation. `10/12` |
| Min-$`p`$ | keep tokens with $`p_i\ge p_{\min}\cdot\max_jp_j`$ | A threshold that scales with the model's confidence. | Sampling. `10/12` |
| Beam search score | $`\dfrac{1}{T^{\lambda}}\sum_{t=1}^{T}\log p(y_t\mid y_{<t},x)`$ | Keep the best partial sequences, length-normalized. | Translation, summarization. `05/11`, `05/16` |
| Constrained decoding | $`p'(x)\propto p(x)\cdot\mathbb{1}[x\text{ is valid}]`$ | Mask tokens that would break a grammar or JSON schema, then renormalize. | Structured outputs. `05/20`, `11/03` |
| Self-consistency | $`\hat a=\arg\max_a\sum_i\mathbb{1}[a_i=a]`$ | Sample several reasoning paths and majority-vote the answer. | Chain-of-thought. `11/02` |
| Speculative decoding: accept | accept the draft token $`x`$ with probability $`\min\!\left(1,\dfrac{p(x)}{q(x)}\right)`$ | A small draft model $`q`$ proposes tokens, the big model $`p`$ verifies them. | Faster generation. `07/16`, `10/15`, `10/25` |
| Speculative decoding: resample | on rejection draw from $`\mathrm{norm}\big(\max(0,\,p-q)\big)`$ | Guarantees the output distribution equals the big model's. | `07/16` |
| Expected tokens per step | $`\dfrac{1-\alpha^{\gamma+1}}{1-\alpha}`$ | With acceptance rate $`\alpha`$ and $`\gamma`$ drafted tokens. | Estimating speed-up. `07/16` |

---

## 18. Quantization and LoRA

| Name | Formula | Meaning | Where used |
|---|---|---|---|
| Affine quantization | $`q=\mathrm{round}\!\left(\dfrac{x}{s}\right)+z,\;\;\hat x=s\,(q-z)`$ | Map floats to small integers with scale $`s`$ and zero-point $`z`$. | INT8 / INT4 models. `10/11` |
| Scale (asymmetric) | $`s=\dfrac{x_{\max}-x_{\min}}{2^{b}-1}`$ | Spread the value range over $`2^b`$ levels. | `10/11` |
| Scale (symmetric) | $`s=\dfrac{\max\lvert x\rvert}{2^{b-1}-1}`$ | Zero-point is 0. | Weight quantization. `10/11` |
| Quantization error | $`\lvert x-\hat x\rvert\le\dfrac{s}{2}`$ | Rounding error is at most half a step. | `10/11` |
| LoRA update | $`W'=W+\dfrac{\alpha}{r}\,BA,\;\;B\in\mathbb{R}^{d\times r},\;A\in\mathbb{R}^{r\times k}`$ | Freeze $`W`$ and learn a low-rank correction. | Efficient fine-tuning. `11/08`, `08/08` |
| LoRA parameter count | $`r\,(d+k)\;\;\text{instead of}\;\;d\,k`$ | For $`d=k=4096`$, $`r=8`$: 65,536 instead of 16,777,216 (0.4%). | `11/08` |
| LoRA initialization | $`B=0,\;\;A\sim\mathcal{N}(0,\sigma^2)`$ | The model starts exactly as the base model. | `11/08` |
| QLoRA | base weights in 4-bit, LoRA adapters in 16-bit | Fine-tune a big model on one GPU. | `11/08` |

---

## 19. Alignment: RLHF, DPO and friends

Notation: $`y_w`$ = preferred (winning) answer, $`y_l`$ = rejected (losing) answer, $`\pi_\theta`$ = policy being trained, $`\pi_{\text{ref}}`$ = frozen reference model.

| Name | Formula | Meaning | Where used |
|---|---|---|---|
| SFT loss | $`\mathcal{L}=-\sum_t\log\pi_\theta(y_t\mid x,y_{<t})`$ | Cross-entropy on demonstration answers. | Instruction tuning. `10/06` |
| Bradley-Terry preference model | $`P(y_w\succ y_l)=\sigma\big(r(y_w)-r(y_l)\big)`$ | The chance that $`y_w`$ is preferred grows with the reward gap. | Reward modelling. `09/09`, `10/07` |
| Reward-model loss | $`\mathcal{L}_{RM}=-\log\sigma\big(r(y_w)-r(y_l)\big)`$ | Train the scorer to rank preferred answers higher. | RLHF. `10/07` |
| RLHF objective | $`\max_\theta\;\mathbb{E}[r(x,y)]-\beta\,D_{KL}\!\left(\pi_\theta\,\Vert\,\pi_{\text{ref}}\right)`$ | Get high reward without drifting far from the reference model. | PPO-based RLHF. `10/07` |
| DPO loss | $`\mathcal{L}=-\log\sigma\!\left(\beta\left[\log\dfrac{\pi_\theta(y_w\mid x)}{\pi_{\text{ref}}(y_w\mid x)}-\log\dfrac{\pi_\theta(y_l\mid x)}{\pi_{\text{ref}}(y_l\mid x)}\right]\right)`$ | Raise the likelihood of the preferred answer relative to the reference and lower the rejected one. No separate reward model or RL loop. | Preference tuning. `10/08` |
| DPO implicit reward | $`r(y)=\beta\log\dfrac{\pi_\theta(y\mid x)}{\pi_{\text{ref}}(y\mid x)}`$ | The language model itself acts as the reward. | `10/08` |
| IPO | $`\mathcal{L}=\left(h-\dfrac{1}{2\beta}\right)^2`$, where $`h`$ is the DPO log-ratio gap | A squared loss with a fixed target, so the gap cannot grow without limit. | `18/03` |
| SimPO | $`-\log\sigma\!\left(\dfrac{\beta}{\lvert y_w\rvert}\log\pi_\theta(y_w)-\dfrac{\beta}{\lvert y_l\rvert}\log\pi_\theta(y_l)-\gamma\right)`$ | Length-normalized, reference-free, with a margin $`\gamma`$. | `18/03` |
| Odds | $`\mathrm{odds}(y)=\dfrac{p(y)}{1-p(y)}`$ | Used by ORPO. | `18/03` |
| ORPO | $`\mathcal{L}=\mathcal{L}_{NLL}+\lambda\left[-\log\sigma\!\left(\log\dfrac{\mathrm{odds}(y_w)}{\mathrm{odds}(y_l)}\right)\right]`$ | SFT and preference tuning in one stage. | `18/03` |
| KL estimator (k3) | $`\dfrac{\pi_{\text{ref}}}{\pi_\theta}-\log\dfrac{\pi_{\text{ref}}}{\pi_\theta}-1`$ | A low-variance, non-negative per-token KL estimate. | GRPO, PPO penalty. `09/08` |
| GRPO advantage | $`A_i=\dfrac{r_i-\mathrm{mean}(r_1,\dots,r_G)}{\mathrm{std}(r_1,\dots,r_G)}`$ | Score a group of $`G`$ sampled answers relative to each other. No value network. | Reasoning-model RL (DeepSeek-R1). `09/08`, `Phase 18` |
| Constitutional AI / RLAIF | the preference labels come from a model that reads written principles | Replace human labellers with AI feedback. | `10/09`, `18/05` |

---

## 20. Reinforcement learning

| Name | Formula | Meaning | Where used |
|---|---|---|---|
| Return | $`G_t=\sum_{k=0}^{\infty}\gamma^kr_{t+k+1}`$ | Total future reward, discounted by $`\gamma\in[0,1)`$. | `09/01` |
| State value | $`V^\pi(s)=\mathbb{E}_\pi[G_t\mid s_t=s]`$ | How good a state is under policy $`\pi`$. | `09/01` |
| Action value | $`Q^\pi(s,a)=\mathbb{E}_\pi[G_t\mid s_t=s,a_t=a]`$ | How good an action is in a state. | `09/01` |
| Bellman expectation | $`V^\pi(s)=\sum_a\pi(a\mid s)\sum_{s'}P(s'\mid s,a)\big[r+\gamma V^\pi(s')\big]`$ | A state's value = immediate reward + discounted value of what follows. | Dynamic programming. `09/02` |
| Bellman optimality | $`Q^{*}(s,a)=\mathbb{E}\big[r+\gamma\max_{a'}Q^{*}(s',a')\big]`$ | The value if you act optimally afterwards. | `09/02` |
| Policy evaluation update | $`V_{k+1}(s)=\sum_a\pi(a\mid s)\sum_{s'}P(s'\mid s,a)[r+\gamma V_k(s')]`$ | Sweep the Bellman equation until values stop changing. | `09/02` |
| Monte-Carlo estimate | $`V(s)\approx\dfrac1n\sum_{i=1}^{n}G^{(i)}`$ | Average the returns of complete episodes. | `09/03` |
| TD(0) update | $`V(s)\leftarrow V(s)+\alpha\,[r+\gamma V(s')-V(s)]`$ | Move the value toward a one-step bootstrapped target. | `09/04` |
| TD error | $`\delta_t=r_t+\gamma V(s_{t+1})-V(s_t)`$ | The surprise: target minus current estimate. | `09/07` |
| Q-learning | $`Q(s,a)\leftarrow Q(s,a)+\alpha\,[r+\gamma\max_{a'}Q(s',a')-Q(s,a)]`$ | Off-policy: learn the best action's value while exploring. | `09/04` |
| SARSA | $`Q(s,a)\leftarrow Q(s,a)+\alpha\,[r+\gamma Q(s',a')-Q(s,a)]`$ | On-policy: uses the action actually taken next. | `09/04` |
| DQN loss | $`\mathcal{L}=\left(r+\gamma\max_{a'}Q_{\text{target}}(s',a')-Q_\theta(s,a)\right)^2`$ | A neural network for $`Q`$ plus a slowly updated target network. | `09/05` |
| Epsilon-greedy | random action with probability $`\epsilon`$, else $`\arg\max_aQ(s,a)`$ | Explore a little, exploit mostly. | `09/04` |
| UCB | $`\bar x_a+c\sqrt{\dfrac{\ln t}{n_a}}`$ | Prefer actions with a high average or little data. | Bandits. `09/01` |
| Policy gradient theorem | $`\nabla_\theta J=\mathbb{E}\big[\nabla_\theta\log\pi_\theta(a\mid s)\,G_t\big]`$ | Make actions that led to high return more likely. | REINFORCE. `09/06` |
| Baseline / advantage | $`A(s,a)=Q(s,a)-V(s)`$ | How much better than average an action was. Reduces variance. | Actor-critic. `09/07` |
| GAE | $`\hat A_t=\sum_{l=0}^{\infty}(\gamma\lambda)^l\,\delta_{t+l}`$ | Blend of short and long advantage estimates. | PPO. `09/08` |
| PPO clipped objective | $`L=\mathbb{E}\big[\min\big(\rho_tA_t,\;\mathrm{clip}(\rho_t,1-\epsilon,1+\epsilon)A_t\big)\big],\;\;\rho_t=\dfrac{\pi_\theta(a_t\mid s_t)}{\pi_{\text{old}}(a_t\mid s_t)}`$ | Take improvement steps but never move the policy too far at once. | RLHF, robotics. `09/08` |
| Entropy bonus | $`+\,c\,H(\pi(\cdot\mid s))`$ | Rewards exploration. | PPO, A2C. `09/07` |
| Softmax policy | $`\pi(a\mid s)=\dfrac{e^{\,Q(s,a)/\tau}}{\sum_be^{\,Q(s,b)/\tau}}`$ | Probabilistic action choice with temperature $`\tau`$. | `09/04` |

---

## 21. Computer vision

| Name | Formula | Meaning | Where used |
|---|---|---|---|
| Pixel normalization | $`x'=\dfrac{x-\mu_c}{\sigma_c}`$ per channel | Standardize with ImageNet-style means and deviations. | Input pipelines. `04/01` |
| Non-maximum suppression | drop a box if $`\mathrm{IoU}(b,b_{\text{best}})>\tau`$ | Keep only the best of overlapping detections. | YOLO, detection. `04/06` |
| YOLO box decoding | $`b_x=\sigma(t_x)+c_x,\;\;b_w=p_we^{t_w}`$ | Convert network outputs into box centre and size relative to a grid cell or anchor. | `04/06` |
| Mask R-CNN loss | $`\mathcal{L}=\mathcal{L}_{cls}+\mathcal{L}_{box}+\mathcal{L}_{mask}`$ | Three heads trained together. | `04/08` |
| CLIP loss | $`\mathcal{L}=\tfrac12\left(\mathrm{CE}(S,I)+\mathrm{CE}(S^{\top},I)\right),\;\;S_{ij}=\dfrac{\cos(\mathbf{v}_i,\mathbf{t}_j)}{\tau}`$ | Matching image-text pairs on the diagonal of a batch similarity matrix are the correct answers. | CLIP, SigLIP. `04/18`, `12/02` |
| Kalman predict | $`\hat{\mathbf{x}}=F\mathbf{x},\;\;P\leftarrow FPF^{\top}+Q`$ | Predict where a tracked object moves next. | Multi-object tracking. `04/27` |
| Kalman update | $`K=PH^{\top}(HPH^{\top}+R)^{-1},\;\;\mathbf{x}\leftarrow\hat{\mathbf{x}}+K(\mathbf{z}-H\hat{\mathbf{x}})`$ | Blend the prediction with a new measurement $`\mathbf{z}`$. | `04/27` |
| MOTA | $`1-\dfrac{FN+FP+IDSW}{GT}`$ | Tracking accuracy: misses, false alarms and identity switches. | `04/27` |
| NeRF volume rendering | $`C=\sum_iT_i\,(1-e^{-\sigma_i\delta_i})\,\mathbf{c}_i,\;\;T_i=\exp\!\left(-\sum_{j<i}\sigma_j\delta_j\right)`$ | Colour of a pixel is the sum of colours along the ray, weighted by density $`\sigma`$ and transmittance $`T`$. | NeRF. `04/13` |
| Gaussian splatting blending | $`C=\sum_i\mathbf{c}_i\,\alpha_i\prod_{j<i}(1-\alpha_j)`$ | Front-to-back alpha compositing of 3D Gaussians. | `04/22` |
| Triangulation-style depth | $`Z=\dfrac{f\,B}{d}`$ | Depth from focal length $`f`$, baseline $`B`$ and disparity $`d`$. | Stereo, depth. `04/26` |

---

## 22. Generative models: VAE, GAN, diffusion, flow matching

| Name | Formula | Meaning | Where used |
|---|---|---|---|
| VAE ELBO | $`\mathcal{L}=\mathbb{E}_{q(z\mid x)}[\log p(x\mid z)]-D_{KL}\!\left(q(z\mid x)\,\Vert\,p(z)\right)`$ | Reconstruct well while keeping the latent code close to the prior. | VAE. `08/02` |
| Gaussian KL (VAE) | $`D_{KL}=-\tfrac12\sum_j\left(1+\log\sigma_j^2-\mu_j^2-\sigma_j^2\right)`$ | Closed form for a diagonal Gaussian versus $`\mathcal{N}(0,I)`$. | `08/02` |
| GAN minimax | $`\min_G\max_D\;\mathbb{E}_x[\log D(x)]+\mathbb{E}_z[\log(1-D(G(z)))]`$ | A forger $`G`$ and a detective $`D`$ train against each other. | GAN. `08/03` |
| Non-saturating generator loss | $`\mathcal{L}_G=-\mathbb{E}_z[\log D(G(z))]`$ | Gives stronger gradients early in training. | `08/03` |
| WGAN loss | $`\mathbb{E}[D(x)]-\mathbb{E}[D(G(z))]`$ with $`D`$ 1-Lipschitz | Based on the Wasserstein distance. More stable. | `08/03` |
| Diffusion forward step | $`q(x_t\mid x_{t-1})=\mathcal{N}\!\left(\sqrt{1-\beta_t}\,x_{t-1},\;\beta_tI\right)`$ | Add a little noise at every step. | DDPM. `08/06` |
| Diffusion closed form | $`x_t=\sqrt{\bar\alpha_t}\,x_0+\sqrt{1-\bar\alpha_t}\,\epsilon,\;\;\bar\alpha_t=\prod_{s\le t}(1-\beta_s)`$ | Jump straight to noise level $`t`$. | `08/06` |
| Diffusion training loss | $`\mathcal{L}=\mathbb{E}_{t,x_0,\epsilon}\left\lVert\epsilon-\epsilon_\theta(x_t,t)\right\rVert^2`$ | Train a network to predict the added noise. | `08/06` |
| DDPM reverse mean | $`\mu_\theta(x_t,t)=\dfrac{1}{\sqrt{\alpha_t}}\left(x_t-\dfrac{\beta_t}{\sqrt{1-\bar\alpha_t}}\,\epsilon_\theta(x_t,t)\right)`$ | Remove a bit of predicted noise to get $`x_{t-1}`$. | `08/06` |
| Score function | $`\nabla_x\log p(x)\approx-\dfrac{\epsilon_\theta(x_t,t)}{\sqrt{1-\bar\alpha_t}}`$ | The direction toward more likely data. Noise prediction and score are the same thing in disguise. | `08/06` |
| Classifier-free guidance | $`\hat\epsilon=\epsilon_\theta(x_t,\varnothing)+w\big(\epsilon_\theta(x_t,c)-\epsilon_\theta(x_t,\varnothing)\big)`$ | Push the sample toward the prompt $`c`$. $`w`$ is the guidance scale. | Stable Diffusion. `08/07`, `04/11` |
| Latent diffusion | encode $`z=\mathcal{E}(x)`$, run diffusion on $`z`$, decode $`\mathcal{D}(z)`$ | Diffuse in a small latent space instead of pixels. | Stable Diffusion. `08/07` |
| Flow-matching path | $`x_t=(1-t)\,x_0+t\,x_1`$ | A straight line between noise $`x_0`$ and data $`x_1`$. | Rectified flow, SD3, FLUX. `08/13`, `04/23` |
| Flow-matching loss | $`\mathcal{L}=\mathbb{E}\left\lVert v_\theta(x_t,t)-(x_1-x_0)\right\rVert^2`$ | Learn the velocity that moves noise to data. | `08/13` |
| ODE sampling | $`x_{t+\Delta t}=x_t+\Delta t\;v_\theta(x_t,t)`$ | Generate by integrating the learned velocity. | `08/13` |

---

## 23. Audio and signal processing

| Name | Formula | Meaning | Where used |
|---|---|---|---|
| Nyquist rate | $`f_s\ge2\,f_{\max}`$ | Sample at least twice the highest frequency to avoid aliasing. | Audio capture. `06/01`, `01/20` |
| Euler's formula | $`e^{i\theta}=\cos\theta+i\sin\theta`$ | A rotating point on the unit circle. | Fourier transform, RoPE. `01/19` |
| Complex magnitude and phase | $`\lvert z\rvert=\sqrt{a^2+b^2},\;\;\arg z=\mathrm{atan2}(b,a)`$ | Strength and angle of a complex number. | Spectrograms. `01/19` |
| Discrete Fourier transform | $`X_k=\sum_{n=0}^{N-1}x_n\,e^{-2\pi ikn/N}`$ | Decompose a signal into frequencies. | `01/20`, `06/02` |
| FFT cost | $`O(N\log N)`$ instead of $`O(N^2)`$ | The fast algorithm for the DFT. | `01/20` |
| Bin frequency and resolution | $`f_k=\dfrac{k\,f_s}{N},\;\;\Delta f=\dfrac{f_s}{N}`$ | The frequency of DFT bin $`k`$ and the spacing between bins. | `06/02` |
| Convolution theorem | $`\mathcal{F}\{f*g\}=\mathcal{F}\{f\}\cdot\mathcal{F}\{g\}`$ | Convolution becomes multiplication in the frequency domain. | Fast convolution, filtering. `01/20` |
| STFT / spectrogram | $`S(m,k)=\left\lvert\sum_nx[n]\,w[n-mH]\,e^{-2\pi ikn/N}\right\rvert^2`$ | Frequency content over time using windows of hop size $`H`$. | `06/02` |
| Mel scale | $`m=2595\log_{10}\!\left(1+\dfrac{f}{700}\right)`$ | A pitch scale that matches human hearing. | Mel spectrograms, Whisper. `06/02`, `06/05` |
| MFCC | $`\mathrm{MFCC}=\mathrm{DCT}\big(\log(\text{mel filterbank energies})\big)`$ | Compact features from the log-mel spectrum. | Classic speech features. `06/02`, `06/03` |
| Decibels | $`\mathrm{dB}=20\log_{10}\dfrac{A}{A_0}=10\log_{10}\dfrac{P}{P_0}`$ | Log scale for amplitude or power. | Loudness, SNR. `06/01` |
| Signal-to-noise ratio | $`\mathrm{SNR}=10\log_{10}\dfrac{P_{\text{signal}}}{P_{\text{noise}}}`$ | Signal strength relative to noise. | Audio quality. `06/17` |
| Residual vector quantization | $`\mathbf{r}_k=\mathbf{r}_{k-1}-q_k(\mathbf{r}_{k-1})`$ | Each codebook quantizes what the previous ones missed. | Neural audio codecs. `06/13` |
| Real-time factor | $`\mathrm{RTF}=\dfrac{\text{processing time}}{\text{audio duration}}`$ | Below 1 means faster than real time. | Streaming ASR and TTS. `06/11` |

---

## 24. Graphs

| Name | Formula | Meaning | Where used |
|---|---|---|---|
| Degree matrix and Laplacian | $`L=D-A`$ | $`A`$ = adjacency matrix, $`D`$ = diagonal of node degrees. | Spectral clustering. `01/21` |
| Normalized Laplacian | $`L_{\text{sym}}=I-D^{-1/2}AD^{-1/2}`$ | Scale-free version of the Laplacian. | Graph neural networks. `01/21` |
| GCN layer | $`H'=\sigma\!\left(\tilde D^{-1/2}\tilde A\tilde D^{-1/2}HW\right),\;\;\tilde A=A+I`$ | Each node averages its neighbours' features, then applies a linear layer. | Graph neural networks. `01/21` |
| PageRank | $`\mathbf{r}=\dfrac{1-d}{N}\mathbf{1}+d\,M\,\mathbf{r}`$ | A page is important if important pages link to it. $`d\approx0.85`$. | Ranking, knowledge graphs. `01/21`, `05/26` |
| Random walk | $`\mathbf{p}_{t+1}=M\,\mathbf{p}_t`$ | Probability of being at each node after one more step. | Graph embeddings. `01/21` |

---

## 25. Quick finder: "I want to ..."

| I want to ... | Use this | Section |
|---|---|---|
| Compare two embeddings | cosine similarity | 1 |
| Know how a weight changes the loss | partial derivative $`\partial\mathcal{L}/\partial w`$ with the chain rule | 3 |
| Turn scores into probabilities | softmax (stable version) | 6 |
| Measure how wrong a classifier is | cross-entropy | 8 |
| Pick an optimizer and schedule | AdamW + warmup + cosine | 9 |
| Stop overfitting | weight decay, dropout, early stopping | 9 |
| Understand attention | $`\mathrm{softmax}(QK^{\top}/\sqrt{d_k})V`$ | 14 |
| Add word-order information | sinusoidal PE, RoPE, ALiBi | 14 |
| Make long contexts cheaper | KV cache, GQA, MLA, sliding window, FlashAttention | 14 |
| Add capacity without more compute | Mixture of Experts | 15 |
| Estimate training cost | $`C\approx6ND`$ and Chinchilla $`D\approx20N`$ | 16 |
| Fit a model in memory | $`N\times\text{bits}/8`$ and LoRA | 16, 18 |
| Control creativity of output | temperature, top-p | 17 |
| Align a model to preferences | reward model, PPO, DPO, GRPO | 19 |
| Train an agent from rewards | Bellman, Q-learning, policy gradient, PPO | 20 |
| Generate images | diffusion loss, classifier-free guidance, flow matching | 22 |
| Evaluate retrieval | Recall@k, MRR, NDCG | 12 |
| Turn audio into features | STFT, mel scale, MFCC | 23 |

---

### Common mistakes to avoid

- **Variance:** use $`n-1`$ in the denominator for a sample, $`n`$ for a whole population.
- **Cross-entropy vs KL:** $`D_{KL}(p\Vert q)=H(p,q)-H(p)`$. When $`p`$ is fixed data they differ by a constant, so minimizing either gives the same model.
- **Softmax:** always subtract the maximum first (`log_softmax` / `logsumexp` do this for you).
- **Attention scaling:** divide by $`\sqrt{d_k}`$ (the per-head size), not $`\sqrt{d_{model}}`$.
- **Weight decay:** with Adam use AdamW. Adding an L2 term to the loss is not the same thing.
- **Parameters vs compute in MoE:** memory follows total parameters, compute follows active parameters.
- **Perplexity:** it depends on the tokenizer, so compare models with bits-per-byte when the vocabularies differ.
- **Matrix shapes:** $`(m\times n)(n\times p)=(m\times p)`$. Most bugs are a transposed matrix.
