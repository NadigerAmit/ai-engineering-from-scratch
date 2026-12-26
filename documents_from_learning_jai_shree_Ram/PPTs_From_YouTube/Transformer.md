# Complete Transformer Guide
## From Zero to MiniLM and Llama - How Every Value Comes

**How to read:** Each section has **Beginner Idea** first, then **Calculation**, then **Advanced Note**.

---

## Table of Contents
1. Big Picture: Encoder vs Decoder
   - 1.1 Training vs Inference: Same Architecture, Two Modes
2. Tokenizer
3. Embedding
4. Positional Encoding and RoPE
5. Weight, Dimension, Feature
6. Q, K, V - Intuition and Origin
7. Self-Attention Calculation Step-by-Step
8. Softmax and Temperature
9. Multi-Head Attention - What is a Head?
10. Masking - Causal Mask for Decoder
11. Feed Forward Network (FFN)
12. Residual Connection
13. Normalization: LayerNorm vs RMSNorm
14. Full Transformer Block Flow
15. Encoder: MiniLM / BERT
16. Decoder: Llama / GPT
17. Output Layer, Logits, Probability, Sampling
18. Training: Loss, Gradient Descent, Backpropagation
19. Vanishing and Exploding Gradients
20. How W_Q Value Actually Updates - Numeric Example
21. Inference in llama.cpp / ONNX
22. One Page Revision Summary

---

## 1. Big Picture: Encoder vs Decoder

**Beginner Idea:**
Transformer is a machine that takes tokens, lets them talk to each other (attention), thinks per token (FFN), repeats many layers.

Two families:
- **Encoder-only:** MiniLM, BERT. Reads full sentence, gives meaning vector. Used for your intent classification, search, embedding.
- **Decoder-only:** Llama, GPT, Qwen. Reads left to right, predicts next token. Used for chat generation.
- **Encoder-Decoder:** Original 2017, T5, Whisper decoder part. Translation, speech to text.

Same block inside, difference is masking and final head.

### 1.1 Training vs Inference: Same Architecture, Two Modes

**Beginner Idea:**
The Transformer architecture is used for **both training and inference**. It is the exact same blueprint of layers (Attention, Feed-Forward, Normalization, Residual) in both stages, only used in different modes.

Think of the Transformer like a car engine:
- **Training** = building and tuning the engine on a test track.
- **Inference** = driving the finished engine on the open road.

The wiring diagram (layers and math blocks) stays identical. Four things change:

| Feature | Training (Learning Mode) | Inference (Using the Trained Model) |
|---|---|---|
| **Internal weights** | **Constantly changing.** Updated after every batch of mistakes using calculus (gradient descent, AdamW). | **Frozen (locked).** Weights are only read to calculate answers. |
| **Direction of math** | **Forward + Backward.** Data goes forward to make a guess, then error signals travel backward (backpropagation, chain rule) to fix weights. | **Forward only.** Data flows from input prompt to output token with zero backward pass. |
| **How tokens are processed** | **All at once (parallel).** The full training sentence is already known, so every position is processed simultaneously (causal mask stops a position from seeing the future). This is called teacher forcing. | **One token at a time (sequential) for generation.** The model predicts one next token, appends it to the prompt, and loops again (autoregressive). |
| **Training helpers (e.g. Dropout)** | **ON.** Randomly switches off neurons so the model does not memorize answers. | **OFF.** Every neuron is active for the best answer. |

**Quick real-world picture:**
1. **Training:** Engineers feed trillions of tokens through the Transformer. Every time it predicts the wrong next token, the calculus engine (backprop + gradient descent) nudges billions of weights until the model gets really good at language.
2. **Inference:** The trained weights are saved into a file (for example `.safetensors`, GGUF, ONNX). When you type a prompt into ChatGPT or Gemini, your text runs through that **exact same architecture** (forward pass only) to generate the answer token by token.

**Calculation (what differs in practice):**

| Aspect | Training | Inference |
|---|---|---|
| PyTorch mode | `model.train()` | `model.eval()` + `torch.no_grad()` |
| Loss function | Computed (cross-entropy vs the true next token) | Not needed |
| Gradients | Computed and stored for every weight | Not computed |
| Memory needed | Weights + gradients + optimizer states (AdamW keeps 2 extra numbers per weight) + saved activations, roughly 3-4x the weights alone or more | Weights + KV cache only |
| Weight precision | Usually bf16/fp16 with fp32 master copy | Can be compressed to int8 / 4-bit (Q4_K_M) |
| Output tokens | Predicts the next token at **every** position at once, for the loss | Only the **last** position's logits matter for sampling |
| Randomness | Dropout noise, data shuffling | Controlled by temperature / top-p (T=0 greedy is deterministic) |

**Advanced Note:**
- **Inference has two phases (decoder-only models):** *Prefill* processes your whole prompt in parallel (looks like training, but no backward pass), then *Decode* generates one token per step, reusing the **KV cache** so earlier tokens are not recomputed (see section 16).
- **Encoder-only inference is not sequential.** BERT / MiniLM read the whole sentence in one parallel forward pass and output an embedding or class. "One token at a time" applies only to decoder generation.
- **Fine-tuning and LoRA are training**, not inference: backward pass is on, only a small set of weights (the LoRA adapters or your classification head) is updated while the rest stay frozen.
- **Variants:** companies sometimes use only half of the original Transformer: **Decoder-only** (GPT, Llama) for text generation, **Encoder-only** (BERT, MiniLM) for search and classification, or **Encoder-Decoder** (T5, Whisper) for translation / speech. Whichever variant is picked, the **same architecture is used for both training and inference** of that model.

```
TRAINING                                   INFERENCE
tokens -> forward -> logits                prompt -> forward -> logits (last pos)
          |                                          |
        loss (vs truth)                       softmax(logits / T)
          |                                          |
   backward (backprop)                        sample next token
          |                                          |
   update weights (AdamW)                     append to prompt, repeat
          |                                   (weights never change)
   repeat on next batch
```

## 2. Tokenizer

**Beginner Idea:** Model cannot read letters. It reads token IDs (numbers).

"open epg" -> ["open", " ep", "g"] -> [2425, 1845, 71] example IDs

Tokenizer types:
- **WordPiece:** BERT / MiniLM. Vocab 30,522. Unknown word split into pieces with ##.
- **BPE:** GPT, Llama. Vocab 32k to 128k. Merges frequent pairs.
- **SentencePiece:** Llama, T5. Treats space as character _.

Why subword? "opening", "opened", "open" share piece "open". Handles new words, no unknown.

Special tokens:
- [CLS] / <s> : start, used for sentence meaning in BERT
- [SEP] / </s> : end
- [PAD] : padding to make batch same length
- [MASK] : used in BERT training

**Advanced:** Tokenizer is trained separately before model, by counting frequencies. It has no gradients. Vocab size trades off: bigger vocab = shorter sequence, but bigger embedding table.

For your TV: "epg" may split, "netflix" may be 1 token if frequent in training.

## 3. Embedding

**Beginner Idea:** Token ID is just index. Embedding converts ID to meaning vector.

Embedding table: [vocab_size x d_model]
MiniLM: [30522 x 384]
Llama 7B: [32000 x 4096]

```
ID 2425 -> row 2425 -> [0.23, -0.51, 0.08, ... 384 numbers]
```

**Where values come from?**
Random init -> training updates row when token appears.
Similar meaning words move close in 384-dim space.

Dimension = feature count.
Human feature example: [is_action, is_object, is_TV, is_food]
```
open  = [1,0,1,0]
epg   = [0,1,1,0]
pizza = [0,1,0,1]
```
Real features are learned, unnamed, mixed.

**Advanced:** Embedding and final output layer often share weights (weight tying) in Llama to save parameters.

## 4. Positional Encoding and RoPE

**Problem:** Attention is permutation invariant. "dog bites man" vs "man bites dog" same set without position.

### 4.1 Learned Absolute (BERT/MiniLM)
Position table [512 x 384], learned like embedding.
```
x = word_embedding + position_embedding[pos]
open pos0: emb_open + pos0
epg pos1: emb_epg + pos1
```
Limit: cannot go beyond 512 trained length.

### 4.2 Sinusoidal (Original Transformer)
Formula using sin/cos of different frequencies. No learning. Model can extrapolate a bit.

### 4.3 RoPE - Rotary Positional Embedding (Llama, Qwen, modern)
**Beginner Idea:** Instead of adding position, rotate Q and K vectors by angle depending on position.

If token at position m, rotate its Q by m*theta. Token at n, rotate K by n*theta.
Then Q dot K automatically depends only on relative distance (m-n).

Why better:
1. Relative position matters: "open" just before "epg" is important, absolute position 5 vs 105 not.
2. Extrapolates to longer context better.
3. Applied only to Q,K, not V, not embedding.

**Calculation idea:** Pair up dimensions (x1,x2), treat as 2D point, rotate:
```
[x1'] = [cos -sin] [x1]
[x2']   [sin  cos] [x2]
angle = pos * theta_i, theta_i smaller for higher dimensions
```

**Advanced:** RoPE base theta = 10000 in Llama2, 500000 in Llama3 for long context. Scaling methods: NTK, YaRN for context extension.

MiniLM does NOT use RoPE. Llama.cpp models DO.

## 5. Weight, Dimension, Feature

**Weight:** A learned number in a matrix. Parameter.
MiniLM total ~33M parameters. Llama 7B = 7 billion weights.

Matrix shape rule:
```
Input [seq x d_in] * Weight [d_in x d_out] = Output [seq x d_out]
[2 x 384] * [384 x 384] = [2 x 384]
```

Every weight starts random small, e.g. Normal(0, 0.02), then gradient descent updates it.

Bias: extra vector added after multiplication. BERT has bias, Llama mostly no bias.

## 6. Q, K, V - Intuition and Origin

**Beginner Analogy: Library / YouTube**
- **Query Q:** What I am searching for
- **Key K:** Label / title of each item, used for matching
- **Value V:** Actual content I get if I pick it

Same input x transformed by 3 different learned matrices:
```
Q = X * W_Q
K = X * W_K
V = X * W_V
```

Why separate? "open" wants object, not similar verb. W_Q rotates open to match W_K rotated epg.

**Where W_Q numbers come from?**
Not formula. Random -> trained.
Toy example in notes uses 0/1 invented for hand calculation.
Real W_Q: 384x384 messy decimals like 0.021, -0.143 stored in ONNX/GGUF file.

Each layer has its own W_Q,W_K,W_V. Each head has slice of them.

## 7. Self-Attention Calculation Step-by-Step

Example: "open epg", toy dim=4

```
X = [[1,0,1,0],   # open
     [0,1,1,0]]   # epg

W_Q = I
W_K = [[0,1,0,0],[1,0,0,0],[0,0,1,0],[0,0,0,1]]
W_V = [[1,0,0,0],[0,1,0,0],[0,0,2,0],[0,0,0,1]]

Q = XW_Q = [[1,0,1,0],[0,1,1,0]]
K = XW_K = [[0,1,1,0],[1,0,1,0]]
V = XW_V = [[1,0,2,0],[0,1,2,0]]
```

### Step A: Scores = Q * K^T
Dot product = similarity. Row dot column.
```
QK^T = [[1,2],
        [2,1]]
```
open scores: itself 1, epg 2 -> wants epg more.

### Step B: Scale by sqrt(d_k)
d_k = head dimension. Toy 4, sqrt=2. MiniLM head dim 32, sqrt~5.66.
```
[[0.5,1.0],
 [1.0,0.5]]
```
Why: In high dim, dot product variance grows, softmax saturates to 0/1, gradient vanishes. Scaling keeps variance ~1.

### Step C: Mask (decoder only, see section 10)

### Step D: Softmax per row
```
softmax([0.5,1.0]) = [0.38,0.62]
softmax([1.0,0.5]) = [0.62,0.38]
```

### Step E: Weighted sum of V
```
open_out = 0.38*V_open + 0.62*V_epg = [0.38,0.62,2,0]
epg_out  = 0.62*V_open + 0.38*V_epg = [0.62,0.38,2,0]
```

**Formula to memorize:**
```
Attention(Q,K,V) = softmax(QK^T / sqrt(d_k)) V
```

Complexity O(seq^2 * d). Double length = 4x attention cost. Reason long context is expensive, FlashAttention optimizes memory.

## 8. Softmax and Temperature

**Softmax:** Convert any scores (logits) to probabilities sum=1, all positive.
```
softmax(z_i) = exp(z_i) / sum_j exp(z_j)
softmax([2,1,0]) = [0.665,0.245,0.090]
```

**Temperature T:** Controls sharpness. Used in attention? No, mainly in generation sampling, also knowledge distillation.
```
softmax(z_i / T)
```
- T = 1.0 : normal
- T -> 0 : argmax, deterministic, picks highest only. [1,0,0]
- T = 0.7 : sharper, more focused, less creative. Good for TV commands.
- T = 1.5 : flatter, more random, creative, more mistakes.
- T -> infinity: uniform random.

Example logits [2,1,0]:
T=0.5: softmax([4,2,0]) = [0.867,0.117,0.016]
T=2.0: softmax([1,0.5,0]) = [0.506,0.307,0.186]

Temperature does not change ranking, only confidence gap.

## 9. Multi-Head Attention - What is a Head?

**Beginner Idea:** One head learns one relation type. We run many in parallel.

Head 1: verb -> object
Head 2: adjective -> noun
Head 3: previous token
Head 4: same topic words
... model discovers, not programmed.

MiniLM: d_model 384, heads 12, head_dim = 384/12 = 32
Llama 7B: d_model 4096, heads 32, head_dim = 128

Each head:
```
W_Q_head shape [384 x 32]
Q_head shape [seq x 32]
Attention output [seq x 32]
```
Concat 12 heads: [seq x 384]
Multiply by W_O [384 x 384] to mix heads. W_O also learned.

**Advanced Variants:**
- **MHA:** Multi-Head Attention, each head own K,V. MiniLM, old Llama.
- **MQA:** Multi-Query, all heads share 1 K,V. Faster inference, slight quality loss.
- **GQA:** Grouped-Query, groups share K,V. Llama3, Qwen. Best balance. KV cache smaller in llama.cpp.

KV Cache: In decoder generation, past K,V saved, not recomputed each token. Main RAM cost in llama.cpp.

## 10. Masking - Causal Mask for Decoder

Encoder (MiniLM): Every token sees every token. Bidirectional.
Decoder (Llama): Token can only see past and itself. Cannot cheat future during training.

Add mask before softmax: future positions = -infinity -> softmax 0.
```
Scores: [[1,2],[2,1]]
Masked: [[1,-inf],[2,1]]
Softmax:[[1,0],[0.73,0.27]]
```
open cannot see epg if epg is future in generation order. Wait order matters.

Padding mask: Ignore [PAD] tokens in both.

Cross-Attention: In encoder-decoder (Whisper), decoder Q attends to encoder K,V. Different source.

## 11. Feed Forward Network (FFN)

**Beginner:** Attention mixes tokens. FFN thinks per token.

```
FFN(x) = W2 * Activation(W1*x + b1) + b2
MiniLM: 384 -> 1536 -> 384  (4x expansion)
Llama: 4096 -> 11008 -> 4096, uses SwiGLU
```

Activation:
- ReLU: max(0,x) old
- GELU: smooth ReLU, BERT/MiniLM
- SwiGLU: gated, Llama/Qwen. Two projections, one gates other. Better quality.

Most parameters and factual knowledge stored in FFN, not attention.

## 12. Residual Connection

```
output = x + Sublayer(x)
output = x + Attention(x)
output = x + FFN(x)
```

Why:
1. Original info not lost
2. Gradient has shortcut highway to early layers, prevents vanishing
3. Deep network (32-80 layers) trainable

Without residual, >10 layers almost impossible.

## 13. Normalization: LayerNorm vs RMSNorm

**Problem:** Numbers grow/shrink layer by layer, training unstable.

**LayerNorm (BERT/MiniLM):** For each token vector, mean=0, variance=1.
```
mu = mean(x), sigma = std(x)
x_norm = (x-mu)/sigma
y = gamma * x_norm + beta   # gamma,beta learned
```

**RMSNorm (Llama):** Simpler, no mean subtraction, no beta.
```
rms = sqrt(mean(x^2))
y = x / rms * gamma
```
Faster, works as well.

**Pre-Norm vs Post-Norm:**
- Post-Norm (original): Norm after residual. Harder train deep.
- Pre-Norm (modern): Norm before attention/FFN, residual clean. Llama, GPT. More stable.

## 14. Full Transformer Block Flow

Modern Pre-Norm Decoder Block (Llama):
```
x
|-> RMSNorm -> Attention (RoPE on Q,K, causal mask) -> + residual
|-> RMSNorm -> FFN (SwiGLU) -> + residual
= output to next layer
```

Encoder Block (MiniLM, Post-Norm style):
```
x -> Attention -> + residual -> LayerNorm
  -> FFN -> + residual -> LayerNorm
```

Repeat N layers:
MiniLM-L6: 6, MiniLM-L12:12, BERT-base:12, Llama7B:32, Llama70B:80

Early layers: syntax, position. Middle: meaning. Late: task-specific.

## 15. Encoder: MiniLM / BERT

Input: [CLS] open epg [SEP]
Output: vector per token [seq x 384]
Mean Pooling: average token vectors (ignore pad)
L2 Normalize: vector length =1
Result: sentence embedding 384

Your head:
```
384 -> Linear 64 -> GELU -> Dropout -> Linear 30 -> logits
intent = argmax
```

Training tasks for MiniLM: contrastive learning, similar sentences close, dissimilar far, knowledge distillation from larger teacher.

## 16. Decoder: Llama / GPT

Input tokens, output logits for next token at last position.
Generate one token, append, repeat. Autoregressive.

```
"The capital of India is" -> logits -> " New" -> append
"The capital of India is New" -> " Delhi"
```

Uses KV cache, RoPE, GQA, RMSNorm, SwiGLU, no bias, causal mask.

llama.cpp runs this efficiently with GGUF quantization Q4_K_M etc. Weights compressed 16-bit -> 4-bit.

## 17. Output Layer, Logits, Probability, Sampling

Final hidden [4096] * W_vocab [4096 x vocab] = logits [vocab]
Logit = raw score, can be negative, not probability.

Softmax with temperature -> probability.
Sampling strategies:
- **Greedy:** pick max. T=0. Deterministic.
- **Top-k:** pick from top 40 tokens only.
- **Top-p / Nucleus:** pick smallest set cumulative prob 0.9.
- **Min-p:** modern alternative.

For TV command generation, use greedy / low T. For movie suggestion chat, T=0.7 top-p 0.9.

## 18. Training: Loss, Gradient Descent, Backpropagation

**Loss:** Single number mistake.
- Classification / next token: Cross-Entropy. -log(probability of correct token)
  If correct prob 0.9, loss 0.105. If 0.1, loss 2.3.
- Embedding: Contrastive / cosine loss.

**Gradient:** Derivative of loss w.r.t each weight. Direction to increase loss. We go opposite.

**Gradient Descent Update:**
```
W_new = W_old - learning_rate * gradient
```
Learning rate: step size. Too big diverge, too small slow. Typical 1e-4 to 3e-4 for LLM, with warmup + cosine decay.

**Optimizer AdamW:** Keeps moving average of gradient and squared gradient per weight, adapts step per weight. Standard.

**Backpropagation:** Chain rule applied layer by layer backwards, computing gradients efficiently. Autograd in PyTorch.

Batch: Process 32-512 sequences together, average gradient, update once. Epoch = one pass over dataset.

## 19. Vanishing and Exploding Gradients

**Vanishing:** Gradient becomes near 0 in early layers. They stop learning.
Causes: Sigmoid saturation, deep network, small weights, softmax saturated.
Solutions: Residual, LayerNorm/RMSNorm, GELU/SwiGLU instead sigmoid, proper init, scaling attention by sqrt(d_k).

**Exploding:** Gradient becomes huge, weights blow up, loss NaN.
Causes: Large weights, high LR, RNN/long sequence.
Solutions: Gradient clipping (max norm 1.0), lower LR, normalization, residual scaling.

Transformer design is largely tricks to avoid these two.

Dropout: Randomly zero 10% neurons during training to prevent overfitting. Off during inference. Llama pretraining often no dropout.

Weight Decay: Penalize large weights, regularization.

## 20. How W_Q Value Actually Updates - Numeric Example

Suppose one weight w = 0.021 in W_Q.
Forward pass gives loss = 2.30.
Backprop calculates gradient dLoss/dw = 0.5
Meaning increasing w increases loss.

Learning rate = 0.001 (simplified, Adam more complex)
```
w_new = 0.021 - 0.001 * 0.5
      = 0.021 - 0.0005
      = 0.0205
```
Next batch gradient maybe -0.2:
```
w_new = 0.0205 - 0.001 * (-0.2) = 0.0207
```
After millions steps, w settles to useful value, maybe 0.143.

All 33M weights in MiniLM updated simultaneously each step using GPU matrix operations.

Your head training is identical, only fewer weights, frozen transformer gradient = 0 (no update).

## 21. Inference in llama.cpp / ONNX

Inference = forward pass only, no backprop, no weight update.
Quantization: Store weight 0.143 as 4-bit integer + scale. Dequantize on fly during multiplication. 4x smaller, faster on CPU, small quality loss.
GGUF format contains weights + tokenizer + RoPE config + architecture metadata.
ONNX contains graph + weights for MiniLM, run by onnxruntime in Rust.

## 22. One Page Revision Summary

```
Text
 -> Tokenizer -> Token IDs
 -> Embedding + Position/RoPE -> X [seq x d]
 -> Repeat N layers:
     Norm -> Q=XW_Q, K=XW_K, V=XW_V
          -> Scores=QK^T/sqrt(d_k) [+mask]
          -> Softmax -> weights
          -> Weighted V -> Concat heads -> W_O
          -> + Residual
     Norm -> FFN (expand, activation, shrink)
          -> + Residual
 -> Encoder: Mean pool -> 384 embedding -> Your head -> Intent
 -> Decoder: Final norm -> Vocab logits -> Softmax/T -> Sample next token -> Repeat
```

**Where every value comes from:**
| Value | Source |
|---|---|
| Token ID | Tokenizer vocab |
| Embedding | Learned table lookup |
| Position | Learned table or RoPE rotation |
| W_Q,W_K,W_V,W_O,W_FFN | Random init -> gradient descent training |
| Q,K,V | X multiplied by W |
| Attention weights | Softmax of Q dot K |
| Logits | Hidden multiplied by vocab matrix |
| Probability | Softmax(logits / T) |
| Gradient | Backprop chain rule from loss |
| Updated weight | W - lr * gradient (AdamW) |

**Golden Rules:**
1. Dimension = number of learned features
2. Weight = learned number, starts random
3. Attention = soft dictionary lookup: Q matches K, returns weighted V
4. Head = parallel attention with different W slice
5. Residual + Norm = make deep training stable
6. Temperature controls randomness, not knowledge
7. Training updates weights, inference only multiplies
