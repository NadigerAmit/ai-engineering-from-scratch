# Transformer Explained From Basics
## For MiniLM / LLM - How Every Value Comes

### Table of Contents
1. What is Dimension / Feature?
2. Word Embedding - Where numbers come from?
3. What are W_Q, W_K, W_V?
4. How are W_Q, W_K, W_V learned?
5. Full Calculation: "open epg"
6. Multi-Head Attention
7. Feed Forward, Residual, LayerNorm
8. How MiniLM makes 384-dim sentence vector
9. Summary Flow

---

## 1. What is Dimension / Feature?

Dimension = length of vector = how many numbers describe a word.

Toy example: dimension = 4
Real MiniLM: dimension = 384
Real Llama 7B: dimension = 4096

Human-invented features would be:
- f1: Is action?
- f2: Is object?
- f3: Is TV related?
- f4: Is food related?

```
open  = [1, 0, 1, 0]
epg   = [0, 1, 1, 0]
pizza = [0, 1, 0, 1]
```

Real model features are NOT human named.
```
open = [0.23, -0.51, 0.08, 1.12, ... 384 numbers]
```
Each number is a learned feature. It may mix many meanings.
Model invented them because they help in training task.

**Rule:** More dimension = more capacity to store meaning, but more compute.

## 2. Word Embedding - Where numbers come from?

Vocabulary size in MiniLM = 30,522 words/subwords.
Embedding table shape = [30522 x 384]

This is a big lookup table stored in model file.

```
Token ID for "open" = 2425
Embedding table row 2425 = [0.23, -0.51, ...]
Token ID for "epg" = 18452
Embedding table row 18452 = [-0.11, 0.74, ...]
```

How did table values come?
1. Start: All rows random small numbers
2. Training: Backprop updates only rows used in that sentence
3. After billions of sentences, similar words get similar vectors

Example after training:
```
king  - man + woman ≈ queen
open  ≈ launch ≈ start
epg   ≈ guide ≈ channel list
```
Nobody programmed this. It emerges.

**Positional Embedding:** Transformer has no order sense.
So we add position vector:
```
final_x = word_embedding + position_embedding
open at pos0: x1 = emb_open + pos0
epg at pos1:  x2 = emb_epg + pos1
```
Position values also learned in BERT/MiniLM, or formula in original Transformer.

Result matrix X:
Toy: X shape = [2 tokens x 4 dim]
Real: X shape = [seq_len x 384]

## 3. What are W_Q, W_K, W_V?

They are weight matrices. Learned tables of numbers.

Toy: W_Q shape = [4 x 4]
Real MiniLM per layer: W_Q shape = [384 x 384] = 147,456 numbers
MiniLM has 6 layers, so 6 different W_Q, 6 W_K, 6 W_V.

Purpose: Transform same input x into 3 different roles.

```
Q = X * W_Q   # Query: What am I looking for?
K = X * W_K   # Key:   What do I contain / advertise?
V = X * W_V   # Value: What info will I give if selected?
```

Analogy - YouTube:
- Q = your search text
- K = video title/tags to match against
- V = actual video content you watch

Why 3 separate matrices?
If we used X directly, a word would only attend to similar words.
"open" is not similar to "epg", but it needs "epg".
W_Q rotates "open" vector so it matches W_K rotated "epg" vector.

## 4. How are W_Q, W_K, W_V Learned?

**They are NOT calculated by formula. They are learned by gradient descent.**

### Step-by-step training loop

1. **Initialize:** W_Q, W_K, W_V = random numbers, e.g. Normal(0, 0.02)
   ```
   W_Q = [[0.021, -0.014, ...],
          [0.008,  0.031, ...]]
   ```

2. **Forward pass:** Model predicts something.
   For MiniLM training task: Given two similar sentences, embeddings should be close. Dissimilar should be far.
   For LLM: Predict next token.

3. **Loss:** One number measuring mistake. High = bad.

4. **Backpropagation:** Calculus chain rule calculates gradient for every single number in W_Q.
   Gradient = "If I increase this weight by 0.001, loss will increase/decrease by how much?"

5. **Update:**
   ```
   W_Q_new = W_Q_old - learning_rate * gradient
   0.021   = 0.021   - 0.0001 * 0.5
           = 0.02095
   ```

6. **Repeat:** Millions of steps, billions of sentences.

Final W_Q in ONNX file is result after all updates. Messy decimals, no pattern visible to human.

**Important for your project:**
You froze W_Q, W_K, W_V. You only train head on top.
That is transfer learning.

## 5. Full Calculation: "open epg"

Toy dimension = 4 for hand calculation.

### 5.1 Input X
```
open -> x1 = [1, 0, 1, 0]
epg  -> x2 = [0, 1, 1, 0]

X = [[1,0,1,0],
     [0,1,1,0]]   shape [2 x 4]
```
These are invented simple values. Real values are decimals from embedding table.

### 5.2 Invented simple W matrices for teaching
Real matrices are learned decimals. We use 0/1 for easy math.

```
W_Q = Identity
W_K = [[0,1,0,0],
       [1,0,0,0],
       [0,0,1,0],
       [0,0,0,1]]
W_V = [[1,0,0,0],
       [0,1,0,0],
       [0,0,2,0],
       [0,0,0,1]]
```

### 5.3 Calculate Q, K, V

Formula: Matrix multiplication. Each output is dot products.

```
Q = X * W_Q = [[1,0,1,0],
               [0,1,1,0]]

K = X * W_K = [[0,1,1,0],   # open's key
               [1,0,1,0]]   # epg's key

V = X * W_V = [[1,0,2,0],
               [0,1,2,0]]
```

Check one value manually:
K for open, first element = dot(x_open, first column of W_K)
= [1,0,1,0] . [0,1,0,0] = 0. Correct.

### 5.4 Attention Scores: Q * K^T

K^T means transpose K (flip rows/columns).
Dot product of Query with every Key = similarity score.

```
QK^T = [[1,0,1,0],    [[0,1],
        [0,1,1,0]]  *  [1,0],
                       [1,1],
                       [0,0]]
     = [[1, 2],
        [2, 1]]
```

Interpretation:
Row for "open": score with itself=1, with "epg"=2
Row for "epg": score with "open"=2, with itself=1
So each word wants the other word more.

This happened because W_Q/W_K were designed/learned that way.

### 5.5 Scale

Divide by sqrt(d_k). d_k = dimension of K = 4, sqrt=2.
Reason: Dot products get large in 384 dim, softmax becomes too sharp, gradients vanish.

```
[[1,2],[2,1]] / 2 = [[0.5,1.0],
                     [1.0,0.5]]
```

### 5.6 Softmax

Convert scores to probabilities, each row sums to 1.
Formula: exp(x_i) / sum(exp(x_j))

```
Row open: softmax([0.5,1.0]) = [0.38, 0.62]
Row epg:  softmax([1.0,0.5]) = [0.62, 0.38]
```

Meaning: "open" will take 38% from itself, 62% from "epg".

In decoder LLM (Llama), causal mask is added here: future tokens get -infinity before softmax, so they get 0 probability. MiniLM is encoder, no mask, all can see all.

### 5.7 Weighted Sum of V

```
Output = Softmax * V

open_out = 0.38*[1,0,2,0] + 0.62*[0,1,2,0]
         = [0.38, 0.62, 2.0, 0]

epg_out  = 0.62*[1,0,2,0] + 0.38*[0,1,2,0]
         = [0.62, 0.38, 2.0, 0]
```

Now each token vector contains context of other token.
This is contextual embedding.

Full formula to memorize:
**Attention(Q,K,V) = softmax(QK^T / sqrt(d_k)) V**

## 6. Multi-Head Attention

One attention head learns one type of relation (verb-object).
We want many relations in parallel: grammar, position, topic, etc.

MiniLM: 12 heads.
384 dim split into 12 heads x 32 dim each.

Each head has its own W_Q, W_K, W_V of shape [384 x 32].
Outputs concatenated back to 384, then multiplied by W_O [384 x 384] output matrix, also learned.

## 7. Rest of Transformer Block

One block = Attention + FFN, each with Residual + LayerNorm.

### 7.1 Residual Connection
```
output = x + attention_output
```
Why: Prevent forgetting original, help gradient flow in deep network.

### 7.2 LayerNorm
Normalize vector to mean 0, variance 1, then scale/shift with learned gamma, beta.
Keeps numbers stable layer after layer.

### 7.3 Feed Forward Network (FFN)
Applied to each token separately, same weights for all tokens.
```
FFN(x) = W2 * GELU(W1 * x + b1) + b2
MiniLM: 384 -> 1536 -> 384
```
W1 shape [384 x 1536], W2 shape [1536 x 384], also learned random -> trained.
Attention mixes tokens. FFN processes/thinks per token. Knowledge/facts stored mostly here.

### 7.4 Repeat
MiniLM-L6: Repeat block 6 times.
Each layer has separate W_Q,W_K,W_V,W_O,W1,W2.
Layer1 learns simple grammar, layer6 learns deep meaning.

## 8. How MiniLM Makes Sentence Vector

After 6 layers, output shape = [seq_len x 384]
For "open epg": [[...384...], [...384...]]

Mean Pooling: Average all token vectors, ignore padding.
```
sentence_emb = (open_out + epg_out) / 2   # 384 dim
```
Then L2 Normalize: divide by length, so cosine similarity = dot product.

This 384 vector goes to your head:
```
logits = Head(sentence_emb)  # your trained 384->64->30
intent = argmax(logits)
```

## 9. Summary Flow - Where Every Value Comes From

| Value | Shape (MiniLM) | Source |
|---|---|---|
| Token ID | scalar | Tokenizer vocab lookup |
| Embedding | 384 | Row from learned embedding table |
| Position emb | 384 | Learned table |
| X | seq x 384 | Embedding + Position |
| W_Q,W_K,W_V | 384 x 384 each | Random init -> trained by backprop |
| Q,K,V | seq x 384 | X multiplied by W |
| Scores | seq x seq | Q dot K |
| Softmax weights | seq x seq | Probabilities from scores |
| Attention out | seq x 384 | Weighted sum of V |
| FFN weights | 384x1536, 1536x384 | Random init -> trained |
| Final token vectors | seq x 384 | After 6 blocks |
| Sentence vector | 384 | Mean pooling + normalize |
| Head weights | 384x64, 64x30 | Trained by YOU on TV data |
| Logits | 30 | Head output |

**Golden Rule:**
Every weight in transformer starts random.
Training nudges it using gradient of loss.
Inference (your Rust code) only does multiplication, no learning.

---

### Revision in 30 Seconds
1. Word -> 384 numbers (embedding)
2. Multiply by W_Q,W_K,W_V to get Q,K,V
3. Q dot K = who should attend to whom
4. Softmax = convert to %
5. Weighted sum of V = new contextual vector
6. FFN + Residual + Norm
7. Repeat 6 layers
8. Mean pool -> 384 sentence vector -> your head