# Transformer Part 2
## Training Your Head, Fine-Tuning, LoRA, and Quantization GGUF

**How to read:** Beginner Idea -> Calculation -> Advanced Note, same as Part 1.

---

## Table of Contents
1. Three Ways to Use a Pretrained Model
2. Your Project Pipeline Revisited
3. Training Your Head on Frozen MiniLM - Full Flow
4. Dataset, Split, Label, Class Imbalance
5. Head Architecture: 384 -> 64 -> 30
6. Loss for Classification: Cross-Entropy Calculation
7. Backprop Only in Head - Numeric Update
8. Optimizer AdamW, Learning Rate, Epoch, Batch
9. Overfitting, Dropout, Weight Decay, Early Stopping
10. Evaluation: Accuracy, Confusion Matrix, Threshold
11. Full Fine-Tuning of Transformer
12. Catastrophic Forgetting
13. LoRA - Low Rank Adaptation From Basics
14. LoRA Calculation and Rank, Alpha
15. QLoRA: LoRA + 4-bit Quantization
16. Adapter, Prefix Tuning, Prompt Tuning - Comparison
17. Instruction Tuning and RLHF / DPO in Short
18. Quantization From Basics: FP32, FP16, INT8, INT4
19. Symmetric vs Asymmetric Quantization Calculation
20. GGUF and Q4_K_M, Q5_K_M, Q8_0 Explained
21. K-Quants: Block, Super-Block, Scale
22. How llama.cpp Runs Quantized Model on CPU
23. Whisper.cpp Quantization q5_0 Similar Idea
24. ONNX Quantization for MiniLM
25. Choosing Model Size for Android TV / Low RAM
26. Complete Revision Summary Part 1 + Part 2

---

## 1. Three Ways to Use a Pretrained Model

**Beginner Idea:** Pretrained model already knows English. You adapt it to TV commands.

1. **Frozen + Head (Your current method)**
   Freeze MiniLM 33M weights, train only small head 26k weights.
   Fast, needs 500-5000 examples, runs on CPU.

2. **Full Fine-Tuning**
   Unfreeze all weights, train everything on your data.
   Needs more data, GPU, risk forgetting English.

3. **LoRA Fine-Tuning**
   Freeze base, add small trainable matrices beside W_Q, W_V etc.
   Best balance for Llama/Qwen chat customization.

Rule: Start with 1. Go to 3 if head accuracy plateaus. Rarely need 2 for small model.

## 2. Your Project Pipeline Revisited

```
Mic Audio
 -> Whisper.cpp q5_0 -> Text: "open epg"
 -> MiniLM ONNX frozen -> 384 embedding
 -> Your Head -> Logits 30 -> Intent: OPEN_EPG, confidence 0.94
 -> If confidence > 0.75: Direct action, no LLM
 -> If intent = CHAT / low confidence: llama.cpp Qwen 1.5B Q4_K_M
 -> Response text -> TTS
```

Why this design: 90% commands are fixed, fast path <100ms.
LLM only for free chat, slow path 1-3 sec acceptable.

## 3. Training Your Head on Frozen MiniLM - Full Flow

### Offline Training (Python / Rust burn / PyTorch)
```
For each example:
  text -> MiniLM -> emb[384]   # no gradient
  emb -> Head -> logits[30]
  loss = CrossEntropy(logits, true_label)
  backprop -> gradient only for head weights
  AdamW update head
```

You can precompute embeddings once for all examples and cache .npy file.
Then head training is super fast, seconds per epoch.

### Online Inference (Rust on TV)
```
text -> MiniLM ONNX -> emb[384]
emb -> Head weights loaded from file -> logits
argmax -> intent
```
No training on device.

## 4. Dataset, Split, Label, Class Imbalance

Example dataset CSV:
```
text,label
open epg,OPEN_EPG
show guide,OPEN_EPG
volume up,VOLUME_UP
increase sound,VOLUME_UP
play netflix,OPEN_APP
```

**Split:**
- Train 80%: learn weights
- Validation 10%: tune LR, early stopping, never train on it
- Test 10%: final honest accuracy, touch once

**Augmentation:** Paraphrase with LLM, add ASR errors from Whisper.
"open epg" -> "open e p g", "open tv guide", "show channels"
Very important because Whisper makes mistakes.

**Class Imbalance:** If VOLUME_UP has 500 examples, OPEN_EPG only 50, model biases to volume.
Solutions: balance dataset, class weights in loss, oversampling.

**Advanced:** Stratified split keeps label ratio same in train/val/test.

## 5. Head Architecture: 384 -> 64 -> 30

```
Input emb: [384]
W1: [384 x 64] = 24,576 weights + b1[64]
Hidden: GELU(emb * W1 + b1) -> [64]
Dropout p=0.1 during training
W2: [64 x 30] = 1,920 weights + b2[30]
Logits: [30]
Total trainable: ~26,590 parameters
```

Why hidden layer 64?
- Direct 384->30 is linear classifier, may be enough if embeddings good.
- 64 hidden allows non-linear combination of features.
- Too big 512 hidden = overfit on small data.

Try both: Logistic regression baseline first, then MLP head.

**Where head weights come from?**
Same as Part 1: Random init, e.g. Xavier/Kaiming init scaled by fan-in, then gradient descent.
Not from MiniLM. You create them.

## 6. Loss for Classification: Cross-Entropy Calculation

True label: OPEN_EPG = class 2 (example index)
Logits from head: [0.2, -1.0, 2.5, 0.1, ... 30 values]

Softmax to probability:
```
exp(logits): [1.22, 0.37, 12.18, 1.11, ...] sum approx 16
prob: [0.076, 0.023, 0.761, 0.069, ...]
```
Prob of correct class = 0.761

Cross-Entropy Loss:
```
Loss = -log(p_correct) = -log(0.761) = 0.273
```
If p_correct = 0.99, loss = 0.01 good.
If p_correct = 0.05, loss = 3.0 bad, big gradient.

**Label Smoothing:** Instead target [0,0,1,0], use [0.01,0.01,0.97,0.01]. Prevents overconfidence. epsilon=0.1 common.

## 7. Backprop Only in Head - Numeric Update

Simplify 1 weight w in W2 connecting hidden h=0.8 to correct logit.

Forward: logit_correct = w*h + b, w init 0.10, logit=0.08
Prob low, loss high.

Backprop gradient: dLoss/dw = (p_correct - 1) * h
If p=0.2, gradient = ( -0.8)*0.8 = -0.64

Update LR=0.01:
```
w_new = w - lr * gradient
      = 0.10 - 0.01*(-0.64)
      = 0.1064
```
Weight increased, next time logit higher, prob higher.

All 26k weights updated similarly via matrix calculus in PyTorch autograd.

MiniLM weights gradient = 0 because requires_grad=False / frozen.

## 8. Optimizer AdamW, Learning Rate, Epoch, Batch

**Batch Size:** Examples per update. 32 good for head.
Dataset 3000, batch 32 -> 94 steps per epoch.

**Epoch:** One full pass over train data. Head: 30-100 epochs. LLM fine-tune: 2-3 epochs.

**Learning Rate:**
Head: 1e-3 to 3e-4
Full fine-tune MiniLM: 2e-5 (much smaller, don't destroy pretrained)
LoRA Llama: 1e-4 to 2e-4

**AdamW Idea:**
SGD: w -= lr * gradient
Adam: Keeps m = moving avg of gradient (momentum), v = moving avg of gradient^2.
Step adapted per weight: frequent large gradient weights get smaller step.
AdamW adds weight decay decoupled: w -= lr * wd * w

Hyperparameters: beta1=0.9, beta2=0.999, epsilon=1e-8, wd=0.01 to 0.1

**Scheduler:** Warmup 5% steps LR rises, then cosine decay to near 0. Prevents early explosion.

## 9. Overfitting, Dropout, Weight Decay, Early Stopping

**Overfitting:** Train accuracy 99%, val accuracy 82%. Memorized train phrasing, fails new phrasing.

Signs: Train loss down, val loss up after epoch X.

Solutions:
- More diverse data / augmentation, best solution
- Dropout: Randomly zero hidden neurons p=0.1-0.3 train only. Forces redundancy.
- Weight Decay: Penalize large weights.
- Smaller head: 384->32->30
- Early Stopping: Save best val checkpoint, stop if val not improve 5 epochs.
- Label smoothing

**Underfitting:** Both train and val low. Need bigger head, more epochs, higher LR, unfreeze MiniLM top layer.

## 10. Evaluation: Accuracy, Confusion Matrix, Threshold

Accuracy = correct / total. Not enough alone.

Confusion Matrix: Which intents confused?
OPEN_EPG confused with OPEN_CHANNEL_LIST -> need more examples distinguishing, or merge labels.

Precision/Recall per class, F1 score.

**Confidence Threshold for TV:**
```
max_prob >= 0.75: execute action
0.50 - 0.75: ask clarification / show options
< 0.50: fallback to LLM chat or "sorry didn't understand"
```
Tune threshold on validation set. Safety: DELETE, POWER_OFF need higher threshold 0.90.

Calibration: Model prob 0.9 should be correct 90% time. Temperature scaling on validation can calibrate head logits.

## 11. Full Fine-Tuning of Transformer

Unfreeze all MiniLM layers, LR 2e-5, train end-to-end text -> intent.

Pros: Embedding adapts to TV domain, "epg", channel names get better vectors.
Cons: Needs GPU, more data (10k+), slower, risk catastrophic forgetting, ONNX file changes.

Strategy: First train head 5 epochs frozen, then unfreeze top 2 layers with low LR. Gradual unfreezing.

For Llama 7B full fine-tune: Needs ~112 GB VRAM with Adam (weights+gradients+optimizer states). Not practical on consumer GPU. Hence LoRA/QLoRA.

Memory calculation full fine-tune:
```
Weights FP16: 7B *2 =14 GB
Gradients FP16: 14 GB
Adam states FP32 m+v: 7B*8=56 GB
Master weights FP32: 28 GB
Total ~112 GB
```

## 12. Catastrophic Forgetting

Train only on TV commands, model forgets general English/chat.
Example: Fine-tune Qwen only on "open epg" style, it stops answering movie questions.

Prevention: Low LR, few epochs, mix general data, LoRA (base frozen), regularization.

## 13. LoRA - Low Rank Adaptation From Basics

**Beginner Idea:** Instead of changing big matrix W [4096x4096]=16.7M weights, learn small correction delta_W made of two thin matrices.

```
W_new = W_frozen + delta_W
delta_W = B * A
A shape [r x 4096], B shape [4096 x r], r = rank, e.g. 8 or 16
Parameters: 2*4096*8=65,536 instead of 16.7M. 256x smaller.
```

Forward:
```
output = x*W_frozen + x*A^T*B^T * scaling
       = base_output + lora_output
```

A initialized random Gaussian, B initialized zero. So delta=0 at start, model starts exactly as pretrained.

Train only A,B. Base frozen, no gradient, can be quantized.

After training, merge: W_merged = W + B*A, save as normal model for llama.cpp, or keep adapter file separate and swap adapters for different tasks.

Apply LoRA to which matrices? Usually W_Q and W_V first, best value. Advanced: all linear W_Q,W_K,W_V,W_O,W_FFN.

## 14. LoRA Calculation and Rank, Alpha

Toy: d=4, r=2
```
W = [[...4x4 frozen...]]
A = [[0.1,-0.2,0.3,0.0],
     [0.0,0.4,-0.1,0.2]]   shape [2x4]
B = [[0,0],
     [0,0],
     [0,0],
     [0,0]] initially zero shape [4x2]
delta = B*A = zero matrix initially
```
Training updates A,B to non-zero, delta becomes low-rank correction.

**Rank r:** Capacity. r=8 enough for style/format, r=16-32 for new domain knowledge, r=64 heavy.
Higher r = more params, more overfit risk.

**Alpha:** Scaling factor.
```
scaling = alpha / r
output += scaling * x*A^T*B^T
```
Common alpha=16, r=8 => scaling=2. Or alpha=2*r rule.
Tune alpha like LR multiplier for LoRA.

**Dropout in LoRA:** p=0.05 on LoRA path.

Trainable params Llama7B, r=16, Q+V only, 32 layers:
```
Per matrix: 2*4096*16=131k
Per layer Q+V: 262k
32 layers: ~8.4M trainable vs 7B frozen. 0.12%
```
File size adapter ~32 MB vs 14 GB base.

## 15. QLoRA: LoRA + 4-bit Quantization

Freeze base in 4-bit NF4 quantization, train LoRA in FP16.
7B model fits in ~6 GB VRAM, train on single consumer GPU.
Dequantize base on fly for forward, gradient flows to LoRA only.

This is how most people fine-tune Llama/Qwen at home.

For inference on TV, you merge LoRA then quantize to GGUF Q4_K_M for llama.cpp.

## 16. Adapter, Prefix Tuning, Prompt Tuning - Comparison

| Method | What trains | Params | Use |
|---|---|---|---|
| Head only | Final classifier | 26k | Your intent |
| LoRA | A,B beside W_Q,W_V | 8M | LLM customization |
| Adapter | Small FFN inserted in block | ~ few M | Older method, adds latency |
| Prefix Tuning | Virtual tokens in K,V per layer | ~ 1M | Control generation style |
| Prompt Tuning | Virtual tokens only at input embedding | ~ 10k | Very light, weaker |
| Full FT | All weights | 7B | Max quality, max cost |

LoRA wins because no inference latency after merge.

## 17. Instruction Tuning and RLHF / DPO in Short

Base Llama: Predicts next token, not chat.
Instruction Tuning (SFT): Train on [Instruction, Response] pairs with LoRA/full. Learns chat format <|user|>, <|assistant|>.

RLHF: Human rank responses, train reward model, PPO optimize LLM to please reward.
DPO: Direct Preference Optimization, simpler, train on chosen vs rejected pair, no reward model. Modern standard.

For your TV assistant, SFT with LoRA on TV dialogues is enough. No RLHF needed.

## 18. Quantization From Basics: FP32, FP16, INT8, INT4

**Beginner Idea:** Store weight with fewer bits, smaller file, faster CPU, small accuracy loss.

```
FP32: 32 bits, 4 bytes. 7B model = 28 GB
FP16/BF16: 16 bits, 2 bytes. 7B = 14 GB. Training/inference GPU standard.
INT8: 8 bits, 1 byte. 7B = 7 GB
INT4: 4 bits, 0.5 byte. 7B = 3.5 GB
```
Values possible:
FP16: ~65k distinct values, wide range.
INT4: Only 16 distinct values: -8 to +7.
So we map float range to 16 levels using scale.

Example weights: [-0.8, -0.2, 0.1, 0.7]
Scale to INT4... see next.

Tradeoff: Q8 almost identical quality, Q4 small loss, Q2 big loss, unusable for small 1B model.

Small models suffer more from quantization than large models. 1.5B Q4 ok, Q3 risky.

## 19. Symmetric vs Asymmetric Quantization Calculation

### Symmetric
Assume range symmetric around 0.
```
max_abs = 0.8
scale = max_abs / 7 = 0.114  # for INT4 signed -7..7
quantized = round(w / scale)
-0.8 -> round(-7.0) = -7
-0.2 -> round(-1.75) = -2
 0.1 -> round(0.88) = 1
 0.7 -> round(6.14) = 6
Dequantized = q * scale
-7*0.114=-0.798 close to -0.8 good
-2*0.114=-0.228 vs -0.2 error 0.028
```
Store q (4-bit) + scale (FP16) per block.

### Asymmetric
Range not symmetric, e.g. weights [0.1 to 0.9] all positive.
Use scale + zero_point / min.
```
scale = (max-min)/(15) for unsigned 0..15
q = round((w-min)/scale)
dequant = q*scale + min
```
Better accuracy, slightly more compute.

GGUF K-quants use asymmetric-like min per sub-block.

**Per-tensor vs Per-channel vs Per-block:**
One scale for whole matrix = bad, outlier ruins.
Per block of 32 weights = one scale per 32, much better. This is key.

## 20. GGUF and Q4_K_M, Q5_K_M, Q8_0 Explained

GGUF: File format by llama.cpp. Contains quantized weights, tokenizer, config, RoPE, architecture. Single file, mmap load fast on TV.

Naming decode:
```
Q4_K_M
Q = Quantized
4 = approx 4 bits per weight
K = K-quant method (block scales quantized too)
M = Medium size variant (S=Small, M=Medium, L=Large)
```
M means some important tensors (attention V, FFN down) use higher bits Q6, rest Q4. Better quality than pure Q4, slightly bigger.

Common choices:
| Type | Bits/weight approx | 1.5B size | Quality | Use |
|---|---|---|---|---|
| Q8_0 | 8.5 | 1.6 GB | Near FP16 | If RAM plenty |
| Q5_K_M | 5.7 | 1.1 GB | Very good | Whisper-like sweet, small LLM |
| Q4_K_M | 4.8 | 0.9 GB | Good, standard | Default for llama.cpp |
| Q4_K_S | 4.5 | 0.85 GB | Slightly worse | Save RAM |
| Q3_K_M | 3.9 | 0.75 GB | Noticeable loss | Emergency only |
| Q2_K | 3.0 | 0.6 GB | Bad | Avoid |

Q8_0 and Q5_0 are older simple block quant, _0 means original method, block 32, one scale.
K-quants newer, smarter.

**Perplexity:** Measure quality loss. Lower better. Q4_K_M perplexity increase ~0.05-0.1 vs FP16, acceptable. Q2 increase >1, bad.

## 21. K-Quants: Block, Super-Block, Scale

**Beginner Idea:** Group weights, share scale, quantize scales themselves to save.

Q4_K structure:
- Super-block = 256 weights
- Divided into 8 sub-blocks of 32 weights
- Each sub-block has own scale and min, but those scales are quantized to 6 bits using super-block scale.
- Each weight stored 4 bits.

Effective bits: 4 + overhead for scales/mins ~0.5 = 4.5-4.8 bits/weight.

Why important tensors higher precision in _M?
Attention V and FFN down projection sensitive. Giving them Q6 improves quality a lot for small size cost. Sensitivity analysis done by llama.cpp authors.

**Advanced:** Importance matrix (imatrix) calibration: Run sample data, measure which weights important, allocate bits accordingly. Q4_K_M with imatrix better.

## 22. How llama.cpp Runs Quantized Model on CPU

1. mmap GGUF file, no need load all into RAM copy.
2. For matrix multiplication X * W_quant:
   - Dequantize block of W to FP16/FP32 in registers, or use integer dot product kernels.
   - Use SIMD: AVX2/AVX512 on x86, NEON on ARM TV SoC.
   - Multi-thread across CPU cores.
3. KV Cache stored FP16 or quantized Q8/Q4 to save RAM for long context.
4. Token generation: Prompt processing (parallel, compute heavy) vs Decoding (one token at a time, memory bandwidth heavy).

Speed bottleneck on TV: Memory bandwidth, not FLOPS. Q4 model reads 0.9 GB per token generation step in theory, so smaller quant = faster tokens/sec.
Example: Bandwidth 10 GB/s, Q4 1.5B ~0.9GB, max ~11 tok/s theoretical.

Threads: Use physical cores, not hyperthreads. --threads 4 typical.

## 23. Whisper.cpp Quantization q5_0 Similar Idea

Whisper model GGML/GGUF, q5_0 = 5-bit, block 32, scale FP16.
```
tiny q5: ~31 MB, base q5: ~57 MB, small q5: ~182 MB
```
q5 chosen because speech accuracy drops more at q4, size still small.
Same dequantize + SIMD matmul as llama.cpp, shared ggml library.

Encoder runs once per audio chunk, decoder autoregressive text tokens with cross-attention to audio.

## 24. ONNX Quantization for MiniLM

MiniLM FP32 ONNX: 33M *4 = 132 MB
FP16: 66 MB
INT8 dynamic quantization: 33 MB, faster CPU, accuracy drop <1% for embedding.
```
onnxruntime quantization: weights INT8 per channel, activations dynamic FP32->INT8 per inference.
```
For TV, INT8 MiniLM + head is ideal. Test cosine similarity FP32 vs INT8 on your commands, ensure intent accuracy same.

Rust crates: ort (onnxruntime), candle, tract. ort with INT8 + NEON fastest.

## 25. Choosing Model Size for Android TV / Low RAM

Typical TV: 2-4 GB RAM total, ARM Cortex-A55/A73, no GPU/NPU usable easily.

Budget:
```
OS + App: 800 MB
Whisper base q5: 60 MB + KV/buffers 100 MB
MiniLM INT8: 35 MB
Head: <1 MB
Qwen1.5B Q4_K_M: 900 MB + KV cache context 2048: ~150 MB
Total: ~2 GB, tight but ok on 3-4GB TV, risky on 2GB.
```
Alternatives 2GB TV:
- Qwen0.5B Q4_K_M: 350 MB, chat quality lower but ok for suggestion.
- Llama3.2 1B Q4: 700 MB
- Run LLM on phone/server, TV only Whisper+MiniLM. Hybrid.

Context length trade: 2048 enough for TV chat, KV cache linear with context. Don't use 8192 on TV.

## 26. Complete Revision Summary Part 1 + Part 2

```
PART 1 INFERENCE:
Text -> Tokenizer -> Embedding+RoPE -> [Attention QKV + FFN + Norm + Residual] x N
     -> Encoder embedding OR Decoder next token probability (softmax/T)

PART 2 TRAINING:
Loss = -log(p_correct)
Gradient = backprop derivative
Update = W - lr * gradient (AdamW)
Frozen head: train 26k, freeze 33M
LoRA: train A,B small, freeze base, delta = B*A, scaling alpha/r
Full FT: train all, expensive, forgetting risk

QUANTIZATION:
Float weight -> round(w/scale) -> INT4/INT8 stored
Dequantize during matmul: w_approx = q*scale (+min)
Block 32 share scale, K-quant super-block 256 quantize scales
Q4_K_M default, Q5_K_M better, Q8_0 best quality
Smaller = faster on CPU memory bandwidth, lower quality
```

**Golden Rules Part 2:**
1. Train smallest thing that works: head first, LoRA second, full last.
2. Data quality > model size for intent. Augment ASR errors.
3. Validation set decides, test set confirms.
4. LoRA rank 8-16, alpha 16-32, target Q,V.
5. Quantize after training/merging, test accuracy after quantization.
6. On TV, RAM and bandwidth decide model, not just quality.

---

### Practical Checklist For Your Project
- [ ] Precompute MiniLM embeddings, train head, check confusion matrix
- [ ] Test threshold 0.75 fallback to LLM
- [ ] Quantize MiniLM INT8, retest accuracy
- [ ] Try Qwen1.5B Q4_K_M vs Q5_K_M speed on target TV
- [ ] If chat needs TV personality, LoRA SFT Qwen on 500 dialogues, merge, re-quantize GGUF
- [ ] Measure end-to-end latency: Whisper + MiniLM + Head, and LLM first token
