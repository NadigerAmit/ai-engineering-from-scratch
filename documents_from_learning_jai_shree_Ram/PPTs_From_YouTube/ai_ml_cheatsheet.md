# AI / ML / Transformer Cheat Sheet
## All Buzzwords, Formulas, Usage - Quick Revision

## 1. Core ML Basics

| Term | What It Is In Brief | Formula / Key Point | Usage In Your Project |
|---|---|---|---|
| Model | Function with learned weights | y = f(x, W) | MiniLM, Whisper, Qwen |
| Parameter / Weight | Learned number | Stored in matrix W | 33M in MiniLM |
| Hyperparameter | Set by human, not learned | LR, batch, epochs, rank | You tune these |
| Feature | Input number describing data | Dimension = feature count | 384 embedding features |
| Label | Correct answer | OPEN_EPG = 2 | Intent class |
| Training | Update weights to reduce loss | W = W - lr * grad | Head training |
| Inference | Use model, no update | Forward pass only | TV runtime Rust |
| Dataset | Examples x,y | Train / Val / Test 80/10/10 | TV commands CSV |
| Epoch | 1 full pass over train data | Steps = dataset / batch | Head 50 epochs |
| Batch Size | Examples per update | 32 typical | Head batch 32 |
| Overfitting | Memorize train, fail new | Train acc high, val low | Need augmentation |
| Underfitting | Too simple, both low | Train and val low | Bigger head needed |
| Generalization | Works on unseen data | Goal of ML | New phrasing works |

## 2. Math Essentials

| Term | What It Is In Brief | Formula / Key Point | Usage |
|---|---|---|---|
| Vector | List of numbers | [0.2, -0.5, 1.1] | Embedding 384-dim |
| Matrix | Table of numbers | Shape [rows x cols] | W_Q [384x384] |
| Dot Product | Vector x Vector = scalar | a.b = sum(a_i*b_i) | Similarity, attention score |
| Matrix Multiplication | Matrix x Matrix = matrix | C_ij = row_i dot col_j | X * W_Q = Q |
| Transpose | Flip rows and cols | K^T shape reversed | Q * K^T |
| Cosine Similarity | Angle between vectors | cos = a.b / (\|a\|\|b\|) | Sentence similarity |
| L2 Norm | Length of vector | sqrt(sum(x_i^2)) | Normalize embedding |
| Eigenvector | Direction unchanged by matrix | A v = lambda v | PCA |
| Eigenvalue | Stretch factor lambda | Larger = more variance | PCA components |
| Gradient | Derivative of loss wrt weight | dLoss/dW | Direction to update |
| Chain Rule | Backprop math | dL/dx = dL/dy * dy/dx | Training all networks |

## 3. Neural Network Basics

| Term | What It Is In Brief | Formula / Key Point | Usage |
|---|---|---|---|
| Neuron / Linear Layer | Weighted sum + bias | y = Wx + b | Head 384->64 |
| Activation | Non-linearity | ReLU, GELU, SwiGLU | Without it, only linear |
| ReLU | max(0,x) | Simple, dead neuron risk | Old networks |
| GELU | Smooth ReLU | Used in BERT/MiniLM | FFN activation |
| SwiGLU | Gated activation | Llama/Qwen FFN | Better quality |
| Sigmoid | Squash 0 to 1 | 1/(1+exp(-x)) | Binary probability |
| Softmax | Scores to probability | exp(z_i)/sum(exp(z_j)) | Intent, next token |
| Logits | Raw scores before softmax | Can be negative | Head output 30 |
| Loss Function | Mistake as 1 number | Lower is better | Cross-entropy |
| Cross-Entropy | Classification loss | -log(p_correct) | Intent, LLM training |
| MSE | Regression loss | mean((y-pred)^2) | Predict number |
| Backpropagation | Compute gradients layerwise | Reverse chain rule | PyTorch autograd |
| Gradient Descent | Step opposite gradient | W -= lr * grad | Update weights |
| SGD | Basic optimizer | Momentum helps | Simple training |
| AdamW | Adaptive optimizer standard | m,v moving averages, wd | Head, LoRA, LLM |
| Learning Rate | Step size | Head 1e-3, FT 2e-5 | Too high diverge |
| Warmup + Cosine Decay | LR schedule | Rise then fall | Stable training |
| Dropout | Random zero neurons train only | p=0.1 to 0.3 | Prevent overfitting |
| Weight Decay | Penalize large weights | W -= lr*wd*W | Regularization |
| BatchNorm | Normalize per batch | CNN mainly | Not in transformer |
| LayerNorm | Normalize per token vector | mean0 var1, gamma beta | MiniLM/BERT |
| RMSNorm | Simpler norm, no mean | x/rms * gamma | Llama/Qwen |
| Residual Connection | Skip shortcut | y = x + F(x) | Deep training, anti-vanishing |
| Vanishing Gradient | Grad -> 0 early layers | Sigmoid, deep, saturated softmax | Solved by residual+norm |
| Exploding Gradient | Grad -> huge, NaN | Large LR/weights | Solved by clipping 1.0 |
| Gradient Clipping | Cap gradient norm | max_norm=1.0 | LLM training |
| Initialization | Starting random weights | Xavier, Kaiming, N(0,0.02) | Before training |
| Mixed Precision | FP16/BF16 training | Faster, less memory | GPU training |
| FP32 / FP16 / BF16 | Float formats 32/16 bit | BF16 wider range | Model storage |

## 4. Transformer Core

| Term | What It Is In Brief | Formula / Key Point | Usage |
|---|---|---|---|
| Tokenizer | Text to token IDs | BPE, WordPiece, SentencePiece | open epg -> [2425,...] |
| Vocab Size | Total tokens known | MiniLM 30522, Llama 128k | Embedding table rows |
| Token | Subword piece | "opening" = open+ing | Handles new words |
| Embedding | ID to vector lookup | Table [vocab x d_model] | 384-dim word meaning |
| d_model | Hidden dimension | MiniLM 384, Llama7B 4096 | Vector length everywhere |
| Positional Encoding | Order information | Learned, Sinusoidal | BERT absolute position |
| RoPE | Rotary position on Q,K | Rotate by pos*theta, relative | Llama/Qwen, long context |
| Q Query | What I look for | Q = X * W_Q | Attention |
| K Key | What I advertise | K = X * W_K | Match with Q |
| V Value | What I give if selected | V = X * W_V | Weighted sum |
| W_Q W_K W_V | Learned projection matrices | [d_model x d_model] | Random -> trained |
| Self-Attention | Tokens attend to each other | softmax(QK^T/sqrt(d_k))V | Core formula memorize |
| Attention Score | Q dot K similarity | Higher = more attention | open->epg score 2 |
| Scaling sqrt(d_k) | Divide score | Prevent softmax saturation | d_k head dim |
| Attention Weights | Softmax probabilities | Row sum = 1 | 0.38 self, 0.62 other |
| Head | Parallel attention slice | head_dim = d_model/heads | MiniLM 12 heads x32 |
| Multi-Head Attention | Many heads concat | Concat -> W_O [384x384] | Learn many relations |
| W_O | Output projection | Mix heads | Learned |
| MHA | Each head own K,V | Original | MiniLM |
| MQA | All heads share 1 K,V | Faster, smaller KV cache | Some models |
| GQA | Groups share K,V | Llama3/Qwen balance | llama.cpp fast |
| Causal Mask | Cannot see future | Future score = -inf | Decoder generation |
| Padding Mask | Ignore PAD tokens | Score = -inf | Batch training |
| Cross-Attention | Q from decoder, K,V encoder | Whisper, translation | Audio to text |
| FFN / MLP | Per-token think layer | d -> 4d -> d, GELU/SwiGLU | Knowledge storage |
| Transformer Block | Attention + FFN + Norm + Residual | Repeat N layers | MiniLM 6, Llama 32 |
| Encoder | Bidirectional, full context | MiniLM, BERT | Embedding, intent |
| Decoder | Left-to-right, causal | Llama, GPT, Qwen | Chat generation |
| Encoder-Decoder | Both, cross-attention | T5, Whisper | Speech, translation |
| Context Length | Max tokens model sees | 512 MiniLM, 8192+ Llama | KV cache grows |
| KV Cache | Save past K,V in generation | Avoid recompute | llama.cpp RAM cost |
| FlashAttention | Fast attention kernel | IO-aware, less memory | GPU training/inference |

## 5. LLM Generation

| Term | What It Is In Brief | Formula / Key Point | Usage |
|---|---|---|---|
| Autoregressive | Generate 1 token, append, repeat | P(x_t \| x_<t) | Llama chat |
| Next Token Prediction | LLM training task | Cross-entropy on vocab | Pretraining |
| Temperature | Randomness control | softmax(logits/T) | T0 greedy, T0.7 chat |
| Greedy Decoding | Pick max prob token | T=0 deterministic | TV commands |
| Top-k Sampling | Pick from top k tokens | k=40 typical | Avoid bad tokens |
| Top-p Nucleus | Pick cumulative prob p | p=0.9 typical | Dynamic pool |
| Repetition Penalty | Punish repeated tokens | llama.cpp option | Avoid loops |
| Prompt | Input instruction text | System + User + Assistant | Chat template |
| Chat Template | Special token format | <\|user\|> ... <\|assistant\|> | Qwen/Llama format |
| System Prompt | Hidden instruction | You are TV assistant | Control behavior |
| Hallucination | Confident wrong answer | LLM limitation | Need grounding/RAG |
| Perplexity | Quality measure, lower better | exp(cross-entropy) | Quantization loss check |
| Tokens Per Second | Generation speed | Memory bandwidth bound | TV performance |

## 6. Training and Adaptation

| Term | What It Is In Brief | Formula / Key Point | Usage |
|---|---|---|---|
| Pretraining | Train on huge general data | Next token / contrastive | MiniLM, Llama base |
| Fine-Tuning | Adapt pretrained to task | Low LR, few epochs | TV domain |
| Full Fine-Tuning | Update all weights | 7B = 112GB VRAM Adam | Expensive |
| Frozen | No gradient update | requires_grad=False | MiniLM in your head |
| Head / Classifier Head | Small task layer on top | 384->64->30 | Your intent |
| Transfer Learning | Reuse pretrained knowledge | Freeze + head | Fast, small data |
| LoRA | Low rank adapter | delta_W = B*A, r=8-16 | Fine-tune Llama cheap |
| Rank r | LoRA capacity | A [r x d], B [d x r] | Higher = more params |
| Alpha | LoRA scaling | scaling = alpha/r | alpha 16-32 |
| QLoRA | LoRA + 4-bit base | 7B fits 6GB GPU | Home fine-tuning |
| Adapter | Insert small FFN modules | Adds latency | Older than LoRA |
| SFT | Supervised instruction tuning | Instruction-response pairs | Make chat model |
| RLHF | Human feedback RL | Reward model + PPO | Align ChatGPT |
| DPO | Preference chosen vs rejected | Simpler than RLHF | Modern alignment |
| Catastrophic Forgetting | Lose general ability | Train narrow, high LR | Avoid with LoRA/low LR |
| Data Augmentation | Create paraphrase variations | LLM paraphrase, ASR errors | Improve head robustness |
| Class Imbalance | Unequal label counts | Class weights, oversample | Intent dataset |
| Label Smoothing | Soft target 0.97 not 1.0 | epsilon=0.1 | Less overconfident |
| Early Stopping | Stop when val worsens | Save best checkpoint | Prevent overfit |
| Checkpoint | Saved weights snapshot | Best val model | Deploy this |
| Confusion Matrix | Which classes confused | Rows true, cols pred | Debug intent errors |
| Precision / Recall / F1 | Per class quality | F1 harmonic mean | Imbalanced evaluation |
| Threshold | Confidence cutoff | >0.75 execute, else fallback | TV safety |

## 7. Embedding and Retrieval

| Term | What It Is In Brief | Formula / Key Point | Usage |
|---|---|---|---|
| Sentence Embedding | 1 vector for whole sentence | Mean pooling tokens | MiniLM 384 output |
| Mean Pooling | Average token vectors | Ignore padding | MiniLM pooling |
| CLS Pooling | Use [CLS] token vector | BERT classification | Alternative pooling |
| Contrastive Learning | Similar close, dissimilar far | InfoNCE loss | Train MiniLM |
| Cosine Similarity Search | Find nearest vectors | Dot after L2 normalize | Semantic search |
| Vector DB | Store/search embeddings | FAISS, Chroma, pgvector | RAG, movie search |
| RAG | Retrieval Augmented Generation | Retrieve docs -> LLM prompt | Answer from TV guide data |
| Chunking | Split doc into pieces | 256-512 tokens overlap | RAG preparation |
| Reranker | Second model reorders results | Cross-encoder | Improve RAG accuracy |
| Cross-Encoder | Pair jointly scored | Slower, more accurate | Reranking |
| Bi-Encoder | Separate embeddings | Fast, MiniLM style | First retrieval |

## 8. Quantization and Deployment

| Term | What It Is In Brief | Formula / Key Point | Usage |
|---|---|---|---|
| Quantization | Fewer bits per weight | FP16 -> INT4 | Smaller, faster CPU |
| Scale | Mapping float to int | scale = max_abs/7 for INT4 | Dequant q*scale |
| Zero Point / Min | Asymmetric offset | dequant = q*scale+min | Better accuracy |
| Block Quantization | Share scale per 32 weights | Less outlier damage | GGUF, Whisper q5 |
| GGUF | llama.cpp file format | Weights+tokenizer+config | Qwen model file |
| Q4_K_M | 4-bit K-quant medium | ~4.8 bits/weight default | Llama/Qwen TV |
| Q5_K_M | 5-bit K-quant medium | ~5.7 bits, better quality | Small LLM sweet spot |
| Q8_0 | 8-bit simple quant | ~8.5 bits, near FP16 | If RAM plenty |
| K-Quant | Quantize scales too, super-block 256 | Sub-block 32 | GGUF advanced |
| ONNX | Portable model format | Graph + weights | MiniLM in Rust ort |
| INT8 Dynamic Quant | ONNX 8-bit weights | 132MB -> 33MB MiniLM | TV deployment |
| llama.cpp | C++ LLM CPU inference | GGML, SIMD NEON/AVX | Run Qwen on TV |
| whisper.cpp | C++ Whisper inference | q5_0 model | Speech to text |
| GGML | Tensor library under llama.cpp | CPU kernels | Shared backend |
| SIMD / NEON / AVX | Parallel CPU vector instructions | ARM NEON on TV SoC | Speed matmul |
| mmap | Memory map file, no copy | Fast load, OS paging | GGUF loading |
| Latency | Time to answer | First token, total | UX measure |
| Throughput | Tokens/sec or req/sec | Bandwidth bound decode | Performance |

## 9. Speech and Multimodal

| Term | What It Is In Brief | Formula / Key Point | Usage |
|---|---|---|---|
| ASR / STT | Speech to text | Whisper encoder-decoder | Mic to command |
| TTS | Text to speech | Piper, Coqui | Assistant voice reply |
| VAD | Voice activity detection | Silero VAD | Detect speech start/end |
| Mel Spectrogram | Audio to image-like features | 80 mel bins, 16kHz | Whisper input |
| WER | Word error rate | Errors / total words | ASR evaluation |
| Wake Word | Trigger phrase detection | openWakeWord | Hey TV |
| Multimodal | Text+image+audio model | CLIP, LLaVA, GPT-4V | Future TV vision |

## 10. Important Formulas Only - Memorize These 12

| No | Formula | Meaning |
|---|---|---|
| 1 | Q = XW_Q, K = XW_K, V = XW_V | Make query key value |
| 2 | Attention = softmax(QK^T/sqrt(d_k))V | Core transformer |
| 3 | Softmax(z_i) = exp(z_i)/sum(exp(z_j)) | Probability |
| 4 | Softmax with T: exp(z_i/T)/sum(exp(z_j/T)) | Temperature |
| 5 | Cross-Entropy = -log(p_correct) | Classification loss |
| 6 | W_new = W_old - lr * gradient | Gradient descent |
| 7 | y = x + F(x) | Residual |
| 8 | LayerNorm: (x-mean)/std * gamma + beta | Normalization |
| 9 | Cosine = a.b / (\|a\|\|b\|) | Similarity |
| 10 | A v = lambda v | Eigen |
| 11 | delta_W = B A, scaling = alpha/r | LoRA |
| 12 | w_approx = q * scale + min | Quantization dequant |

## 11. Quick Decision Checklist

| Situation | Choose This |
|---|---|
| Fixed TV commands, small data | Frozen MiniLM + Head |
| New phrasing fails | Augment data, check confusion matrix |
| Confidence low | Threshold fallback to LLM |
| Customize LLM personality | LoRA SFT r16 alpha32 |
| Model too big for TV RAM | Q4_K_M, smaller model 0.5B-1.5B, context 2048 |
| Chat too random | Lower temperature 0.2-0.7 |
| Chat repeats / boring | Raise temperature, top-p 0.9 |
| Training loss NaN | Lower LR, gradient clipping, check data |
| Val accuracy drops | Early stopping, dropout, more data |
| Inference slow on CPU | Quantize more, fewer threads? test 4, smaller context, KV cache quant |


# Python Libraries Cheat Sheet for AI / ML Math
## NumPy, SciPy, Pandas, Scikit-learn, PyTorch

**Rule to remember:**
- NumPy = vectors, matrices, math
- SciPy = advanced math, stats, distance, optimization
- Pandas = table data, CSV, dataset cleaning
- Scikit-learn = ML metrics, PCA, train_test_split, classic ML
- PyTorch = neural network, autograd, transformer training

---

## 1. NumPy - Core Math for Transformer

| Concept | NumPy Function | Example | Usage |
|---|---|---|---|
| Create vector | np.array | np.array([1,0,1,0]) | Embedding |
| Create matrix | np.array 2D | np.array([[1,0],[0,1]]) | X, W_Q |
| Zeros / Ones | np.zeros, np.ones | np.zeros((2,384)) | Init, padding |
| Random normal | np.random.randn | np.random.randn(384,384)*0.02 | Init W_Q like transformer |
| Random uniform | np.random.rand | np.random.rand(10) | Dropout mask |
| Shape | arr.shape | X.shape # (2,384) | Debug dimension |
| Reshape | arr.reshape | x.reshape(12,32) | Split heads 12x32 |
| Transpose | arr.T, np.transpose | K.T | Q * K^T |
| Dot product vector | np.dot, a @ b | np.dot([1,2],[3,4]) #11 | Similarity |
| Matrix multiplication | np.matmul, A @ B | Q @ K.T | Attention scores |
| Elementwise multiply | A * B | weights * V | Hadamard product |
| Sum | np.sum | np.sum(x, axis=1) | Mean pooling sum |
| Mean | np.mean | np.mean(X, axis=0) | Sentence embedding |
| Std / Variance | np.std, np.var | np.std(x) | LayerNorm |
| Max / Argmax | np.max, np.argmax | np.argmax(logits) | Predicted intent |
| Min / Argmin | np.min, np.argmin | np.argmin(loss) | Best checkpoint |
| Exp | np.exp | np.exp(logits) | Softmax numerator |
| Log | np.log | -np.log(p_correct) | Cross-entropy |
| Sqrt | np.sqrt | np.sqrt(32) | Scale sqrt(d_k) |
| Power | np.power, x**2 | x**2 | L2 norm |
| L2 Norm | np.linalg.norm | np.linalg.norm(emb) | Normalize vector |
| Normalize vector | x / np.linalg.norm(x) | emb / norm | Cosine = dot after |
| Cosine similarity manual | a@b/(norm(a)*norm(b)) | See formula | Sentence similarity |
| Softmax manual | exp(z)/sum(exp(z)) | np.exp(z)/np.sum(np.exp(z)) | Probability |
| ReLU manual | np.maximum(0,x) | np.maximum(0,hidden) | Activation |
| Sigmoid manual | 1/(1+np.exp(-x)) | sigmoid(logit) | Binary prob |
| Concatenate | np.concatenate | np.concatenate(heads, axis=1) | Multi-head concat |
| Stack | np.stack | np.stack([emb1,emb2]) | Batch embeddings |
| Split | np.split | np.split(x,12,axis=1) | Split into heads |
| Squeeze / Expand dims | np.squeeze, np.expand_dims | x[None,:] | Add batch dim |
| Broadcasting | Automatic | X + position_emb | Add position to all tokens |
| Clip | np.clip | np.clip(grad,-1,1) | Gradient clipping idea |
| Round | np.round | np.round(w/scale) | Quantization |
| Quantize manual | np.round(w/scale).astype(np.int8) | q values | INT8/INT4 idea |
| Dequantize | q * scale | q*0.114 | Approx weight |
| Save / Load | np.save, np.load | np.save("emb.npy",emb) | Cache MiniLM embeddings |
| Eigenvalues/vectors | np.linalg.eig | vals,vecs=np.linalg.eig(A) | Eigen concept |
| SVD | np.linalg.svd | U,S,Vt=np.linalg.svd(X) | PCA, LoRA rank idea |
| Inverse matrix | np.linalg.inv | np.linalg.inv(A) | Math, rarely ML |
| Determinant | np.linalg.det | np.linalg.det(A-lambda*I) | Eigen equation |
| Solve linear | np.linalg.solve | np.linalg.solve(A,b) | Ax=b |

## 2. SciPy - Advanced Math and Stats

Install name: scipy, import as `from scipy import ...`

| Concept | SciPy Function | Example | Usage |
|---|---|---|---|
| Softmax stable | scipy.special.softmax | softmax(logits,axis=1) | Use this, not manual |
| Log softmax | scipy.special.log_softmax | log_softmax(logits) | Cross-entropy stable |
| Sigmoid | scipy.special.expit | expit(x) | Sigmoid function |
| GELU approx | scipy.special.erf based | 0.5*x*(1+erf(x/sqrt2)) | Activation formula |
| Cosine distance | scipy.spatial.distance.cosine | 1-cosine(a,b)=similarity | Embedding search |
| Euclidean distance | scipy.spatial.distance.euclidean | euclidean(a,b) | Vector distance |
| Manhattan distance | scipy.spatial.distance.cityblock | cityblock(a,b) | L1 distance |
| Pairwise distance | scipy.spatial.distance.cdist | cdist(embs,embs,'cosine') | All vs all similarity |
| Mean/std stats | scipy.stats.describe | describe(data) | Dataset analysis |
| Normal distribution | scipy.stats.norm | norm.pdf(x), norm.rvs() | Init, probability |
| Entropy | scipy.stats.entropy | entropy(p) | Uncertainty, loss |
| KL Divergence | scipy.stats.entropy(p,q) | entropy(p,q) | Distillation MiniLM |
| Correlation | scipy.stats.pearsonr | pearsonr(x,y) | Feature relation |
| Optimization minimize | scipy.optimize.minimize | minimize(loss,x0) | Classic ML training |
| FFT | scipy.fft.fft | fft(audio) | Audio, mel spectrogram base |
| Signal filter | scipy.signal | spectrogram, resample | Whisper audio preprocessing |
| Sparse matrix | scipy.sparse | csr_matrix | Large vocab, TF-IDF |
| Eigen sparse | scipy.sparse.linalg.eigs | eigs(A,k=10) | Large matrix PCA/PageRank |
| SVD sparse | scipy.sparse.linalg.svds | svds(X,k=64) | Dimensionality reduction |

## 3. Pandas - Dataset and Table

| Concept | Pandas Function | Example | Usage |
|---|---|---|---|
| Read CSV | pd.read_csv | pd.read_csv("commands.csv") | Load intent dataset |
| Read Excel / JSON | pd.read_excel, pd.read_json | pd.read_json("data.json") | Dataset formats |
| Head / Info | df.head(), df.info() | df.head(10) | Inspect data |
| Shape / Columns | df.shape, df.columns | df.shape # (3000,2) | Dataset size |
| Value counts | df['label'].value_counts() | Count per intent | Class imbalance check |
| Missing values | df.isna().sum(), df.dropna() | Clean null text | Data cleaning |
| Drop duplicates | df.drop_duplicates() | Remove repeat commands | Cleaning |
| Filter rows | df[df.label=="OPEN_EPG"] | Subset intent | Analysis |
| Groupby | df.groupby('label').count() | Per class stats | Imbalance |
| Shuffle | df.sample(frac=1) | Random order | Before split |
| Train test split manual | df.iloc[:80%] | Use sklearn instead | Split |
| Apply function | df['text'].apply(str.lower) | Lowercase text | Preprocessing |
| Save CSV | df.to_csv | df.to_csv("clean.csv",index=False) | Save dataset |
| Merge / Concat | pd.merge, pd.concat | Combine datasets | Augmentation merge |
| Describe | df.describe() | Numeric stats | Embedding stats |
| Crosstab | pd.crosstab(y_true,y_pred) | Confusion matrix table | Evaluation |
| Convert to NumPy | df.values, df.to_numpy() | X=df.values | Feed to model |

## 4. Scikit-learn - Classic ML and Evaluation

Import: `from sklearn... import ...`

| Concept | Sklearn Function | Example | Usage |
|---|---|---|---|
| Train/val/test split | train_test_split | train_test_split(X,y,test_size=0.2,stratify=y) | Dataset split |
| Accuracy | accuracy_score | accuracy_score(y_true,y_pred) | Head evaluation |
| Confusion matrix | confusion_matrix | confusion_matrix(y_true,y_pred) | Which intent confused |
| Classification report | classification_report | print(classification_report(...)) | Precision recall F1 |
| Precision/Recall/F1 | precision_score etc | f1_score(...,average='macro') | Imbalanced metric |
| Cosine similarity matrix | cosine_similarity | cosine_similarity(embs) | Sentence search |
| Normalize | normalize | normalize(embs) # L2 | Embedding normalize |
| PCA | PCA | PCA(n_components=64).fit(X) | 384 -> 64 reduction, eigen |
| StandardScaler | StandardScaler | scaler.fit_transform(X) | Feature mean0 std1 |
| Logistic Regression | LogisticRegression | Baseline head 384->30 | Compare MLP head |
| MLP Classifier | MLPClassifier | hidden_layer_sizes=(64,) | Quick head prototype |
| KMeans clustering | KMeans | KMeans(n_clusters=30) | Discover intents |
| TF-IDF | TfidfVectorizer | Old text feature | Baseline before MiniLM |
| Label Encoder | LabelEncoder | le.fit_transform(labels) | Text label to number |
| Cross validation | cross_val_score | 5-fold CV | Reliable accuracy small data |
| Grid search | GridSearchCV | Tune LR, hidden size | Hyperparameter tuning |

## 5. PyTorch - Neural Network and Transformer

Import: `import torch, torch.nn as nn, torch.nn.functional as F`

| Concept | PyTorch Function | Example | Usage |
|---|---|---|---|
| Tensor create | torch.tensor, torch.randn | torch.randn(2,384) | Like NumPy but GPU+grad |
| Matrix multiply | torch.matmul, @ | Q @ K.transpose(-2,-1) | Attention |
| Linear layer | nn.Linear | nn.Linear(384,64) | Head, W_Q projection |
| Embedding layer | nn.Embedding | nn.Embedding(30522,384) | Token embedding table |
| Softmax | F.softmax, nn.Softmax | F.softmax(logits,dim=-1) | Probability |
| Log softmax | F.log_softmax | Stable | Loss calc |
| Cross-entropy loss | nn.CrossEntropyLoss | loss_fn(logits,labels) | Intent + LLM training |
| MSE loss | nn.MSELoss | Regression | Predict number |
| ReLU / GELU | F.relu, F.gelu | F.gelu(hidden) | FFN activation |
| Sigmoid | torch.sigmoid | torch.sigmoid(x) | Binary |
| Dropout | nn.Dropout | nn.Dropout(0.1) | Regularization |
| LayerNorm | nn.LayerNorm | nn.LayerNorm(384) | Transformer norm |
| RMSNorm manual | x / sqrt(mean(x^2)) | Llama norm | Implement yourself |
| Multihead Attention built-in | nn.MultiheadAttention | nn.MultiheadAttention(384,12) | Quick transformer |
| Transformer Encoder | nn.TransformerEncoder | Stack blocks | Prototype |
| Optimizer AdamW | torch.optim.AdamW | AdamW(params,lr=1e-3,weight_decay=0.01) | Train head/LoRA |
| Optimizer SGD | torch.optim.SGD | SGD(params,lr=0.01,momentum=0.9) | Classic |
| LR Scheduler | torch.optim.lr_scheduler | CosineAnnealingLR | Warmup+decay |
| Backward | loss.backward() | Compute gradients | Backprop autograd |
| Gradient step | optimizer.step() | Update weights | After backward |
| Zero grad | optimizer.zero_grad() | Clear old grad | Every batch start |
| Gradient clipping | nn.utils.clip_grad_norm_ | clip_grad_norm_(params,1.0) | Anti-exploding |
| Freeze weights | param.requires_grad=False | Freeze MiniLM | Head only training |
| Train/eval mode | model.train(), model.eval() | Dropout on/off | Important bug source |
| No grad inference | with torch.no_grad(): | Faster, less memory | Embedding extraction |
| Device GPU/CPU | .to(device), cuda | model.to('cuda') | Training speed |
| Save/load weights | torch.save, torch.load | torch.save(model.state_dict(),"head.pt") | Checkpoint |
| Dataset/DataLoader | Dataset, DataLoader | DataLoader(ds,batch_size=32,shuffle=True) | Batch training |
| Cosine similarity | F.cosine_similarity | F.cosine_similarity(a,b,dim=1) | Embedding compare |
| Normalize | F.normalize | F.normalize(emb,p=2,dim=1) | L2 normalize |
| Mean pooling | emb.mean(dim=1) | Masked mean in real code | Sentence vector |
| Argmax | torch.argmax | torch.argmax(logits,dim=1) | Predicted intent |
| Top-k sampling | torch.topk | torch.topk(logits,k=40) | LLM generation |
| Temperature sampling | softmax(logits/T) | F.softmax(logits/0.7,dim=-1) | Creative generation |
| Multinomial sample | torch.multinomial | Sample next token | LLM decoding |

## 6. HuggingFace + Other Important Libs

| Library | Main Function | Example | Usage |
|---|---|---|---|
| transformers | AutoTokenizer.from_pretrained | tokenizer("open epg") | MiniLM/Qwen tokenizer |
| transformers | AutoModel.from_pretrained | model(**inputs) | Load MiniLM |
| sentence-transformers | SentenceTransformer | model.encode(texts) | Easy MiniLM embedding |
| datasets | load_dataset | load_dataset("...") | HF datasets |
| peft | LoraConfig, get_peft_model | LoRA training | Fine-tune Qwen |
| trl | SFTTrainer | Instruction tuning | Chat fine-tune |
| accelerate | Accelerator | Multi-GPU training | Scale training |
| onnxruntime | ort.InferenceSession | sess.run(None,inputs) | Run MiniLM ONNX in Python/Rust idea |
| faiss | faiss.IndexFlatIP | index.search(emb,k=5) | Vector search RAG |
| librosa | librosa.load, feature.melspectrogram | Audio load 16kHz | Whisper preprocessing |
| torchaudio | torchaudio.load | Audio tensor | Speech pipeline |

## 7. One Example Connecting All Libs - Your Head Training

```python
import pandas as pd, numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from sentence_transformers import SentenceTransformer
import torch, torch.nn as nn

# Pandas load
df = pd.read_csv("commands.csv")
print(df['label'].value_counts())  # imbalance

# MiniLM embedding NumPy
model = SentenceTransformer("all-MiniLM-L6-v2")
X = model.encode(df['text'].tolist(), normalize_embeddings=True)  # [N,384] numpy
y = pd.factorize(df['label'])[0]  # label to number

# Sklearn split
X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,stratify=y)

# PyTorch head
head = nn.Sequential(nn.Linear(384,64), nn.GELU(), nn.Dropout(0.1), nn.Linear(64,30))
opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=0.01)
loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)

# Train loop simplified
for epoch in range(50):
    head.train()
    logits = head(torch.tensor(X_train,dtype=torch.float32))
    loss = loss_fn(logits, torch.tensor(y_train))
    opt.zero_grad(); loss.backward(); opt.step()

# Evaluate sklearn
head.eval()
with torch.no_grad():
    pred = torch.argmax(head(torch.tensor(X_test,dtype=torch.float32)),dim=1).numpy()
print(classification_report(y_test,pred))
print(confusion_matrix(y_test,pred))
np.save("head_embeddings.npy", X)  # cache
```

## 8. Quick Memory Trick

| Need | Use Library |
|---|---|
| Matrix math, attention calc | NumPy @, transpose, exp |
| Stable softmax, distance | SciPy special, spatial |
| CSV, label count, clean | Pandas |
| Split, accuracy, PCA | Scikit-learn |
| Train neural net, autograd | PyTorch |
| Load MiniLM/Qwen tokenizer | HuggingFace transformers |
| LoRA fine-tune | PEFT + TRL |
| Vector search | FAISS |
| Audio features | Librosa / torchaudio |