# Section B — Architecture & LoRA Questions

Model configuration:
- Hidden size $d_{\text{model}} = 2048$
- Layers $L = 16$
- Query heads $n_q = 32$, Key/Value heads $n_{kv} = 8$, head size $d_{\text{head}} = 64$
- MLP intermediate size $d_{\text{ff}} = 8192$
- LoRA rank $r = 32$, $\alpha = 32$
- Applied to `q, k, v, o, gate, up, down` projections (no biases)

---

## Q1. Trainable LoRA parameters per layer and in total

For a weight matrix $W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$, LoRA introduces $A \in \mathbb{R}^{r \times d_{\text{in}}}$ and $B \in \mathbb{R}^{d_{\text{out}} \times r}$, giving:
$$\text{Params}(W) = r \cdot (d_{\text{in}} + d_{\text{out}})$$

Note the Grouped-Query Attention (GQA) projection dimensions:
- Query output dim: $n_q \times d_{\text{head}} = 32 \times 64 = 2048$
- Key / Value output dim: $n_{kv} \times d_{\text{head}} = 8 \times 64 = 512$

Per projection per layer ($r = 32$):
1. `q_proj` ($2048 \to 2048$): $32 \times (2048 + 2048) = 32 \times 4096 = 131{,}072$
2. `k_proj` ($2048 \to 512$): $32 \times (2048 + 512) = 32 \times 2560 = 81{,}920$
3. `v_proj` ($2048 \to 512$): $32 \times (2048 + 512) = 32 \times 2560 = 81{,}920$
4. `o_proj` ($2048 \to 2048$): $32 \times (2048 + 2048) = 32 \times 4096 = 131{,}072$
5. `gate_proj` ($2048 \to 8192$): $32 \times (2048 + 8192) = 32 \times 10{,}240 = 327{,}680$
6. `up_proj` ($2048 \to 8192$): $32 \times (2048 + 8192) = 32 \times 10{,}240 = 327{,}680$
7. `down_proj` ($8192 \to 2048$): $32 \times (8192 + 2048) = 32 \times 10{,}240 = 327{,}680$

- **Per layer**:
  $$131{,}072 + 81{,}920 + 81{,}920 + 131{,}072 + 327{,}680 + 327{,}680 + 327{,}680 = \mathbf{1{,}409{,}024\text{ parameters}}$$
- **Total across 16 layers**:
  $$16 \times 1{,}409{,}024 = \mathbf{22{,}544{,}384\text{ parameters}}\ (\approx 22.54\text{M})$$

---

## Q2. LoRA scaling factor vs. rsLoRA scaling factor

- **Standard LoRA scaling factor**:
  $$s_{\text{LoRA}} = \frac{\alpha}{r} = \frac{32}{32} = \mathbf{1.0}$$
- **rsLoRA (Rank-Stabilized LoRA) scaling factor**:
  $$s_{\text{rsLoRA}} = \frac{\alpha}{\sqrt{r}} = \frac{32}{\sqrt{32}} = \frac{32}{4\sqrt{2}} = 4\sqrt{2} \approx \mathbf{5.6569}$$

---

## Q3. Scaling attention scores by $\sqrt{d_k}$ and standard deviation of $q \cdot k$

**Why divide by $\sqrt{d_k}$?**
Suppose each component $q_i, k_i$ ($i = 1, \dots, d_k$) is independent with mean $0$ and variance $1$. Then each product $q_i k_i$ has mean $0$ and variance:
$$\text{Var}(q_i k_i) = \text{Var}(q_i)\text{Var}(k_i) = 1 \cdot 1 = 1$$
Summing across $d_k$ independent terms:
$$\text{Var}(q \cdot k) = \sum_{i=1}^{d_k} \text{Var}(q_i k_i) = d_k$$
Without dividing by $\sqrt{d_k}$, large $d_k$ pushes dot-product logits into extreme positive or negative tails of the softmax function, causing softmax saturation and near-zero gradients during backpropagation. Dividing by $\sqrt{d_k}$ rescales the variance back to $\frac{d_k}{(\sqrt{d_k})^2} = 1$, keeping softmax gradients well-behaved.

**Standard deviation at $d_k = 64$:**
$$\text{Std}(q \cdot k) = \sqrt{\text{Var}(q \cdot k)} = \sqrt{d_k} = \sqrt{64} = \mathbf{8}$$

---

## Q4. Zero-initialization of $B$ and what `merge_and_unload()` does

- **Why initialize $B = 0$?**
  LoRA parameterizes the adapted weight as $W = W_0 + s \cdot B A$, where $A \sim \mathcal{N}(0, \sigma^2)$ and $B = 0$ at step 0. Because $B = 0$, the update $\Delta W = s \cdot B A = 0$ at initialization, so the model starts with the **exact same function** as the pre-trained base model $W_0$ (no random output perturbation). Meanwhile, because $A \neq 0$, the gradient $\frac{\partial \mathcal{L}}{\partial B}$ is immediately non-zero on step 1, breaking symmetry cleanly and allowing both $A$ and $B$ to learn (whereas initializing both $A=0$ and $B=0$ would leave gradients stuck at zero).
- **What does `merge_and_unload()` do?**
  It folds the learned low-rank adapter weights directly into the frozen base linear layers by computing:
  $$W_{\text{merged}} = W_0 + s \cdot (B A)$$
  for every LoRA-adapted module, strips out the PEFT wrapper modules and separate $A, B$ matrices from memory, and returns a standalone Hugging Face `PreTrainedModel`. This eliminates all runtime LoRA branching overhead during inference.
