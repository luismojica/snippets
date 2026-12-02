# Sparse feature conditioning in transformer LLMs

## Problem
Given text tokens and a high-dimensional sparse vector x, condition a pretrained decoder-only LLM on both. Represent x as active (feature ID, value) pairs rather than materializing the full vector. Learn feature embeddings and encode numeric values explicitly (including sign and magnitude where relevant).

## Architectural options

| Approach | Mechanism | Trade-offs |
|---|---|---|
| Text serialization | Serialize active features as key-value text in the prompt. | No architecture changes; token overhead and weak numeric inductive bias. |
| Feature tokens | Map each active feature to a learned embedding, project to model width, and prepend to text embeddings. | Preserves individual features; sequence length grows with sparsity count. |
| Soft prompting | Pool value-aware feature embeddings and project to K learned, input-dependent virtual tokens. | Fixed context overhead; pooling may lose feature interactions. |
| Attention resampling | Use K learned queries to cross-attend to active feature embeddings (Perceiver-style), then project to model width. | Fixed LLM context cost and richer interactions; additional encoder compute. |
| Cross-attention | Keep feature embeddings in a separate memory; add cross-attention blocks to selected transformer layers. | Direct access to features throughout generation; architecture and serving changes. |
| FiLM conditioning | Generate layer-wise scale and shift vectors from the features: h' = gamma(x) * h + beta(x). | No extra sequence tokens; modifies hidden-state computation and may require careful initialization. |

## Implementation details
For active feature i with value v_i, construct z_i = E[i] + g(v_i), where E is a learned ID embedding and g is a learned numeric encoder. Alternatively use value-weighted embeddings for appropriate feature semantics. Apply padding masks; use permutation-invariant pooling or attention for unordered features. Project feature representations to the LLM hidden dimension before prefixing. Mask feature positions out of the language-model loss, while allowing text tokens to attend to them. For FiLM, initialize near identity (gamma=1, beta=0); for cross-attention consider zero-initialized residual gates.

## Recommended experiment
1. Establish text-only and serialized-feature baselines.
2. Start with a frozen 1–3B parameter decoder-only LLM, 64-dimensional feature embeddings, and trainable feature projection. Compare individual feature tokens with a pooled prefix of eight virtual tokens. These sizes are starting hypotheses, not validated optima.
3. Replace pooling with a learned attention resampler if compression limits quality.
4. Compare LoRA adaptation, cross-attention, and FiLM only if simpler approaches underperform.

Train using conditional next-token cross-entropy or a task-specific objective. Backpropagate through the frozen LLM to train the feature encoder. Evaluate task quality, feature ablations and shuffling, robustness to missing/unseen features, latency, memory, and context overhead. Compare at matched training and inference budgets. Prefix tokens increase prefill and KV-cache costs; separate cross-attention adds its own memory and compute costs.

## Related reading
- Li and Liang, Prefix-Tuning (2021): https://arxiv.org/abs/2101.00190
- Lester et al., The Power of Scale for Parameter-Efficient Prompt Tuning (2021): https://arxiv.org/abs/2104.08691
- Jaegle et al., Perceiver IO (2021): https://arxiv.org/abs/2107.14795
- Perez et al., FiLM (2018): https://arxiv.org/abs/1709.07871

These are architectural inspirations, not evidence that a particular configuration is optimal for sparse feature conditioning.
