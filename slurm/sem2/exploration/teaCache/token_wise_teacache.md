# Token-Wise TeaCache (Wan 2.1 1.3B)

Research note on accelerating TeaCache further by replacing global (all-token) recomputation with **per-token selective recomputation** using sensitivity-weighted error accumulation.

---

## 1. Core Idea

In vanilla TeaCache, a single scalar error accumulator decides whether to recompute **all $N$ tokens** or skip the step and reuse the cached residual for **all $N$ tokens**.

Token-wise TeaCache refines this to spatiotemporal caching over a 50-step denoising cycle:

1. **Steps 1–10 (Warmup):** Run vanilla TeaCache normally and collect per-token sensitivity between successive full-compute steps (accumulating $\delta_t$ across any skipped steps in between, skipping early spike steps `2–4`).
2. **Sensitivity estimation:** For each full-compute transition $p \to t$, measure each token's relative velocity change divided by the accumulated TeaCache proxy change $\Delta_{p \to t} = \sum_{k=p+1}^{t} \delta_k$.
3. **Clamping (no min-max normalization):** Clamp raw sensitivity $s_i$ to $[s_{\min}, s_{\max}]$ with $s_{\min} > 0$ and $s_{\max} = 1.0$. If most tokens saturate at `1.0`, the algorithm gracefully reverts to vanilla TeaCache.
4. **Steps 11–50 (Selective recomputation):** Maintain a per-token L1 accumulator $E_i$ updated each step by $s_i \cdot \delta_t$.
5. **Active / Inactive partition:** Tokens with $E_i \ge \tau$ are **active** ($\mathcal{A}_t$); the rest are **inactive** ($\mathcal{I}_t$).
6. **Partial forward pass:** Run the transformer stack only on active tokens $\mathcal{A}_t$, letting them attend to all $N$ tokens via cached keys/values ($O(|\mathcal{A}_t| \cdot N)$ self-attention).
7. **Token update:** Update all tokens using fresh outputs for $\mathcal{A}_t$ and cached residuals for $\mathcal{I}_t$.
8. **Accumulator reset:** Reset $E_i \leftarrow 0$ only for active tokens; inactive tokens keep accumulating.

---

## 2. Design Decisions

| Decision | Choice |
| :--- | :--- |
| **Target model** | Wan 2.1 1.3B |
| **CFG handling** | Shared active mask, sensitivity map, and accumulator across `cond` and `uncond` branches |
| **Step-change proxy ($\delta_t$)** | TeaCache's `poly1d(rel_l1(modulated_inp))` (or Wan 2.1's `e0` modulation polynomial) |
| **KV caching** | Store per-block cached `(K, V)` for both CFG branches to achieve true $O(A \cdot N)$ self-attention |
| **Sensitivity normalization** | **No min-max normalization.** Clamp directly into $[s_{\min}, 1.0]$ (with $s_{\min} > 0$ so no token freezes forever) |
| **Warmup pairs** | **Accumulated (`delta_accum`):** use every successive full-compute pair $p \to t$ in steps `sens_start_step..10`, summing $\delta_t$ across any skipped steps in between; fall back to $s = \mathbf{1}$ if none occur |

---

## 3. Grounding in Vanilla TeaCache

At each denoising step $t$, standard TeaCache computes the relative L1 difference of the first block's AdaLN-modulated input $h_t^{\text{mod}} \in \mathbb{R}^{N \times d}$ and rescales it with a pre-fitted polynomial:

$$\delta_t = \operatorname{poly1d}\!\left(\frac{\|h_t^{\text{mod}} - h_{t-1}^{\text{mod}}\|_1}{\|h_{t-1}^{\text{mod}}\|_1 + \epsilon}\right)$$

*(Note: clamp $\delta_t = \max(\delta_t, 0)$ to guard against negative polynomial tail values.)*

Vanilla TeaCache updates a single scalar accumulator $E_t = E_{t-1} + \delta_t$. If $E_t \ge \tau$, it runs a full forward pass, caches $R_{\text{prev}} = O_t - I_t$, and resets $E_t \leftarrow 0$. Otherwise, it returns $O_t = I_t + R_{\text{prev}}$.

---

## 4. Formalization: Token-Wise TeaCache

Let:
- $N$: number of 3D latent video tokens
- $T = 50$: total denoising steps
- $T_{\text{warm}} = 10$: warmup steps
- $L$: number of Wan 2.1 DiT blocks
- $b \in \{\text{cond}, \text{uncond}\}$: CFG branches

### Phase 1: Warmup & Sensitivity Estimation ($t = 1, \dots, T_{\text{warm}}$)

Run vanilla TeaCache on both CFG branches, populating `(K, V)` caches whenever a full forward pass executes.

Let $\mathcal{P}$ be the set of successive full-compute pairs $(p, t)$ during warmup with $t \ge T_{\text{sens\_start}}$ (e.g., `5` to skip early spike steps `2–4`), where step $p$ was the previous full-compute step and any steps in $\{p+1, \dots, t-1\}$ were skipped by TeaCache. Define the accumulated proxy change across the interval:

$$\Delta_{p \to t} = \sum_{k=p+1}^{t} \delta_k$$

For each $(p, t) \in \mathcal{P}$ and each token $i \in \{1, \dots, N\}$:

$$\hat{s}_{p \to t, i} = \frac{\|v_{t, i} - v_{p, i}\|_1 / (\|v_{p, i}\|_1 + \epsilon)}{\Delta_{p \to t} + \epsilon}$$

where $v_{t, i} = \text{out}_{t, i}^{\text{cond}}$ (or optionally the CFG-guided velocity).

At the end of warmup ($t = T_{\text{warm}}$):

- If $|\mathcal{P}| > 0$:
  $$\bar{s}_i = \frac{1}{|\mathcal{P}|} \sum_{(p, t) \in \mathcal{P}} \hat{s}_{p \to t, i}, \qquad s_i = \operatorname{clip}(\bar{s}_i,\, s_{\min},\, s_{\max})$$
  with a small floor $s_{\min} > 0$ (e.g., `1e-3`) and $s_{\max} = 1.0$.
- If $|\mathcal{P}| = 0$: fall back to $s_i = 1.0\;\forall i$, reverting cleanly to vanilla TeaCache.

### Phase 2: Shared-Mask Selective Recomputation ($t = T_{\text{warm}}+1, \dots, T$)

Maintain:
- Shared per-token error accumulator $E \in \mathbb{R}^N$ (initialized to $0$)
- Per-branch cached full-stack residual $R_{\text{prev}}^{(b)} \in \mathbb{R}^{N \times d}$
- Per-branch, per-block KV cache $(K_{\text{cache}}^{(\ell, b)}, V_{\text{cache}}^{(\ell, b)}) \in \mathbb{R}^{N \times d}$ for $\ell = 1, \dots, L$

At step $t$:

1. **Accumulate** per-token proxy change for all tokens (before thresholding):
   $$E_i \leftarrow E_i + s_i \cdot \delta_t \quad \forall i \in \{1, \dots, N\}$$
2. **Partition** using threshold $\tau$ (shared across CFG branches):
   $$\mathcal{A}_t = \{i : E_i \ge \tau\} \quad (\text{active}), \qquad \mathcal{I}_t = \{1, \dots, N\} \setminus \mathcal{A}_t \quad (\text{inactive})$$
3. **Partial forward pass** (for each branch $b \in \{\text{cond}, \text{uncond}\}$, if $\mathcal{A}_t \neq \emptyset$):
   - Gather $h^{(b)} = X^{(b)}[\mathcal{A}_t] \in \mathbb{R}^{|\mathcal{A}_t| \times d}$.
   - For each block $\ell = 1, \dots, L$:
     - Compute $Q_{\mathcal{A}}^{(b)}, K_{\mathcal{A}}^{(b)}, V_{\mathcal{A}}^{(b)}$ only on active tokens.
     - Apply Wan 2.1's 3D RoPE using the **original token positions** `freqs[active_idx]` (not `0..A-1`).
     - Scatter post-RoPE keys and values into cache:
       $$K_{\text{cache}}^{(\ell, b)}[\mathcal{A}_t] \leftarrow K_{\mathcal{A}}^{(b)}, \qquad V_{\text{cache}}^{(\ell, b)}[\mathcal{A}_t] \leftarrow V_{\mathcal{A}}^{(b)}$$
     - Run rectangular self-attention ($O(|\mathcal{A}_t| \cdot N)$):
       $$\text{AttnOut}^{(b)} = \operatorname{Attention}\!\left(Q_{\mathcal{A}}^{(b)},\, K_{\text{cache}}^{(\ell, b)},\, V_{\text{cache}}^{(\ell, b)}\right)$$
     - Run cross-attention, FFN, and AdaLN on $|\mathcal{A}_t|$ tokens only.
   - Update cached residual for active tokens:
     $$R_{\text{prev}}^{(b)}[\mathcal{A}_t] \leftarrow h^{(b)} - X^{(b)}[\mathcal{A}_t]$$
4. **Update all tokens** on both branches:
   $$O^{(b)} = X^{(b)} + R_{\text{prev}}^{(b)} \quad \forall b \in \{\text{cond}, \text{uncond}\}$$
5. **Reset** accumulators for active tokens only:
   $$E[\mathcal{A}_t] \leftarrow 0$$

---

## 5. Pseudocode

```python
# Config
T = 50
T_warm = 10
T_sens_start = 5         # skip early spike steps 2..4
tau = rel_l1_thresh
s_min = 1e-3             # strictly > 0 so no token freezes forever
s_max = 1.0              # saturating at 1.0 reverts to TeaCache
eps = 1e-8

# Shared state
E_global = 0.0
E = zeros(N)             # per-token L1 accumulator
s = ones(N)              # per-token sensitivity in [s_min, s_max]
sens_samples = []
prev_mod_inp = None
prev_v = None
prev_calc_step = None
delta_since_prev_calc = 0.0

# Per-branch CFG caches (b in {"cond", "uncond"})
R_prev = {"cond": None, "uncond": None}
KV_cache = {
    "cond":   [None] * L,
    "uncond": [None] * L,
}

for t in range(1, T + 1):
    x_in = {"cond": latent_tokens(t), "uncond": latent_tokens(t)}

    # TeaCache proxy change (Wan 2.1 modulated_inp / e0 with poly1d)
    mod_inp = get_modulated_input(x_in["cond"], t)
    if prev_mod_inp is None:
        delta_t = float("inf")
    else:
        rel_l1 = (mod_inp - prev_mod_inp).abs().mean() / (prev_mod_inp.abs().mean() + eps)
        delta_t = max(poly1d(rel_l1), 0.0)

    # ==========================================================
    # Phase 1: Warmup (Steps 1..10) — Vanilla TeaCache
    # ==========================================================
    if t <= T_warm:
        if t == 1 or (E_global + delta_t >= tau):
            x_out = {}
            for b in ("cond", "uncond"):
                x_out[b], KV_cache[b] = forward_full_and_cache_kv(x_in[b], t, branch=b)
                R_prev[b] = x_out[b] - x_in[b]
            E_global = 0.0
            cur_was_calc = True
        else:
            x_out = {b: x_in[b] + R_prev[b] for b in ("cond", "uncond")}
            E_global += delta_t
            cur_was_calc = False

        # Accumulate delta_t across any skipped steps since the last full compute
        if prev_calc_step is not None and isfinite(delta_t):
            delta_since_prev_calc += delta_t

        # Collect sensitivity for every successive full-compute pair (p -> t)
        if cur_was_calc:
            if (
                t >= T_sens_start
                and prev_v is not None
                and prev_calc_step is not None
                and delta_since_prev_calc > eps
            ):
                cur_v = x_out["cond"]
                token_rel_dv = (
                    (cur_v - prev_v).abs().mean(dim=-1)
                    / (prev_v.abs().mean(dim=-1) + eps)
                )
                sens_samples.append(token_rel_dv / (delta_since_prev_calc + eps))

            prev_v = x_out["cond"]
            prev_calc_step = t
            delta_since_prev_calc = 0.0

        # Finalize sensitivity at step 10 (no min-max normalization)
        if t == T_warm:
            if len(sens_samples) > 0:
                s_raw = stack(sens_samples, dim=0).mean(dim=0)   # [N]
                s = clamp(s_raw, min=s_min, max=s_max)
            else:
                s = ones(N)   # graceful fallback to vanilla TeaCache
            E = zeros(N)

    # ==========================================================
    # Phase 2: Shared-Mask Selective Recomputation (Steps 11..50)
    # ==========================================================
    else:
        # 1. Accumulate per-token diff BEFORE thresholding
        E += s * delta_t

        # 2. Shared active / inactive partition
        active_idx = nonzero(E >= tau)   # length A

        # 3. Partial forward pass on both branches using the same active_idx
        if len(active_idx) > 0:
            rope_active = rope_freqs_3d[active_idx]   # original 3D positions

            for b in ("cond", "uncond"):
                h = x_in[b][active_idx]               # [A, D]
                for l in range(L):
                    q_a, k_a, v_a = blocks[l].qkv(h)
                    q_a = apply_rope_3d(q_a, rope_active)
                    k_a = apply_rope_3d(k_a, rope_active)

                    # Scatter fresh K, V into cache; keep inactive K, V cached
                    K_all, V_all = KV_cache[b][l]
                    K_all[active_idx] = k_a
                    V_all[active_idx] = v_a
                    KV_cache[b][l] = (K_all, V_all)

                    # Rectangular self-attention: O(A * N)
                    attn_out = attention(q_a, K_all, V_all)
                    h = blocks[l].post_attn_cross_ffn(h, attn_out, t, branch=b)

                # Update cached residual for active tokens
                R_prev[b][active_idx] = h - x_in[b][active_idx]

        # 4. Update all tokens (fresh for active, cached residual for inactive)
        x_out = {b: x_in[b] + R_prev[b] for b in ("cond", "uncond")}

        # 5. Reset accumulator ONLY for active tokens
        E[active_idx] = 0.0

    prev_mod_inp = mod_inp
    step_scheduler_with_cfg(x_out["cond"], x_out["uncond"], t)
```

---

## 6. Implementation Notes & Caveats

1. **Apply 3D RoPE before caching `K`:** Store post-RoPE `K_all` so inactive tokens never need RoPE re-applied during rectangular attention. Always index `rope_freqs_3d[active_idx]` (not `0..A-1`).
2. **Clamp `delta_t >= 0`:** Because `poly1d` can go slightly negative at small tail values, clamping prevents subtracting from $E$ or flipping the sign of $\hat{s}_{t, i}$.
3. **Stale sensitivity across denoising stages:** Early steps (1–10) capture global layout/motion; later steps (25–50) refine fine texture/edges. Worth benchmarking static vs. periodic sensitivity refresh.
4. **KV cache memory:** Caching `(K, V)` for all $L$ blocks and both CFG branches adds $O(2 \cdot L \cdot N \cdot d)$ memory.
5. **Gather/scatter overhead:** When $|\mathcal{A}_t| / N$ is high (e.g., $> 0.7$), sparse indexing and variable sequence lengths may cost more than a full pass. Consider a full-pass fallback threshold.
