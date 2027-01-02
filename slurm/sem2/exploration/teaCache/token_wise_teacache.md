# Token-Wise TeaCache (Wan 2.1 1.3B, experiment 10)

Both classifier-free guidance (CFG) branches share one sensitivity map and one token mask. **Every step contributes to the velocity estimate. Only full recomputations recalibrate sensitivity.**

## 1. Sensitivity between full recomputations

Let $p$ and $t$ be consecutive full recomputation steps. Write $m(x)$ for the mean absolute value of a tensor, taken over channels for a single token. Use $\epsilon=10^{-8}$.

At each step $k>1$, compute the global proxy from Wan's projected timestep embedding $e_k$ and its fitted polynomial $P$.

$$
\delta_k=P\left(\frac{m(e_k-e_{k-1})}{m(e_{k-1})}\right),
\qquad
\Delta_{p,t}=\sum_{k=p+1}^{t}\delta_k.
$$

For token $i$ and branch $b$, let $v^{(b)}_{k,i}$ be the output head's projected velocity. Sum **absolute changes between adjacent steps**, including partial and skipped steps. Use the velocity magnitude at $p$ as the fixed reference throughout the interval.

$$
\hat s^{(b)}_{p,t,i} =
\frac{\sum_{k=p+1}^{t}m(v^{(b)}_{k,i}-v^{(b)}_{k-1,i})}
{m(v^{(b)}_{p,i})\,(\Delta_{p,t}+\epsilon)}.
$$

Combine the two branch estimates using normalized absolute CFG weights. At the default guidance scale $g=6$, the weights are $6/11$ and $5/11$.

$$
\hat s_{p,t,i} =
\frac{|g|\hat s^{(\mathrm{cond})}_{p,t,i}
+|g-1|\hat s^{(\mathrm{uncond})}_{p,t,i}}{|g|+|g-1|}.
$$

> **Implementation note.** The code uses `max(0, P(...))` to prevent negative proxy changes and `max(magnitude, ε)` on the reference embedding and velocity magnitudes to prevent division by zero.

Use a sample only when $\Delta_{p,t}$ is finite and greater than $\epsilon$. Every full pass starts a new interval, even if the previous sample was invalid.

## 2. Warmup (steps 1–10)

- Force full passes on steps 1–5. For steps 6–10, recompute all tokens when the global accumulated proxy reaches $\tau$, otherwise reuse cached residuals. Reset the global accumulator on full passes.
- Average valid interval estimates ending at steps 5–10. The first eligible pair is $4\to5$. Use ones if no samples qualify.
- At step 10, clamp the raw average to $[0.001,1]$ and initialize per-token errors to zero. If step 10 was skipped, carry the unfinished measurement interval into step 11.

## 3. Selective recomputation (steps 11–50)

1. Accumulate $E_i\leftarrow E_i+s_i\delta_t$ and select tokens with $E_i\ge\tau$. Run separate generations for $\tau=0.04$ and $0.08$.
2. Force a full refresh every eight steps after warmup, at **18, 26, 34, 42 and 50**. Otherwise, if exactly one token qualifies, add the remaining token with the largest error to avoid Wan's singleton dimension issue. The default full-pass fallback fraction is 1.0.
3. On each branch, run transformer blocks only for active tokens. Apply 3D RoPE at the original token positions. Update each block's cached keys after RoPE and its values for active tokens. Active queries attend to all $N$ cached keys and values, costing $O(|\mathcal A_t|N)$ for self-attention.
4. Update active residuals $R_i^{(b)}=h_i^{(b)}-X_i^{(b)}$. Run the output head on $X^{(b)}+R^{(b)}$ for every token, even when the active set is empty. Reset only active errors after both branches finish.
5. After **any full pass** with a valid sample, update the raw sensitivity and clamp it for subsequent steps.

$$
s_i^{\mathrm{raw}}\leftarrow\alpha\hat s_{p,t,i}+(1-\alpha)s_i^{\mathrm{raw}},
\qquad s_i\leftarrow\operatorname{clip}(s_i^{\mathrm{raw}},0.001,1).
$$

The default $\alpha=1$ replaces the previous estimate. Partial and skipped passes preserve the sensitivity map and continue the measurement interval.

## 4. Pseudocode

~~~python
# Run once per threshold. Velocity arrays contain both CFG branches.
global_error = delta_sum = 0
samples = []
previous = reference = None
alpha, eps = 1.0, 1e-8

for t in range(1, 51):
    delta = projected_embedding_proxy(t) if t > 1 else 0
    if t <= 10:
        global_error += delta
        active = ALL if t <= 5 or global_error >= tau else EMPTY
        if active == ALL:
            global_error = 0
    else:
        E += s * delta
        active = ALL if (t - 10) % 8 == 0 else select_with_promotion(E, tau)

    update_branch_kv_and_residuals(active, t)
    v = project_all_tokens(t)
    if previous is not None:
        path += mean_abs_channels(v - previous)
        delta_sum += delta
    previous = v

    if t > 10:
        E[active] = 0
    if active == ALL:
        if reference is not None and t >= 5 and isfinite(delta_sum) and delta_sum > eps:
            scale = mean_abs_channels(reference)  # Safeguards described in Section 1
            estimate = cfg_weighted_mean(path / scale / (delta_sum + eps))
            if t <= 10:
                samples.append(estimate)
            else:
                raw = alpha * estimate + (1 - alpha) * raw
                s = clip(raw, 0.001, 1.0)
        reference = v
        path = zeros_like(mean_abs_channels(v))
        delta_sum = 0

    if t == 10:
        raw = mean(samples, axis=0) if samples else ones(N)
        s = clip(raw, 0.001, 1.0)
        E = zeros(N)
    step_scheduler_with_cfg(v, t)
~~~

[Experiment 10 runner](experiment10/token_teacache_runner.py) · [Generation defaults](experiment10/generate.sh) · [Velocity accumulation](experiment9/token_teacache_runner.py) · [Selection and recalibration](experiment7/token_teacache_runner.py)
