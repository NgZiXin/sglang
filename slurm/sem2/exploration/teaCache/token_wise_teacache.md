# Token-Wise TeaCache (Wan 2.1 1.3B, experiment 15)

Both classifier-free guidance (CFG) branches share one sensitivity map and one token mask. **Normalize each velocity change by the immediately preceding step's velocity magnitude, then accumulate.** This rolling reference applies during warmup and online recalibration, including partial and skipped steps.

## 1. Sensitivity over a measurement interval

Let $p$ be the step before the first change measured and $t$ the final step. Write $m(x)$ for the mean absolute value, taken over channels for a single token.

At each step $k>1$, compute the global proxy from Wan's projected timestep embedding $e_k$ and its fitted polynomial $P$.

$$
\delta_k=P\left(\frac{m(e_k-e_{k-1})}{m(e_{k-1})}\right),
\qquad
\Delta_{p,t}=\sum_{k=p+1}^{t}\delta_k.
$$

For token $i$ and branch $b$, let $v^{(b)}_{k,i}$ be the output head's projected velocity. Compute the relative change at each step, then divide the sum of these changes by the accumulated proxy.

$$
r^{(b)}_{k,i} =
\frac{m(v^{(b)}_{k,i}-v^{(b)}_{k-1,i})}{m(v^{(b)}_{k-1,i})},
\qquad
\hat s^{(b)}_{p,t,i} =
\frac{\sum_{k=p+1}^{t} r^{(b)}_{k,i}}{\Delta_{p,t}}.
$$

Combine the two branch estimates using normalized absolute CFG weights. At the default guidance scale $g=6$, the weights are $6/11$ and $5/11$.

$$
\hat s_{p,t,i} =
\frac{|g|\hat s^{(\mathrm{cond})}_{p,t,i}
+|g-1|\hat s^{(\mathrm{uncond})}_{p,t,i}}{|g|+|g-1|}.
$$

> **Implementation note.** With $\epsilon=10^{-8}$, the code uses `max(0, P(...))` to prevent negative proxy changes and `max(magnitude, ε)` to avoid division by zero for embeddings and velocities. It accepts only finite $\Delta_{p,t}>\epsilon$ and adds $\epsilon$ to that denominator.

## 2. Warmup (steps 1–10)

- Force full passes on steps 1–5. For steps 6–10, recompute all tokens when the global accumulated proxy reaches $\tau$. Otherwise, reuse cached residuals. Reset the global error on each full pass.
- Use **one continuous calibration interval** from step 4 to step 10. Sum six relative changes ($4\to5$ through $9\to10$) and the six corresponding proxy changes. Full passes during warmup leave these sums intact.
- At the end of step 10, even if skipped, combine the branch estimates, clamp to $[0.001,1]$ and initialize per-token errors to zero. If the interval is invalid, use sensitivity 1 for every token.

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

The default $\alpha=1$ replaces the previous estimate. Online recalibration uses a separate interval from the preceding full pass $p$ through the current full pass $t$. Every full pass resets these interval sums, even if the sample is invalid. Partial and skipped passes keep accumulating without changing sensitivity.

For example, if step 9 was the last full pass before step 18, the first online update sums changes from $9\to10$ through $17\to18$. The change at step 10 contributes to both warmup and this online interval.

## 4. Pseudocode

~~~python
# Run once per threshold. Each path holds one value per branch and token.
global_error = warm_delta = online_delta = 0.0
warm_path = zeros((2, N))
online_path = zeros((2, N))
previous = None
alpha, eps = 1.0, 1e-8

def estimate(path, total, fallback):
    if not isfinite(total) or total <= eps:
        return fallback
    return cfg_weighted_mean(path / (total + eps))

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
        # Apply the numerical safeguards in Section 1.
        change = mean_abs_channels(v - previous) / mean_abs_channels(previous)
        online_path += change
        online_delta += delta
        if 5 <= t <= 10:
            warm_path += change
            warm_delta += delta
    previous = v

    if t == 10:
        raw = estimate(warm_path, warm_delta, ones(N))
        s = clip(raw, 0.001, 1.0)
        E = zeros(N)
    elif t > 10:
        E[active] = 0
        if active == ALL:
            sample = estimate(online_path, online_delta, raw)
            raw = alpha * sample + (1 - alpha) * raw
            s = clip(raw, 0.001, 1.0)

    if active == ALL:
        online_path.fill(0)
        online_delta = 0.0
    step_scheduler_with_cfg(v, t)
~~~

[Experiment 15 runner](experiment15/token_teacache_runner.py) · [Generation defaults](experiment15/generate.sh) · [Selection and recalibration](experiment7/token_teacache_runner.py)
