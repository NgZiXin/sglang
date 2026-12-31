# Token-Wise TeaCache Results Summary (Wan 2.1 T2V 1.3B)

Setup: `480×832`, `81` frames (`21×30×52 = 32,760` latent tokens), `50` steps, `CFG=6`, `seed=42`, `flow_shift=8`, prompt: `"a horse galloping across an open field"`. Shared CFG mask, `WAN_1_3B_COEFFS_RET` on `timestep_proj`, clamping `[0.001, 1.0]` (no min-max norm), post-RoPE KV cache with `O(A·N)` FlashAttention.

---

## 1. Speed & Compute (`perf.json` apples-to-apples, excl. step 1 warmup)

| `tau` | Run ID | Method | Steps (`full / skip / part`) | Selective Active (11–50) | Selective Time (11–50) | Total Denoise (excl. step 1) | Peak VRAM |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`0.04`** | `1506080` | Vanilla TeaCache baseline | `35 / 15 / 0` | — | `36.46s` | `47.03s` | `22.4 GB` |
| **`0.04`** | **`1505626`** | **Token-Wise (`delta_accum`)** | **`10 / 1 / 39`** | **`48.2%` (`19.27` eq)** | **`26.31s` (`-27.8%`)** | **`38.03s` (`-19.1%`)** | **`22.2 GB`** |
| **`0.08`** | `1502064` | Vanilla TeaCache fallback | `23 / 27 / 0` | `40.0%` (`16.00` eq) | `19.85s` | `30.48s` | `22.2 GB` |
| **`0.08`** | `1505094` | Token-Wise (`st5` only) | `7 / 5 / 38` | `27.8%` (`11.11` eq) | `15.59s` (`-21.5%`) | `23.70s` (`-22.2%`) | `22.2 GB` |
| **`0.08`** | `1505126` | Token-Wise (dense `5–10`) | `10 / 2 / 38` | `28.0%` (`11.20` eq) | `15.48s` (`-22.0%`) | `27.22s` (`-10.7%`) | `22.2 GB` |
| **`0.08`** | **`1505627`** | **Token-Wise (`delta_accum`)** | **`7 / 5 / 38`** | **`26.3%` (`10.53` eq)** | **`13.92s` (`-29.9%`)** | **`21.52s` (`-29.4%`)** | **`22.2 GB`** |

*`1506080` step count is derived from `denoise_steps_ms > 50ms` in `perf.json`. `steps.csv` DiT-only times follow the same trend (`1505627`: `13.53s` sel / `20.79s` total excl. step 1 vs. `1502064`: `19.50s` sel / `26.84s` total).*

---

## 2. Sensitivity & Correlation Summary

| Run ID | Warmup Pairs | `s_raw` mean / med | `s_clamped` mean / med (`% at 1.0`) | Corr vs dense `avg(5–10)`<br>(raw / clamped) | Corr vs `st10`<br>(raw / clamped) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `1502064` (`start=2`) | `4` (`2,3,4,5`) | `6.977 / 7.034` | `1.000 / 1.000` (`100.0%`) | — | — |
| `1505094` (`st5` only) | `1` (`4→5`) | `0.817 / 0.580` | `0.650 / 0.580` (`19.5%`) | `0.776 / 0.800` | `0.433 / 0.648` |
| `1505126` (dense `5–10`) | `6` (`4→5..9→10`) | `0.772 / 0.595` | `0.657 / 0.595` (`17.0%`) | `1.000 / 1.000` | `0.774 / 0.829` |
| **`1505627` (`0.08, accum`)** | `3` (`4→5, 5→7, 7→9`) | `0.719 / 0.528` | `0.610 / 0.528` (`15.0%`) | **`0.959 / 0.937`** | `0.590 / 0.669` |
| **`1505626` (`0.04, accum`)** | `5` (`4→5..8→9`) | `0.779 / 0.609` | `0.665 / 0.609` (`16.7%`) | **`0.986 / 0.981`** | `0.656 / 0.732` |

- **Exclude steps 2–4:** Velocity spikes in steps 2–4 (`s_sample = 6.1–10.6`) saturate every token to `1.0`; starting at step 5 drops `s_clamped` mean to `~0.61–0.67` (`0%` at `0.001` floor).
- **Cross-threshold consistency:** `delta_accum` heatmaps at `0.04` vs `0.08` match at **`r = 0.969` overall** (`0.916–0.988` per frame).
- **Sensitivity drift:** Adjacent steps correlate strongly (`st9` vs `st10`: `r = 0.864–0.897`), while `st5` vs `st10` drops to `r = 0.433` raw (`0.648` clamped).

---

## 3. Key Takeaways

1. **Consistent speedup at both thresholds with no VRAM penalty (`~22.2 GB`):**
   - `tau=0.04`: **`-27.8%`** selective (`-19.1%` total excl. step 1) vs. vanilla TeaCache `1506080`.
   - `tau=0.08`: **`-29.9%`** selective (`-29.4%` total excl. step 1) vs. vanilla TeaCache `1502064`.
2. **`delta_accum` beats both `st5`-only and dense warmup:** Gets `r = 0.959 / 0.937` vs. the 6-pair dense average while keeping all warmup skips.
3. **Low sparse overhead:** Partial steps at `~29%` active tokens take `396–399 ms` vs. `1218 ms` full (`~3.5%` overhead).
4. **Sharp localization:** Heatmaps cleanly isolate the moving horse and descending horizon/sky pan band from static background.

---

## 4. Next Steps

- Visually/quantitatively compare video quality (`1506080` vs `1505626`, `1502064` vs `1505627`).
- Test periodic sensitivity refresh during steps 11–50 to address early-to-late drift.
- Sweep higher thresholds (`tau = 0.10, 0.12`) and additional prompts/seeds.
