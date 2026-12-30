# Experiment 45 · Street threshold sweep

Submit `sbatch generate.sh` from this folder. One H100 job runs three videos sequentially
at 0.09, 0.08 and 0.07. Seed 42, 50 steps, five warmup steps, no forced tail or age
limit. This imports Experiment 43's historical CFG with linear raw e0 accumulation.
Keep experiments 4, 12, 19, 26 and 43 in the checkout.

By default the comparison reads Experiment 43's 1496637_street_qMg8sV
from scratch. Set EXP43_STREET to override its location. This job never
regenerates the two reference videos. If scratch has been cleared, all three
new videos and final latents are still saved. After copying the results locally,
run `python report.py PATH_TO_SWEEP PATH_TO_1496637_street_qMg8sV` to add references.

Open report.html or summary.csv to compare overall and early token activity,
denoising time and final latent error. Dense and 0.10 timings come from a separate job.
