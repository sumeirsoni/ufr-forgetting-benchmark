# Activation Geometry Is Not Gradient Isolation: Testing UFO, ANNA, and Top-k SAEs on Continual Learning

## TL;DR

- **Activation regularization left little recoverable Factor 2 information.** UFO, ANNA, ANNA + covariance, and Top-k SAE finished at **3.9% to 4.6%** with the frozen head and **3.7% to 5.2%** after fitting a fresh linear probe. Both ranges are close to **3.45%** chance. The probe supports loss of linear recoverability under the tested budget.
- **Nuclear norm had the strongest retention among the soft penalties.** Its means were **8.4%** frozen and **13.0%** with a fresh probe. In the earlier (p=53) sweep, MLP ANNA at λ = 0.1 brought mean Layer 0 RankMe to **3.6**, compared with **390.0** for the no-decay baseline, and had lower shifted-rule accuracy.
- **Partial isolation and sparsity left Factor 2 vulnerable.** Split MLP had mean cross-factor gradient cosine **+0.0055** and retained **3.5%**. The L1 run had **48.3%** near-zero trunk linear weights and retained **3.4%**.
- **Full structural isolation preserved both rules through the shift.** The factored model reached **100%** shifted-rule accuracy, **100%** frozen-head retention, and **100%** probe recovery. AdamW received all trunk parameters after warmup. Its mean grokking step was **467**, versus **2,000** for weight decay, a **4.3×** speedup by step count.

## Motivation & hypothesis

Kumar, Clune, Lehman, and Stanley use *unified factored representations* to describe internal representations that capture reusable regularities and separate distinct factors. Sheppard, Albalak, Lehman, and Stanley use an auxiliary autoencoder to encourage compressible activations. The-puzzler's ANNA instead pulls each activation toward its nearest neighbors in activation space. This benchmark uses a per-example bottleneck autoencoder as its UFO-inspired penalty and a two-layer ANNA schedule. [UFR and the fractured entangled representation hypothesis](https://arxiv.org/abs/2505.11581v2) · [Unified Factored Organizers](https://arxiv.org/abs/2611.11862) · [Beautiful on the Inside](https://the-puzzler.github.io/blog/beautiful-on-the-inside/)

A single-factor shift gives these ideas a test. The model first learns two independent rules. It then receives supervision for a replacement of one rule alone. Compression or alignment can change activation geometry while updates to shared parameters still change the untouched computation. End-to-end factoring predicts that updates for one rule leave the other rule's parameters and predictions intact.

## Experimental setup

- **Task.** A two-layer causal Transformer reads `[x1, y1, x2, y2, =]` with (p=29). The rules are `z1 = (x1 + y1) % p` and `z2 = (x2 - y2) % p`. Separate heads read the final-position residual stream after its last normalization. The train and test sets contain 12,000 and 4,000 distinct tuples, with a fixed split seed of 1729. Each condition uses training seeds 0, 1, and 2.
- **Phase 1.** AdamW uses learning rate 0.001, batch size 512, and weight decay 1.0 for the main comparison. Training runs for up to 3,000 steps. The gate requires both test accuracies to reach 98% at three consecutive evaluations, 100 steps apart. The reported grokking step is the first evaluation in that streak. The MLP regularizers act at the equals token in both layers and are disabled for the shift.
- **Phase 2.** The shifted rule is `z1_new = (x1 + 2*y1) % p`. The unchanged rule supplies zero training gradient. For 100 steps, only `head1` trains at learning rate 0.001. A fresh AdamW optimizer then trains the trunk and `head1` at 0.0005 through step 1,000. Weight decay is zero in both stages. `head2` stays frozen.
- **Probe.** A fresh linear `z2` head trains for 300 steps on frozen post-normalization readout features from the original training split. Its test accuracy estimates the original rule's remaining linear recoverability.

In `sep_embed`, the two operand pairs have separate embeddings and share the dense trunk. In `split_mlp`, the MLPs and readouts are split by channel, with attention shared. In `l1_sparse`, Phase 1 penalizes the sum of absolute trunk linear weights. In `full_factored`, the operand pairs have separate embeddings, attention projections, MLPs, normalization, and readouts. Each stream has 64 channels and receives positional embeddings and its own equals-token embedding.

## Main results

![Two-panel dot and bar comparison of frozen-head and probe accuracy and steps to grok across all ten conditions](assets/hero_comparison.png)

| Method | Phase 1 grokking step (hits) | Shifted-rule accuracy | Frozen `head2` | Linear probe `z2` | Phase 1 trunk gradient cosine |
| --- | ---: | ---: | ---: | ---: | ---: |
| `weight_decay` | 2,000 (3/3) | 100.0% | 4.7% | 5.5% | +0.0601 |
| `nuclear_norm` | 2,050 (2/3) | 100.0% | 8.4% | 13.0% | -0.0981 |
| `ufo` | 2,433 (3/3) | 100.0% | 3.9% | 4.0% | -0.3844 |
| `anna` | 1,833 (3/3) | 100.0% | 4.2% | 3.7% | +0.2437 |
| `anna_cov` | 2,000 (3/3) | 100.0% | 4.6% | 5.2% | +0.2015 |
| `sae_topk` | 1,800 (2/3) | 100.0% | 4.6% | 5.0% | -0.2149 |
| `sep_embed` | 967 (3/3) | 100.0% | 3.7% | 4.1% | -0.1033 |
| `split_mlp` | 2,250 (2/3) | 100.0% | 3.5% | 3.4% | +0.0055 |
| `l1_sparse` | 2,500 (1/3) | 100.0% | 3.4% | 3.5% | +0.1952 |
| `full_factored` | 467 (3/3) | 100.0% | 100.0% | 100.0% | +0.0000 |

Accuracies average all three seeds. Grokking steps average only seeds that reached the gate. The frozen-head and probe columns both measure Factor 2 at step 1,000. [Dense endpoint CSV](results/p29_warmup_sae/summary.csv) · [Structural endpoint CSV](results/p29_structural/summary.csv)

![Frozen-head Factor 2 accuracy trajectories with mean plus or minus one sample standard deviation and a trunk-unfreezing marker](assets/forgetting_curves.png)

The figure shows means and ±1 sample SD across seeds. All seven plotted shared-trunk comparisons lose retention at the first evaluation after unfreezing, step 125. Fully factored accuracy stays flat at 100%. [Dense curves](results/p29_warmup_sae/curves.csv) · [Structural curves](results/p29_structural/curves.csv)

## Key mechanistic findings

### Linear recoverability after the shift

A large probe gain over the frozen head would show that a new linear readout can recover Factor 2. The near-chance scores under activation regularization are consistent with loss of linearly accessible Factor 2 computation. A 300-step linear probe leaves open the possibility of recovery with a stronger probe. Nuclear norm showed the largest recovery among the shared-trunk conditions, from 8.4% to 13.0%. [Dense endpoint CSV](results/p29_warmup_sae/summary.csv)

### Rank and task selectivity

On the 25 runs that passed the Phase 1 gate, the Pearson correlation between Phase 1 Layer 0 RankMe and the fraction of Layer 1 units selective for a single factor was **0.44**. Across the 22 qualifying runs after omitting the fully factored condition, it was **0.01**. These are descriptive run-level correlations. They show how strongly the pooled association depends on the architecture with known task boundaries. [Dense endpoint CSV](results/p29_warmup_sae/summary.csv) · [Structural endpoint CSV](results/p29_structural/summary.csv)

### ANNA’s contractive collapse at (p=53)

![Log-scale scatter of Layer 0 RankMe and final shifted-rule accuracy for the no-decay baseline, weight decay, and both ANNA branches](assets/p53_rank_collapse.png)

In the initial MLP sweep, Layer 0 mean RankMe was **390.0** for the no-decay baseline and **3.6** for ANNA at λ = 0.1. Mean final plasticity was **97.5%** for the baseline, **93.5%** for ANNA with its Phase 2 penalty off, and **80.7%** with it on. The small points are individual seeds, and the large points mark condition means. This diagnostic comes from the earlier modulus and adaptation protocol. [Initial endpoint CSV](results/p53_initial/summary.csv) · [Phase 1 checkpoint audit](results/p53_initial/phase1_audit_p53.csv)

### Gradient isolation, cosine, and sparsity

Gradient cosine averages alignment between the two task gradients. Shared parameters can receive updates even at low cosine, and near-zero weights under L1 can still change. Split MLP leaves dense attention as a route between task channels. In the fully factored model, AdamW received both trainable streams after warmup. Factor 2's maximum absolute gradient was **0** at all **900** joint-adaptation steps in each seed, and its trunk parameters stayed bitwise identical. This gives a direct mechanism for unchanged predictions in that condition. [Structural endpoint CSV](results/p29_structural/summary.csv)

## Limitations & open directions

The two toy rules were designed to be independent, and the fully factored model receives that partition in its architecture. The comparison has three seeds per condition, with some seeds reaching the Phase 1 step cap. The same test split is used for the grokking gate and evaluation. The probe is linear and has a fixed budget. The study estimates behavior under these choices. Learned hard routing or a sparse top-1 mixture of experts could test whether task boundaries can emerge between the partial isolation of Split MLP and the supplied partition of Full Factored.

## Reproducing the experiments

Run from the repository root with Python 3.11. The runner selects CUDA, MPS, or CPU. Pass `--device cpu` to force a CPU run. The included CSVs are the archived results. New training writes beneath the ignored `checkpoints/` directory.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e .

# Exercise all four structural methods, warmup, and the probe on one seed.
python -m ufr_forgetting.run_sweep --smoke --p 29 --target mlp --device cpu \
  --methods sep_embed split_mlp l1_sparse full_factored \
  --head1_warmup 25 --phase2_wd 0 --output checkpoints/smoke

# Dense p=29 sweeps. The MLP checkpoints are inputs to the warmup run.
python -m ufr_forgetting.run_sweep --p 29 --target mlp \
  --output checkpoints/p29_dense_mlp
python -m ufr_forgetting.run_sweep --p 29 --target attn \
  --output checkpoints/p29_dense_attn

# Reuse the dense Phase 1 checkpoints and train the three Top-k SAE checkpoints.
python -m ufr_forgetting.run_sweep --p 29 --target mlp \
  --head1_warmup 100 --phase2_wd 0 --lambda-sae 0.01 \
  --phase1-source checkpoints/p29_dense_mlp --output checkpoints/p29_warmup_sae

# Train the structural conditions using the successful L1 pilot setting.
python -m ufr_forgetting.run_sweep --p 29 --target mlp \
  --methods sep_embed split_mlp l1_sparse full_factored --lambda-l1 3e-5 \
  --head1_warmup 100 --phase2_wd 0 \
  --compare-summary checkpoints/p29_warmup_sae/summary.csv \
  --output checkpoints/p29_structural

# Regenerate all three publication figures from the archived CSVs.
python scripts/make_readme_figures.py
```

For the earlier (p=53) MLP protocol, run `python -m ufr_forgetting.run_sweep --p 53 --target mlp --weight-decay 0.03 --phase2_wd 0.03 --lambda-mlp-anna 0.1 --phase1-steps 5000 --output checkpoints/p53_initial`. Use `--target attn` and a separate output directory for its attention sweep. The archived runs used PyTorch 2.7.1 on Apple MPS. Device and library differences can change individual training trajectories.
