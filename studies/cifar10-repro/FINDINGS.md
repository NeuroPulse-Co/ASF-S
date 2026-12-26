## Verdict

We asked whether a careful, step-by-step re-implementation of Artificial Structure Function Search (ASF-S) reproduces the paper's result for Conv2Net on CIFAR-10. Every step up to and including pruning matched the paper, but the headline result did not reproduce.

The paper reports that after removing 75.8% of the parameters and retraining only the final fully connected (FC) layer, accuracy falls by 3.78 points (Table 5). At exactly the same operating point:
- Our best selection rule loses 10.50 points of test accuracy (mean of three fine-tuning seeds, standard deviation 0.05).
- The authors' literal Principal Gradient Importance (PGI) formula loses 15.00 points, which is no better than picking filters at random (−15.07).

The hypothesis did not hold. When we fine-tune the whole network instead of only the FC layer, we come much closer to the paper (−5.00 against −3.78). So we think the paper's Table 5 number was most likely produced with full fine-tuning.

## Update, 2026-12-26

*Added after the study closed, by Ravindu Wanigasooriya. The verdict above and the text below are unchanged. Details are in the [log entry of the same date](LOG.md).*

The authors' repository still holds their CIFAR-10 checkpoints and raw pruning results in its git history (commit `6b81a13`, folder `CNN/`). Checking them changes how three statements on this page should be read:

1. **Table 5 is a full fine-tuning result, as this page suspected.** The authors' results file was written by the script that fine-tunes the whole network. Next to the Table 5 point it shows −3.33 points (25 and 16 filters kept) and −4.41 points (21 and 16 kept). The fair comparison for Table 5 is therefore our full fine-tuning result (−5.00), which is about one point away. The step 8 gate compared an FC-only result with Table 5, which was the wrong target. For FC-only fine-tuning, the paper's numbers are Table 1 (−7.74, against our −8.66 at 72.1% of parameters removed) and Fig. 6.
2. **"Corrected PGI beats L1 by about 1.5 points" may not carry over to other dense models.** In a quick check on the authors' own checkpoint (72.68% test accuracy), L1 was slightly ahead of corrected PGI in all three filter configurations we tried, by 0.2 to 0.5 points. That check used one seed and a shortened fine-tuning schedule.
3. **The corrected PGI has a flaw.** It includes the factor γ/σ from batch normalisation. Rescaling a filter's weights changes σ but not what the network computes, so the score depends on something that has no effect. The numbers on this page use that formula. The fix, using γ alone for the layer being scored, is in the ASF-S_Hard_Freezing repository; we have not rerun this study with it.

The finding that the authors' literal formula behaves like random selection held up. Their complete original procedure, run on their own checkpoint, also matched random selection.

## Evidence

We built the method in nine steps (0 to 8) and checked each one against the paper before starting the next. The table below lists what each gate checked and how our implementation compared. All numbers come from the `gate.json` files of the canonical run (`outputs/run01/conv2net_paper/`).

Accuracies are on the CIFAR-10 test set. Following the authors' original scripts, the test set also served as the validation set for early stopping; we call this the "paper" protocol.

| Step | What was checked | Ours | Paper | Pass |
|---|---|---|---|---|
| 0 | Conv2Net parameters and FLOPs (Table 4) | 183,434 params; 40,894,484 FLOPs | 183K; 40.89M | yes |
| 1 | Dense test accuracy, at least paper − 1.5 (one-sided) | 75.32% | 72.69% | yes |
| 2 | At least S = 50 correct and incorrect images per class | smallest group 71 | 50 | yes |
| 3 | Artificial Functional Connectivity (AFC) maps: truck closer to automobile than to dog (Fig. 3) | distance 0.83 vs 4.85 | qualitative | yes |
| 4 | First principal gradient (PG1) well defined: eigenvalue gaps above 1e-3 | gaps 0.405 and 0.152 | (our check) | yes |
| 5 | Share of variance in the top 4 principal components (§C.3) | 92.7% | about 90% | yes |
| 6 | PGI scores finite, spanning 0 to 1, not degenerate | all filters distinct | (sanity check) | yes |
| 7 | Physical pruning equals masking; Table 5's kept-filter counts exist | max logit difference 1.1e-5; (19, 16) kept gives 75.84% params removed | 75.8% | yes |
| 8 | Accuracy change with FC-only fine-tuning at (19, 16) kept, at least −3.78 − 2 | −10.50 (3 seeds) | −3.78 | **no** |

Step 8 also checked that PGI beats L1-norm and random selection, and our corrected PGI does: −10.50, against −11.99 for L1 and −15.07 for random.

The next table shows every selection rule at the paper's operating point: 19 conv1 and 16 conv2 filters kept, which removes 75.84% of parameters and 82.67% of FLOPs. Values are accuracy changes in points on the test set, relative to our dense model at 75.32%. Each is the mean ± standard deviation over three fine-tuning seeds (42, 43, 44). The random row instead uses three different random selections with one seed each.

| Selection rule | FC-only fine-tuning | Full fine-tuning |
|---|---|---|
| Corrected (aligned) PGI | −10.50 ± 0.05 | −5.00 ± 0.42 |
| L1 norm | −11.99 ± 0.19 | −4.96 ± 0.62 |
| L2 norm | −11.91 ± 0.39 | −4.81 ± 0.12 |
| Authors' literal PGI | −15.00 ± 0.10 | −5.61 ± 0.61 |
| Random (3 draws) | −15.07 ± 0.55 | −6.30 ± 0.48 |
| Paper, Table 5 (ASF-S) | | −3.78 (fine-tuning mode not stated) |

We also swept 49 pruning configurations with FC-only fine-tuning to see the whole accuracy-against-sparsity curve, which the next figure shows.

![Test accuracy after FC-only fine-tuning against the share of parameters removed (seed 42 for the grid). Look at the dotted red line, which is where the paper's Table 5 result would sit: none of our points at around 76% removed reach it, including the corrected PGI star at (19, 16). Accuracy falls steadily as more is removed, and no configuration keeps the dense accuracy (dashed black line), even at 17% removed.](outputs/run01/conv2net_paper/step8_finetune/fig6_pareto.png)

The grid point closest to the paper's Table 1 setting keeps 26 and 18 filters and removes 72.1% of parameters. It loses 8.66 points (one seed), close to the 7.74 points that Table 1 reports at "70% sparsity". So Table 1's Conv2Net accuracy is roughly reproducible, while Table 5's −3.78 with FC-only fine-tuning is not.

The earlier steps did reproduce the paper's qualitative claims about functional connectivity. The next figure is our version of the paper's Fig. 3.

![AFC matrices of the ten output units for truck, automobile and dog, built from 50 correctly and 50 incorrectly classified images each. Look at the top row: truck and automobile have almost the same block pattern, while dog's is different. This is the paper's claim that semantically similar classes have similar connectivity, and it holds in our implementation.](outputs/run01/conv2net_paper/step3_afc/fig3_afc.png)

## Why we think this happened

We have ruled out several explanations:
- **The architecture** is exactly the paper's: step 0 matches both the parameter and the FLOP counts.
- **The data augmentation** matches the authors' torchvision pipeline. A statistical comparison over 2,000 images found no difference in augmentation strength.
- **The FC-only learning rate** is not the cause. Rates of 1e-3 and 3e-3 made every method worse than the original 1e-4, and the ranking of methods stayed the same.
- **Updating the batch-normalisation statistics** during FC-only fine-tuning is not the cause either. Freezing them changed results by about ±1 point, with no consistent direction.
- **Seed noise** is far too small to explain a gap of 6.7 points. The three FC-only seeds of corrected PGI span only 0.09 points.

What we suspect, in decreasing order of confidence:

- **Table 5 was produced with full fine-tuning.** The paper does not say which fine-tuning mode Table 5 uses. The authors' original pruning script fine-tunes the whole model. Our full fine-tuning results for the non-random rules (−4.8 to −5.6) fall within about 1 to 2 points of −3.78. Read that way, Table 5 roughly reproduces, and only the FC-only claim does not.
- **Our dense model is stronger than the paper's.** Our Conv2Net reaches 75.32% against the paper's 72.69%, and four training runs landed between 74.8% and 76.5%. A stronger or weaker starting model may prune differently. We did not run the planned check with a model near 72.7%.
- **The method as written is ambiguous in places,** and the original code resolves the ambiguity in ways that weaken it.
  - The kernel width σ = 0.1 used in the original scripts makes the AFC graph fall apart into disconnected pieces, so PG1 is not uniquely defined. We used a median rule (σ = 0.831) instead.
  - Equation 12 multiplies vectors of different lengths. The original code truncates them, and its filter ranking is essentially uncorrelated with our dimensionally consistent reading (Spearman ρ of −0.16 and +0.03 for the two layers).
  - We have not run the fully original pipeline end to end, so we cannot say how much each of these matters for the final number.

We would change our mind in either of two cases:
- the paper's authors confirmed that Table 5 used FC-only fine-tuning with a setting we have not tried, or
- the fully original pipeline reached about −3.78 with FC-only fine-tuning.

## Limits

- We tested one architecture (Conv2Net) on one dataset (CIFAR-10). We did not attempt Conv6Net or the step 9 baselines from Table 5.
- All numbers use the "paper" protocol, where the test set is also used for early stopping and checkpoint selection, so they are optimistic. We never ran the "clean" protocol, which holds out a separate validation set.
- The three seeds vary only the fine-tuning. The dense model and the selected filters are the same for every seed, so the numbers leave out the variance from retraining the dense model or redrawing the PG1 images. The 49-point grid and the learning-rate check used a single seed.
- Two planned fairness checks were not run: the fully original pipeline end to end, and a weaker dense model near the paper's 72.7%.

## What this means for the project

We stop trying to reproduce the FC-only recovery claim, and treat it as not reproduced on Conv2Net. Two results carry forward:
1. The corrected (aligned) PGI is the only PGI variant that beats simple magnitude scores, and only under FC-only fine-tuning, where it beats L1 and L2 by about 1.5 points. Under full fine-tuning, all non-random rules are within seed noise of each other.
2. The authors' literal formula behaves like random selection.

These two points motivate Workstream 2. It asks, under a careful evaluation protocol, whether preserving functional connectivity selects better filters than simple scores, and it starts from our corrected PGI rather than the original formula. The detailed reasoning and every run are in this study's [lab log](LOG.md).
