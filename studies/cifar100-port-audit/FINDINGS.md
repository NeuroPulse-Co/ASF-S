## Verdict

We asked whether Artificial Structure Function Search (ASF-S), the structured pruning method we build on, stays close to the unpruned accuracy on CIFAR-100. The test was to prune with its Principal Gradient Importance (PGI) score and then retrain only the output fully connected (FC) layer. We ported the authors' code to CIFAR-100 and read it line by line against the paper. We then fixed three bugs that made the reported numbers mean something other than their column names.

**With those fixes, ASF-S does not reproduce on CIFAR-100 Conv2Net.**
- With 68.7% of parameters removed, it reaches 40.46% test accuracy. That is 12.1 points below our unpruned 52.52% (one seed).
- Its filter choice is only slightly better than random, and worse than plain L1-norm.
- Network slimming, SVD and HRank all beat it once half or more of the parameters are removed.

The hypothesis did not hold, so we closed the study as negative.

Two points of fairness matter here:
- **This was not the paper's own setting when we ran the study.** The draft we worked from reports its convolutional results on CIFAR-10 and MNIST, not CIFAR-100. This study therefore tests whether the method carries over to a harder dataset; it does not re-run the paper's own table. *The arXiv version does report CIFAR-100: see the update below.*
- **We started from a fork.** The CIFAR-100 code we started from is a fork of the authors' repository. Several of the problems below are porting issues or gaps in the paper's description, not errors in the paper's reported results.

## Update, 2026-12-26

*Added after the study closed, by Ravindu Wanigasooriya. The verdict above is unchanged. Details are in the [log entry of the same date](LOG.md).*

The arXiv version of the paper (2609.24401v1, 21 September 2026) adds CIFAR-100 results for Conv2Net, Conv6Net and VGG-16 to Table 1. Eleven of its twelve CIFAR-100 entries match the result files we kept in [`original_fork/`](cifar100/pg_project_output/original_fork/README.md), so we can now compare directly:

- **The ASF-S rows labelled "70% sparsity" removed far fewer parameters than the baselines they are compared with.** Counting every parameter, ASF-S removed 32.8% on Conv2Net and 34.4% on Conv6Net. The baselines removed 70.5% and 75.2%.
- **At its true sparsity, the Conv2Net entry agrees with our run.** The paper reports a loss of 3.55 points at 32.8% of parameters removed. Our nearest setting loses 3.34 points at 26.6% (run 02).
- **We could not trace the VGG-16 ASF-S entry.** The only matching row in our copy of the files is at a different operating point. This is a question for the authors, and it may simply come from a run that was not committed.

So the comparison at matched sparsity on this page still stands, and the paper's Table 1 does not contradict it.

## Evidence

**What we ran.** All runs used Conv2Net (two convolutional layers and one FC layer) on CIFAR-100, on one RTX 2080 server, with seed 42 in every pruning row. We kept the authors' fork results unchanged as the reference, in [`original_fork/`](cifar100/pg_project_output/original_fork/README.md).

- [Run 01](runs/20260916-0031-intellisense08-EWISPro9900G-run01-conv2net/run.yaml) trained Conv2Net with the unmodified code and computed the first principal gradient (PG1) vectors. These showed the single-sample collapse described below.
- [Run 02](runs/20260928-1314-intellisense08-EWISPro9900G-run02-conv2net/run.yaml) applied fixes 1 to 3 and ran the full 81-point ASF-S threshold grid, reusing run 01's checkpoint.
- [Run 03](runs/20260929-1207-intellisense08-EWISPro9900G-run03-baselines/run.yaml) re-ran the baselines (HRank, SVD, network slimming and SNOWS) on the same checkpoint and the same fixed code.

**The code audit.** We found fifteen issues in total. The table below lists the ones that change what a number means. The full list, with file and line references, is in [`LOG.md`](LOG.md) and [`docs/cifar100-status.md`](docs/cifar100-status.md#other-findings).

| # | Problem | Effect on results | What we did |
|---|---|---|---|
| 1 | `rebuild_fc` copied the *first* FC columns instead of the columns belonging to the kept channels | After pruning, the FC layer was rewired at random. Every accuracy measured before fine-tuning sat near chance (0.66% to 1.83% in the fork) | Fixed: we copy the kept channels' columns. The pruned network now matches the unpruned one with those channels silenced (largest logit difference about 1e-7) |
| 2 | The pruned model's parameters were counted after the convolutions were frozen, so only the FC layer was counted | Sparsity was overstated: by under 1.2% on Conv2Net, but severely on VGG16 | Fixed: we count every parameter in both models |
| 3 | PG1 was built from one image per class and split (S = 1), although the paper's Eq. 1 needs S samples | Every PG1 vector had one or two distinct values, and 26 of 100 "incorrect" vectors were constant | Fixed: we use up to 50 samples |
| 4 | Eq. 12 multiplies three vectors indexed by unrelated things (class, FC input feature and filter weight), and the code cuts them to a common prefix | Each filter's score becomes, in effect, a fixed random projection of its weights | Left unchanged on purpose. Any repair changes the method, so it is a question for the authors |
| 5 | ASF-S prunes by a threshold on the normalised score, while the baselines prune to an exact ratio | A threshold of 0.7 is not 70% sparsity | We compared methods at achieved sparsity, using Pareto dominance |
| 6 | The "validation" loader is the CIFAR-100 test set, and it is used for early stopping | Every reported accuracy is the best test accuracy seen during fine-tuning, which is optimistic | Left unchanged, and noted on every number here |

**PG1 after fix 3.** Run 02 confirmed that the fix worked:
- No "incorrect" vector was constant, where 26 of 100 had been before.
- The first principal component of the correct-minus-incorrect contrast explained 38.8% of the variance, up from 5.0%.
- The graph was well connected at the code's kernel width: 87% to 88% of off-diagonal affinities were above 0.01. So the concern that the graph might be nearly empty did not come true.

**Accuracy after pruning.** The next table sets our fixed-code results beside the authors' fork results at similar settings. It shows how far ASF-S falls short of baseline accuracy, and that our fixes did not move the final numbers much. All values are test accuracy in percent, from one seed, after FC-only fine-tuning unless stated.

| Setting | Ours | Authors' fork |
|---|---|---|
| Unpruned Conv2Net | 52.52 (run 01) | 51.93 |
| ASF-S, lightest pruning | 51.12 at 11.0% of parameters removed (run 02) | 50.03 at 10.4% removed |
| ASF-S, about two thirds removed | 40.46 at 68.7% removed (run 02) | 43.31 at 66.0% removed |
| ASF-S, 10/20 filters kept (69.0% removed) | 32.00 (run 02) | not run |
| Network slimming, ratio 0.7 (70.5% removed) | 37.02 (run 03) | 36.16 |
| SVD, ratio 0.7 | 33.99 (run 03) | 35.92 |
| SNOWS, ratio 0.7 | 32.34 (run 03) | 33.69 |
| HRank, ratio 0.2 | 46.88 (run 03) | 47.58 |

Our baselines land within −1.9 to +0.9 points of the fork's. This tells us that once the FC layer is retrained, the `rebuild_fc` bug hardly changes the final accuracy. Repeated grid settings that kept identical filter counts differed by 0.29 points on average and by 0.73 at most. So we treat differences under about one point as noise.

**Does PGI choose better filters?** To separate the filter choice from the FC retraining, we evaluated the pruned networks *before* any fine-tuning. Each network kept exactly ASF-S's filter counts, and we chose the filters by PGI, by highest L1-norm, or at random (10 draws).
- Over 8 settings, PGI averaged only 1.8 points above the random mean, and 30 of the 80 random draws matched or beat it.
- L1-norm beat PGI in 7 of the 8 settings.
- At the lightest setting (30 of 32 and 57 of 64 filters kept), PGI reached 33.67%, against 42.10% for L1-norm and 28.66% ± 5.77 for random.

**Against the baselines at matched compression (run 03).**
- ASF-S is competitive only at light pruning. Its points beat HRank at ratios 0.2 and 0.3, though the first margin is within noise.
- From about 50% of parameters removed, HRank (ratios 0.5 to 0.8), SVD and network slimming each dominate points on ASF-S's Pareto front.
- At the paper's operating point of about 70%, network slimming reaches 37.02% against ASF-S's 32.00%, while removing slightly *more* parameters (70.5% against 69.0%).

This study has no figures, because the archived runs contain only CSV files and PG1 arrays.

## Why we think this happened

Our main explanation is Eq. 12, the step that turns PG1 into a score for each filter. The paper scores a filter as the inner product of its weights with a PCA component of PG1, multiplied element by element with the mean output-layer weight. For Conv2Net these three vectors have different lengths:
- 27 or 288: one filter's weights
- 100: one entry per class
- 16,384: one entry per FC input feature

Their entries refer to unrelated things. The paper does not say how they line up, and the code resolves the mismatch by taking the first entries of each. The resulting score carries almost none of the PG1 structure. That fits what we measured: once fix 3 made PG1 meaningful, the final accuracy did not change, and the filter choice stayed close to random.

We are fairly confident in this explanation, because the arithmetic is unambiguous. However, we have not tested a repaired Eq. 12, so we cannot yet say whether a version with consistent dimensions would work.

The rest of the shortfall has several sources:
- **Our porting choices or the fork's.** The code uses 8 PCA components instead of the paper's 4. It passes a row-normalised diffusion operator to an eigensolver that assumes a symmetric matrix. It draws the PG1 samples from the training set.
- **Gaps in the paper.** The paper does not state the sample count, and it does not define the dimensions in Eq. 12.
- **The setting.** With 100 output units, the contrast matrix has no small set of dominant directions. The paper's "four components explain about 90%" refers to CIFAR-10's 10 output units.

Separately, even the best baseline here loses 15.5 points at about 70% removal. On CIFAR-100 Conv2Net, recovering full accuracy at that sparsity by retraining only the FC layer looks out of reach for every method we tried, not only ASF-S.

What would change our mind is a version of Eq. 12, agreed with the authors, that beats L1-norm and random selection at the same kept counts over several seeds.

## Limits

- We used one model (Conv2Net), one dataset (CIFAR-100) and one seed per setting. We never ran the Conv6Net or VGG16 grids on the fixed code. The VGG16 training script also never steps its learning-rate schedule.
- Every accuracy is the best *test* accuracy seen during fine-tuning, because the code uses the test set for early stopping. This flatters all methods equally, but no number here is a clean held-out estimate.
- CIFAR-100 is not the paper's setting, so this study does not show that the paper's CIFAR-10 numbers are wrong.
- We compared PGI with random and L1-norm filter choices only before fine-tuning. The comparison after FC fine-tuning, at ASF-S's exact kept counts, is still open.
- Our network slimming and SNOWS baselines are the fork's approximations, not the published methods. The slimming score is singular-value energy times the batch-norm scale, and the SNOWS score is the mean squared activation.

## What this means for the project

This study closes the CIFAR-100 part of workstream W1. We decided not to spend GPU time on Conv6Net or VGG16 with the current Eq. 12, because on the model where we can check cheaply, the filter scores it produces are close to random. Two actions follow:

1. Before publishing this page, we will raise three questions with the authors: Eq. 12, the sample count S, and which script produced which figure.
2. We carry these lessons into workstream W2. There, a way of scoring filters by their effect on the output layer's functional connectivity, with consistent dimensions, is compared with simple scores under a careful protocol.

**Acknowledgements.** Dewmina Wijekoon did most of the porting, auditing and runs. The GitHub users `llckbhk` and `ravindusw` made smaller contributions to this code; `llckbhk` added the CIFAR-100 baseline scripts in the fork.

**Reference.** *Artificial Structure Function Search: Preserving Artificial Functional Connectivity for Structured Pruning* (2026).
