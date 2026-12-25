## 7. Results

All numbers are top-1 accuracy on the official 3,669-image test set, in percent,
averaged over seeds; ± is one standard deviation. "pp" means percentage points.

### 7.1 Clean accuracy against training-set size

{{TABLE_ACC_RESNET18}}

{{TABLE_ACC_SMALLCNN}}

![Figure 1](figures/fig1_accuracy_vs_fraction.png)

<figcaption>Figure 1. Clean test accuracy against training-set size, one line per
augmentation arm. Error bars are ±1 standard deviation over seeds. The x-axis is
logarithmic, so the step from 5% to 10% occupies as much horizontal space as
25% to 100%.</figcaption>

![Figure 2](figures/fig2_gain_heatmap.png)

<figcaption>Figure 2. Accuracy gain over the no-augmentation baseline, in
percentage points. Red is better than no augmentation, blue is worse.</figcaption>

For the pretrained ResNet18 the picture at 5% data is unambiguous: the mild
combined setting reaches **61.0 ± 0.4**, horizontal flip 60.8 ± 0.6 and the
medium combined setting 60.6 ± 0.5, against **58.1 ± 0.4** for no augmentation.
The gain is real — +2.7 pp for flip, well beyond seed noise — and it is not
uniform across arms. Cropping alone gives +1.4 pp and brightness alone +0.7 pp,
so most of the combined recipe's benefit is already captured by flipping.

At 100% data the ordering reverses. No augmentation reaches 88.5 ± 0.4, flip
88.4 ± 0.2, brightness 88.1 ± 0.1, flip+crop 88.0 ± 0.5 and the combined recipe
87.8 ± 0.4; cropping alone is the only arm that is clearly worse at 86.8 ± 0.5.
The best arm at 5% and the best arm at 100% are therefore different, and at
100% the no-augmentation arm is at least as good as every augmented arm.

The from-scratch SmallCNN tells a different story. Its accuracy is much lower
everywhere — 7.5 ± 0.2 at 5% and 45.3 ± 2.2 at 100% without augmentation — and
the two heavy arms are the worst at 100%: the combined recipe gives 38.1 ± 3.8
and the strong recipe 36.8 ± 3.9, about **7–8 pp below no augmentation**.
Horizontal flip (46.8 ± 4.4) and brightness (46.0 ± 1.4) are the only arms that
match the baseline. Whatever the combined recipe does to a pretrained backbone,
it does not do it to a model that has to learn its features from 3,311 images in
30 epochs.

### 7.2 The augmentation gain shrinks as data grows

The central quantitative result is the slope of that gain. For ResNet18,
horizontal flip improves accuracy by **+2.7 pp at 5%**, +2.0 pp at 10%,
+1.3 pp at 25% and −0.1 pp at 100% data. Cropping follows the same decay but
from a lower starting point (+1.4, +0.4, −1.7, −1.6). The combined recipe
degrades more gently (+2.5, +1.0, 0.0, −0.6), because its crop and brightness
components cancel out at large fractions.

ResNet50 corroborates the pattern with twice the capacity: at 10% data flip
gives 77.4 ± 0.1 against 75.8 ± 0.1 for no augmentation (+1.6 pp), and at 100%
every arm lands between 88.5 and 89.3. A larger pretrained model does not
change the direction of the effect, only its size in absolute terms.

This is the answer the assignment asks for, stated as a number: augmentation
substitutes for missing data, and its value falls to zero as the substitute
becomes unnecessary.

Pairing predictions image by image (seed 0, 2,000 bootstrap resamples) confirms
it: at 5% the combined recipe beats no augmentation by +2.5 pp [95% CI +1.3,
+3.7] for ResNet18, while for the SmallCNN the two are indistinguishable
(+0.2 pp [−0.8, +1.3]). At 100% the combined recipe is 0.9 pp below none for
ResNet18 [−1.7, −0.1] and 4.8 pp below for the SmallCNN [−6.5, −3.3] — the
30-epoch penalty that Section 7.7 revisits.

### 7.3 How much augmentation is the right amount?

![Figure 4](figures/fig4_strength_sweep.png)

<figcaption>Figure 4. The combined recipe at three magnitudes, with the
no-augmentation baseline for each fraction as a dashed line. Error bars are ±1
standard deviation over seeds.</figcaption>

At 5% data the three magnitudes are 61.0 ± 0.4 (mild), 60.6 ± 0.5 (medium) and
60.5 ± 1.3 (strong), against 58.1 for none. At 100% they are 87.5 ± 0.1,
87.8 ± 0.4 and 87.9 ± 0.6, against 88.5. Two things follow, and the second is
the more interesting one.

First, under a clean-accuracy objective no interior optimum appears on
ResNet18. All three strengths beat no augmentation at 5% by 2.4–2.9 pp, and
their differences from each other (0.5 pp at 5%, under 0.5 pp at 100%) are at or
below seed noise. We therefore do not crown a "best" strength from these test
numbers — doing so would be post-hoc test-set selection — and report the plateau
itself as the result.

Second, the *amount* matters less than the *kind*. Flipping alone (60.8), the
mild (61.0) and the medium (60.6) combined recipes are indistinguishable: once
you augment at all, one transform or three land within 0.4 pp. Cropping alone is
the only arm that consistently hurts clean accuracy at 100% (86.8).

**The optimum depends on the objective.** The assignment asks for the optimal
balance, so we make the objective explicit rather than choosing it after the
fact. If the objective is clean accuracy, the best amount at 100% is no
augmentation (88.5%) and at 5% any moderate augmentation (+2.4–2.9 pp). If the
objective is expected accuracy averaged over the eight altered conditions, the
ranking is monotone in strength and the best amount is the strongest recipe
tested: 85.5% against 84.1% for none at 100% (+1.4 pp) and +5.1 pp at 5%. On the
compound crop+brightness condition alone the strong recipe wins by 3.1 pp at
100% and 7.4 pp at 5%.

{{TABLE_UTILITY}}

There is therefore an optimum, but it sits at opposite ends of the strength axis
depending on what the model is for: zero augmentation for clean inputs, maximal
tested augmentation for inputs that will be corrupted. On this dataset the
"right amount" is not a property of the data alone, which is why a single-number
answer would have been misleading.

The scratch model is where strength does matter, in the opposite direction at
the fixed 30-epoch budget: at 100% data the combined recipe loses 7.2 pp and the
strong recipe 8.5 pp relative to none. Section 7.7 shows that this is a budget
artefact rather than a property of the transform.

### 7.4 Overfitting

![Figure 5](figures/fig5_overfitting_gap.png)

<figcaption>Figure 5. Generalisation gap — clean training accuracy minus clean
test accuracy after the final epoch. A larger gap means more memorisation of the
training subset.</figcaption>

For ResNet18 the gap panel is mechanical and should be read as such: training
accuracy is 100% in every run at every fraction, so the gap is exactly
100 − test accuracy. It records the accuracy effect but explains nothing, and we
draw no causal conclusion from it.

For the SmallCNN the gap is informative because training accuracy does *not*
saturate. It is enormous at small fractions and augmentation attacks it
violently: at 5% it falls from 84.9 pp (none) to 50.9 pp (combined) and
30.0 pp (strong); at 100% it falls from 40.3 pp to 17.1 pp and 14.0 pp. But test
accuracy moves in the opposite direction at 100% (45.3 → 38.1 → 36.8). The
training accuracy of the combined arm drops to 55% — the model can no longer fit
its own training set within 30 epochs. This is the underfitting failure mode in
its purest form, with one caveat that Section 7.7 settles: the weakness is the
schedule, not the transform.

### 7.5 What augmentation buys: robustness, not clean accuracy

![Figure 3](figures/fig3_invariance_matrix.png)

<figcaption>Figure 3. Each cell is the accuracy change of one ResNet18 arm
relative to the no-augmentation baseline, in percentage points, at 100% data
(blue = worse, red = better). Absolute accuracies are in the table above.</figcaption>

{{TABLE_COND_RESNET18}}

Averaged over all eight altered conditions, the no-augmentation model loses
4.4 pp relative to its clean accuracy. The strong combined arm loses 2.5 pp and
the base combined recipe 2.9 pp, while flip alone loses 4.3 pp — barely better
than nothing. That one number is the study's answer to "does augmentation help?", and it is
not visible from clean accuracy alone.

The clean column of that matrix moves by at most 1.7 pp; the other columns move
much more. Concretely:

- **Horizontal flip buys almost nothing** (+0.4 pp: 88.6 vs 88.2) even though a
  flipped test image is exactly what it trains on. ImageNet-pretrained features
  are already flip-invariant, so the arm has little left to learn. The
  augmentation that looks most obviously "matched" is the one with the smallest
  headroom.
- **Cropping buys scale robustness, and strength decides how much.** The base
  crop arm gains +1.0 pp on the strong crop (87.3 vs 86.4), which is
  extrapolative for it. The strong combined arm gains +2.0 pp on the same
  condition (88.3 vs 86.4), but that arm trains down to 45% area, so its gain is
  matched rather than extrapolative.
- **Brightness buys exposure robustness**: 87.1 vs 86.1 (+1.0 pp) at strong
  brightness and 87.8 vs 87.0 (+0.7 pp) in the dark direction.
- **Crop buys blur robustness, which it was never trained on**: 70.0 vs 65.3
  (+4.7 pp), and flip+crop 70.3 (+5.0 pp). Blur destroys high-frequency detail in
  the same way aggressive cropping does, so scale-invariant features transfer.
  This is the one place where the robustness generalises beyond the transform.
- **The combined recipe buys compound robustness**: 87.2 for all-strong vs 84.1
  for none (+3.1 pp) on the crop+brightness condition.

So augmentation's main product on this dataset is not clean accuracy but a
1–5 pp improvement in the conditions it models, plus one spill-over (crop to
blur). It removes no information the classifier needs on clean images — at these
strengths — but the information it protects is narrow.

### 7.6 Control 1: is the 5% result about data or about optimisation steps?

![Figure 6](figures/fig6_equal_step_control.png)

<figcaption>Figure 6. Equal-step control at 5% data: 20 epochs (~60 steps)
against 347 epochs (~1,041 steps, matching the 100% budget), ResNet18.</figcaption>

A 20-epoch budget at 5% data takes only ~60 gradient steps, so the 58% baseline
could be read as "under-optimised" rather than "data-starved". Giving the same
model 1,041 steps answers the question: no augmentation falls to 56.4 ± 0.2 and
the combined recipe to 59.4 ± 0.7. More optimisation makes both arms slightly
worse, which is what overfitting on 185 images looks like, and the augmentation
advantage (+3.0 pp) survives unchanged. The 5% result is about data, not steps.

### 7.7 Control 2: does the scratch model need a bigger budget?

{{TABLE_EP60}}

![Figure 10](figures/fig10_epoch_budget.png)

<figcaption>Figure 10. SmallCNN trained for 30 and 60 epochs, none vs combined
vs strong augmentation, at 5% and 100% data.</figcaption>

{{EP60_TEXT}}

### 7.8 BatchNorm statistics

![Figure 7](figures/fig7_bn_recalibration.png)

<figcaption>Figure 7. Clean accuracy recovered by recomputing BatchNorm running
statistics on clean training images, for the arms whose training pixels differ
most from the clean test distribution (seed 0 checkpoints).</figcaption>

{{BN_TEXT}}

### 7.9 Qualitative check

![Figure 8](figures/fig8_gradcam.png)

<figcaption>Figure 8. Grad-CAM for the same six test images, ResNet18 trained at
5% data with no augmentation (top) and with the strong combined recipe (bottom).
Warmer regions contribute more to the predicted class.</figcaption>

The saliency maps disagree with the naive expectation. Both rows attend to the
animal rather than the background, but the shape of the evidence differs: the
no-augmentation model's maps concentrate on the head and, in several panels, on
a specific body region, while the strongly augmented model spreads a broader,
more uniformly face-centred blob over the whole head. That is what a scale- and
flip-tolerant model looks like — it has stopped relying on one local cue. On
these six test images (all Abyssinian) both models get two right and confuse the
rest with similar breeds, so the figure is about where the evidence sits, not
about accuracy.

## 8. Discussion

Four findings organise the results.

**Augmentation is insurance against missing data, and the premium decays.** The
flip gain falls monotonically from +2.7 pp to −0.1 pp as the training set grows
from 5% to 100%, and the same decay appears in cropping, in the combined recipe
and in ResNet50. This is the quantitative version of the intuition in the
assignment: augmentation substitutes for examples, so it is worth most when
examples are scarce.

**The right amount depends on the objective, and clean accuracy alone gives the
wrong answer.** On a pretrained backbone, mild, medium and strong combined
recipes differ by less than seed noise in clean accuracy at both ends of the
data range. But the ranking is not flat under every objective: averaged over the
eight altered conditions, the strongest recipe is best at both ends (+1.4 pp at
100%, +5.1 pp at 5%), and on the compound corruption it wins by 3.1 pp. A
practitioner optimising clean accuracy should augment little or not at all at
100% data; one optimising expected accuracy under corruptions should use the
strong recipe. The interesting choice is still which transform: crop is the only
one that clearly hurts clean accuracy at 100%, and brightness is nearly neutral.

**Regularisation can overshoot, and the overshoot is a budget artefact.** The
scratch model makes the assignment's second failure mode visible: at the fixed
30-epoch budget heavy augmentation cuts the generalisation gap by 40% at 5%
(84.9 → 50.9 pp) and 58% at 100% (40.3 → 17.1 pp) and still loses accuracy,
because training accuracy itself collapses.
Doubling the budget removes the penalty — 53.8% for the combined arm against
52.9% for none at 100% — so the transform was not deleting information; it was
making the optimisation problem harder than 30 epochs could solve. The
BatchNorm control points the same way: the baseline does not move under
recalibration (−0.1 pp), while the augmented arms recover 0.9–1.6 pp. The gap metric
alone would call the 30-epoch model a success, the test metric calls it a
failure, and only the budget control tells us which.

**Robustness is the real product, and it is partly transferable.** Clean
accuracy moves by ≤1.7 pp across arms, while matched and extrapolative
conditions move by up to 5 pp. Flip gives nothing because pretraining already
supplies the invariance; crop gives the largest gain, including on blur, a
corruption no arm trained on. The practical recipe that follows is: use flip as
a free default, use moderate crop and brightness for conditions you expect at
test time, and, when the model is already optimisation-limited, lengthen the schedule
rather than removing the augmentation.

## 9. Limitations

- One dataset and one domain. Pet breeds are fine-grained and texture-rich;
  the optimal strength may not transfer to domains where flips and crops are not
  label-preserving at all (medical imaging, text in the scene, oriented aerial
  imagery).
- Seed count. Headline cells use five seeds, the rest three. Differences below
  roughly one point should not be read as rankings, which is why the strength
  sweep is reported as flat rather than ranked.
- Pretraining confound. ResNet18 and ResNet50 carry ImageNet features, and the
  flipped-image result shows that one of our "augmentations" is already baked
  into those features. The SmallCNN is the cleaner test of the augmentation
  hypothesis, at the cost of much lower absolute accuracy.
- Fixed epoch budget. The equal-step control addresses the confound for
  ResNet18 at 5%, and Section 7.7 doubles the budget for the SmallCNN, but a
  full budget sweep per arm was out of scope.
- Only three magnitudes. A finer sweep, or a learned policy such as RandAugment,
  could locate a peak that our three points miss.

## 10. Conclusion

On Oxford-IIIT Pet, augmentation behaves as a substitute for training data
rather than a free accuracy boost. For a pretrained ResNet18 it is worth about
+3 pp at 5% of the data, +2 pp at 10%, +1 pp at 25% and nothing at 100%. For a
from-scratch SmallCNN the heavy recipes appear to cost 7–8 pp at 100%, but that
penalty disappears when the epoch budget doubles (53.8% vs 52.9%) and most of
the rest disappears when the BatchNorm statistics are recomputed on clean
images. The best amount is not a single number: it is "mild, and only the
transforms whose corruptions you expect", with horizontal flip as the free
default and moderate crop and brightness for robustness — provided the training
schedule is long enough to absorb them. Evaluating only clean accuracy would
have hidden the most consistent effect in the study: a 1–5 pp gain in robustness
to the conditions the augmentations model.

## References

1. O. M. Parkhi, A. Vedaldi, A. Zisserman, C. V. Jawahar. Cats and Dogs. CVPR 2012.
2. J. Deng, W. Dong, R. Socher, L.-J. Li, K. Li, L. Fei-Fei. ImageNet: A Large-Scale Hierarchical Image Database. CVPR 2009.
3. K. He, X. Zhang, S. Ren, J. Sun. Deep Residual Learning for Image Recognition. CVPR 2016.
4. C. Shorten, T. M. Khoshgoftaar. A Survey on Image Data Augmentation for Deep Learning. Journal of Big Data, 6(1), 2019.
5. L. Perez, J. Wang. The Effectiveness of Data Augmentation in Image Classification using Deep Learning. arXiv:1712.04621, 2017.
6. E. D. Cubuk, B. Zoph, D. Mane, V. Vasudevan, Q. V. Le. AutoAugment: Learning Augmentation Policies from Data. CVPR 2019.
7. E. D. Cubuk, B. Zoph, J. Shlens, Q. V. Le. RandAugment: Practical Automated Data Augmentation with a Reduced Search Space. CVPR 2020.
8. H. Zhang, M. Cisse, Y. N. Dauphin, D. Lopez-Paz. mixup: Beyond Empirical Risk Minimization. ICLR 2018.
9. C. Szegedy, V. Vanhoucke, S. Ioffe, J. Shlens, Z. Wojna. Rethinking the Inception Architecture for Computer Vision. CVPR 2016.
10. S. Ioffe, C. Szegedy. Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift. ICML 2015.
11. R. R. Selvaraju, M. Cogswell, A. Das, R. Vedantam, D. Parikh, D. Batra. Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization. ICCV 2017.
12. I. Loshchilov, F. Hutter. Decoupled Weight Decay Regularization. ICLR 2019.
13. I. Loshchilov, F. Hutter. SGDR: Stochastic Gradient Descent with Warm Restarts. ICLR 2017.
14. T. He, Z. Zhang, H. Zhang, Z. Zhang, J. Xie, M. Li. Bag of Tricks for Image Classification with Convolutional Neural Networks. CVPR 2019.

## Appendix A. Hyperparameters

{{TABLE_HYPER}}

No early stopping, no label smoothing, no test-time ensembling. The test set is
evaluated once per run after the last epoch.

## Appendix B. Reproduction

```bash
python -m src.run_experiments --budget-minutes 330   # 216-run grid, resumable
python scripts/run_ep60.py                           # 18-run epoch-budget control
python -m src.analyze                                # tables + Figures 1-6
python -m src.bn_recalibrate                         # BN statistics, Figure 7
python -m src.gradcam                                # Figure 8 and Figure 9
python -m src.paired_stats                           # paired bootstrap CIs
python -m src.analyze                                # regenerate Figure 7
python scripts/fill_report.py                        # report.md
python scripts/make_report.py                        # report.pdf
```

## Appendix C. Run coverage

{{TABLE_COVERAGE}}

Per-run records, including per-epoch curves, are in `results/runs.jsonl`; the
aggregated table is `results/summary.csv`.
