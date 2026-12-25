# Finding the Right Amount of Data Augmentation

<div class="authors">Ömer Zeyveli · Ebrar Naci Hocagil · Yusuf Bayrak · Mustafa Atıf</div>
<div class="meta">Introduction to Deep Learning (BLM22438E / SEN22438E / ADE25343E) — Course Project, December 2026</div>

## Abstract

Data augmentation is the cheapest regulariser available when labelled images are
scarce, but it is not free: a transformation strong enough to prevent overfitting
can also delete the evidence a classifier needs. We study this trade-off on
Oxford-IIIT Pet (37 breeds) with a controlled grid: six augmentation settings
(none, horizontal flip, random crop, brightness, flip+crop, all three) crossed
with four training-set sizes (5%, 10%, 25%, 100%), three models (ImageNet
ResNet18, from-scratch SmallCNN, and a ResNet50 capacity check), and three
strength levels for the combined recipe. Every arm shares one training protocol,
one set of subset indices and one test set, and is evaluated on clean images and
under eight altered conditions whose strength is inside or outside the training
range of the arm being tested.
Augmentation turns out to be a substitute for data rather than a free accuracy
boost. On the pretrained ResNet18, horizontal flip is worth +2.7 pp at 5% of the
data, +2.0 pp at 10%, +1.3 pp at 25% and −0.1 pp at 100%; no augmentation
matches the best augmented arm once the full training set is available. All
three strength levels of the combined recipe land within half a point of each
other, so *which* transform matters more than *how much*. The from-scratch
SmallCNN exposes a budget effect rather than a data effect: at 30 epochs the
heavy recipes cut its generalisation gap by 40–58% yet cost 7–8 pp of test
accuracy, but at 60 epochs the same arms recover to 53.8% and 53.9% against
52.9% for no augmentation. Recomputing BatchNorm statistics on clean images likewise
recovers the 0.9–1.6 pp that augmented arms appeared to lose at 100% data. Neither
failure is lost information; both are artefacts of how the augmented
distribution is optimised. The most consistent benefit is not clean accuracy
but robustness: 1–5 pp on the conditions the transforms model, including a
4.7 pp gain on blur from crop augmentation, a corruption no arm was trained on.
With clean accuracy and robustness weighted equally, the best amount at 100%
data is the strongest recipe tested (86.7 vs 86.3 for none), so the optimal
balance exists only relative to an objective.
An equal-step control confirms that the 5% results reflect missing data, not
missing optimisation steps.

## 1. Introduction

A classifier trained on a few hundred photographs memorises them. The standard
remedy is augmentation: apply label-preserving transformations so that each
image yields many plausible training examples. The remedy has a failure mode.
Horizontal flipping is safe for cats and dogs; a crop that removes the animal's
head is not. Brightness changes preserve the breed until the coat colour, which
is often the discriminative cue, is washed out. The practical question is
therefore not *whether* to augment but *how much*, and the answer should depend
on how much data is available.

This project measures that dependence directly. We fix the model, optimiser,
schedule, epoch budget and evaluation set, and vary only the augmentation. We
repeat the grid at four training-set sizes, because the same recipe that rescues
a 5% subset may be unnecessary — or harmful — at 100%. We then test each trained
model under conditions that its augmentation either did or did not model, which
turns "did augmentation help?" into "what did it buy, and where?".

Our contributions are:

- A fully controlled six-by-four augmentation grid on Oxford-IIIT Pet, run with
  three seeds (five on the headline cells), with identical subset indices across
  every arm so that differences are attributable to the transform alone.
- A strength sweep (mild / medium / strong) on the combined recipe, which
  addresses the "right amount" question rather than only "which transform".
- An evaluation protocol with nine test conditions that distinguishes matched
  from extrapolative corruption, plus an untargeted blur condition that no
  augmentation models.
- Two controls that a naive grid would miss: an equal-optimisation-step control
  at 5% data, and a BatchNorm statistics recalibration that separates covariate
  shift from lost features.
- A capacity comparison between a pretrained ResNet18 and a from-scratch
  SmallCNN, showing where the overfitting narrative actually lives.

## 2. Related Work

Augmentation is usually studied as an accuracy lever. Shorten and Khoshgoftaar
survey the standard families — geometric transforms, colour jitter, noise,
cropping, and learned policies — and note that the benefit shrinks as training
data grows [4]. Perez and Wang show the same effect for small image datasets and
warn that the choice of transform matters more than the number of transforms [5].

Learned augmentation policies push this further. AutoAugment searches a policy
space per dataset [6] and RandAugment reduces the search to two scalars, the
number of operations and their magnitude [7]. Both make the "amount" of
augmentation an explicit hyperparameter, and both report that the optimal
magnitude depends on the dataset and the training-set size. Our strength sweep is
a small, interpretable version of the same idea: instead of searching, we hold
the operations fixed and vary their magnitude.

The datasets and architectures we use are standard. Oxford-IIIT Pet was introduced
by Parkhi et al. [1]; ResNet [3] is the reference convolutional backbone; AdamW
[12] with cosine annealing [13] is the optimisation recipe we fix across arms.
BatchNorm [10] matters here for a subtle reason: an arm trained on aggressively
cropped images learns running statistics for a different pixel distribution than
the clean test set, so part of its clean-accuracy drop is a statistics mismatch
rather than destroyed features. We measure that contribution explicitly.

Finally, Grad-CAM [11] provides the qualitative check: if heavy augmentation
forces a model to rely on background context, the saliency maps should show it.

## 3. Dataset and Splits

Oxford-IIIT Pet contains 7,349 images of 37 cat and dog breeds, with high
intra-class variation in pose, scale and background and low inter-class variation
between similar breeds [1]. We use the official split: 3,680 images for
training/validation and 3,669 for testing. All images are decoded once, resized
to 256×256 and cached as uint8; the cache is memory-mapped so that DataLoader
workers share pages instead of copying 1.4 GB each.

The 3,680 trainval images are split stratified by breed into 90% training
(3,311) and 10% validation (369). The validation split is used only to draw
learning curves; it drives no early stopping and no model selection, so the
reported numbers are not selection-optimistic.

Training-set size is varied by stratified subsampling of the training split at
5%, 10%, 25% and 100%. A single permutation of the training indices fixes the
ranking within each breed, and each fraction keeps the first
`ceil(fraction · n_c)` images of every breed in that ranking. This makes the
fractions nested (5% ⊂ 10% ⊂ 25% ⊂ 100%) and, more importantly, makes the subset
for a given fraction *identical* for every model, augmentation arm and seed.
Differences between arms therefore cannot come from seeing different images.

Subsampling happens before augmentation, so a 5% arm still applies its transform
to every image it sees; it simply sees fewer distinct images.

## 4. Label-Preserving Augmentations

All arms share one base pipeline — resize to 256, then the arm's operations,
then conversion to float and ImageNet normalisation. Sharing the base matters:
it makes `crop` a one-factor change instead of a different preprocessing stack.

| arm | definition (on top of resize 256) | nuisance factor targeted |
|---|---|---|
| none | Resize(256), CenterCrop(224) | — |
| flip | none + horizontal flip, p=0.5 | left/right pose |
| crop | RandomResizedCrop(224), area 65–100% | scale, translation, context |
| bright | none + brightness ±30% | exposure, time of day |
| flip+crop | crop + flip | pose and scale |
| all | crop + flip + brightness ±30% | all three |


The label-preservation argument is per transform. Horizontal flip maps a cat to a
cat and a dog to a dog; the breed is unchanged and the task has no left/right
semantics. Random crop with a minimum area of 65% keeps the animal's head and
body in frame, and the base recipes stop there. The strong variant goes down to
45% area, which is where the argument becomes marginal — a 45% crop can cut off
the head — so we treat that arm as a deliberate stress test and report it
separately rather than as a safe default. Brightness jitter of ±30% changes
exposure, not breed; the strong setting (±50%) is the point where coat colour
starts to saturate and is treated the same way.

Figure 9 shows one image under each arm, which is the visual version of the same
argument.

![Figure 9](figures/fig9_augmentation_samples.png)

<figcaption>Figure 9. One Oxford-IIIT Pet image under each training arm. Every
transform preserves the breed label; the crop keeps the animal in frame.</figcaption>

### Strength levels

The combined recipe is also run at three magnitudes, which is how we operationalise
"the right amount":

| strength | crop area range | brightness jitter |
|---|---|---|
| mild | 80–100% | ±15% |
| medium | 65–100% | ±30% |
| strong | 45–100% | ±50% |


## 5. Models and Training Protocol

Three models span the capacity axis:

- **ResNet18** (11.2 M parameters), ImageNet-pretrained, final layer replaced
  with a 37-way linear head. This is the realistic small-data recipe.
- **SmallCNN** (2.4 M parameters), trained from scratch: a strided 3×3 stem,
  four blocks of two 3×3 convolutions with BatchNorm and ReLU followed by 2×2
  max-pooling, global average pooling, dropout 0.3, linear head. This is the
  model in which overfitting is measurable, so it carries the full grid.
- **ResNet50** (25.6 M parameters), ImageNet-pretrained, as an optional capacity
  check at two fractions.

Every arm uses the same protocol. AdamW with learning rate 3e-4 for pretrained
models and 1e-3 for the scratch model, weight decay 1e-4 and 5e-4 respectively.
Cosine annealing to zero over a fixed epoch budget: 20 epochs for ResNet18, 30
for SmallCNN, 12 for ResNet50. Batch size 64, mixed precision (fp16), no label
smoothing. There is no early stopping: with a cosine schedule, early stopping
would let one arm stop at a high learning rate and another at zero, and the
resulting accuracy difference would be a schedule artefact rather than an
augmentation effect. Each run reports its final weights.

The training accuracy used for the overfitting gap is measured after training on
the *clean* training subset with no augmentation, so the gap is not inflated by
scoring the model on the transformed images it was fitted to.

## 6. Experimental Grid

| id | model | arms | fractions (%) | seeds | runs | purpose |
|---|---|---|---|---|---|---|
| E1 | ResNet18 | 6 arms | 5, 10, 25, 100 | 0,1,2 (+3,4 on flip/5%) | 74 | main transfer grid |
| E2 | SmallCNN | 6 arms | 5, 10, 25, 100 | 0,1,2 | 72 | overfitting grid |
| E3 | ResNet18 | mild, strong | 5, 100 | 0,1,2 | 12 | strength sweep |
| E4 | ResNet18 | none, all | 5 | 0,1,2 | 6 | equal-step control |
| E5 | both | none, all, strong | 5, 100 | 3,4 (5 total) | 30 | five-seed headline cells |
| E6 | ResNet50 | 6 arms | 10, 100 | 0,1 | 24 | capacity check |
| E7 | SmallCNN | none, all, strong | 5, 100 | 0,1,2 | 18 | epoch-budget control (60 epochs) |


Evaluation uses nine conditions, all applied to the same 3,669 test images:

| # | condition | relation to training augmentations |
|---|---|---|
| clean | resize 256 + centre crop 224 | reference |
| hflip | clean + horizontal flip | matched to `flip` |
| crop matched | random crop 80–100% area | inside training range |
| crop strong | random crop 50–70% area | outside training range |
| bright +20% | ×1.2 exposure | inside ±30% range |
| bright +40% | ×1.4 exposure | outside range |
| dark −40% | ×0.6 exposure | outside range |
| blur | Gaussian, σ=1.5 | no arm models it |
| combined | crop 50–70% + ×1.4 | compound shift |


Conditions 3–7 are split into *matched* and *extrapolative* strengths,
relative to the six base arms. A base crop arm has seen crops down to 65% area;
the matched condition (80–100%) lies inside that range and the strong condition
(50–70%) lies outside it. Likewise a base brightness arm has seen ±30%, so ×1.2
is interpolation and ×1.4 / ×0.6 are extrapolation. The strong combined arm is
the exception: it trains down to 45% area and ±50% brightness, so the "strong"
conditions are inside *its* range. We keep the labels for the base arms and read
the strong arm's gains on those conditions as matched rather than extrapolative.
Matched conditions measure whether the model learned the invariance;
extrapolative ones measure how it degrades. Blur is in the set precisely because no arm trains on it: it tests
whether augmentation produces a general robustness or only a matched one.

Two controls complete the design. First, at 5% data a fixed 20-epoch budget
gives only ~60 optimisation steps, so a poor 5% result could mean "scarce data"
or "scarce optimisation". We therefore rerun `none` and `all` at 5% with 347
epochs — 1,041 steps, matching the 1,040 of the 100% budget — and compare. Second, for the
`all` and `all-strong` arms we recompute BatchNorm running statistics on clean
training images (forward passes only) and re-evaluate the clean test set, which
isolates the statistics contribution to any clean-accuracy drop.

## 7. Results

All numbers are top-1 accuracy on the official 3,669-image test set, in percent,
averaged over seeds; ± is one standard deviation. "pp" means percentage points.

### 7.1 Clean accuracy against training-set size

| aug | 5% | 10% | 25% | 100% |
|---|---|---|---|---|
| none | 58.1 ± 0.4 | 68.0 ± 0.6 | 80.5 ± 0.3 | 88.5 ± 0.4 |
| flip | 60.8 ± 0.6 | 69.9 ± 0.9 | 81.8 ± 0.4 | 88.4 ± 0.2 |
| crop | 59.5 ± 0.4 | 68.3 ± 0.3 | 78.8 ± 0.5 | 86.8 ± 0.5 |
| bright | 58.8 ± 0.6 | 67.9 ± 0.5 | 80.9 ± 0.3 | 88.1 ± 0.1 |
| flip+crop | 60.5 ± 0.5 | 68.5 ± 0.4 | 80.0 ± 0.4 | 88.0 ± 0.5 |
| all | 60.6 ± 0.5 | 68.9 ± 1.1 | 80.5 ± 0.8 | 87.8 ± 0.4 |
| all-mild | 61.0 ± 0.4 | - | - | 87.5 ± 0.1 |
| all-strong | 60.5 ± 1.3 | - | - | 87.9 ± 0.6 |


| aug | 5% | 10% | 25% | 100% |
|---|---|---|---|---|
| none | 7.5 ± 0.2 | 9.6 ± 0.1 | 20.1 ± 0.3 | 45.3 ± 2.2 |
| flip | 7.3 ± 0.4 | 9.6 ± 0.5 | 19.5 ± 0.5 | 46.8 ± 4.4 |
| crop | 6.4 ± 0.5 | 8.7 ± 0.6 | 16.6 ± 1.9 | 39.5 ± 3.5 |
| bright | 7.5 ± 0.4 | 9.8 ± 1.3 | 20.4 ± 1.1 | 46.0 ± 1.4 |
| flip+crop | 6.8 ± 0.7 | 9.4 ± 0.3 | 17.9 ± 1.4 | 40.7 ± 2.6 |
| all | 6.9 ± 0.6 | 8.2 ± 0.9 | 17.2 ± 0.9 | 38.1 ± 3.8 |
| all-strong | 6.2 ± 0.8 | - | - | 36.8 ± 3.9 |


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

| data | strength | clean | mean altered | 50/50 utility | compound |
|---|---|---|---|---|---|
| 5% | none | 58.1 | 53.6 | 55.9 | 52.5 |
| 5% | mild | 61.0 | 57.7 | 59.4 | 57.2 |
| 5% | medium | 60.6 | 58.0 | 59.3 | 58.6 |
| 5% | strong | 60.5 | 58.7 | 59.6 | 59.9 |
| 100% | none | 88.5 | 84.1 | 86.3 | 84.1 |
| 100% | mild | 87.5 | 84.3 | 85.9 | 85.2 |
| 100% | medium | 87.8 | 84.9 | 86.4 | 86.4 |
| 100% | strong | 87.9 | 85.5 | 86.7 | 87.2 |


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

| aug | clean | hflip | crop_matched | crop_strong | bright_matched | bright_strong | dark_strong | blur | combined | mean altered | drop |
|---|---|---|---|---|---|---|---|---|---|---|---|
| none | 88.5 | 88.2 | 87.7 | 86.4 | 87.7 | 86.1 | 87.0 | 65.3 | 84.1 | 84.1 | 4.4 |
| flip | 88.4 | 88.6 | 87.7 | 86.5 | 87.8 | 86.1 | 87.2 | 64.7 | 84.2 | 84.1 | 4.3 |
| crop | 86.8 | 86.9 | 87.6 | 87.3 | 85.8 | 83.1 | 86.0 | 70.0 | 83.9 | 83.8 | 3.0 |
| bright | 88.1 | 88.1 | 87.8 | 86.7 | 88.0 | 87.1 | 87.8 | 65.4 | 85.4 | 84.6 | 3.5 |
| flip+crop | 88.0 | 87.9 | 88.4 | 87.9 | 86.7 | 84.4 | 86.9 | 70.3 | 84.7 | 84.6 | 3.3 |
| all | 87.8 | 87.8 | 88.3 | 88.0 | 87.5 | 86.2 | 87.4 | 67.9 | 86.4 | 84.9 | 2.9 |
| all-mild | 87.5 | 87.4 | 88.3 | 87.3 | 87.0 | 85.2 | 86.6 | 67.3 | 85.2 | 84.3 | 3.2 |
| all-strong | 87.9 | 87.9 | 88.5 | 88.3 | 87.9 | 87.1 | 88.0 | 68.8 | 87.2 | 85.5 | 2.5 |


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

| arm | 5% / 30 ep | 5% / 60 ep | 100% / 30 ep | 100% / 60 ep |
|---|---|---|---|---|
| none | 7.5 ± 0.2 | 8.5 ± 0.4 | 45.3 ± 2.2 | 52.9 ± 1.4 |
| all | 6.9 ± 0.6 | 8.7 ± 0.2 | 38.1 ± 3.8 | 53.8 ± 3.6 |
| all-strong | 6.2 ± 0.8 | 7.9 ± 1.0 | 36.8 ± 3.9 | 53.9 ± 4.5 |


![Figure 10](figures/fig10_epoch_budget.png)

<figcaption>Figure 10. SmallCNN trained for 30 and 60 epochs, none vs combined
vs strong augmentation, at 5% and 100% data.</figcaption>

At 5% data the extra epochs help every arm a little: no augmentation goes from 7.5 to 8.5 and the combined recipe from 6.9 to 8.7, leaving the augmentation effect at -0.6 pp and +0.1 pp. At 100% data no augmentation moves from 45.3 to 52.9 and the combined recipe from 38.1 to 53.8. Doubling the budget **removes the penalty**: the combined arm goes from -7.3 pp to +0.9 pp relative to no augmentation at 100% data, so the 30-epoch gap was an optimisation artefact, not lost information.


### 7.8 BatchNorm statistics

![Figure 7](figures/fig7_bn_recalibration.png)

<figcaption>Figure 7. Clean accuracy recovered by recomputing BatchNorm running
statistics on clean training images, for the arms whose training pixels differ
most from the clean test distribution (seed 0 checkpoints).</figcaption>

Recomputing the running statistics on clean training images (seed 0 checkpoints, so these are single runs) changes clean accuracy as follows: `none` at 5%: 58.8 → 58.7 (-0.1 pp); `none` at 100%: 88.5 → 88.4 (-0.1 pp); `all` at 5%: 61.1 → 62.7 (+1.6 pp); `all` at 100%: 87.6 → 88.7 (+1.1 pp); `all-strong` at 5%: 61.8 → 63.3 (+1.5 pp); `all-strong` at 100%: 87.5 → 88.4 (+0.9 pp). Augmented arms gain 0.9–1.6 pp; the no-augmentation baseline does not. At 100% data the baseline moves from 88.5% to 88.4%, while the combined arm moves from 87.6% to 88.7% and the strong arm from 87.5% to 88.4%. The clean-accuracy penalty that augmentation appeared to pay at 100% is therefore a BatchNorm statistics mismatch, not lost features: trained on heavily transformed pixels, the running statistics no longer match the clean test distribution, and a forward-only recalibration removes the gap.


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

| model | parameters | learning rate | weight decay | epochs | batch | init |
|---|---|---|---|---|---|---|
| ResNet18 | 11.2 M | 3e-4 | 1e-4 | 20 | 64 | ImageNet |
| SmallCNN | 2.4 M | 1e-3 | 5e-4 | 30 / 60 | 64 | scratch |
| ResNet50 | 25.6 M | 3e-4 | 1e-4 | 12 | 64 | ImageNet |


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

| model | 5% | 10% | 25% | 100% | controls | total runs |
|---|---|---|---|---|---|---|
| resnet18 | 32 | 18 | 18 | 30 | 6 | 104 |
| smallcnn | 27 | 18 | 18 | 27 | 18 | 108 |
| resnet50 | 0 | 12 | 0 | 12 | 0 | 24 |
| total | 59 | 48 | 36 | 69 | 24 | 236 |

212 headline records = the 210 planned grid cells plus 2 extra seeds on the headline flip cell; plus 6 equal-step and 18 epoch-budget runs = **236 runs in total**.


Per-run records, including per-epoch curves, are in `results/runs.jsonl`; the
aggregated table is `results/summary.csv`.
