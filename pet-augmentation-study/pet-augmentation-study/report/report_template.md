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

{{TABLE_AUG}}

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

{{TABLE_STRENGTH}}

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

{{TABLE_GRID}}

Evaluation uses nine conditions, all applied to the same 3,669 test images:

{{TABLE_CONDITIONS}}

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
