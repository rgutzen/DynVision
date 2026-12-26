# Training regimes under which feedback learns

Status: reading, 2026-12-26 (item F1, Track F). Hypothesis H2, ideas I28
and I29 of [progress.md](progress.md). Log entry: [log/F1.md](log/F1.md).
Labels as in [README.md](README.md) §Format: a claim carries a citation, or
**estimate**, **inference** or **from memory**. **Toy** marks a result of
the agent's toy runs in this session (log/F1.md §Method).

## Question

In recurrent and feedback CNN models of vision, which tasks, losses, delays
and initializations make the FB weights matter? How large are the effects
the papers report? Which interventions should CIRCE try first, at what cost,
and what measure would show that they work?

## Short answer

1. **The task decides whether FB matters; the initialization barely does.**
   FB gains are large where the input is degraded: heavy occlusion, clutter,
   Gaussian noise (Spoerer et al. 2017; Ernst et al. 2021; Lindsay et al.
   2022). On clean static images the gain is small (Konkle & Alvarez 2023;
   Spoerer et al. 2017) or absent (DyRCNNx8: Gutzen & Lindsay 2026, §3.6),
   although trained FB can still be used (Kietzmann et al. 2019). Clean
   static images are DyRCNN's regime and CIRCE's default.
2. **Lateral recurrence takes most of the gain when both are trained.** In
   two-layer models with lateral (L) and top-down (T) connections, BLT's
   error differs from BL's by −0.5 to +1.8 points under occlusion
   (Spoerer et al. 2017; Ernst et al. 2021). Under heavy Gaussian noise BLT
   is 2.7 points better (Spoerer et al. 2017). CIRCE has a recurrence in
   every population. FB must therefore be tested with the
   recurrence kept (`fboff`, C3), not against a feedforward model.
3. **Under Adam, a small FB gradient alone does not stall learning.** Adam
   divides each gradient by its running RMS. What stalls a weight is a
   gradient below the coupled L2 term wd·|w| (5 × 10⁻⁷ at CIRCE's FB init),
   or below Adam's ε (10⁻⁸), or a gradient whose sign changes from batch to
   batch (toy for the L2 term; inference from Adam's update rule for ε and
   the sign; Loshchilov & Hutter 2017). H2, as worded, measures a quantity
   that Adam normalizes away (§Mechanisms).
4. **The ranked list (§Interventions) puts degraded-input training first.**
   Removing weight decay from the FB group comes second, and dropout third.
   The second costs nothing; the first costs a small code change and no
   extra GPU time.

## Mechanisms: why FB weights may not learn

Three mechanisms are distinct and need distinct remedies.

**(a) No incentive.** The loss may be minimized without FB. The DyRCNN
manuscript states this as one cause: "the static image classification task
provides little incentive for strong top-down signals" (Gutzen & Lindsay
2026, §3.6). The literature below supports it: FB gains scale with input
degradation.

**(b) Few loss terms.** FB arrives late, so it enters only the late loss
terms. The manuscript gives this as the second cause: FB weights "only
contribute to the final few model outputs" (§3.6). In CIRCE at `tfb=30`
(delay index 15) with `tsim=40`, `dt=2` and `lossrt=4`, the inter-area FB
paths 5 and 6 reach about 5 of the 18 loss steps. Path 4 (L5/6 → L4,
delay index 1) reaches almost all of them (inference from
`config_circe.yaml` and the C2 delays in SPECS; F2 measures the real window).
H2's timing argument applies to paths 5 and 6 only.

**(c) Optimizer and weight decay.** DynVision trains with `torch.optim.Adam`
and `weight_decay: 0.0005` (`config_defaults.yaml`; CIRCE does not override
it). In PyTorch's Adam, weight decay is an L2 term added to the gradient
before the adaptive scaling (toy: with zero task gradient the weights
vanish within the run, which decoupled decay at this learning rate would
not do). It is therefore not equivalent to decoupled
weight decay (Loshchilov & Hutter 2017, abstract). Two consequences follow
(toy, log/F1.md §Result):

- **Gradient scale.** Without weight decay, a branch learns its full
  contribution with the loss scaled by 10⁻⁶. Adam normalizes the scale away.
- **Erasure.** With coupled L2, a weight with a constant task gradient g
  settles at −g/wd, the optimum of the regularized loss. Adam gets there
  at about one learning rate per step, whatever the scale of g. Under SGD
  the same pull acts at rate lr·wd, a time constant of about 5 × 10⁶ steps
  at lr 4 × 10⁻⁴ (estimate). A weight whose gradient stays below wd·|w|
  therefore shrinks fast. With the loss scaled by 10⁻⁴ and wd = 5 × 10⁻⁴,
  every weight of the toy collapsed. A branch that the target did not need
  lost its upstream weights too (rms 0.25 → 0.0009).

The DyRCNNx8 FB weights did not collapse. They ended at −0.00005 ± 0.0009
(additive) and 0.0004 ± 0.0023 (multiplicative), from 0 ± 0.001 (§3.6).
A final SD near the init fits a consistent gradient of order wd·σ ≈
5 × 10⁻⁷, or a gradient whose sign changes from batch to batch. It rules
out a gradient far below 5 × 10⁻⁷ in most weights, which would have shrunk
them well below the init (inference from the toy). Together with §3.6's
own reading, this points to (a) rather than to a gradient too small in
magnitude (inference).

**Learning:** Adam's per-parameter normalization makes the update size
nearly independent of the gradient's magnitude. The relevant quantities are
the gradient's signal-to-noise ratio across batches and its size relative
to ε and to the L2 term. A 10× smaller FB gradient changes the speed of
learning under SGD, but under Adam it changes little unless one of those
thresholds is crossed (inference from the update rule; toy).

## Evidence by regime

### Occlusion and clutter

- **Spoerer et al. (2017)** trained two-layer models for 4 steps, with
  cross-entropy summed over all steps, SGD with momentum and L2 5 × 10⁻⁴.
  Their digit-debris and digit-clutter sets added occluders to the training
  and test images (full text). Errors under heavy debris: B 75.6%, B-K
  (larger kernels) 29.6%, BT 17.0%, BL 11.1%, BLT 9.3%. With 5 digits of
  clutter: B-K 14.0%, BT 15.8%, BLT 11.5%. The authors found lateral
  connections more useful than top-down ones under debris.
- **Ernst et al. (2021)** trained the same family on stereo occluded
  objects, with cross-entropy summed over 4 steps, 5 runs (full text).
  OS-MNIST, monocular, random position, errors: B 51.3%, B-D (deeper
  feedforward) 33.8%, BT 31.5%, BL 25.2%, BLT 24.5%. On 3D objects (OS-YCB,
  monocular) the deeper feedforward model won: B-D 19.9%, BLT 21.2%, BT
  25.2%. Over time the recurrent models discount occluders. They keep a
  correct first guess in about 80% of test images and revise it in about
  20%.
- **Tang et al. (2018)**: humans recognized objects at < 15% visibility.
  Backward masking impaired this, and human ventral responses to partial
  objects were delayed (abstract). A Hopfield-type attractor added to
  AlexNet's fc7 restored performance. It was set from whole-object
  representations, not trained by backpropagation on partial objects (full
  text). Pattern completion here needs no trained FB.
- **Rajaei et al. (2019)** and **Wyatte et al. (2012)**: in human MEG and
  masking experiments, occlusion and low contrast increase the dependence on
  recurrent processing (abstracts). Wyatte's model used excitatory FB.
- **Konkle & Alvarez (2023)**: multiplicative long-range FB, $x + x\cdot F$
  with F a tanh of normalized source activity, is the motif of CIRCE's path
  5. It raised the recognition of overlaid composite images from 5.1% to
  51.8% when FB carried a category goal (full text). This is FB driven by
  an external goal, not a training regime. It shows that a multiplicative
  FB path can carry large effects once it is trained.

### Noise

- **Spoerer et al. (2017)**, MNIST with additive Gaussian noise, errors at
  SNR 0.5: B 39.0%, B-K 17.4%, BT 8.7%, BL 11.5%, BLT 8.9%; clean: B-K 1.4%,
  all recurrent 0.95% (full text). Among the comparisons cited here, this
  is the only one where top-down beats lateral. Training on the noisy sets is an inference from the paper's
  train/test protocol.
- **Lindsay et al. (2022)** froze a feedforward core trained on clean
  digits. They then trained only added FB or lateral weights on noisy,
  blurred, low-contrast and occluded digits, with the loss at the final
  step (full text). All four recurrence types raised accuracy over step 0
  for noise levels 2–5 (p < 0.05); random untrained recurrence did not.
  Task-trained FB and task-trained lateral recurrence behaved alike. FB
  trained to predict layer-1 activity behaved differently: it de-noised
  layer 1. A note in the paper: models trained with recurrence from the
  start on clean and noisy images needed several steps even for clean
  images.
- **Alamia et al. (2023)**: when the optimizer may set the weight of the
  predictive feedback, the network relies more on it as noise increases.
  The effect is strongest at lower layers of deeper networks (abstract).
- **Greco et al. (2025; published 2026)** trained ConvRNNs with and without
  FB on clean CIFAR-10, 10 replicas per cell, with cumulative cross-entropy
  over 10 steps (full text of the preprint). Without dropout, FB models
  were *less* robust to test-time noise than models without FB. With
  dropout (p = 0.5), FB models were the most robust. Clean accuracy was
  about 70% in all cells.
- **DyRCNNx8**: FB showed no systematic noise-robustness benefit across
  seeds (Gutzen & Lindsay 2026, §3.10.3). Training used clean images.

### Images that IT solves late

- **Kar et al. (2019)**: for "challenge" images, a behaviorally sufficient
  IT code emerged about 30 ms later than for control images. Feedforward
  CNNs predicted these late IT responses poorly; very deep CNNs and
  shallower recurrent CNNs predicted them better (abstract).
- **Kar & DiCarlo (2021)**: inactivating ventrolateral PFC degraded the
  late (> 150 ms) IT code and behavior for late-solved images (abstract).
  The loop that carries late information may run through PFC, outside the
  ventral stream.
- **Nayebi et al. (2022)**: ConvRNNs predicted the time at which each image
  becomes decodable (abstract).
- **No paper found trains FB on late-solved images.** Upweighting images
  that the early steps misclassify is therefore an inference, not a tested
  regime. The more direct use is as a measure: the FB benefit on images
  wrong at early steps (Ernst et al. 2021 report such revisions).

### Loss on every step vs. on late steps

| Study | Loss window | FB result |
|---|---|---|
| Spoerer et al. 2017; Ernst et al. 2021 | sum over all steps | top-down helps under occlusion and noise |
| Spoerer et al. 2020 | mean over all readouts | no top-down (BL only); readout accuracy drops at late steps, which the authors attribute to the per-step loss favoring speed |
| Kietzmann et al. 2019 | mean over all steps (plus a loss on MEG representations) | cooling top-down input to the lowest layer hurt classification most |
| Greco et al. 2025 | sum over all steps | FB helps only with dropout |
| Konkle & Alvarez 2023 | mean of the feedforward pass and one FB pass | FB pass beats the feedforward pass |
| Nayebi et al. 2018 | last step only (plus an auxiliary classifier) | most long-range FB connections hurt; a few helped |
| Lindsay et al. 2022 | final step | all trained recurrences help under noise |
| DyRCNNx8 (§3.4) | from 4 ms on | the loss on the last steps only (lossrt ≥ 18 ms) gave runaway dynamics |

Sources: full texts, as in §Sources. The table shows no controlled
comparison of the loss window for FB. Two points follow (inference):

- A loss on late steps only is unsafe in DynVision. DyRCNNx8 ran away with
  it (§3.4).
- What should matter for FB is the share of the loss that FB-affected
  steps carry.
  Konkle & Alvarez gave the FB pass half of the loss. CIRCE at `tfb=30`
  gives paths 5–6 about 5 of 18 terms; `tfb=4` (wave 1, W1.3) gives them all.

### Auxiliary and reconstruction losses

- **Choksi et al. (2021)**, Predify: FB deconvolutions on a frozen,
  pretrained VGG16 or EfficientNetB0, trained to reconstruct the layer below
  (full text). Training took < 5 epochs, 7–8 h on one GPU. Accuracy on
  ImageNet with Gaussian noise rose over 15 steps: VGG16 at σ = 0.5 from
  35.6% to 38.6%; EfficientNetB0 at σ = 1.0 from 17.0% to 23.6%. Clean
  accuracy fell by 0.2 and 1.9 points. The mean corruption error over all
  ImageNet-C corruptions improved only after the dynamics' hyperparameters
  were optimized.
- **Huang et al. (2020)**, CNN-F: generative FB with a reconstruction loss
  at the input and at intermediate layers, on every iteration (full text).
  The intermediate losses "help stabilizing the gradients". With
  adversarial training on CIFAR-10, PGD accuracy rose from 42.3% to 48.9%,
  with clean accuracy 78.7–80.3% vs. 79.1% (3 runs).
- **Lindsay et al. (2022)**: predictive FB (trained to predict layer-1
  activity) de-noised layer 1 and lowered its dimensionality. Task-trained
  FB did neither (full text).
- **Kietzmann et al. (2019)**: a loss on the match to MEG representations
  plus classification, on 141,000 natural images in 61 categories. BLT
  reached 73.9% top-1 vs. about 64% for parameter-matched feedforward
  models (full text).

**Association:** a reconstruction loss gives FB its own, consistent gradient
whether or not the task needs FB. Mechanism (a) of §Mechanisms then no longer
applies. This mirrors predictive coding's division of labor: FB predicts,
FF carries the residual.

### FB initialization

- **DyRCNNx8**: FB truncated normal, σ = 0.001; FF Kaiming, σ = 0.025–0.053
  (Gutzen & Lindsay 2026, Table of the training configuration). CIRCE keeps
  σ = 0.001 for paths 4–6 (SPECS C2).
- **Greco et al. (2025)** used Xavier initialization for all weights,
  including FB (full text); FB still helped only with dropout.
- **Zero-initialized branches train.** ReZero gates each residual branch
  with a single zero-initialized scalar, and it trains fast (Bachlechner et
  al. 2020, abstract). Fixup rescales a standard initialization
  (Zhang et al. 2019, abstract). That Fixup sets the last layer of each
  branch to zero is from memory. Nayebi et al. (2018) found that cells which
  bypass a zero-initialized state train, while cells without bypassing
  failed (full text).
- **Toy:** in a feedforward model with a two-factor branch (Kaiming, then
  σ 10⁻³ or 2.5 × 10⁻²), the branch's final contribution did not depend on
  its init scale (log/F1.md §Result).
- **CIRCE's L5/6 is a branch of this kind.** Its only outputs are paths 4–6
  (architecture.md). The gradient into path 3 and the L5/6 recurrence is
  proportional to the FB weights, about 10⁻³ at init (inference). Adam
  compensates the scale (toy). The coupled L2 term erases path 3 if the
  task does not need L5/6 (toy).
- **Multiplicative FB.** Konkle & Alvarez (2023) z-score the source
  activity, pass it through a tanh with a learned scale, then a 1×1
  convolution (full text). CIRCE's gain $x(1+\tanh h)$ has no normalization
  of h. Lindsay & Miller (2018) found that gain changes applied by tuning at
  early layers propagate weakly to performance (abstract). A gain on V1 L2/3
  may thus need to be large before it changes the readout (inference).

### Other regimes found

- **Dropout** (Greco et al. 2025): see §Noise. Their analysis credits
  dropout with preventing co-adaptation of units, and FB with stabilizing
  the dynamics (abstract of the preprint).
- **Staged training** (Lindsay et al. 2022; Choksi et al. 2021): a frozen
  feedforward core forces any gain onto the added connections. Lindsay et
  al. note that training everything from the start changes how the network
  handles clean images.
- **Architecture search** (Nayebi et al. 2018): over 80% of randomly
  sampled ConvRNNs failed to learn or had exploding gradients. Gating and
  bypassing were needed. "a small subset of long-range feedback connections
  boosted task performance even as the majority had a negative effect"
  (full text).

## Effect sizes at a glance

| Regime | Comparison | Effect | Source |
|---|---|---|---|
| heavy occlusion (digits) | BLT vs. BL; vs. B-K | 9.3 vs. 11.1% error; vs. 29.6% | Spoerer et al. 2017 |
| occlusion (OS-MNIST) | BLT vs. BL; vs. B-D | 24.5 vs. 25.2%; vs. 33.8% | Ernst et al. 2021 |
| occlusion (3D objects) | BLT vs. B-D | 21.2 vs. 19.9% (FF deeper wins) | Ernst et al. 2021 |
| Gaussian noise, SNR 0.5 | BT vs. BL; BLT vs. B-K | 8.7 vs. 11.5%; 8.9 vs. 17.4% | Spoerer et al. 2017 |
| noise, clean training | FB vs. no FB, without / with dropout | FB worse / FB best | Greco et al. 2025 |
| noise, reconstruction FB | 15 steps vs. step 0 | +3.0 (VGG16, σ 0.5), +6.6 points (EffNetB0, σ 1.0) | Choksi et al. 2021 |
| adversarial, generative FB | CNN-F vs. CNN (adv. training) | +6.6 points PGD accuracy | Huang et al. 2020 |
| clean ImageNet / ecoset | BL vs. B-D (no top-down) | +1.7 / +1.6 points | Spoerer et al. 2020 |
| clean static images, DyRCNNx8 | FB vs. no FB | minimal effect on activity and accuracy | Gutzen & Lindsay 2026 |

Most of these models have two layers, 4–10 steps, and FB delayed by one
step. CIRCE has four areas, three populations per area and FB delays of
2–15 steps. Transferring the effect sizes to CIRCE is an inference.

## Interventions for CIRCE, ranked

The ranking weighs the evidence that an intervention makes FB matter
against its cost. GPU cost assumes one CIRCE training run at about 3.2
A100-h (architecture.md; estimate), so about 10 A100-h per configuration at
3 seeds. CPU pilots (P1, F3) take at most 1 h per run. Each success measure
compares against the baseline over the same seeds, with δ from
[predictions.md](predictions.md).

| Rank | Intervention | Evidence | Code | GPU per config (3 seeds) | Success measure |
|---|---|---|---|---|---|
| 1 | Train with degraded input: Gaussian noise on a share of training images; occlusion second | Spoerer et al. 2017 (full text); Lindsay et al. 2022 (full text); Alamia et al. 2023 (abstract); Ernst et al. 2021 (full text) | small: a noise transform in the training batch path. `StimulusNoiseDataLoader` (`dataloader.py:722`) serves tests (inference: no training option found) | +0 (same epochs) | `fb` > δ; and with `fboff` at test, accuracy on noisy test images drops by > 2 points, while clean `acc` stays within 2 points of baseline |
| 2 | No coupled L2 on the FB group: `lr_parameter_groups.feedback.weight_decay: 0`, or optimizer AdamW | Loshchilov & Hutter 2017 (abstract); toy | none: config (inference: `lightning.py:420–431` passes extra group keys to the optimizer) | +0 | FB weight rms after training ≥ its init; FB gradient per weight > wd·\|w\| through training; then `fb` vs. baseline |
| 3 | Dropout on population outputs during training | Greco et al. 2025 (full text of preprint) | small: one train-only dropout per population in `circe.py` | +0 | `noise` with FB minus `noise` with `fboff` > δ |
| 4 | More loss on FB-affected steps: `tsim=80`, or per-step loss weights giving the steps after FB arrival half the loss | Konkle & Alvarez 2023 (full text); Gutzen & Lindsay 2026 §3.4 (full text) | none for `tsim`; small for weights | about ×2 for `tsim=80` (estimate, linear in steps); +0 for weights | `fb` at `tfb=30` > δ, `stab` = 0 |
| 5 | Reconstruction loss on the additive FB paths 4 and 6: FB output predicts the target population's FF drive | Choksi et al. 2021; Huang et al. 2020; Lindsay et al. 2022 (full texts) | medium: a loss term reading path outputs and targets; path 5 (gain) needs its own target | +10–30% (estimate) | `fb` > δ; V1 L2/3 response to a noisy image moves toward its clean response over steps (correlation distance falls) |
| 6 | Staged training: FF first (`feedforward_only`), then recurrence and FB with FF frozen (`lr_factor: 0` for `regular`) | Lindsay et al. 2022; Choksi et al. 2021 (full texts) | small to medium: a checkpoint load between stages (not verified in the workflow) | about ×1.5–2 (estimate) | accuracy gain of stage 2 > 2 points, and its loss under `fboff` |
| 7 | FB init or gain normalization: larger σ, or z-scored source with a learned tanh scale | Konkle & Alvarez 2023 (full text); Bachlechner et al. 2020, Zhang et al. 2019 (abstracts); toy | small | +0 | FB weight trajectory during training; `fb` |
| 8 | Upweight images that early steps misclassify | none: inference from Kar et al. 2019 (abstract) | small to medium | +0 | FB benefit on images wrong at early steps |

Reasons for the order:

- **Rank 1 has the most evidence for an effect.** The largest FB gains
  appeared with degraded input, in training or at test. On clean images,
  trained FB was used (Kietzmann et al. 2019: cooling; Konkle & Alvarez
  2023: FB pass more accurate), but its gain was small or not separated
  from lateral recurrence. Rank 1 changes the task.
  Every wave that compares FB must then share it, and clean `acc` must be
  reported beside it. A mix (e.g. half the images noisy) keeps the clean
  task (inference).
- **Rank 2 is nearly free but may change little.** The DyRCNNx8 FB weights
  did not collapse, so erasure was probably not the bottleneck there
  (§Mechanisms). It removes one confound, and F2 can tell whether it is
  needed: it is if the FB gradient per weight falls below wd·|w|.
- **Rank 3 rests on one study.** Greco et al. used CIFAR-10 and p = 0.5.
  CIRCE's smallest population has 25 channels (V1 L4). A lower p may be
  needed there (inference). Ranks 1 and 3 can combine.
- **Rank 4 tests the timing lever that H2 names.** Wave 1 already tests it
  through `tfb=4` (W1.3). It ranks below 1–3 because the literature shows
  no case where the loss window alone made FB matter.
- **Rank 5 has strong effects but needs a design choice.** Path 5 is a
  gain, so "reconstruction" has no obvious target there. It also adds a
  second objective, which every later wave would inherit.
- **Ranks 6–8 are weak for CIRCE.** Staged training describes a different
  model than end-to-end training. Init scale did not matter in the toy.
  Rank 8 has no tested basis.

**For F3:** the two cheapest are ranks 2 (config only) and 1 (small code,
no extra compute). The agent recommends piloting these two. Rank 4 with
`tsim=80` is also config only, but it doubles the CPU time per pilot step.

## Open points

- **H2 measures magnitude, but under Adam magnitude is not what stalls a
  weight.** F2 should report, per FB weight: the gradient's mean and SD
  across batches (sign consistency), and its ratio to wd·|w| and to ε. F3's
  trigger ("FB gradient per weight more than 10× below FF") would then
  become: FB gradient below wd·|w|, or a sign-consistency ratio below that
  of FF weights (inference; the threshold needs F2's data).
- **This reading found no study that separates top-down from lateral
  recurrence in a laminar model with delays.** CIRCE's `fboff` ablation
  would be such a test.
- **Path 5's gain has no normalized input.** Whether a z-scored, scaled tanh
  (Konkle & Alvarez 2023) trains better is untested in CIRCE.
- **Most effect sizes come from small models on digits and CIFAR-10.**
  Only Spoerer et al. 2020, Choksi et al. 2021, Konkle & Alvarez 2023 and
  Nayebi et al. 2018 used ImageNet or ecoset.

## Sources

Checked on 2026-12-26 against the Crossref record (DOI, title, authors,
journal, year), or against the arXiv record where no journal version exists.
The 12 journal articles with a PMID were also checked against their PubMed
record. "Abstract" and "full text" as in [references.md](references.md).

| Reference | Used for | Checked |
|---|---|---|
| Alamia A, Mozafari M, Choksi B, VanRullen R (2023). On the role of feedback in image recognition under noise and adversarial attacks: a predictive coding perspective. *Neural Netw* 157:280–7. [doi:10.1016/j.neunet.2022.10.020](https://doi.org/10.1016/j.neunet.2022.10.020) | reliance on FB grows with noise | Crossref, PubMed; abstract |
| Bachlechner T, Majumder BP, Mao HH, Cottrell GW, McAuley J (2020). ReZero is all you need: fast convergence at large depth. arXiv:2003.04887. [doi:10.48550/arXiv.2003.04887](https://doi.org/10.48550/arXiv.2003.04887) | zero-initialized branch gate trains | arXiv record; abstract |
| Choksi B, Mozafari M, Biggs O'May C, Ador B, Alamia A, VanRullen R (2021). Predify: augmenting deep neural networks with brain-inspired predictive coding dynamics. arXiv:2106.02749 (NeurIPS 2021, from memory). [doi:10.48550/arXiv.2106.02749](https://doi.org/10.48550/arXiv.2106.02749) | reconstruction-trained FB, noise gains, cost | arXiv record; full text |
| Ernst MR, Burwick T, Triesch J (2021). Recurrent processing improves occluded object recognition and gives rise to perceptual hysteresis. *J Vis* 21(13):6. [doi:10.1167/jov.21.13.6](https://doi.org/10.1167/jov.21.13.6) | occlusion errors B/BT/BL/BLT; revisions | Crossref, PubMed; full text |
| Greco A, D'Alessandro M, Friston KJ, Pezzulo G, Siegel M (2026). Robust inference via top-down feedback and neural variability in recurrent vision models. *Patterns* 101693. [doi:10.1016/j.patter.2026.101693](https://doi.org/10.1016/j.patter.2026.101693). Preprint: Sensory robustness through top-down feedback and neural stochasticity in recurrent vision models, arXiv:2508.07115 (2025) | FB helps noise robustness only with dropout; Xavier init | Crossref record (journal version); full text of the arXiv preprint, not of the journal version |
| Gutzen R, Lindsay GW (2026). Modeling dynamical vision with biologically plausible recurrent convolutional networks. Preprint. `~/01_PROJECTS/Modeling_Dynamical_Vision/manuscript/` | DyRCNNx8 FB result (§3.6), loss window (§3.4), noise (§3.10.3), init and optimizer table | full text (`main.tex`) |
| Huang Y, Gornet J, Dai S, Yu Z, Nguyen T, Tsao DY, Anandkumar A (2020). Neural networks with recurrent generative feedback. arXiv:2007.09200 (NeurIPS 2020, from memory). [doi:10.48550/arXiv.2007.09200](https://doi.org/10.48550/arXiv.2007.09200) | CNN-F: reconstruction losses, adversarial gains | arXiv record; full text |
| Kar K, DiCarlo JJ (2021). Fast recurrent processing via ventrolateral prefrontal cortex is needed by the primate ventral stream for robust core visual object recognition. *Neuron* 109:164–176.e5. [doi:10.1016/j.neuron.2020.09.035](https://doi.org/10.1016/j.neuron.2020.09.035) | late IT code depends on vlPFC | Crossref, PubMed; abstract |
| Kar K, Kubilius J, Schmidt K, Issa EB, DiCarlo JJ (2019). Evidence that recurrent circuits are critical to the ventral stream's execution of core object recognition behavior. *Nat Neurosci* 22:974–83. [doi:10.1038/s41593-019-0392-5](https://doi.org/10.1038/s41593-019-0392-5) | challenge images solved ~30 ms later | Crossref, PubMed; abstract |
| Kietzmann TC, Spoerer CJ, Sörensen LKA, Cichy RM, Hauk O, Kriegeskorte N (2019). Recurrence is required to capture the representational dynamics of the human visual system. *PNAS* 116:21854–63. [doi:10.1073/pnas.1905544116](https://doi.org/10.1073/pnas.1905544116) | BLT vs. FF accuracy; cooling; loss over time | Crossref, PubMed; full text |
| Konkle T, Alvarez G (2023). Cognitive steering in deep neural networks via long-range modulatory feedback connections. *Adv Neural Inf Process Syst* 36:21613–34. [doi:10.52202/075280-0945](https://doi.org/10.52202/075280-0945) | multiplicative FB motif, two-pass loss, steering effect | Crossref; full text |
| Lindsay GW, Miller KD (2018). How biological attention mechanisms improve task performance in a large-scale visual system model. *eLife* 7:e38105. [doi:10.7554/eLife.38105](https://doi.org/10.7554/eLife.38105) | early-layer gain propagates weakly | Crossref, PubMed; abstract |
| Lindsay GW, Mrsic-Flogel TD, Sahani M (2022). Bio-inspired neural networks implement different recurrent visual processing strategies than task-trained ones do. *bioRxiv* (preprint). [doi:10.1101/2022.03.07.483196](https://doi.org/10.1101/2022.03.07.483196) | frozen core, task-trained vs. predictive FB | Crossref; full text |
| Loshchilov I, Hutter F (2017). Decoupled weight decay regularization. arXiv:1711.05101 (ICLR 2019). [doi:10.48550/arXiv.1711.05101](https://doi.org/10.48550/arXiv.1711.05101) | L2 ≠ weight decay under Adam | arXiv record; abstract |
| Nayebi A, Bear D, Kubilius J, Kar K, Ganguli S, Sussillo D, DiCarlo JJ, Yamins DLK (2018). Task-driven convolutional recurrent models of the visual system. arXiv:1807.00053 (NeurIPS 2018, from memory). [doi:10.48550/arXiv.1807.00053](https://doi.org/10.48550/arXiv.1807.00053) | most long-range FB hurt; gating, bypassing; last-step loss | arXiv record; full text |
| Nayebi A, Sagastuy-Brena J, Bear DM, Kar K, Kubilius J, Ganguli S, Sussillo D, DiCarlo JJ, Yamins DLK (2022). Recurrent connections in the primate ventral visual stream mediate a trade-off between task performance and network size during core object recognition. *Neural Comput* 34:1652–75. [doi:10.1162/neco_a_01506](https://doi.org/10.1162/neco_a_01506) | ConvRNNs predict per-image decode times | Crossref, PubMed; abstract |
| Rajaei K, Mohsenzadeh Y, Ebrahimpour R, Khaligh-Razavi SM (2019). Beyond core object recognition: recurrent processes account for object recognition under occlusion. *PLoS Comput Biol* 15:e1007001. [doi:10.1371/journal.pcbi.1007001](https://doi.org/10.1371/journal.pcbi.1007001) | occlusion needs recurrence (MEG) | Crossref, PubMed; abstract |
| Spoerer CJ, Kietzmann TC, Mehrer J, Charest I, Kriegeskorte N (2020). Recurrent neural networks can explain flexible trading of speed and accuracy in biological vision. *PLoS Comput Biol* 16:e1008215. [doi:10.1371/journal.pcbi.1008215](https://doi.org/10.1371/journal.pcbi.1008215) | per-readout loss; BL vs. B-D | Crossref, PubMed; full text |
| Spoerer CJ, McClure P, Kriegeskorte N (2017). Recurrent convolutional neural networks: a better model of biological object recognition. *Front Psychol* 8:1551. [doi:10.3389/fpsyg.2017.01551](https://doi.org/10.3389/fpsyg.2017.01551) | occlusion, clutter and noise errors B/BT/BL/BLT | Crossref, PubMed; full text |
| Tang H, Schrimpf M, Lotter W, Moerman C, et al. (2018). Recurrent computations for visual pattern completion. *PNAS* 115:8835–40. [doi:10.1073/pnas.1719397115](https://doi.org/10.1073/pnas.1719397115) | pattern completion by an untrained attractor | Crossref, PubMed; full text |
| Wyatte D, Curran T, O'Reilly R (2012). The limits of feedforward vision: recurrent processing promotes robust object recognition when objects are degraded. *J Cogn Neurosci* 24:2248–61. [doi:10.1162/jocn_a_00282](https://doi.org/10.1162/jocn_a_00282) | masking × occlusion and contrast | Crossref, PubMed; abstract |
| Zhang H, Dauphin YN, Ma T (2019). Fixup initialization: residual learning without normalization. arXiv:1901.09321 (ICLR 2019). [doi:10.48550/arXiv.1901.09321](https://doi.org/10.48550/arXiv.1901.09321) | rescaled init trains residual nets; zero last layer from memory | arXiv record; abstract |
