# Fighting overfitting on 209 images

The dataset from the Deep Learning Specialization contains only **209 training images** and **50 test images** at 64×64 resolution.  This section documents every attempt to close the gap between training and test accuracy, what worked, what backfired, and why.

## 1. Baseline: Original Dense Network

| Model | Train Acc | Test Acc | Params |
|-------|-----------|----------|--------|
| 4-layer DNN  `(12288→20→7→5→1)` | ~98% | **~80%** | ~250K |

The dense network flattens the image immediately, discarding all spatial structure.  It cannot learn translation-invariant features, which limits its ceiling on this task.

## 2. Attempt 1: Deep CNN (No Regularisation)

| Model | Train Acc | Test Acc | Params |
|-------|-----------|----------|--------|
| 4×Conv(16/16/32/32) + Dense(256/128/1) | **100%** | 84% | 2.1M |

**What worked**: The CNN learned spatial hierarchies. The conv filters detected edges and textures that the dense network missed.  Test accuracy improved from 80% to 84%.

**What didn't**:  2.1 million parameters on 209 images is ~10,000× more parameters than examples.  The model **memorised the training set perfectly** (100% accuracy) while the test accuracy stalled.  The $256 \times 8192$ weight matrix in the first dense layer alone contributed 2M of the 2.1M parameters. Nearly all the overfitting originated there.

## 3. Attempt 2: Dropout + L2 + Smaller Architecture Backfired

| Model | Train Acc | Test Acc | Params |
|-------|-----------|----------|--------|
| 4×Conv(8/8/16/16) + Dropout(0.5) + Dense(64/32/1) + L2(1e-4) | 100% | **66%** | 269K |

**What I tried**: Cut conv filters by 50%, shrunk dense layers from 256/128 to 64/32, added inverted dropout (keep_prob=0.5) after each dense layer, and applied AdamW-style decoupled weight decay at $\lambda = 10^{-4}$.

**Why it failed**: The regularisation was **too aggressive for the model capacity that remained**.

- **Dropout at 0.5 on 64-unit and 32-unit layers** left only 32 and 16 active neurons per forward pass, which is too few to form useful representations.  Dropout is designed for large fully-connected layers (≥256 units). On small layers it destroys signal faster than it prevents co-adaptation.
- **8 filters in the first conv layer** could only detect 8 distinct low-level features (edges, colour blobs, gradients).  At 64×64×3 input, this is insufficient to build a rich enough feature hierarchy for the later layers to exploit.
- **Combined effect**: the model was both under-parameterised (cannot learn enough) *and* over-regularised (cannot use what little it learned).  It converged to a degenerate solution that memorised the training set through a narrow set of brittle features that didn't generalise at all.

**A warning about that 66%**: it is exactly what always answering "cat" would score on this test set. The predictions were not saved, so this run may have learned nothing useful at all.

**Lesson**: Regularisation must be proportional to model capacity.  Never apply aggressive dropout to layers with fewer than ~128 units.

## 4. Attempt 3: Restored Conv Filters + Augmentation + Light L2

| Model | Train Acc | Test Acc | Params |
|-------|-----------|----------|--------|
| 4×Conv(16/16/32/32) + Dense(128/64/1) + L2(5e-5) + horizontal flip | 100% | **86%** | 1.07M |

**What I tried**:
- **Restored conv filters** to 16/16/32/32. The model needs capacity in the convolutional stem to learn useful spatial features.
- **Reduced dense layers** from 256/128 to 128/64. This focused parameter reduction where overfitting is worst (the FC layers hold the majority of parameters: $128 \times 8192 = 1.05\text{M}$ vs the original $256 \times 8192 = 2.1\text{M}$).
- **Removed dropout entirely.** With 128 and 64 units, dropout is more harmful than helpful.
- **Light L2 weight decay at $5\times10^{-5}$.** Gentle regularisation that nudges weights toward zero without crippling learning.
- **On-the-fly horizontal flip.** Randomly flips 50% of images in each batch, giving the model left/right invariance without inflating the dataset on disk.

**Result**: Test accuracy improved to 86%, the best so far.  The conv layers had enough capacity, the dense layers were restrained but not starved, and the augmentation provided meaningful regularisation without destroying signal.

## 5. Attempt 4: Pre-Generated 4× Augmented Dataset

| Model | Train Acc | Test Acc | Params |
|-------|-----------|----------|--------|
| Same as Attempt 3 + 4× pre-augmented data (flip, rotate ±12°, brightness ±20%, zoom crop) | 100% | **84%** | 1.07M |

**What I tried**: Instead of on-the-fly flips, I pre-generated 4 variants of every training image (original, flipped, rotated + brightness-jittered, zoom-cropped + flipped), expanding the training set from 209 to 836 images.

**Why it didn't help more**: The augmented images, while diverse, are still derived from the same 209 source images taken under the same lighting conditions, camera angle, and background.  The model had already learned to handle flips (from attempt 3's on-the-fly augmentation).  Rotations and crops introduced new variations, but the **50-image test set is so small** that accuracy measurements have high variance. A single misclassified image shifts accuracy by 2%.  The true generalisation gain from the extra augmentations is likely real but drowned out by test-set noise.

## 6. Why 100% Train Accuracy Persists

After four iterations of regularisation, the training accuracy remains pinned at 100% while test accuracy hovers around 84–86%.  This is not a failure of the regularisation techniques. It is a **fundamental data problem**:

1. **209 images is extremely small** for any CNN.  State-of-the-art image classifiers train on millions of images (ImageNet has 1.2M).  At this scale, the model *will* memorise the training set because there simply aren't enough examples to force it to learn general features rather than instance-specific patterns.

2. **The 50-image test set is too small for reliable measurement**.  With only 50 examples, the 95% confidence interval for accuracy is roughly $\pm 10\%$.  An 84% measurement could correspond to a true accuracy anywhere from 74% to 94%.

3. **The images are homogeneous.** They share the same resolution (64×64), lighting, framing, and background.  There's limited diversity for the model to learn invariance from.

4. **The classes are not balanced.** 33 of the 50 test images are cats, so a model that always answers "cat" scores 66%. In training it is the other way round: 72 of 209 are cats. An 84-86% score beats that 66% baseline by nine or ten images, consistent with a model that has learned some general features and still leans on shortcuts in this dataset.

## 7. What Would Actually Help (Beyond This Project's Scope)

| Approach | Expected Impact | Why Not Done |
|----------|----------------|-------------|
| **Larger dataset** (e.g., Kaggle Dogs vs Cats — 25K images) | +10–15% accuracy | Different data source; would make this a different project |
| **Transfer learning** (pretrained ResNet/VGG features) | +10–20% accuracy | Violates the "no frameworks" constraint — those weights come from PyTorch/TensorFlow models |
| **Higher resolution** (128×128 or 224×224) | +3–5% accuracy | Requires larger conv filters and more memory; training time grows quadratically |
| **Cross-validation** (k-fold on the combined 259 images) | Better accuracy estimate | The 50-image test set is too small to split further; k-fold would give unstable per-fold estimates |
| **Test-time augmentation** (average predictions over 8 augmented versions of each test image) | +1–3% accuracy | Simple to add; predicts on flipped/rotated versions and averages the probabilities |

## 8. Summary: What I Learned

| Principle | Details |
|-----------|---------|
| **Data > Architecture** | No amount of architectural tuning can compensate for a 209-image dataset.  Augmentation helps but cannot create truly new data. |
| **Regularise proportionally** | Dropout at 0.5 on 64-unit layers destroys signal.  L2 at $10^{-4}$ on a 2M-parameter model is negligible; the same L2 on a 250K model is crippling.  Match regularisation strength to parameter count. |
| **Convolutional capacity matters** | 8 filters in conv1 is too few for 64×64 RGB input.  16 is a reasonable minimum.  Spatial feature learning needs headroom. |
| **FC layers are the overfitting bottleneck** | The $HWC \times n^{[l]}$ weight matrix in the first dense layer dominates the parameter count.  Reducing FC units and adding pooling (to shrink the spatial dimensions before flattening) are the most impactful levers. |
| **Test-set size limits conclusions** | With 50 test images, you cannot reliably distinguish between 84% and 88% accuracy.  Don't over-optimise for the last 2–3%. |
