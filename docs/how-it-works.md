# How it works: forward and backward propagation

This section walks through every operation in the CNN, from input image to gradient update, with exact shapes at each step.  All variables use the following conventions:

| Symbol | Meaning | Example shape |
|--------|---------|---------------|
| $m$ | batch size | 32 |
| $H, W, C$ | height, width, channels of a feature map | 64, 64, 3 |
| $f_h, f_w$ | kernel spatial size | 3, 3 |
| $F$ | number of filters (output channels) | 16 |
| $S$ | stride | 1 |
| $P$ | zero-padding per side | 1 (for "same") |
| $n^{[l]}$ | number of units in dense layer $l$ | 128 |

---

## 1. Conv2D Layer

### Forward pass: $Z = A_{\text{prev}} \ast W + b$

Direct convolution with nested loops is too slow in pure Python.  Instead I use the **im2col** trick:

1. **Pad** the input with $P$ zeros on each spatial side:

   $$A_{\text{pad}} \in \mathbb{R}^{m \times (H+2P) \times (W+2P) \times C}$$

2. **Extract patches:** for every output position $(i, j)$, grab the $f_h \times f_w \times C$ receptive field:

   $$X_{\text{col}} \in \mathbb{R}^{(m \cdot H_{\text{out}} \cdot W_{\text{out}}) \;\times\; (f_h \cdot f_w \cdot C)}$$

   Each row of $X_{\text{col}}$ is one flattened image patch.  The output spatial dimensions are:

   $$
   H_{\text{out}} = \left\lfloor\frac{H + 2P - f_h}{S}\right\rfloor + 1, \qquad
   W_{\text{out}} = \left\lfloor\frac{W + 2P - f_w}{S}\right\rfloor + 1
   $$

3. **Matrix multiply:** reshape the filter bank $W \in \mathbb{R}^{F \times f_h \times f_w \times C}$ into a matrix $W_{\text{col}} \in \mathbb{R}^{(f_h f_w C) \times F}$, then:

   $$Z_{\text{col}} = X_{\text{col}} \, W_{\text{col}} + b \qquad b \in \mathbb{R}^{F}$$

4. **Reshape** back to 4-D:

   $$Z \in \mathbb{R}^{m \times H_{\text{out}} \times W_{\text{out}} \times F}$$

For `padding = "same"` with $S = 1$, $P = \lfloor f_h/2 \rfloor$ so that $H_{\text{out}} = H$ and $W_{\text{out}} = W$.

### Backward pass: gradients w.r.t. $W$, $b$, and $A_{\text{prev}}$

Given the upstream gradient $\frac{\partial \mathcal{L}}{\partial Z}$ of shape $(m, H_{\text{out}}, W_{\text{out}}, F)$, flatten it to $\mathrm{d}Z_{\text{col}} \in \mathbb{R}^{(m H_{\text{out}} W_{\text{out}}) \times F}$.

| Gradient | Formula | Shape |
|----------|---------|-------|
| $\displaystyle\frac{\partial \mathcal{L}}{\partial W}$ | $\mathrm{d}W_{\text{col}} = X_{\text{col}}^\top \; \mathrm{d}Z_{\text{col}}$, then reshape to $(F, f_h, f_w, C)$ | same as $W$ |
| $\displaystyle\frac{\partial \mathcal{L}}{\partial b}$ | $\mathrm{d}b = \displaystyle\sum_{m,\,H_{\text{out}},\,W_{\text{out}}} \mathrm{d}Z$ | $(F,)$ |
| $\displaystyle\frac{\partial \mathcal{L}}{\partial A_{\text{prev}}}$ | $\mathrm{d}X_{\text{col}} = \mathrm{d}Z_{\text{col}} \; W_{\text{col}}^\top$, then **col2im** scatters the rows back to 4-D | $(m, H, W, C)$ |

**col2im** is the exact inverse of im2col. It takes each row of $\mathrm{d}X_{\text{col}}$, reshapes it to $(f_h, f_w, C)$, and *adds* it to the correct spatial location in the (padded) gradient map.  Regions visited multiple times (when $S < f_h$) accumulate gradients.  After filling the padded array, the padding strip is sliced off to recover the original $(H, W)$ dimensions.

---

## 2. ReLU Activation

$$A = \max(0, Z)$$

**Backward**:  $\displaystyle\frac{\partial \mathcal{L}}{\partial Z} = \frac{\partial \mathcal{L}}{\partial A} \odot \mathbf{1}[Z > 0]$

The gradient passes through unchanged where $Z > 0$, and is zeroed out everywhere else.  This is an element-wise operation, so shapes are preserved.

---

## 3. MaxPool Layer

### Forward pass

For a pool window of size $p \times p$ and stride $S$:

$$A_{i,j} = \max_{(u,v) \in \text{window}} A_{\text{prev}}[\,u, v\,]$$

While computing the max, I record the **argmax position** inside each window in a binary mask $M$ (same shape as $A_{	ext{prev}}$) where $M = 1$ at every winning pixel and $0$ elsewhere.

Output shape:

$$
H_{\text{out}} = \left\lfloor\frac{H - p}{S}\right\rfloor + 1, \qquad
W_{\text{out}} = \left\lfloor\frac{W - p}{S}\right\rfloor + 1, \qquad C_{\text{out}} = C
$$

### Backward pass

The upstream gradient $\frac{\partial \mathcal{L}}{\partial A}$ lives on the down-sampled grid.  To propagate it back:

1. **Upsample:** for each output position, broadcast its scalar gradient across the entire $p \times p$ window.
2. **Mask:** multiply element-wise by $M$, so the gradient only reaches the pixel that actually won the max.

$$
\frac{\partial \mathcal{L}}{\partial A_{\text{prev}}} =
\text{upsample}\!\left(\frac{\partial \mathcal{L}}{\partial A}\right) \;\odot\; M
$$

This is the standard "max-pooling switch" technique. Only the neuron that fired in the forward pass receives a gradient in the backward pass.

---

## 4. Flatten Layer

### Forward

$$
A_{\text{flat}} = \text{reshape}\!\left(A_{\text{prev}},\; (m,\; HWC)\right)^\top
\;\in\; \mathbb{R}^{HWC \;\times\; m}
$$

The transpose puts features along rows and examples along columns, which matches the convention used by the Dense layers.

### Backward

$$
\frac{\partial \mathcal{L}}{\partial A_{\text{prev}}} =
\text{reshape}\!\left(
  \left(\frac{\partial \mathcal{L}}{\partial A_{\text{flat}}}\right)^\top,\;
  (m, H, W, C)
\right)
$$

The original 4-D shape is cached during the forward pass so the backward pass can restore it exactly.

---

## 5. Dense (Fully-Connected) Layer

A dense layer computes `LINEAR → ACTIVATION`.

### Linear forward

$$Z = W A_{\text{prev}} + b, \qquad W \in \mathbb{R}^{n^{[l]} \times n^{[l-1]}},\; b \in \mathbb{R}^{n^{[l]} \times 1}$$

### Activation forward

$$
A = g(Z) \quad\text{where}\quad
g(z) = \begin{cases}
  \max(0, z)            & \text{ReLU (hidden layers)} \\[4pt]
  \dfrac{1}{1 + e^{-z}} & \text{Sigmoid (output layer)}
\end{cases}
$$

### Linear backward

Given $\mathrm{d}Z = \frac{\partial \mathcal{L}}{\partial Z}$:

$$
\frac{\partial \mathcal{L}}{\partial W} = \frac{1}{m}\; \mathrm{d}Z \; A_{\text{prev}}^\top, \qquad
\frac{\partial \mathcal{L}}{\partial b} = \frac{1}{m} \sum_{\text{cols}} \mathrm{d}Z, \qquad
\frac{\partial \mathcal{L}}{\partial A_{\text{prev}}} = W^\top \mathrm{d}Z
$$

The $\frac{1}{m}$ factor averages the gradient over the mini-batch so the weight update scale is independent of batch size.

### Activation backward

- **Sigmoid**:  $\displaystyle\mathrm{d}Z = \mathrm{d}A \;\odot\; \sigma(Z) \odot (1 - \sigma(Z))$
- **ReLU**:     $\displaystyle\mathrm{d}Z = \mathrm{d}A \;\odot\; \mathbf{1}[Z > 0]$

---

## 6. Loss Function and Initial Gradient

I use **binary cross-entropy** for this two-class problem:

$$
\mathcal{L} = -\frac{1}{m} \sum_{i=1}^{m} \Big[
  y^{(i)} \log \hat{y}^{(i)} + (1 - y^{(i)}) \log(1 - \hat{y}^{(i)})
\Big]
$$

where $\hat{y} = A^{[L]}$ is the Sigmoid output of the final layer.

The backward pass is seeded with the gradient of $\mathcal{L}$ w.r.t. the output activation:

$$
\frac{\partial \mathcal{L}}{\partial A^{[L]}} =
-\left(\frac{Y}{A^{[L]}} - \frac{1 - Y}{1 - A^{[L]}}\right)
\;\in\; \mathbb{R}^{1 \times m}
$$

From here, the chain rule propagates this gradient backward through every layer in **reverse architecture order**: Dense → Flatten → MaxPool → ReLU → Conv2D. Each layer computes $\frac{\partial \mathcal{L}}{\partial A_{\text{prev}}}$ for the layer before it and $\frac{\partial \mathcal{L}}{\partial W}, \frac{\partial \mathcal{L}}{\partial b}$ for its own parameters.

---

## 7. Parameter Update (Adam)

Once all gradients are collected, Adam updates each trainable parameter $\theta$:

$$v_t = \beta_1 v_{t-1} + (1 - \beta_1)\,\nabla_\theta\mathcal{L}$$

$$s_t = \beta_2 s_{t-1} + (1 - \beta_2)\,(\nabla_\theta\mathcal{L})^2$$

$$\hat{v}_t = \frac{v_t}{1 - \beta_1^t}, \qquad \hat{s}_t = \frac{s_t}{1 - \beta_2^t}$$

$$\theta \leftarrow \theta - \alpha\;\frac{\hat{v}_t}{\sqrt{\hat{s}_t} + \epsilon}$$

Default hyper-parameters: $\alpha = 0.001$, $\beta_1 = 0.9$, $\beta_2 = 0.999$, $\epsilon = 10^{-8}$.  Vanilla gradient descent is also available as a simpler alternative.
