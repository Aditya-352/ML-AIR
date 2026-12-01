# Formula-Based Atmospheric Haze Detection Using Image Processing & Machine Learning

An interpretable, first-principles computer vision and machine learning system for detecting and classifying atmospheric haze intensity into 5 distinct categories without depending entirely on black-box deep neural networks.

---

## 1. Project Overview & Physical Intuition

Atmospheric haze occurs when airborne particulates (dust, aerosols, moisture, particulate matter) scatter incident light. This physical phenomenon is modeled by **Koschmieder's Law**:

$$I(x) = J(x) \cdot t(x) + A \cdot (1 - t(x))$$

Where:
- $I(x)$: Observed hazy image captured by the camera sensor.
- $J(x)$: Pristine scene radiance (clear scene without haze).
- $A$: Global atmospheric airlight (ambient skylight illumination).
- $t(x) = \exp(-\beta \cdot d(x))$: Medium transmission map ($0 \le t(x) \le 1$).

As haze increases, $t(x) \to 0$, causing:
1. **Dark Channel Prior Elevation**: Airlight scatters into shadowed areas.
2. **Contrast Compression**: Dynamic range collapses.
3. **Color Desaturation**: Mie scattering attenuates spectral chromaticity toward white.
4. **Information Entropy Reduction**: Fine edge gradients and textures are obscured.

---

## 2. 5 Haze Intensity Classification Categories

| Tier | Category | Haze Index (HI) | Visual Characteristics |
| :---: | :--- | :---: | :--- |
| **0** | **Clear Atmosphere** | **0 – 35** | High dynamic range, rich color saturation, deep shadows |
| **1** | **Low Haze** | **35 – 50** | Faint distant veil, foreground sharp and vibrant |
| **2** | **Moderate Haze** | **50 – 65** | Noticeable horizon washout, distant landscape obscured |
| **3** | **High Haze** | **65 – 75** | Severe contrast deficit, desaturated colors |
| **4** | **Severe Haze** | **75 – 100** | Sky & ground near indistinguishable, dense airlight |

---

## 3. Mathematical Formulas Implemented

### A. Dark Channel Prior (DCP)
$$D(x) = \min_{y \in \Omega(x)} \left( \min_{c \in \{R, G, B\}} I^c(y) \right)$$
- Evaluated over a local $15 \times 15$ structuring window $\Omega(x)$.
- Atmospheric light $A$ is estimated from the top $0.1\%$ brightest pixels in $D(x)$.

### B. Image Contrast Metrics
- **Michelson Contrast**: $C_{\text{michelson}} = \frac{I_{\max} - I_{\min}}{I_{\max} + I_{\min} + \epsilon}$
- **RMS Contrast**: $C_{\text{rms}} = \sqrt{\frac{1}{MN}\sum (I(x,y) - \bar{I})^2}$
- **Laplacian Edge Energy**: $\text{Var}(\nabla^2 I)$

### C. Color Saturation & Chroma
- **HSV Saturation**: $S = \frac{\max(R,G,B) - \min(R,G,B)}{\max(R,G,B) + \epsilon}$
- **RGB Chroma Spread**: $\text{Chroma} = \max(R,G,B) - \min(R,G,B)$

### D. Shannon Information Entropy
$$H = -\sum_{i=0}^{255} p(i) \log_2(p(i))$$
- Normalization: $H_{\text{norm}} = \frac{H}{8.0}$

### E. Calibrated Physical Haze Index (HI)
$$\text{HI} = 100 \times \left( W_1 \cdot D + W_2 \cdot (1 - C) + W_3 \cdot (1 - S) + W_4 \cdot N \right)$$
- Weights experimentally calibrated via non-negative Ridge regression on training data:
  - $W_1 (\text{Dark Channel}) = 0.870$
  - $W_2 (\text{Contrast Deficit}) = 0.043$
  - $W_3 (\text{Saturation Deficit}) = 0.043$
  - $W_4 (\text{Atmospheric Light}) = 0.043$

---

## 4. Machine Learning Benchmark Results

Evaluated on **unseen test scenes** (with zero scene overlap or data leakage):

| Model | 5-Fold CV Accuracy | Test Accuracy | Test Weighted F1 |
| :--- | :---: | :---: | :---: |
| **Random Forest Classifier** *(Selected)* | **100.00% (±0.00%)** | **98.00%** | **97.99%** |
| **Support Vector Machine (RBF Kernel)** | 96.50% (±2.00%) | 98.00% | 97.99% |
| **Logistic Regression** | 94.00% (±3.74%) | 98.00% | 97.99% |

### Top Discriminating Features (Random Forest Gini Impurity)
1. `dark_channel_mean` (0.428)
2. `saturation_deficit` (0.174)
3. `rms_contrast` (0.112)
4. `atmospheric_light_scalar` (0.098)
5. `entropy_global` (0.065)

---

## 5. Quickstart Guide

### 1. Installation
```bash
cd haze_detection
pip install -r requirements.txt
```

### 2. Dataset Synthesis (or Drop-in Real Datasets)
```bash
python dataset/generate_dataset.py
```
*(To use external datasets like O-HAZE or RESIDE, simply place images into `dataset/train/<category>/` and `dataset/test/<category>/`)*

### 3. Model Training & Validation
```bash
python ml/train.py
python ml/evaluate.py
```

### 4. Interactive Streamlit Dashboard
```bash
streamlit run app.py
```

---

## 6. Regulatory & Sensor Fusion Notice
The optical **Haze Index (HI 0-100)** measures atmospheric light scattering and visibility impairment. While physically correlated with airborne aerosols, it is **not** an official regulatory AQI or direct mass reading of PM2.5/PM10. For official environmental monitoring, image-based inference should be fused with calibrated electrochemical and optical particle counter (OPC) sensor arrays.
