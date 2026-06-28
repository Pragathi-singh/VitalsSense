# VitalSense — AI-Based Remote Physiological Monitoring Platform

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [System Architecture](#2-system-architecture)
   - [2.1 Logical Architecture](#21-logical-architecture)
   - [2.2 Data Flow](#22-data-flow)
   - [2.3 Real-Time Processing Flow](#23-real-time-processing-flow)
   - [2.4 AI Insights Flow](#24-ai-insights-flow)
3. [Technology Stack](#3-technology-stack)
4. [Remote PPG (rPPG) Theory](#4-remote-ppg-rppg-theory)
5. [Face Detection + ROI Extraction](#5-face-detection--roi-extraction)
6. [Signal Extraction Pipeline](#6-signal-extraction-pipeline)
7. [Signal Processing](#7-signal-processing)
8. [FFT Analysis](#8-fft-analysis)
9. [BPM Estimation](#9-bpm-estimation)
10. [HRV (Heart Rate Variability)](#10-hrv-heart-rate-variability)
11. [Respiratory Rate Estimation](#11-respiratory-rate-estimation)
12. [Stress Estimation](#12-stress-estimation)
13. [Confidence System](#13-confidence-system)
14. [Datasets](#14-datasets)
15. [Machine Learning Models](#15-machine-learning-models)
16. [Database Design](#16-database-design)
17. [Gemini AI Integration](#17-gemini-ai-integration)
18. [Session Engine](#18-session-engine)
19. [PDF Report System](#19-pdf-report-system)
20. [Frontend Architecture](#20-frontend-architecture)
21. [API Documentation](#21-api-documentation)
22. [Performance Optimization](#22-performance-optimization)
23. [Security](#23-security)
24. [Limitations](#24-limitations)
25. [Future Scope](#25-future-scope)
26. [Final Conclusion](#26-final-conclusion)

---

## 1. PROJECT OVERVIEW

### What VitalSense is

VitalSense is a full-stack remote physiological monitoring platform built to extract cardiovascular and wellness metrics from face video using camera-based remote photoplethysmography (rPPG). It is designed for research-grade monitoring, healthcare analytics, and AI-assisted interpretation.

This platform is not a toy application: it is an engineering-focused pipeline combining video preprocessing, signal processing, machine learning inference, API orchestration, session persistence, AI summarization, and PDF reporting.

### Problem statement

Traditional vital sign monitoring relies on contact sensors, wearables, or clinical devices. These approaches are limited by user compliance, device placement, compatibility, and cost.

VitalSense addresses a significant problem: enabling non-contact physiological monitoring through standard camera inputs, suitable for telehealth, wellness monitoring, early screening, and human factors research.

### Motivation

The motivation for VitalSense is to unlock unobtrusive health monitoring with

- minimal user friction,
- low marginal hardware cost,
- real-time feedback,
- and a pathway for future telemedicine and remote care integration.

### Why remote healthcare monitoring matters

Remote monitoring enables longitudinal data collection outside clinics, early anomaly detection, and better patient adherence. It reduces hospital visits and supports continuous wellness tracking.

For chronically ill patients, post-acute care, or preventative screening, remote monitoring provides a second set of eyes that can be deployed without physical contact.

### Why camera-based monitoring matters

Camera-based monitoring: 

- leverages existing hardware (webcams, laptops, smartphones)
- is inherently contactless
- can supply additional context such as facial expression and posture
- avoids some of the adoption barriers of dedicated wearables

This is a compelling paradigm for telehealth, because it turns any video-enabled encounter into an opportunity to derive physiological insights.

### Healthcare applications

VitalSense is targeted at:

- remote health screening
- wellness and stress monitoring
- mental health tracking
- rehabilitation and recovery monitoring
- patient triage
- non-intrusive clinical research

### AI applications

The platform uses AI to:

- regress heart rate from optical signals
- estimate respiratory rate and HRV
- create stress and health scores
- generate human-readable interpretations using Gemini/OpenAI
- produce dashboard-ready analytics and session summaries

### Advantages over wearable devices

- no skin contact or adhesive required
- no wearable battery limitations
- lower cost barrier
- fewer user compliance issues
- accessible in passive video sessions

### Project goals

VitalSense is designed to achieve the following engineering goals:

- robust, repeatable rPPG extraction from face video
- production-ready real-time inference pipeline
- stable API integration for healthcare workflows
- quality-driven decision-making and model validation
- AI-based interpretation while preventing hallucinations
- easy handoff documentation for engineering teams

### System capabilities

The system provides:

- real-time heart rate estimation
- respiratory rate estimation
- HRV approximation
- stress detection heuristics
- session persistence and historical analytics
- AI-powered chat interaction
- professional PDF report generation
- frontend visualization and dashboard support

---

## 2. SYSTEM ARCHITECTURE

VitalSense is architected into three primary tiers:

1. Frontend user experience
2. Backend API and session management
3. Core AI and signal pipeline

### 2.1 Logical Architecture

```text
+-------------------+       +--------------------------+       +-------------------------+
|   Frontend UI     | <---> |     Backend API         | <---> |   Persistence Layer     |
|  React / Zustand  |       |   FastAPI / SQLAlchemy  |       |  PostgreSQL / SQLite    |
+-------------------+       +--------------------------+       +-------------------------+
                                   |
                                   v
                           +--------------------------+
                           |  Inference + Signal      |
                           |  Processing Engine       |
                           |  Python / OpenCV / ML    |
                           +--------------------------+
                                   |
                                   v
                           +--------------------------+
                           |   Gemini / OpenAI Layer  |
                           |   AI Insight Generator   |
                           +--------------------------+
```

### 2.2 Data Flow

At the highest level, the data flow is:

1. Camera captures frames in the frontend.
2. Frames are transmitted to `/api/predict`.
3. The backend decodes and validates image bytes.
4. The inference engine performs face detection and ROI extraction.
5. Temporal signals are extracted, detrended, filtered, and analyzed.
6. ML and FFT produce BPM, confidence, HRV, respiratory rate, and stress scores.
7. Validated predictions are persisted to sessions and predictions tables.
8. AI summarization may annotate metrics and produce a narrative.
9. Reports are rendered and exposed via the reports endpoint.

### 2.3 Real-Time Processing Flow

The real-time flow has four stages:

1. Frame ingestion
2. ROI feature buffering
3. Signal pipeline execution
4. Prediction validation and smoothing

```text
[frame] -> [face detection] -> [ROI extraction] -> [9-D BGR features] -> [temporal buffer] -> [signal processing] -> [model + FFT] -> [prediction] -> [smoothing] -> [session write]
```

### 2.4 AI Insights Flow

The AI insights flow is deliberately isolated:

1. Session metrics are computed from actual predictions.
2. GeminiService prepares a system prompt enforcing no fabrication.
3. The AI engine receives a JSON payload of real metrics.
4. Gemini/OpenAI returns clinical-style summaries.
5. The backend stores the summary and serves it through chatbot and report endpoints.

This ensures AI is an interpretation layer, not a source of raw vitals.

---

## 3. TECHNOLOGY STACK

### Frontend

- React: component-driven UI architecture and declarative rendering.
- Zustand: lightweight state management for session, chart, and chat states.
- Recharts: visualization library for time series, heart rate trends, and quality gauges.
- Tailwind CSS: utility-first styling for consistent design and rapid frontend iteration.

**Why selected**:

- React is the de facto standard for modern dashboards.
- Zustand scales without boilerplate and fits the dashboard state model.
- Recharts supports animation and repeated time-series plots.
- Tailwind keeps styling maintainable and responsive.

### Backend

- FastAPI: asynchronous, type-driven API framework with auto-generated docs.
- Python: mature scientific ecosystem and fast prototyping for AI.
- OpenCV: low-level image handling, ROI warping, and face-alignment utilities.
- NumPy: numerical array primitives for signal representation.
- SciPy: filtering, FFT, and signal processing algorithms.
- SQLAlchemy: database ORM for persistence and safe schema evolution.
- PostgreSQL: production-grade relational storage when deployed in cloud.

**Why selected**:

- FastAPI provides request validation and performance.
- Python is standard in AI, and the repo already uses TensorFlow/PyTorch.
- OpenCV is the best tool for real-time frame transformations.
- SciPy is required for Butterworth filtering and FFT.
- SQLAlchemy abstracts database differences and supports SQLite/Postgres.

### AI

- Gemini API: primary natural language interpretation layer.
- OpenAI: fallback provider for AI generation and resilience.
- TensorFlow / PyTorch: model backends for inference.
- Signal processing algorithms: CHROM, POS, green channel, FFT.

**Why selected**:

- The Gemini layer provides clinical-style narratives while the raw metrics remain anchored to actual predictions.
- Hybrid ML + signal processing increases robustness and interpretability.

---

## 4. REMOTE PPG (rPPG) THEORY

Remote photoplethysmography (rPPG) is a non-contact method for estimating cardiovascular pulse from subtle optical changes in skin reflectance.

### 4.1 What rPPG is

rPPG extracts blood volume pulse (BVP) signals from a standard RGB camera by analyzing periodic changes in facial skin color intensity caused by pulsatile blood flow.

### 4.2 Optical pulse detection

The physiological event is:

- each heartbeat pumps blood into the skin microvasculature,
- skin reflectance changes as hemoglobin concentration varies,
- the camera records these variations as periodic color changes.

### 4.3 Blood volume pulse

Blood volume pulse is the change in volume of blood in the skin capillary bed. In rPPG, we estimate it as a temporally varying waveform extracted from pixel intensity.

### 4.4 Skin reflectance

Skin reflectance operates as:

```math
I(t) = I_0(t) \, [ \, 1 - a \cdot P(t) \, ]
```

where:

- `I(t)` = observed intensity,
- `I_0(t)` = incident illumination,
- `P(t)` = blood volume pulse component,
- `a` = absorption constant depending on wavelength.

### 4.5 RGB signal extraction

The raw signal is derived from ROI mean pixel values:

```math
R(t) = \frac{1}{N} \sum_{x,y \in ROI} R(x,y,t)
```

and similarly for `G(t)` and `B(t)`.

### 4.6 Physiological basis

The green channel is most sensitive because hemoglobin absorption peaks around green wavelengths. Therefore:

- `G(t)` contains the strongest pulse component,
- `R(t)` and `B(t)` provide complementary chrominance information.

### 4.7 Why green works best

Green is optimal because:

- hemoglobin absorption is maximal in the green band,
- skin scattering is moderate,
- signal-to-noise ratio is highest.

Mathematically, the pulsatile component `P(t)` is more pronounced in green, making it the primary channel for BPM estimation.

### 4.8 Noise sources

Common noise sources are:

- user motion (head rotation, expression changes)
- illumination fluctuation (lighting intensity and color shift)
- camera auto-exposure / auto-white balance
- sensor noise and compression artifacts

### 4.9 Motion artifacts

Motion creates non-physiological variations by altering ROI alignment and changing pixel composition. This project mitigates motion through ROI stability heuristics, temporal smoothing, and quality filtering.

### 4.10 Illumination variation

Changes in lighting affect all RGB channels. The system reduces this by using normalized chrominance signals (CHROM, POS) and by applying adaptive ROI weighting.

### 4.11 Temporal physiological consistency

Physiological signals have continuity: heart rate cannot change arbitrarily from one second to the next. VitalSense enforces temporal smoothing and physiological inertia to avoid spurious predictions.

---

## 5. FACE DETECTION + ROI EXTRACTION

VitalSense uses a face detection and landmark pipeline to select stable skin regions that are optimal for rPPG extraction.

### 5.1 Face detection pipeline

The face detection pipeline currently uses a layered strategy:

1. MediaPipe FaceMesh landmarks when available.
2. OpenCV Haar cascade fallback.
3. OpenCV DNN fallback if models exist.

The system is modular and chooses the best available detector at runtime.

### 5.2 ROI regions

The system extracts the following ROIs:

- forehead
- left cheek
- right cheek

These regions are selected because they provide:

- stable skin exposure,
- reduced motion compared to the jaw and mouth,
- rich vascularization for pulse detection,
- high signal-to-noise ratio under normal lighting.

### 5.3 Why those regions are used

- Forehead: relatively planar, less occluded by facial hair, and often centrally illuminated.
- Cheeks: have strong vasculature and are large enough to average over noise.

These ROIs are combined to form a fused representation that is robust to local artifacts.

### 5.4 Illumination stability

ROI selection is designed to avoid shadows and specular highlights. The signal pipeline computes brightness and exposure metrics, and regions with unstable illumination are down-weighted or excluded.

### 5.5 Skin exposure

Forehead and cheeks are commonly exposed and free of dense facial hair, making them ideal for skin-based optical monitoring.

### 5.6 Motion sensitivity

Motion sensitivity is reduced by:

- using landmark-guided ROI extraction,
- discarding frames where landmark detection fails,
- computing ROI quality scores,
- maintaining temporal ROI continuity across sliding windows.

### 5.7 ROI masking and averaging

ROIs are cropped and mean pixel values are computed per channel:

```python
mean_bgr = np.array([mean(B), mean(G), mean(R)], dtype=np.float32)
```

These means become the 9-D feature vector used by the inference engine.

### 5.8 Temporal ROI continuity

The system buffers `window_size = 300` frames and uses overlapping windows with `step_size = 50`. This allows continuity and avoids one-shot predictions.

---

## 6. SIGNAL EXTRACTION PIPELINE

The signal extraction pipeline is the core of VitalSense. It converts raw video into a time-series representation suitable for physiological inference.

### Step 1: Frame capture

The frontend captures frames from a webcam or recorded video. Each frame is encoded as JPEG and posted to `/api/predict`.

The backend decodes the frame using OpenCV:

```python
nparr = np.frombuffer(contents, np.uint8)
frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
```

### Step 2: Face detection

The inference engine detects a face and landmarks. If no face is detected, the prediction is skipped.

```python
landmarks = self.face_detector.detect_face(frame)
```

### Step 3: ROI extraction

The engine extracts forehead, left cheek, and right cheek ROIs using landmark geometry.

```python
forehead, _, _ = self.face_detector.extract_roi_forehead(frame, landmarks)
left_cheek, _, _, right_cheek, _, _ = self.face_detector.extract_roi_cheeks(frame, landmarks)
```

### Step 4: RGB averaging

Each ROI is reduced to its mean BGR vector:

```python
mean_bgr = self._mean_bgr(roi)
```

The final feature vector is 9-dimensional:

```python
np.concatenate([forehead_mean, left_cheek_mean, right_cheek_mean])
```

### Step 5: Temporal buffering

Frames are accumulated in a deque of length 300. Prediction is only attempted when the buffer is full.

```python
self.roi_buffer.append(rgb_mean)
```

### Step 6: Detrending

Temporal detrending removes slow drift from the interpolated signal.

The system uses Savitzky-Golay filtering or moving-window detrending. The config indicates `detrending: savgol` and `detrending_window: 31`.

### Step 7: Normalization

Signals are normalised using median and interquartile range (IQR):

```python
med = np.median(features, axis=0, keepdims=True)
q75 = np.percentile(features, 75, axis=0, keepdims=True)
q25 = np.percentile(features, 25, axis=0, keepdims=True)
normalized = np.clip((features - med) / np.maximum(q75 - q25, 1e-6), -5, 5)
```

This robust normalization reduces influence of outliers and lighting changes.

### Step 8: Filtering

The pipeline applies bandpass filtering on candidate signals using a Butterworth filter. The default configuration is:

- low cutoff: `0.5 Hz` (30 BPM)
- high cutoff: `3.5 Hz` (210 BPM)
- order: `4`

### Step 9: FFT

The filtered signal is analyzed in the frequency domain using FFT to locate the dominant cardiac frequency.

### Step 10: BPM estimation

The heart rate estimate is derived from the dominant frequency:

```math
BPM = f_{peak} \times 60
```

### Step 11: Confidence estimation

Signal quality and FFT confidence are computed and fused with model confidence to create a final prediction confidence.

### Step 12: Temporal smoothing

The platform applies smoothing using an EMA and rolling median window to prevent physiologically implausible jumps.

---

## 7. SIGNAL PROCESSING

Signal processing is the mathematical backbone of VitalSense. It converts noisy ROI traces into analyzable pulse waveforms.

### 7.1 Detrending

Detrending removes low-frequency baseline wander.

The key formula for Savitzky-Golay smoothing is:

```math
y_{trend}(t) = \sum_{k=-m}^{m} c_k y(t+k)
```

The detrended signal is:

```math
x_{detrended}(t) = x(t) - y_{trend}(t)
```

### 7.2 Normalization

Normalized signal `x_n(t)` is:

```math
x_n(t) = \frac{x(t) - \text{median}(x)}{\text{IQR}(x)}
```

This supports illumination invariance and mitigates exposure drift.

### 7.3 Butterworth filtering

A Butterworth bandpass filter is defined by:

```math
H(s) = \frac{1}{\sqrt{1 + (\frac{s}{\omega_c})^{2n}}}
```

In discrete time, the normalized frequencies are:

```math
\omega_{low} = \frac{0.5}{fs/2}, \quad \omega_{high} = \frac{3.5}{fs/2}
```

The implementation uses SciPy's `butter` and `filtfilt`.

### 7.4 Bandpass filtering

Bandpass filtering removes

- slow drift below 0.5 Hz,
- high-frequency sensor noise above 3.5 Hz.

This isolates the physiological cardiac band.

### 7.5 Temporal smoothing

The platform uses exponential moving average (EMA) to smooth BPM:

```math
EMA_t = \alpha \cdot x_t + (1-\alpha) \cdot EMA_{t-1}
```

With `\alpha = 0.25` or similar.

### 7.6 Rolling median

The rolling median uses a short window to reject outliers while preserving trend.

```math
\tilde{x}_t = \text{median}(x_{t-k}, ..., x_{t}, ..., x_{t+k})
```

### 7.7 Hampel filtering

Although not explicit in all modules, Hampel filtering is a robust outlier removal technique:

```math
x_t' = \begin{cases}
\text{median} \pm n \cdot \sigma & \text{if } |x_t - \text{median}| > n \sigma \\
 x_t & \text{otherwise}
\end{cases}
```

### 7.8 Z-score normalization

Z-score normalization can be described as:

```math
z_t = \frac{x_t - \mu}{\sigma}
```

It is useful for detection of abnormal deviations.

### 7.9 Why each technique is used

- Detrending: remove drift from lighting and camera exposure.
- Normalization: make signals comparable across sessions.
- Butterworth filtering: isolate cardiac band and reduce aliasing.
- Smoothing: enforce physiological continuity.
- Rolling median / Hampel: reject spurious peaks and noise.
- Z-score: quantify deviation relative to the local distribution.

---

## 8. FFT ANALYSIS

Fast Fourier Transform is used for frequency-domain heart rate estimation.

### 8.1 Fast Fourier Transform

The FFT converts a time signal `x[n]` into frequency components `X[k]`:

```math
X[k] = \sum_{n=0}^{N-1} x[n] \cdot e^{-j 2 \pi k n / N}
```

### 8.2 Frequency-domain analysis

The system computes the magnitude spectrum and identifies dominant peaks within the physiological band.

### 8.3 Physiological frequency bands

The platform uses these physiological bands:

- Cardiac band: `0.5 Hz` to `3.5 Hz` (30–210 BPM)
- Respiratory band: `0.08 Hz` to `0.7 Hz` (5–42 breaths per minute)

### 8.4 Dominant frequency selection

The dominant frequency is selected as the frequency with the highest spectral magnitude in the cardiac band.

### 8.5 Why low frequencies are rejected

Low frequencies below `0.5 Hz` correspond to slow drift, movement, and illumination changes, not cardiac pulsations.

### 8.6 Temporal FFT continuity

The system tracks frequency peaks across subsequent windows and penalizes abrupt shifts. This encourages continuity in the estimated heart rate.

### 8.7 FFT peak tracking

The implementation compares the ML prediction with FFT output and computes differences:

```python
ml_fft_diff = abs(ml_bpm - fft_bpm)
```

If the difference exceeds configured thresholds, the prediction can be rejected.

### 8.8 Spectral confidence

Spectral confidence is derived from FFT peak sharpness and ratio of peak power to total power.

### 8.9 BPM conversion

The basic BPM conversion is:

```math
BPM = f_{peak} \times 60
```

This is the principal formula for frequency-domain heart rate estimation.

---

## 9. BPM ESTIMATION

BPM estimation in VitalSense is a hybrid of learning-based regression and spectral validation.

### 9.1 BPM extraction

The model predicts a raw BPM and the FFT provides an independent estimate.

### 9.2 Temporal stabilization

The model output is smoothed using an EMA and median window before being exposed.

### 9.3 Smoothing logic

Implementation example:

```python
self.ema_bpm = alpha * ml_bpm + (1 - alpha) * self.ema_bpm
```

Where `alpha` is typically `0.25`.

### 9.4 Physiological continuity

The system uses rules such as maximum acceptable BPM velocity and continuity thresholds. Heart rate is not allowed to jump more than a few BPM per window unless driven by strong evidence.

### 9.5 BPM inertia

This is implemented by combining current prediction with history:

```math
BPM_t = \alpha \cdot BPM_{raw,t} + (1-\alpha) \cdot BPM_{t-1}
```

This enforces physiological inertia.

### 9.6 Why BPM cannot jump rapidly physiologically

Heart rate changes are constrained by human physiology: maximum realistic change is on the order of 10–20 BPM per minute under normal conditions. Abrupt jumps usually indicate noise.

### 9.7 Confidence-weighted stabilization

The final BPM is weighted by confidence:

```math
BPM_{final} = w \cdot BPM_{smoothed} + (1-w) \cdot BPM_{previous}
```

Where `w` is derived from signal and spectral confidence.

### 9.8 Rolling median formulas

A 5-window rolling median is computed as:

```math
BPM_{median,t} = \text{median}(BPM_{t-2}, ..., BPM_t, ..., BPM_{t+2})
```

### 9.9 EMA formulas

```math
EMA_t = \alpha x_t + (1 - \alpha) EMA_{t-1}
```

This reduces noise while preserving trend.

---

## 10. HRV (HEART RATE VARIABILITY)

Heart rate variability is a measure of beat-to-beat interval variability and is a proxy for autonomic nervous system activity.

### 10.1 What HRV is

HRV quantifies the variation in time between successive heartbeats, typically using RR intervals.

### 10.2 Why HRV matters

Higher HRV generally indicates better autonomic flexibility and recovery capacity, while lower HRV can signal stress, fatigue, or poor cardiovascular resilience.

### 10.3 SDNN

Standard deviation of NN intervals (SDNN) is calculated as:

```math
SDNN = \sqrt{\frac{1}{N-1} \sum_{i=1}^{N} (IBI_i - \overline{IBI})^2 }
```

Where `IBI_i` are interbeat intervals.

### 10.4 RMSSD

Root mean square of successive differences:

```math
RMSSD = \sqrt{\frac{1}{N-1} \sum_{i=1}^{N-1} (IBI_{i+1} - IBI_i)^2 }
```

### 10.5 HRV estimation in VitalSense

Because this platform does not have explicit beat timing, HRV is approximated from sequential BPM samples:

```python
ibis = 60.0 / bpms
sdnn = np.std(ibis) * 1000.0  # ms
```

This is a coarse proxy and should be considered a derived wellness feature rather than a clinical HRV measurement.

### 10.6 Limitations of camera-based HRV

Camera-based HRV is limited by:

- temporal resolution (frame rate)
- lack of explicit beat timestamps
- noise and algorithmic smoothing

Therefore the system reports HRV as an estimate and uses it primarily as a relative stress input.

---

## 11. RESPIRATORY RATE ESTIMATION

Respiratory rate is derived from low-frequency modulations in the pulse signal.

### 11.1 Respiratory modulation

Respiration affects peripheral blood flow and pulse amplitude. These modulations can appear as low-frequency oscillations in rPPG.

### 11.2 Pulse amplitude modulation

During breathing, venous return and thoracic pressure oscillations alter pulse amplitude and baseline.

### 11.3 Low-frequency extraction

The system searches the FFT spectrum between `0.08` and `0.7 Hz` for respiratory peaks.

### 11.4 Respiratory rate formula

```math
RR = f_{resp} \times 60
```

Where `f_{resp}` is the strongest spectral peak within the respiratory band.

### 11.5 Limitations

This estimate is heuristic and best viewed as a trend indicator, not a clinical respiratory measure.

---

## 12. STRESS ESTIMATION

Stress estimation in VitalSense is a composite heuristic driven by HR and HRV.

### 12.1 HRV relationship

Low HRV is associated with stress, while higher HRV is associated with recovery.

### 12.2 Respiratory relationship

Respiratory rate and the shape of the pulse waveform influence perceived stress and autonomic balance.

### 12.3 BPM relationship

Sustained elevated BPM may indicate stress, exertion, or arousal.

### 12.4 Motion relationship

Motion increases signal noise and can mimic physiological activation. The system uses a signal quality heuristic to discount stress flags when motion is high.

### 12.5 Stress states

VitalSense classifies stress semantics into:

- Calm
- Relaxed
- Focused
- Elevated
- Fatigued
- Restless

### 12.6 Logic and thresholds

A simplified stress score is:

```python
hr_norm = np.clip((mean_bpm - 60.0) / 60.0, 0.0, 2.0)
hrv_norm = np.clip(hrv_ms / 100.0, 0.0, 2.0)
stress_score = np.clip(hr_norm * (1.0 - min(hrv_norm, 1.0)), 0.0, 1.0)
```

Where:

- `stress_score` near 0.0 implies calm,
- `stress_score` near 1.0 implies elevated stress.

In combination with signal quality, the platform maps this to qualitative states.

---

## 13. CONFIDENCE SYSTEM

Confidence is a weighted composite of quantitative quality measures.

### 13.1 Confidence scoring

The inference engine computes:

- signal quality from spectral structure,
- algorithmic quality from CHROM/POS/green fusion,
- FFT confidence from peak clarity.

### 13.2 ROI quality

ROI quality is measured using:

- sharpness,
- contrast,
- exposure consistency.

A representative quality weight is:

```python
weight = clip(0.45 * tanh(sharpness/120)
             + 0.35 * tanh(contrast/60)
             + 0.20 * exposure, 0.05, 1.0)
```

### 13.3 Illumination score

Illumination score estimates the stability of brightness within the ROI. It penalizes over/under-exposed inputs.

### 13.4 Motion score

Motion score derives from frame-to-frame ROI displacement and landmark jitter. Large motion lowers confidence.

### 13.5 FFT sharpness

FFT sharpness is defined by the ratio of peak power to total band power and the distinctness of the dominant spectral peak.

### 13.6 Temporal consistency

Confidence is lowered when current BPM differs strongly from the recent history and when spectral support is weak.

### 13.7 Why confidence changes

Confidence varies based on:

- lighting conditions,
- face detection stability,
- ROI quality,
- motion or occlusion,
- agreement between ML and FFT,
- the absolute magnitude of spectral peaks.

In practice, Confidence < 0.3 means the session is noisy and predictions are not reliable.

---

## 14. DATASETS

### 14.1 Why dataset selection matters

Dataset selection drives how well the model generalizes across:

- subject diversity,
- illumination conditions,
- motion artifacts,
- camera quality,
- physiological labels.

High-quality datasets ensure the model learns robust pulse features rather than dataset-specific artifacts.

### 14.2 UBFC-rPPG

**Source**: UBFC-rPPG public dataset.

**Structure**:

- `dataset/UBFC/subjectXX/`
- `vid.avi`
- `ground_truth.txt`

**Number of subjects**: typically 42+ subjects.

**Illumination conditions**: indoor, natural light, moderate variation.

**Motion conditions**: mild head motion and facial expression.

**Labels**: BPM, pulse waveform, timestamps.

**Strengths**: realistic face video, synchronized gold-standard heart rate.

**Weaknesses**: limited extreme motion and lighting coverage.

### 14.3 PURE Dataset

**Source**: PURE dataset for pulse estimation.

**Contents**: face videos with annotated pulse and respiration.

**Notes**: high-quality controlled recordings with varying head motion.

### 14.4 COHFACE

**Source**: COHFACE dataset.

**Contents**: front-facing face video and corresponding bio-signals.

**Notes**: includes illumination changes and moderate motion.

### 14.5 VIPL-HR

**Source**: VIPL-HR dataset.

**Contents**: smartphone video, diverse subjects, multiple lighting scenarios.

**Notes**: more aggressive motion and real-world variation.

### 14.6 MMSE-HR

**Source**: MMSE-HR dataset.

**Contents**: multiple-modality face video and heart rate labels.

**Notes**: good for testing generalization across sensors.

### 14.7 Dataset selection summary

VitalSense is built around UBFC-rPPG but the architecture is dataset-agnostic. Future training can incorporate COHFACE, VIPL-HR, PURE, and MMSE-HR for stronger robustness.

---

## 15. MACHINE LEARNING MODELS

### 15.1 Models used

VitalSense uses a hybrid model architecture with:

- 3D convolutional processing,
- transformer temporal encoding,
- bidirectional LSTM temporal aggregation.

### 15.2 Why chosen

- 3D CNNs capture spatiotemporal patterns in ROI video.
- Transformers model long-range dependencies across frames.
- LSTMs capture sequential pulse rhythm.

This hybrid architecture is appropriate for rPPG because the signal is both spatial (across ROI pixels) and temporal (across frames).

### 15.3 Inference flow

1. Extract 9-D region means over time.
2. Preprocess into normalized feature tensors.
3. Run the model to regresses BPM.
4. Validate against FFT and quality metrics.

### 15.4 Feature extraction

The model input is not raw RGB frames alone; it leverages ROI mean color dynamics and fused signal representations.

### 15.5 Physiological constraints

The output is constrained to a plausible heart rate range of `30–210 BPM`.

### 15.6 Lightweight ML vs deep learning

VitalSense uses deep learning minimally where it improves performance, but retains classical signal analysis for explainability and validation.

This hybrid approach avoids over-reliance on a black-box model and provides stronger resilience in production.

### 15.7 Regression and temporal modeling

The model is fundamentally a regression model, not a classification model. It returns a scalar BPM value.

Temporal modeling is achieved through the transformer and LSTM core, enabling the architecture to learn pulse rhythm over 300-frame windows.

---

## 16. DATABASE DESIGN

The backend uses SQLAlchemy to manage persistence. By default it uses SQLite, with Postgres support via `DATABASE_URL`.

### 16.1 Tables

The key tables are:

- `users`
- `patient_profiles`
- `sessions`
- `predictions`
- `chat_messages`
- `refresh_tokens`

### 16.2 Table relationships

- `users.user_id` -> `patient_profiles.user_id`
- `sessions.user_id` -> `users.user_id`
- `predictions.session_id` -> `sessions.session_id`
- `chat_messages.session_id` -> `sessions.session_id`

### 16.3 Schema details

#### `users`
- `id`, `user_id`, `email`, `name`, `password_hash`, `created_at`

#### `patient_profiles`
- user demographic data, medical history, lifestyle, resting BPM, stress level

#### `sessions`
- `session_id`, `user_id`, `start_time`, `end_time`
- `mean_bpm`, `min_bpm`, `max_bpm`, `std_bpm`
- `num_frames`, `status`, `session_phase`
- `metrics_json`, `ai_summary`, `affect_state`
- `session_quality`, `wellness_score`, `report_generated`

#### `predictions`
- `session_id`, `frame_index`, `bpm`
- `confidence`, `respiratory_rate`, `hrv_ms`
- `stress_score`, `signal_quality`, `health_score`, `ai_insight`
- `face_detected`, `timestamp`

#### `chat_messages`
- `user_id`, `session_id`, `role`, `content`, `created_at`

### 16.4 Persistence flow

Prediction persistence is gated by signal quality and confidence. Invalid frames are not written.

The session record is finalized when `/api/end-session` is called or when the session reaches the configured duration.

### 16.5 ER Diagram

```text
+------------+      +-------------------+      +----------------+
|   users    |1----*| patient_profiles  |      | refresh_tokens |
+------------+      +-------------------+      +----------------+
      |                    
      |1
      |
      *
+-------------+    1   +-------------+
|  sessions   |--------| predictions |
+-------------+        +-------------+
      |
      *
      |
      +-------+----------------+
              | chat_messages  |
              +----------------+
```

---

## 17. GEMINI AI INTEGRATION

### Why Gemini is used

Gemini/OpenAI is used exclusively for interpretation, narrative generation, and chatbot responses. It is not used to produce raw vital metrics.

### AI interpretation layer

The `GeminiService` wraps both Gemini and OpenAI. It uses environment-based provider resolution and fallback logic.

### Insights generation

Insights are generated from real session metrics. The service builds prompts that include a JSON context block and a strict system instruction.

### Chatbot

The chatbot uses `ChatbotService.answer()`.

- If Gemini/OpenAI is configured, it tries to generate an answer.
- If the LLM fails or is unavailable, a deterministic rule-based fallback answers common health questions.

### Summaries

`GeminiService.interpret_session()` produces a professional summary with sections for:

- session summary
- physiological findings
- signal quality notes
- recommendations

### Safety guarantee

Gemini is explicitly instructed:

- to only interpret provided metrics,
- to never invent BPM, HRV, respiratory rate, or other vitals,
- to report insufficient signal if data is missing,
- to avoid medical diagnosis language.

This makes the AI layer a controlled interpretation engine rather than a source of primary biometric values.

---

## 18. SESSION ENGINE

Sessions are designed to represent a complete monitoring window with persistence, analytics, and AI annotation.

### 18.1 5-minute session flow

The default session duration is `300 seconds`.

### 18.2 Stabilization phase

Early frames are used to fill the ROI buffer and build signal quality metrics. Predictions are not persisted until the system is sufficiently stable.

### 18.3 Monitoring phase

Once the window buffer is full, the system produces periodic predictions, computes metrics, and updates session history.

### 18.4 Final analysis phase

At session end, the backend computes aggregate metrics such as mean, min, max, standard deviation, and persistence metadata.

### 18.5 Session persistence

Session state is held in `SessionEngine`, which tracks live session timelines and writes to the database through `SessionService`.

### 18.6 Historical analytics

The system supports per-session retrieval and full user history queries.

### 18.7 Trend generation

Stored session summaries and prediction sequences can be plotted as trends on the frontend.

---

## 19. PDF REPORT SYSTEM

The report subsystem generates hospital-style PDF reports for completed sessions.

### 19.1 ReportLab

Report generation uses a Python PDF rendering library (likely ReportLab or equivalent) inside `ReportService`.

### 19.2 Chart rendering

Waveforms, heart rate trends, and score gauges are rendered into charts and embedded into PDF.

### 19.3 Waveform export

Metrics are serialized into JSON and plotted as time-series charts for inclusion in the report.

### 19.4 Report generation pipeline

1. Fetch session and patient data.
2. Load metrics and AI summary.
3. Compose report sections with headings, tables, and figures.
4. Render PDF bytes and return as downloadable content.

### 19.5 Hospital-style formatting

The reports are designed with:

- professional section headings,
- patient metadata,
- numeric summary tables,
- clinical-style narrative,
- embedded charts,
- export-ready PDF attachments.

---

## 20. FRONTEND ARCHITECTURE

The frontend is a React application in `frontend/`.

### 20.1 Routing

The UI is organized around the following pages:

- monitoring page
- analytics page
- insights chat page
- session history page
- report download page

### 20.2 Stores

State management uses Zustand. This handles:

- current session state,
- prediction streams,
- chat history,
- user profile and auth tokens.

### 20.3 Realtime rendering

The frontend renders time-series charts, numeric metrics, and session status in real-time.

### 20.4 Charting

Recharts is used for:

- line charts,
- area charts,
- bar charts,
- trend visualizations.

### 20.5 Websocket/API flow

While the repo uses REST for prediction ingestion, the frontend may poll or push frames to `/api/predict`. The live session endpoints provide session state.

### 20.6 State management

Zustand stores are are integrated with React components and services for:

- frame upload queues,
- backend response caching,
- chatbot history,
- session lifecycle.

### 20.7 Monitoring page

The monitoring page displays:

- current heart rate
- respiratory rate
- HRV estimate
- stress score
- confidence and signal quality
- session countdown

### 20.8 Analytics page

The analytics page visualizes:

- session history trends,
- BPM distributions,
- quality heatmaps,
- patient summaries.

### 20.9 Insights page

The insights page allows natural language questions to be answered by the AI/chat engine.

---

## 21. API DOCUMENTATION

This section documents the available endpoints.

### Base path

All APIs are prefixed with `/api`.

### `/api/predict`

- Method: `POST`
- Description: submit a camera frame and return physiological predictions.
- Request:
  - `file`: form file upload of image bytes
  - `session_id` (optional): string
  - `frame_index` (optional): int
  - `capture_ts_ms` (optional): float
- Response:
  - `heart_rate`
  - `respiratory_rate`
  - `hrv_ms`
  - `stress_score`
  - `signal_quality`
  - `confidence`
  - `face_detected`
  - `valid_prediction`
  - `buffer_fill`
  - `debug`
- Example payload:

```http
POST /api/predict
Content-Type: multipart/form-data

file=@frame.jpg&session_id=test_session&frame_index=42
```

### `/api/start-session`

- Method: `POST`
- Description: create a new monitoring session and return `session_id`.
- Request:
  - `user_id`: string
- Response:
  - `session_id`
  - `status`
  - `duration_seconds`
  - `duration_limit_sec`

### `/api/end-session`

- Method: `POST`
- Description: finalize a session and compute aggregate metrics.
- Request:
  - `session_id`: string
- Response:
  - `status`
  - session summary fields from `SessionService`

### `/api/history/{session_id}`

- Method: `GET`
- Description: retrieve session summary and number of predictions.
- Response:
  - `mean_bpm`, `min_bpm`, `max_bpm`, `std_bpm`
  - `num_frames`
  - `start_time`, `end_time`
  - `num_predictions`

### `/api/sessions/{session_id}/live`

- Method: `GET`
- Description: live session countdown and metrics preview.
- Response: live state with partial session metrics.

### `/api/sessions`

- Method: `GET`
- Description: list sessions for authenticated user.
- Query params: `skip`, `limit`
- Response: paginated session list.

### `/api/sessions/{session_id}`

- Method: `GET`
- Description: session details and full prediction history.
- Response: session record and predicted values.

### `/api/reports/{session_id}/pdf`

- Method: `GET`
- Description: download a generated PDF report for a completed session.
- Response: `application/pdf`

### `/api/chatbot/ask`

- Method: `POST`
- Description: ask a question about a session or data.
- Request:
  - `question`: string
  - `session_id` (optional): string
- Response:
  - `answer`
  - `sources`
  - `engine`

### `/api/chatbot/history`

- Method: `GET`
- Description: retrieve chat history for the current user.
- Response: message list.

### `/api/auth/login`

- Method: `POST`
- Description: authenticate and receive JWT tokens.
- Request:
  - `email`, `password`, `remember_me`
- Response:
  - `access_token`, `refresh_token`
  - `user_id`, `email`, `name`, `profile`

### `/api/auth/signup`

- Method: `POST`
- Description: create a user and health profile.
- Request: user credentials and optional health fields.
- Response: same as login.

### `/api/auth/refresh`

- Method: `POST`
- Description: refresh JWT tokens.
- Request:
  - `refresh_token`
- Response:
  - new token payload.

### `/api/auth/logout`

- Method: `POST`
- Description: revoke a refresh token.
- Request:
  - `refresh_token`
- Response:
  - success boolean.

### `/api/auth/me`

- Method: `GET`
- Description: retrieve authenticated user info.
- Response:
  - `user_id`, `email`, `name`, `profile`

### `/api/auth/health-profile`

- Method: `POST` / `GET`
- Description: update or retrieve patient health profile.
- Request: health profile fields.
- Response: updated profile data.

---

## 22. PERFORMANCE OPTIMIZATION

The project is optimized for low-latency inference and scalable backend throughput.

### 22.1 FPS optimization

- Use of OpenCV for fast image decoding.
- Face detection and ROI extraction are cached to reduce repeated computation.
- Prediction only occurs when the ROI buffer is full.

### 22.2 Adaptive capture

The frontend can throttle frame submission to match the inference window and avoid overwhelming the backend.

### 22.3 Frame dropping

Invalid frames or unsupported resolutions are rejected early.

### 22.4 Backend load reduction

- Use asynchronous FastAPI request handling.
- Only persist valid predictions.
- Keep model and signal processor instances singleton-like via `InferenceService.get_instance()`.

### 22.5 Temporal buffering

The system buffers 300 frames and steps every 30 frames, reducing redundant model evaluation and smoothing predictions.

### 22.6 Async processing

FastAPI endpoints are asynchronous where possible, and heavy processing is delegated to CPU-bound worker code.

---

## 23. SECURITY

### 23.1 JWT auth

Authentication uses JWT access tokens and refresh tokens managed by `AuthService`.

### 23.2 Password hashing

User passwords are stored as salted hashes.

### 23.3 Protected APIs

Routes such as session history and profile endpoints require a bearer token.

### 23.4 Database security

- Use environment variable `DATABASE_URL` to configure the production database.
- The repo defaults to SQLite for local development.

### 23.5 PHI considerations

While current dataset and system are research-oriented, any patient profile or session data is protected by authentication and should be treated as protected health information in production.

- minimize per-session logging of personal data,
- use HTTPS in deployment,
- enforce access control on endpoints.

---

## 24. LIMITATIONS

VitalSense is a powerful engineering prototype, but there are real limitations.

### 24.1 Illumination sensitivity

Performance degrades in low light, strong shadows, or abrupt lighting changes.

### 24.2 Motion sensitivity

Large head motion, rapid facial expression, or occlusion reduces signal quality.

### 24.3 Camera quality dependency

Low-resolution webcams and poor frame rates reduce accuracy.

### 24.4 Medical limitations

This system is not a medical diagnostic device. It provides wellness trends and monitoring support, not clinical diagnosis.

### 24.5 Non-diagnostic nature

The product should be used for informational monitoring only. Always recommend professional medical evaluation where appropriate.

---

## 25. FUTURE SCOPE

VitalSense is built with extensibility in mind.

### 25.1 SpO2 estimation

Add a pulse oximetry estimation layer using multi-channel optical absorption models.

### 25.2 Blood pressure estimation

Incorporate pulse transit time and machine learning to infer blood pressure trends.

### 25.3 Arrhythmia detection

Detect irregular rhythm events using beat timing and waveform morphology.

### 25.4 Emotion detection

Add affect detection from facial expressions and heart rate dynamics.

### 25.5 Telemedicine integration

Integrate with EHRs and telehealth platforms.

### 25.6 Wearable fusion

Fuse camera-based metrics with wearable sensor data for hybrid monitoring.

### 25.7 Edge AI deployment

Deploy inference models to mobile and edge devices for offline monitoring.

### 25.8 Mobile app

Build a mobile-native app for iOS/Android connectivity.

### 25.9 Cloud analytics

Add aggregated analytics, cohort analysis, and anomaly detection dashboards.

---

## 26. FINAL CONCLUSION

VitalSense is a scientific engineering platform that bridges non-contact optical monitoring with robust API architecture and AI-based interpretation.

It combines:

- real-time signal extraction,
- hybrid ML inference,
- physically grounded spectral validation,
- a session persistence engine,
- AI-powered explanation without hallucination,
- a dashboard-ready frontend architecture.

For teammates and future engineers, the platform represents a mature system design that is both research-informed and production-conscious.

It is not a finished medical device, but it is a strong foundation for remote healthcare monitoring, wellness analytics, and AI-assisted patient interaction.
