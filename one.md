# VitalSense rPPG AI Healthcare System — Complete Project Overview

## 1. Project Summary

This project is a full-stack remote photoplethysmography (rPPG) system designed to estimate heart rate and wellness metrics from video using AI. It combines dataset preprocessing, signal extraction, deep learning, real-time inference, backend APIs, and a frontend dashboard.

The overall goal is to provide a contactless health-monitoring pipeline that can process face video, extract physiological signals, make predictions, and expose those predictions through a REST API and React dashboard.

---

## 2. What is rPPG?

Remote photoplethysmography (rPPG) uses tiny color changes in facial skin captured by a camera to estimate cardiovascular signals. Because blood volume changes with each heartbeat, the reflected light intensity on the face also changes. These changes are most visible in the green color channel and can be extracted even in ordinary video.

### 2.1 Basic principle

- Light from a camera illuminates the face.
- Blood flow in skin subsurface dynamics modulates reflectance.
- The camera records small periodic changes in color intensity.
- Signal processing converts these changes into pulse frequency.

### 2.2 Why it matters

- Contactless measurement is safer and more convenient.
- Useful for wellness monitoring, stress detection, and remote health assessment.
- Can run on consumer webcams, making it accessible.

---

## 3. Dataset and Why It Was Chosen

### 3.1 UBFC-rPPG dataset

This project uses the UBFC-rPPG dataset, a well-known public benchmark for remote heart rate estimation. The dataset contains:

- Video recordings of human faces.
- Ground truth physiological data such as pulse signals and heart rate.
- Multiple subjects, lighting conditions, and facial motions.

### 3.2 Dataset structure

The repository stores the dataset under `dataset/UBFC/`. Typical data organization is:

- `subject01/`, `subject03/`, ...
- `vid.avi` or similar facial video files
- `ground_truth.txt` or equivalent files with pulse signal and BPM labels

### 3.3 Why UBFC?

- It is realistic and clinically oriented.
- It contains synchronized ground truth metrics.
- It is suitable for training and evaluating rPPG models.
- It supports subject-based splits, which help avoid leakage.

---

## 4. Preprocessing Pipeline

The preprocessing pipeline converts raw videos into machine learning-ready structured data.

### 4.1 Face detection and ROI extraction

The system likely uses MediaPipe or a similar face-landmark library to detect the face. It isolates regions of interest (ROIs) such as:

- forehead
- left cheek
- right cheek

These regions are less affected by facial motion and provide good blood-volume signals.

### 4.2 Frame sampling and window generation

Data is processed in temporal windows, typically 300 frames per sample, with overlap between windows. This gives stable input sequences for the model.

### 4.3 Signal extraction

For each ROI, the following signals are extracted:

- Green channel mean intensity
- CHROM (chrominance-based rPPG)
- POS (plane-orthogonal-to-skin)
- Additional fused or combined channels

### 4.4 Filtering and normalization

The extracted time series are filtered to isolate physiological frequencies:

- Bandpass filter, typically 0.5–3.5 Hz (30–210 BPM)
- Savitzky–Golay or detrending to remove slow drift
- Normalization to remove lighting changes

### 4.5 Output format

Processed data is saved into `processed/` as compressed numpy archives or structured files. Each sample usually includes:

- ROI image sequence array: `(T, H, W, C)`
- Extracted signals
- BPM labels from ground truth
- Session metadata and quality metrics

---

## 5. Signal Processing Methods

### 5.1 Green channel method

The simplest rPPG signal source is the average green intensity of ROI pixels.

- `green_signal(t) = mean(image[:,:,1])`
- Green is chosen because hemoglobin absorption peaks around the green band.

### 5.2 CHROM algorithm

CHROM uses chrominance to remove motion and illumination noise. A standard CHROM formula is:

- `X = 3R - 2G`
- `Y = 1.5R + G - 1.5B`
- Then normalize and combine these channels to generate a pulse signal.

The exact implementation may vary, but the principle is to encode skin color changes while rejecting artifacts.

### 5.3 POS algorithm

POS is a projection-based method that uses an orthogonal plane to skin-tone variations:

- Compute the normalized RGB signals: `R', G', B'`
- Project the skin-color variation onto an orthogonal plane
- Combine components into a robust pulse estimate

A common POS combination is:

- `S1 = X - Y * std(X)/std(Y)`
- `S2 = X + Y`

POS is designed to be robust in the presence of motion and lighting changes.

### 5.4 Filtering and spectral analysis

After signal extraction, the pipeline applies:

- Butterworth bandpass filter: preserves heart-rate frequencies
- Detrending to remove baseline wander
- FFT to estimate the frequency peak corresponding to pulse rate

### 5.5 Quality metrics

Signal quality is computed from metrics like:

- SNR of the estimated heart-rate peak
- Confidence of the FFT peak
- Consistency between different ROI channels

A quality score is used to decide whether a measurement is usable.

---

## 6. Deep Learning Model Architecture

The model is a hybrid spatiotemporal architecture that uses both convolution and sequential layers.

### 6.1 Input shape

The model is built for sequences of ROI video frames, typically:

- Input shape: `(300, 64, 64, 3)`

This means 300 frames of 64×64 RGB pixels.

### 6.2 Model components

1. `3D CNN` feature extractor
   - Extracts spatiotemporal features from frame sequences
   - Temporal convolution captures motion and color changes

2. `Transformer encoder blocks`
   - Self-attention learns long-range dependencies across time
   - Helps the model focus on periodic pulse-related patterns

3. `BiLSTM` layers
   - Bidirectional LSTM captures temporal sequence structure
   - Useful for heart-rate rhythm modeling

4. Dense regression layers
   - Fully connected layers reduce features to a single output
   - Final output is predicted BPM

### 6.3 Loss and optimization

The training pipeline uses regression loss:

- Mean Absolute Error (MAE)

It also uses:

- AdamW optimizer with weight decay
- Learning rate scheduling, possibly cosine annealing
- Early stopping to avoid overfitting

### 6.4 Regularization

To improve generalization, the architecture uses:

- BatchNorm / LayerNorm
- Dropout in dense layers
- L2 weight decay

---

## 7. Training Pipeline

Training is orchestrated by `train_model.py` and uses `src.training.Trainer`.

### 7.1 Configuration

Training settings are loaded from `src.config_loader` and include:

- `batch_size`: 32
- `epochs`: 150
- `learning_rate`: 0.001
- `weight_decay`: 0.0001
- `early_stopping_patience`: 15
- `use_mixed_precision`: true
- `data_augmentation`: true

### 7.2 Data loading

The trainer loads preprocessed samples from the `processed/` directory and builds subject-based splits:

- Training set
- Validation set
- Test set

This split ensures no subject appears in both train and test.

### 7.3 Training loop

The model training loop:

- builds the model
- loads training and validation samples
- performs forward/backward passes
- logs metrics and saves best weights
- evaluates final test performance

### 7.4 Outputs

Trained models and training history are saved under:

- `models/rppg_model.h5`
- `training_history.json`
- `graphs/` for metric plots
- `outputs/` for reports and evaluation summaries

---

## 8. Inference and Monitoring

The inference engine is implemented in `src.inference`.

### 8.1 Real-time webcam monitoring

`run_monitoring.py` loads the trained model and connects to a webcam:

- `model_path`: `models/rppg_model.h5`
- `camera_id`: 0
- `fps`: 30

The monitor reads camera frames, applies ROI extraction, runs inference, and displays realtime heart-rate output.

### 8.2 Offline inference mode

The same inference engine can also process prerecorded videos or extracted sequences for evaluation.

---

## 9. Backend Architecture

The backend is a FastAPI server contained in `backend/app`.

### 9.1 Main server

- `run_api.py` starts Uvicorn serving `backend.app.main:app`
- The API listens on port `8000`

### 9.2 Service layers

Key modules in `backend/app/services` include:

- `chatbot_service.py`: handles question-answering and fallback rules
- `gemini_service.py`: handles LLM integration with Gemini/OpenAI
- `insights_engine.py`: produces session insights and summaries
- `session_engine.py`: manages live session state
- `auth_service.py`: provides authentication/profile lookup

### 9.3 Database

- SQLite backend stored in `rppg_system.db`
- DB models under `backend/app/models`
- Session and chat history persistence with SQLAlchemy

### 9.4 API routes

Routes are registered under `backend/app/routes` and expose endpoints for:

- session management
- analytics and metrics
- `chatbot/ask` for question answering
- reports and health checks

---

## 10. Frontend Architecture

The React frontend lives under `frontend/` and supplies a dashboard for:

- real-time camera monitoring
- session analytics
- chat-based interpretation
- historical session comparison

The frontend likely uses:

- React components in `frontend/src/components`
- page routing under `frontend/src/pages`
- API service clients under `frontend/src/services`

---

## 11. System Architecture and Data Flow

### 11.1 High-level flow

1. `preprocess_dataset.py` converts raw UBFC videos into processed training data.
2. `train_model.py` trains the rPPG deep learning model on processed samples.
3. `run_api.py` launches the FastAPI backend for session management, insights, and chatbot.
4. `run_monitoring.py` runs the real-time webcam inference engine.
5. The React frontend queries the backend and visualizes results.

### 11.2 Data flow details

- Video frames are captured by the webcam.
- Face ROI extraction isolates the best signal regions.
- Signal processing extracts rPPG candidates.
- A neural model predicts BPM from the temporal video sequence.
- The backend stores session metrics and quality.
- The frontend displays results and allows chat-based interpretation.

---

## 12. Formulas and Computations

### 12.1 Heart rate from frequency domain

After filtering, the system uses FFT to find the dominant frequency.

- `X[f] = FFT(signal[t])`
- `f_peak = argmax(|X[f]|)` within 0.5–3.5 Hz
- `bpm = f_peak * 60`

### 12.2 Butterworth bandpass filter

A 4th-order Butterworth filter is commonly used with normalized frequencies:

- `y[n] = b0 x[n] + b1 x[n-1] + ... - a1 y[n-1] - ...`
- Passband: `0.5 Hz ≤ f ≤ 3.5 Hz`

### 12.3 CHROM / POS normalization

CHROM and POS normalize color channels to suppress illumination:

- `R' = R / (R+G+B)`
- `G' = G / (R+G+B)`
- `B' = B / (R+G+B)`

These normalized channels are then combined to highlight pulse-related variation.

### 12.4 Quality score

The system computes a confidence score from signal-to-noise characteristics, such as:

- ratio of the peak magnitude to the spectral average
- agreement between multiple ROI estimates
- consistency of estimated BPM across windows

A sample quality rule is:

- `quality_pct = round(signal_quality * 100)`
- `quality >= 0.8` → good
- `quality < 0.6` → unreliable

---

## 13. Why This Project Structure Works

### 13.1 Modularity

- Separate preprocessing, training, inference, backend, and frontend.
- Makes development easier and reduces coupling.

### 13.2 Reproducibility

- `requirements.txt` defines Python dependencies.
- `config_loader` centralizes parameters.
- `processed/` caches intermediate data.

### 13.3 Extensibility

- New models can be added in `src/models`
- New signal algorithms can be added in `src/signal_processing`
- API endpoints can be extended in `backend/app/routes`

---

## 14. Practical Usage

### 14.1 Full installation

```bash
cd c:\Users\praga\Desktop\final_vital
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### 14.2 Run preprocessing

```bash
python preprocess_dataset.py
```

### 14.3 Train the model

```bash
python train_model.py
```

### 14.4 Start backend

```bash
python run_api.py
```

### 14.5 Run monitoring

```bash
python run_monitoring.py
```

---

## 15. Recommended File Structure After Cleanup

```
final_vital/
├── backend/
├── dataset/
├── models/
├── outputs/
├── processed/
├── src/
├── frontend/
├── requirements.txt
├── README.md
├── one.md
└── run_api.py
```

This file explains the entire system in one place: the dataset, preprocessing, signal formulas, model architecture, training, backend design, and frontend purpose.
