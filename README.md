# Safe-Flow: Crowd Detection and Stampede Risk Assessment Using Fixed CCTV

An end-to-end computer vision pipeline for **crowd density estimation, individual & collective motion anomaly detection, short-term risk forecasting, and explainable risk alerting** from fixed-view CCTV footage.

> **Scope & Safety Disclaimer**
> - This system is designed exclusively for **fixed-view CCTV** cameras (UAV/drone footage is excluded).
> - It estimates crowd-risk indicators to support early human intervention and **does not guarantee stampede prediction or prevention**.
> - Perspective scaling (`W(v)`), anomaly triggers, and percentile alert thresholds are heuristic/data-driven approximations tuned for surveillance monitoring rather than certified life-safety instrumentation.

---

## Repository Contents

| Notebook | Purpose | Key Features |
| :--- | :--- | :--- |
| [`crowd-detection-and-stampede-prevention.ipynb`](./crowd-detection-and-stampede-prevention.ipynb) | Initial full research pipeline & interactive Kaggle UI | Fixed `3x3` zone grid (`Z1`–`Z9`), CSRNet V1/V2 training & evaluation, `YOLOv8n` + ByteTrack velocity anomaly detection (MAD threshold), Farneback optical flow metrics, C1–C4 verification, Persistence vs. Linear Trend forecasting, and interactive `ipywidgets` `run_cctv_analysis` UI exporting WebM video + CSV reports. |
| [`crowdrisk.ipynb`](./crowdrisk.ipynb) | Refined adaptive pipeline & benchmarked release | Adaptive grid partitioning (`1x1`, `2x2`, or `3x3`), Improved CSRNet (`WeightedRandomSampler` + horizontal flip) vs. No-Flip baseline, `YOLO26n` vs. `YOLO11n` benchmark, 4-rule sustained individual anomaly detection, multi-zone temporal forecasting, percentile-calibrated C4 alerts (`NORMAL` / `CAUTION` / `HIGH`), and optimized multi-segment UMN rendering with `COLORMAP_TURBO` density overlays. |

---

## System Architecture

The pipeline fuses **macroscopic crowd density estimation** with **microscopic pedestrian tracking and dense motion flow** across spatial zones:

1. **Macroscopic Density Estimation (CSRNet)**
   - **Architecture**: VGG-16 ImageNet-pretrained frontend (`features[:23]`) + 6-layer dilated convolution backend (`[512, 512, 512, 256, 128, 64]`, `dilation=2`) + `1x1` output convolution (`16,263,489` parameters, stride-8 density map output).
   - **Training Improvements**: Combats extreme crowd-count imbalance in `JHU-CROWD++` using a 5-bin `WeightedRandomSampler` (`<50`, `50–100`, `100–300`, `300–600`, `>600` counts; bin sizes `[656, 428, 660, 266, 262]`) and 50% random horizontal flipping with Adam + `ReduceLROnPlateau` + AMP.

2. **Microscopic Person Detection & Multi-Object Tracking**
   - **Detectors**: Ultralytics `YOLOv8n`, `YOLO11n`, and `YOLO26n`.
   - **Tracker**: `ByteTrack` (`bytetrack.yaml`) for persistent track IDs and per-person trajectory history.

3. **Dense Motion & Optical Flow Analysis**
   - **Algorithm**: Dense Farneback Optical Flow (`pyr_scale=0.5`, `levels=3`, `winsize=15`, `iterations=3`, `poly_n=5`, `poly_sigma=1.2`).
   - **Zone Grid**:
     - Fixed `3x3` (`Z1`–`Z9`) in `crowd-detection-and-stampede-prevention.ipynb`.
     - Adaptive grid in `crowdrisk.ipynb` calibrated once per video from the median detected person count (`1x1` for `<= 10` people, `2x2` for `11–30` people, `3x3` for `> 30` people).

---

## Core Contributions (C1–C4)

### C1 — Perspective-Aware Regional Crowd Density
Applies a heuristic vertical perspective weight across image height `H` to counteract camera foreshortening:

$$W(v) = 1 + \alpha \left(1 - \frac{v}{H}\right), \quad \alpha = 0.5$$

Computes regional weighted density and temporal density change $\Delta D_z(t)$ over `0.5s` windows (`FRAME_STEP`).

### C2 — Dual-Level Motion & Anomaly Detection
- **Macroscopic Optical Flow Indicators**:
  - **Mean Flow Magnitude** & **Flow Variation**
  - **Directional Entropy** (8-bin angular histogram)
  - **Counter-Flow Ratio** (opposing motion vs. dominant flow)
  - **Convergence / Compression** (negative flow divergence $-\left(\frac{\partial u}{\partial x} + \frac{\partial v}{\partial y}\right)$)
- **Microscopic Individual Anomaly Detection**:
  - Track velocities normalized by bounding-box height (`height-normalized velocity`).
  - *In `crowd-detection-and-stampede-prevention.ipynb`*: Adaptive robust threshold $\text{median} + 3 \times 1.4826 \times \text{MAD}$.
  - *In `crowdrisk.ipynb`*: 4-condition detector (sustained running `>= 0.065`, sudden acceleration, abrupt direction reversal `>= 140°`, and sudden stop) gated by `REQUIRED_ANOMALY_FRAMES = 2` consecutive frames, paired with collective top-95th-percentile persistent window screening.

### C3 — Short-Term Crowd-Risk Forecasting
- *In `crowd-detection-and-stampede-prevention.ipynb`*: Evaluates 1–5s horizon forecasting across 4,995 `CUHK Avenue 01` records (`Persistence`: MAE `0.0495`, RMSE `0.0643` vs. `Linear Trend`: MAE `0.0701`, RMSE `0.0943`).
- *In `crowdrisk.ipynb`*: Temporal 10-step lookback / 5-step horizon density prediction with non-negativity constraints across adaptive zones (`401` train / `101` test samples).

### C4 — Explainable Crowd-Risk Scoring & Alerts
- *In `crowd-detection-and-stampede-prevention.ipynb`*: Equal-weight min-max normalized composite risk score $R = 0.2(D + M + V + E + C)$ (`Low < 0.30`, `Moderate < 0.60`, `High >= 0.60`) with exact additive indicator decomposition (`0.0` max reconstruction error across `1,080` observations; mean risk `0.3111`).
- *In `crowdrisk.ipynb`*: Training-split percentile thresholds (`75th` / `90th` percentiles on `<= 414` training frames) assigning indicator severity levels $I(x) \in \{0, 1, 2\}$ and emitting `NORMAL`, `CAUTION`, or `HIGH` zone alerts with plain-text causal explanations.

---

## Datasets Used

| Dataset | Usage in Repo | Key Details Verified in Notebooks |
| :--- | :--- | :--- |
| **JHU-CROWD++** | CSRNet density training & validation | `2,272` train / `500` val / `1,600` test pairs; Gaussian density maps (`SIGMA = 4`, `RADIUS = 16`, stride-8). |
| **UMN Crowd Anomaly** | End-to-end anomaly & risk pipeline | `Crowd-Activity-All.avi` (`320x240`, `30.0 FPS`, `7,739` frames, `257.97s`); segmented multi-clip evaluation (`4,644` frames in final run). |
| **CUHK Avenue** | Detection, tracking & forecasting tests | `58` AVI videos (`01.avi`: `640x360`, `25 FPS`, `1,439` frames, `57.56s`). |
| **MOT20** | Dense pedestrian CSRNet generalization | `8` sequences (`MOT20-05`: `1654x1080`, `25 FPS`, `3,315` frames, `194.98` avg / `220` max people; `MOT20-03`: `130.42` avg). |
| **QMUL Mall / ShanghaiTech / PETS 2009** | Configured / dataset verification | QMUL Mall (`2,000` frames), ShanghaiTech, and PETS 2009 dataset checks in `crowdrisk.ipynb`. |

---

## Key Experimental Results (Tesla T4)

### 1. CSRNet Crowd Counting (`JHU-CROWD++` Validation & `MOT20-05`)
| Model / Variant | Notebook | Best Epoch | Val MAE | Val RMSE | Notes |
| :--- | :--- | :---: | :---: | :---: | :--- |
| CSRNet V1 (Baseline) | `crowd-detection-and-stampede-prevention` | 4 | `77.9828` | `250.8626` | Standard sampling |
| CSRNet V2 (`WeightedRandomSampler` + Flip) | `crowd-detection-and-stampede-prevention` | 10 | `68.4816` | — | Also evaluated on `111` sampled `MOT20-05` frames: MAE `71.2842`, RMSE `71.9209` |
| Controlled Baseline (`CSRNet_NoFlip_Best.pth`) | `crowdrisk` | 18 | `69.4278` | `257.7450` | `WeightedRandomSampler`, no horizontal flip |
| **Improved CSRNet (`CSRNet_Improved_Best.pth`)** | `crowdrisk` | 16 | **`67.0832`** (-3.38%) | **`240.0406`** (-6.87%) | `WeightedRandomSampler` + 50% horizontal flip |

### 2. Detection & Tracking Throughput
- **YOLO Fair Benchmark (`40` UMN frames, `batch=8`, `imgsz=640`, Tesla T4)**:
  - `YOLO26n`: **`79.65 FPS`** (`12.55 ms/frame`)
  - `YOLO11n`: `14.29 FPS` (`69.97 ms/frame`)
- **Avenue `01.avi` Runtime (`YOLOv8n` + ByteTrack, `300` frames, `imgsz=960`)**: **`78.69 FPS`** (`0.0127 s/frame`)
- **Full ByteTrack Preview (`crowdrisk.ipynb`, `300` frames)**: **`40.05 FPS`**, `37` unique tracked IDs

### 3. Zone Density Forecasting (`crowdrisk.ipynb` C3 Test Split — `101` samples)
Non-negative constrained MAE across the 4 adaptive zones (`Zone_1` to `Zone_4`):
- `Zone_1`: `2.3636` | `Zone_2`: `2.2393` | `Zone_3`: `1.6650` | `Zone_4`: `1.0047`

### 4. End-to-End UMN Risk Assessment Run (`crowdrisk.ipynb`)
- **Processed Video**: `4,644` frames across 4 UMN segments rendered at `30.00 FPS` (`11.62 MB` WebM output with thermal head markers and subtle `COLORMAP_TURBO` CSRNet density overlay)
- **Generated Risk Records**: `18,576` zone-window records (`7,033` `NORMAL`, `6,138` `CAUTION`, `5,405` `HIGH`)

---

## Interactive Analysis & Usage

Both notebooks were built and executed in **Kaggle** with GPU acceleration (`Tesla T4`):

1. Attach the required crowd datasets (`JHU-CROWD++`, `UMN`, `CUHK Avenue`, `MOT20`, etc.) in `/kaggle/input/`.
2. Run [`crowdrisk.ipynb`](./crowdrisk.ipynb) for the latest adaptive-grid pipeline, Improved CSRNet training/weights, `YOLO26n` benchmarking, and multi-segment UMN evaluation.
3. Alternatively, run [`crowd-detection-and-stampede-prevention.ipynb`](./crowd-detection-and-stampede-prevention.ipynb) to launch the interactive `ipywidgets` **CCTV Analysis UI** (`run_cctv_analysis`), supporting local uploads, Kaggle dataset selection, or direct video URLs, and exporting annotated WebM VP9/VP8 videos plus per-frame/per-zone CSV reports.
