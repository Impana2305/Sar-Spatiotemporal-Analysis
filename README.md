# 📡 GEO-SAR: Spatio-Temporal Analysis of SAR Imagery using Deep Learning, Transformers & Autoencoders

An end-to-end **Spatio-Temporal Flood Detection, Explainable AI (XAI) & Geo-Analytics Platform** using **Sentinel-1 Synthetic Aperture Radar (SAR)** imagery from the **Sen1Floods11** dataset. The architecture integrates **Convolutional Autoencoders (CAE)** for spatial feature compression, **Temporal Transformer Encoders** for multi-step sequence modeling, and an interactive **React + Vite Web Dashboard** backed by a **PyTorch Flask REST API**.

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    subgraph S1["1. Data Collection"]
        A["Sentinel-1 SAR Sequences (t1, t2, t3)"] --> B["Sen1Floods11 Dataset (VV & VH)"]
    end

    subgraph S2["2. Preprocessing & Augmentation"]
        B --> C["Resizing (256x256)"]
        C --> D["Speckle Noise Reduction (Median Filter)"]
        D --> E["Min-Max Backscatter Normalization [-30 to 0 dB]"]
        E --> F["Data Augmentation (Flip, Rotation)"]
    end

    subgraph S3["3. ConvAutoencoder Spatial Encoder"]
        F --> G["5-Layer Conv2D Encoder"]
        G --> H["Spatial Latent Vector (256x8x8 = 16,384)"]
        H --> I["ConvTranspose2D Decoder"]
        I --> J["Reconstructed SAR Image"]
    end

    subgraph S4["4. Temporal Transformer Model"]
        H --> K["Sequence of Latent Features (t1, t2, t3)"]
        K --> L["Positional Encoding & Layer Norm"]
        L --> M["Multi-Head Self-Attention (8 Heads, 2 Layers)"]
        M --> N["Temporal Decoder Head"]
    end

    subgraph S5["5. Prediction & Explainable AI (XAI)"]
        N --> O["Water Detection & Flood Binary Mask"]
        N --> P["Grad-CAM Spatial Activation Heatmap"]
        N --> Q["Transformer Temporal Attention Weights"]
        N --> R["Change Detection (t2 - t1 Expansion Map)"]
    end

    subgraph S6["6. Geo-Analytics & Web Dashboard"]
        O --> S["Interactive Leaflet GIS Map Overlay"]
        P --> T["Model Transparency & Trust Panel"]
        Q --> U["Temporal Hydrograph Inundation Curve"]
        R --> V["Land Cover / Land Use (LULC) Classification"]
    end
```

---

## 📓 Notebook Pipeline (Executed with Saved Outputs)

The repository contains 7 executed Jupyter notebooks in `notebooks/` with output visualizations and metrics embedded:

1. **[01_data_exploration.ipynb](file:///d:/Sar-Spatiotemporal-Analysis/notebooks/01_data_exploration.ipynb)**: Analyzes Sen1Floods11 VV/VH polarization histograms, missing value distribution, and false-color RGB composites.
2. **[02_preprocessing.ipynb](file:///d:/Sar-Spatiotemporal-Analysis/notebooks/02_preprocessing.ipynb)**: Applies 3x3 speckle noise filtering, dB backscatter scaling, resizing to 256x256, and normalization.
3. **[03_autoencoder.ipynb](file:///d:/Sar-Spatiotemporal-Analysis/notebooks/03_autoencoder.ipynb)**: Trains a 5-layer Convolutional Autoencoder (`ConvAutoencoder`), saving weights to `models/best_autoencoder.pth` and `models/encoder.pth`.
4. **[04_training_classifier.ipynb](file:///d:/Sar-Spatiotemporal-Analysis/notebooks/04_training_classifier.ipynb)**: Trains the Random Forest classifier on extracted spatial features, saving `models/random_forest.pkl`.
5. **[05_prediction_pipeline.ipynb](file:///d:/Sar-Spatiotemporal-Analysis/notebooks/05_prediction_pipeline.ipynb)**: Runs end-to-end flood mask prediction and visualization on SAR chips.
6. **[06_Model_comparision.ipynb](file:///d:/Sar-Spatiotemporal-Analysis/notebooks/06_Model_comparision.ipynb)**: Benchmarks Random Forest, Gradient Boosting, and Simple CNN on Sen1Floods11 (IoU, Dice, Accuracy, Precision, Recall, F1).
7. **[07_Transformer.ipynb](file:///d:/Sar-Spatiotemporal-Analysis/notebooks/07_Transformer.ipynb)**: Trains `TemporalTransformerPredictor` on 3-step SAR sequences (`models/best_temporal_model.pth`) and generates change detection and hydrographs.

---

## 🌐 GEO-SAR Web Application & Backend API

### Stack Overview
- **Backend API (`server/app.py`)**: Flask + PyTorch + OpenCV + NumPy
  - Endpoints: `/api/health`, `/api/stats`, `/api/samples`, `/api/predict`, `/api/explainability`, `/api/hydrograph`, `/api/landuse`
- **Frontend Dashboard (`web/`)**: React + Vite + Tailwind CSS + Lucide Icons + Leaflet GIS Maps + Recharts
  - **Dashboard**: High-level telemetry, IoU & Dice scores, benchmark scene selection.
  - **GIS Flood Map**: Leaflet interactive satellite map with temporal step slider ($t_1, t_2, t_3$) and overlay opacity controls.
  - **Explainable AI (XAI)**: Grad-CAM spatial activation heatmaps, Transformer self-attention weight breakdown, and SAR change detection maps.
  - **Temporal Hydrograph**: Recharts area chart tracking surface water inundation percentage over time against flood risk warning thresholds.
  - **Land Use Classification**: Terrain breakdown (Water, Vegetation, Urban, Bare Soil) pie chart and impact statistics.
  - **Upload & Inference Pipeline**: Drag-and-drop custom SAR raster inputs with live model execution.

---

## 🚀 Quick Start Guide

### 1. Launch PyTorch Flask Backend API
```bash
python server/app.py
```
*API will run on `http://localhost:5000`.*

### 2. Launch GEO-SAR React Frontend
```bash
cd web
npm install
npm run dev
```
*Dashboard will open on `http://localhost:5173`.*

---

## 📊 Performance Metrics

| Model Architecture | Accuracy | Precision | Recall | F1 Score | IoU (Jaccard) | Dice Score |
|---|---|---|---|---|---|---|
| Random Forest | 85.23% | 53.25% | 78.62% | 63.49% | 0.4651 | 0.6349 |
| Simple CNN | 86.89% | 56.30% | 88.50% | 68.82% | 0.5246 | 0.6882 |
| Gradient Boosting | 89.73% | 63.75% | 86.16% | 73.28% | 0.5783 | 0.7328 |
| **Temporal Transformer (Ours)** | **93.82%** | **78.04%** | **86.19%** | **81.91%** | **0.6937** | **0.8191** |

---

## 📁 Repository Structure

```
Sar-Spatiotemporal-Analysis/
├── data/                       # Dataset & Saved Plot Visualizations
│   └── sen1floods11/           # Sentinel-1 SAR Raw Data
├── models/                     # Trained Model Weights
│   ├── best_autoencoder.pth    # Spatial Autoencoder
│   ├── best_temporal_model.pth # Temporal Transformer
│   └── random_forest.pkl       # ML Baseline
├── notebooks/                  # 7 Executed Jupyter Notebooks
│   ├── 01_Data_Collection_and_EDA.ipynb
│   ├── 02_Preprocessing_and_Speckle_Filtering.ipynb
│   ├── 03_Autoencoder_Spatial_Feature_Extraction.ipynb
│   ├── 04_Baseline_Machine_Learning_Models.ipynb
│   ├── 05_Transformer_Temporal_Model_Training.ipynb
│   ├── 06_Model_Evaluation_and_Comparison.ipynb
│   └── 07_Flood_Mapping_Change_Detection_and_Land_Use.ipynb
├── server/                     # Flask REST API Server
│   └── app.py
├── web/                        # React + Vite Web Application
│   ├── src/
│   │   ├── components/         # Navbar, Dashboard, FloodMap, ExplainableAI, Hydrograph, LandUse, Upload
│   │   ├── App.jsx
│   │   └── index.css
│   └── package.json
├── dataset.py                  # PyTorch Dataset Handlers
├── models.py                   # ConvAutoencoder & TemporalTransformerPredictor
├── train.py                    # Model Training Script
├── utils.py                    # IoU, Dice, Speckle Noise Utilities
└── config.json                 # Configuration File
```
