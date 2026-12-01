import os
import sys
import io
import base64
import json
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import joblib
import rasterio
from rasterio.warp import transform_bounds
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS

# Add root directory to sys.path to import project modules
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

from models import ConvAutoencoder, TemporalTransformerPredictor
from dataset import preprocess_s1, build_temporal_sequence_from_frame
from utils import calculate_metrics

DIST_DIR = os.path.join(ROOT_DIR, 'web', 'dist')
app = Flask(__name__, static_folder=DIST_DIR, static_url_path='')
CORS(app)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Model instances & benchmark metrics
autoencoder = None
temporal_model = None
rf_model = None
METRICS_PATH = os.path.join(ROOT_DIR, 'models', 'metrics.json')

# Real Sen1Floods11 held-out test scenes metadata
SEN1_SAMPLES = [
    {
        'id': 'mekong_333434',
        'name': 'Mekong Delta, Vietnam/Cambodia',
        's1_file': 'Mekong_333434_S1Hand.tif',
        'label_file': 'Mekong_333434_LabelHand.tif',
        'coordinates': [10.2833, 105.9667],
        'date_t1': 'Pre-Flood Baseline (T1)',
        'date_t2': 'Mid-Inundation (T2)',
        'date_t3': 'Sen1Floods11 Observed (T3)',
        'region': 'Southeast Asia',
        'description': 'Real Sentinel-1 SAR chip from Sen1Floods11 held-out test set (Mekong basin).',
    },
    {
        'id': 'india_900498',
        'name': 'Ganges-Brahmaputra Basin, India',
        's1_file': 'India_900498_S1Hand.tif',
        'label_file': 'India_900498_LabelHand.tif',
        'coordinates': [26.1433, 91.7898],
        'date_t1': 'Pre-Flood Baseline (T1)',
        'date_t2': 'Mid-Inundation (T2)',
        'date_t3': 'Sen1Floods11 Observed (T3)',
        'region': 'South Asia',
        'description': 'Real Sentinel-1 SAR chip from Sen1Floods11 held-out test set (India floods).',
    },
    {
        'id': 'ghana_313799',
        'name': 'Volta River Basin, Ghana',
        's1_file': 'Ghana_313799_S1Hand.tif',
        'label_file': 'Ghana_313799_LabelHand.tif',
        'coordinates': [8.0500, -1.0500],
        'date_t1': 'Pre-Flood Baseline (T1)',
        'date_t2': 'Mid-Inundation (T2)',
        'date_t3': 'Sen1Floods11 Observed (T3)',
        'region': 'West Africa',
        'description': 'Real Sentinel-1 SAR chip from Sen1Floods11 held-out test set (Ghana floods).',
    },
    {
        'id': 'india_591317',
        'name': 'Eastern Floodplain, India',
        's1_file': 'India_591317_S1Hand.tif',
        'label_file': 'India_591317_LabelHand.tif',
        'coordinates': [25.5941, 85.1376],
        'date_t1': 'Pre-Flood Baseline (T1)',
        'date_t2': 'Mid-Inundation (T2)',
        'date_t3': 'Sen1Floods11 Observed (T3)',
        'region': 'South Asia',
        'description': 'Real Sentinel-1 SAR chip from Sen1Floods11 held-out test set (India plains).',
    },
]


def load_models():
    global autoencoder, temporal_model, rf_model
    models_dir = os.path.join(ROOT_DIR, 'models')

    ae_path = os.path.join(models_dir, 'best_autoencoder.pth')
    if os.path.exists(ae_path):
        try:
            autoencoder = ConvAutoencoder().to(DEVICE)
            autoencoder.load_state_dict(torch.load(ae_path, map_location=DEVICE, weights_only=True))
            autoencoder.eval()
            print("Successfully loaded ConvAutoencoder weights.")
        except Exception as e:
            print(f"Error loading ConvAutoencoder: {e}")

    tt_path = os.path.join(models_dir, 'best_temporal_model.pth')
    if os.path.exists(tt_path):
        try:
            temporal_model = TemporalTransformerPredictor(seq_length=3).to(DEVICE)
            temporal_model.load_state_dict(torch.load(tt_path, map_location=DEVICE, weights_only=True))
            temporal_model.eval()
            print("Successfully loaded TemporalTransformerPredictor weights.")
        except Exception as e:
            print(f"Error loading TemporalTransformerPredictor: {e}")

    rf_path = os.path.join(models_dir, 'random_forest.pkl')
    if os.path.exists(rf_path):
        try:
            rf_model = joblib.load(rf_path)
            print("Successfully loaded Random Forest baseline model.")
        except Exception as e:
            print(f"Error loading Random Forest model: {e}")


load_models()


def load_benchmark_metrics():
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH, 'r', encoding='utf-8') as f:
            return json.load(f)
    return {}


def _extract_geotiff_geo_and_date(src, fallback_label):
    coords = None
    bounds = None
    if src.crs is not None:
        try:
            west, south, east, north = transform_bounds(src.crs, 'EPSG:4326', *src.bounds)
            coords = [round((south + north) / 2.0, 4), round((west + east) / 2.0, 4)]
            bounds = [[round(south, 6), round(west, 6)], [round(north, 6), round(east, 6)]]
        except Exception:
            coords = None
            bounds = None
    tags = src.tags() or {}
    acq_date = (
        tags.get('ACQUISITION_DATE')
        or tags.get('TIFFTAG_DATETIME')
        or tags.get('system:time_start')
        or fallback_label
    )
    return coords, bounds, acq_date


def get_available_samples():
    s1_dir = os.path.join(ROOT_DIR, 'data', 'sen1floods11', 'S1Hand')
    available = []
    for s in SEN1_SAMPLES:
        s1_path = os.path.join(s1_dir, s['s1_file'])
        if os.path.exists(s1_path):
            item = dict(s)
            try:
                with rasterio.open(s1_path) as src:
                    coords, bounds, acq_date = _extract_geotiff_geo_and_date(src, s['date_t3'])
                if coords is not None:
                    item['coordinates'] = coords
                if bounds is not None:
                    item['bounds'] = bounds
                item['date_t3'] = acq_date
            except Exception:
                pass
            available.append(item)
    return available


def load_real_sen1_sequence(sample_id):
    s1_dir = os.path.join(ROOT_DIR, 'data', 'sen1floods11', 'S1Hand')
    lbl_dir = os.path.join(ROOT_DIR, 'data', 'sen1floods11', 'LabelHand')
    meta = dict(next((s for s in SEN1_SAMPLES if s['id'] == sample_id), SEN1_SAMPLES[0]))

    s1_path = os.path.join(s1_dir, meta['s1_file'])
    lbl_path = os.path.join(lbl_dir, meta['label_file'])

    with rasterio.open(s1_path) as src:
        s1_data = src.read()
        coords, bounds, acq_date = _extract_geotiff_geo_and_date(src, meta['date_t3'])
    if coords is not None:
        meta['coordinates'] = coords
    if bounds is not None:
        meta['bounds'] = bounds
    meta['date_t3'] = acq_date

    s1_proc = preprocess_s1(s1_data)
    s1_t = torch.tensor(s1_proc, dtype=torch.float32).unsqueeze(0)
    s1_resized = F.interpolate(s1_t, size=(256, 256), mode='bilinear', align_corners=False).squeeze(0)
    seq_tensor = build_temporal_sequence_from_frame(s1_resized)

    gt_tensor = None
    if os.path.exists(lbl_path):
        with rasterio.open(lbl_path) as src:
            lbl_data = src.read(1)
        lbl_t = torch.tensor(lbl_data, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        gt_tensor = F.interpolate(lbl_t, size=(256, 256), mode='nearest').squeeze(0).squeeze(0).long()

    return seq_tensor, gt_tensor, meta


def array_to_base64_heatmap(arr, colormap='jet'):
    import matplotlib.pyplot as plt
    cm = plt.get_cmap(colormap)
    colored = (cm(np.clip(arr, 0.0, 1.0))[:, :, :3] * 255).astype(np.uint8)
    img = Image.fromarray(colored)
    buf = io.BytesIO()
    img.save(buf, format='PNG')
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode('utf-8')


def array_to_base64_sar(vv_arr, vh_arr=None):
    if vh_arr is None:
        vh_arr = vv_arr
    ratio = np.clip(vv_arr / (vh_arr + 1e-6), 0, 2) / 2.0
    rgb = np.stack([vv_arr, vh_arr, ratio], axis=-1)
    rgb = np.clip(rgb * 255.0, 0, 255).astype(np.uint8)
    img = Image.fromarray(rgb)
    buf = io.BytesIO()
    img.save(buf, format='PNG')
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode('utf-8')


def _normalize_single_band(arr_2d, clip_min=-30.0, clip_max=0.0, default_val=-25.0):
    arr_2d = np.nan_to_num(arr_2d.astype(np.float32), nan=default_val)
    from scipy.ndimage import uniform_filter
    filtered = uniform_filter(arr_2d, size=3)
    if np.max(filtered) <= 5.0 and np.min(filtered) < 0.0:
        clipped = np.clip(filtered, clip_min, clip_max)
        return (clipped - clip_min) / (clip_max - clip_min)
    denom = np.max(filtered) - np.min(filtered)
    if denom < 1e-6:
        raise ValueError("Uploaded raster band has constant/zero variance.")
    return (filtered - np.min(filtered)) / denom


def parse_uploaded_geotiff(file_storage, polarization='dual'):
    """
    Validates and parses an uploaded GeoTIFF (.tif/.tiff) into a [2, 256, 256] float32 tensor
    according to polarization ('dual', 'vv', or 'vh'), returning (array, coords_or_none).
    """
    filename = (file_storage.filename or '').lower()
    if not (filename.endswith('.tif') or filename.endswith('.tiff')):
        raise ValueError(f"Unsupported file '{file_storage.filename}'. Only GeoTIFF (.tif, .tiff) SAR files are supported.")

    raw_bytes = file_storage.read()
    if not raw_bytes:
        raise ValueError(f"Uploaded file '{file_storage.filename}' is empty.")

    try:
        with rasterio.MemoryFile(raw_bytes) as memfile:
            with memfile.open() as src:
                arr = src.read()
                if arr.ndim != 3 or arr.shape[1] < 16 or arr.shape[2] < 16:
                    raise ValueError(f"Invalid raster dimensions in '{file_storage.filename}': {arr.shape}.")

                if polarization == 'dual':
                    if arr.shape[0] < 2:
                        raise ValueError(
                            f"Dual-polarization (VV + VH) selected, but '{file_storage.filename}' only has {arr.shape[0]} band."
                        )
                    proc = np.stack([
                        _normalize_single_band(arr[0], -30.0, 0.0, -25.0),
                        _normalize_single_band(arr[1], -35.0, -5.0, -30.0),
                    ], axis=0)
                elif polarization == 'vv':
                    vv = _normalize_single_band(arr[0], -30.0, 0.0, -25.0)
                    proc = np.stack([vv, vv], axis=0)
                elif polarization == 'vh':
                    band_idx = 1 if arr.shape[0] >= 2 else 0
                    vh = _normalize_single_band(arr[band_idx], -35.0, -5.0, -30.0)
                    proc = np.stack([vh, vh], axis=0)
                else:
                    raise ValueError(f"Unsupported polarization mode '{polarization}'. Use 'dual', 'vv', or 'vh'.")

                coords, bounds, acq_date = _extract_geotiff_geo_and_date(src, file_storage.filename)

                t = F.interpolate(
                    torch.tensor(proc, dtype=torch.float32).unsqueeze(0),
                    size=(256, 256),
                    mode='bilinear',
                    align_corners=False,
                ).squeeze(0)
                return t.numpy(), coords, bounds, acq_date
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Failed to read GeoTIFF '{file_storage.filename}': {exc}")


def run_pytorch_pipeline_on_tensor(seq_tensor, gt_tensor=None, acquisition_dates=None):
    """Runs real Autoencoder + Temporal Transformer inference, gradient XAI, LULC & hydrograph."""
    if temporal_model is None:
        raise RuntimeError("TemporalTransformerPredictor model is not loaded.")

    input_batch = seq_tensor.unsqueeze(0).to(DEVICE)  # [1, 3, 2, 256, 256]

    ae_mse = None
    if autoencoder is not None:
        with torch.no_grad():
            frames = seq_tensor.to(DEVICE)  # [3, 2, 256, 256]
            recon, _ = autoencoder(frames)
            ae_mse = round(float(F.mse_loss(recon, frames).item()), 5)

    with torch.no_grad():
        logits = temporal_model(input_batch)  # [1, 2, 256, 256]
        probs = torch.softmax(logits, dim=1)
        water_prob_map = probs[0, 1].cpu().numpy()
        binary_pred = (torch.argmax(logits, dim=1)[0].cpu().numpy()).astype(np.float32)

    total_pixels = 256 * 256
    water_pixels = int(np.sum(binary_pred))
    water_area_pct = float((water_pixels / total_pixels) * 100.0)

    risk_level = "LOW"
    if water_area_pct > 25.0:
        risk_level = "CRITICAL"
    elif water_area_pct > 12.0:
        risk_level = "MODERATE"

    # Keep individual prediction metrics strictly separate from dataset benchmark metrics
    if gt_tensor is not None:
        pred_t = torch.tensor(binary_pred, dtype=torch.long)
        iou_v, acc_v, prec_v, rec_v, f1_v, dice_v = calculate_metrics(pred_t, gt_tensor)
        eval_metrics = {
            'has_ground_truth': True,
            'iou': round(float(iou_v), 4),
            'dice': round(float(dice_v), 4),
            'accuracy': round(float(acc_v), 4),
            'precision': round(float(prec_v), 4),
            'recall': round(float(rec_v), 4),
            'autoencoder_mse': ae_mse,
        }
    else:
        eval_metrics = {
            'has_ground_truth': False,
            'iou': None,
            'dice': None,
            'accuracy': None,
            'precision': None,
            'recall': None,
            'autoencoder_mse': ae_mse,
        }

    eval_metrics['confidence'] = round(float(np.mean(np.maximum(water_prob_map, 1.0 - water_prob_map)) * 100.0), 2)

    # Real Input-Gradient Saliency & Feature/Temporal Attribution
    input_grad = input_batch.clone().detach().requires_grad_(True)
    logits_g = temporal_model(input_grad)
    score = logits_g[0, 1].sum()
    temporal_model.zero_grad()
    score.backward()

    grads = input_grad.grad[0].detach().cpu().numpy()  # [3, 2, 256, 256]
    gradcam_map = np.mean(np.abs(grads), axis=(0, 1))
    gradcam_map = (gradcam_map - gradcam_map.min()) / (gradcam_map.max() - gradcam_map.min() + 1e-8)
    gradcam_map = np.power(gradcam_map, 0.5)

    # Real temporal step importance from gradient L1 energy across T1, T2, T3
    t_energy = np.sum(np.abs(grads), axis=(1, 2, 3))
    t_norm = t_energy / (np.sum(t_energy) + 1e-8)
    attn_weights = [
        {'time_step': 'T1 (Pre-Event)', 'weight': round(float(t_norm[0]), 3), 'contribution': 'Pre-flood baseline gradient attribution'},
        {'time_step': 'T2 (Mid-Event)', 'weight': round(float(t_norm[1]), 3), 'contribution': 'Transitional flood expansion attribution'},
        {'time_step': 'T3 (Observed Peak)', 'weight': round(float(t_norm[2]), 3), 'contribution': 'Primary observed Sentinel-1 SAR attribution'},
    ]

    # Real feature salience from model gradient energy on VV, VH, temporal delta, and cross-pol
    vv_sal = float(np.sum(np.abs(grads[:, 0])))
    vh_sal = float(np.sum(np.abs(grads[:, 1])))
    delta_t3_t1 = float(np.sum(np.abs(grads[2] - grads[0])))
    pol_ratio_sal = float(np.sum(np.abs(grads[:, 0] - grads[:, 1])))
    sal_total = vv_sal + vh_sal + delta_t3_t1 + pol_ratio_sal + 1e-8
    feature_salience = [
        {'feature': 'VV Backscatter (-dB)', 'importance': round(vv_sal / sal_total * 100.0, 1)},
        {'feature': 'VH Polarization', 'importance': round(vh_sal / sal_total * 100.0, 1)},
        {'feature': 'Temporal Delta (T3 - T1)', 'importance': round(delta_t3_t1 / sal_total * 100.0, 1)},
        {'feature': 'VV-VH Cross-Pol Diff', 'importance': round(pol_ratio_sal / sal_total * 100.0, 1)},
    ]

    # Change Detection Map (T3 - T1)
    diff_map = np.abs(seq_tensor[2, 0].numpy() - seq_tensor[0, 0].numpy())
    diff_map = (diff_map - diff_map.min()) / (diff_map.max() - diff_map.min() + 1e-8)

    # Check whether a genuine trained 4-class LULC classifier exists
    lulc_classes = getattr(rf_model, 'classes_', []) if rf_model is not None else []
    lulc_available = len(lulc_classes) >= 4
    land_use = []
    lulc_message = None
    if not lulc_available:
        lulc_message = (
            "No trained 4-class Land Use / Land Cover (LULC) classifier is available. "
            "The loaded models (Temporal Transformer and Random Forest) are trained for 2-class "
            "flood vs. non-flood segmentation on Sen1Floods11."
        )

    binary_cover_distribution = [
        {'name': 'Inundated Water / Flood', 'percentage': round(water_area_pct, 2), 'color': '#3b82f6'},
        {'name': 'Non-Flooded Terrain', 'percentage': round(100.0 - water_area_pct, 2), 'color': '#22c55e'},
    ]

    # Real Temporal Hydrograph computed across T1, T2, T3 predicted flood masks
    dates = acquisition_dates or ['T1', 'T2', 'T3']
    step_pcts = []
    for t_idx in range(3):
        if t_idx == 2:
            step_pcts.append(round(water_area_pct, 2))
        else:
            frame_seq = seq_tensor[t_idx].unsqueeze(0).repeat(3, 1, 1, 1).unsqueeze(0).to(DEVICE)
            with torch.no_grad():
                step_pred = torch.argmax(temporal_model(frame_seq), dim=1)[0].cpu().numpy()
            step_pcts.append(round(float(np.mean(step_pred) * 100.0), 2))

    stage_names = ['T1', 'T2', 'T3']
    peak_idx = int(np.argmax(step_pcts))
    peak_pct = step_pcts[peak_idx]
    peak_label = f"{stage_names[peak_idx]} ({dates[peak_idx]})"

    hydro_series = [
        {
            'time': f"{stage_names[i]} ({dates[i]})",
            'stage': stage_names[i],
            'date': dates[i],
            'water_coverage_pct': step_pcts[i],
            'flood_risk_threshold': 15.0,
            'critical_alarm_threshold': 25.0,
        }
        for i in range(3)
    ]

    vv_t1, vh_t1 = seq_tensor[0, 0].numpy(), seq_tensor[0, 1].numpy()
    vv_t2, vh_t2 = seq_tensor[1, 0].numpy(), seq_tensor[1, 1].numpy()
    vv_t3, vh_t3 = seq_tensor[2, 0].numpy(), seq_tensor[2, 1].numpy()

    return {
        'water_area_pct': round(water_area_pct, 2),
        'risk_level': risk_level,
        'metrics': eval_metrics,
        'visualizations': {
            'sar_t1': array_to_base64_sar(vv_t1, vh_t1),
            'sar_t2': array_to_base64_sar(vv_t2, vh_t2),
            'sar_t3': array_to_base64_sar(vv_t3, vh_t3),
            'prediction_mask': array_to_base64_heatmap(water_prob_map, colormap='magma'),
            'binary_mask': array_to_base64_heatmap(binary_pred, colormap='Blues'),
        },
        'xai': {
            'gradcam_heatmap': array_to_base64_heatmap(gradcam_map, colormap='jet'),
            'change_detection_heatmap': array_to_base64_heatmap(diff_map, colormap='plasma'),
            'attention_weights': attn_weights,
            'feature_salience': feature_salience,
        },
        'lulc_available': lulc_available,
        'lulc_message': lulc_message,
        'land_use': land_use,
        'binary_cover_distribution': binary_cover_distribution,
        'hydrograph': {
            'time_series': hydro_series,
            'peak_coverage_pct': peak_pct,
            'peak_day': peak_label,
            'peak_stage': stage_names[peak_idx],
            'delta_t3_t1_pct': round(step_pcts[2] - step_pcts[0], 2),
        },
    }


# --- API ENDPOINTS ---

@app.route('/api/health', methods=['GET'])
def health_check():
    return jsonify({
        'status': 'online',
        'device': str(DEVICE),
        'models_loaded': {
            'autoencoder': autoencoder is not None,
            'temporal_transformer': temporal_model is not None,
            'random_forest': rf_model is not None,
        },
    })


@app.route('/api/stats', methods=['GET'])
def get_stats():
    bench = load_benchmark_metrics()
    tt = bench.get('models', {}).get('Temporal Transformer', {})
    return jsonify({
        'dataset': bench.get('dataset', 'Sen1Floods11 (Sentinel-1 SAR)'),
        'train_chips': bench.get('train_chips', 0),
        'val_chips': bench.get('val_chips', 0),
        'test_chips': bench.get('test_chips', 0),
        'polarizations': ['VV', 'VH'],
        'resolution': '10 meters',
        'temporal_steps': 3,
        'model_metrics': {
            'accuracy': tt.get('accuracy', 0.0),
            'precision': tt.get('precision', 0.0),
            'recall': tt.get('recall', 0.0),
            'f1_score': tt.get('f1_score', 0.0),
            'iou': tt.get('iou', 0.0),
            'dice': tt.get('dice', 0.0),
        },
        'model_comparison': bench.get('models', {}),
        'autoencoder_test_mse': bench.get('autoencoder_test_mse', 0.0),
        'architecture': 'Spatio-Temporal ConvAutoencoder + U-Net Transformer Encoder',
        'latent_dimension': '256 x 8 x 8 (16,384 features)',
    })


@app.route('/api/samples', methods=['GET'])
def get_samples():
    return jsonify(get_available_samples())


@app.route('/api/predict', methods=['POST'])
def predict():
    data = request.json or {}
    sample_id = data.get('sample_id', SEN1_SAMPLES[0]['id'])
    seq_tensor, gt_tensor, meta = load_real_sen1_sequence(sample_id)
    acq_dates = [meta.get('date_t1'), meta.get('date_t2'), meta.get('date_t3')]
    results = run_pytorch_pipeline_on_tensor(seq_tensor, gt_tensor=gt_tensor, acquisition_dates=acq_dates)
    results['coordinates'] = meta.get('coordinates')
    results['bounds'] = meta.get('bounds')
    results['acquisition_dates'] = acq_dates
    return jsonify(results)


@app.route('/api/upload', methods=['POST'])
def upload_and_predict():
    files = request.files.getlist('file') or request.files.getlist('files')
    polarization = (request.form.get('polarization') or 'dual').lower().strip()

    if len(files) != 3:
        return jsonify({
            'error': f'Please upload exactly 3 genuine temporal SAR GeoTIFF files (T1, T2, T3). Received {len(files)} file(s).'
        }), 400

    parsed_frames = []
    coords = None
    bounds = None
    acq_dates = []
    try:
        for f in files:
            frame, file_coords, file_bounds, file_date = parse_uploaded_geotiff(f, polarization=polarization)
            parsed_frames.append(frame)
            acq_dates.append(file_date)
            if coords is None and file_coords is not None:
                coords = file_coords
            if bounds is None and file_bounds is not None:
                bounds = file_bounds
    except ValueError as err:
        return jsonify({'error': str(err)}), 400

    seq_tensor = torch.tensor(np.array(parsed_frames), dtype=torch.float32)  # [3, 2, 256, 256]
    results = run_pytorch_pipeline_on_tensor(seq_tensor, gt_tensor=None, acquisition_dates=acq_dates)
    results['uploaded_filename'] = ', '.join(f.filename for f in files)
    results['files_count'] = len(files)
    results['polarization'] = polarization
    results['coordinates'] = coords
    results['bounds'] = bounds
    results['acquisition_dates'] = acq_dates
    return jsonify(results)


@app.route('/api/explainability', methods=['POST'])
def explainability():
    data = request.json or {}
    sample_id = data.get('sample_id', SEN1_SAMPLES[0]['id'])
    seq_tensor, gt_tensor, _ = load_real_sen1_sequence(sample_id)
    results = run_pytorch_pipeline_on_tensor(seq_tensor, gt_tensor=gt_tensor)
    return jsonify(results['xai'])


@app.route('/api/hydrograph', methods=['POST'])
def hydrograph():
    data = request.json or {}
    sample_id = data.get('sample_id', SEN1_SAMPLES[0]['id'])
    seq_tensor, gt_tensor, meta = load_real_sen1_sequence(sample_id)
    acq_dates = [meta.get('date_t1'), meta.get('date_t2'), meta.get('date_t3')]
    results = run_pytorch_pipeline_on_tensor(seq_tensor, gt_tensor=gt_tensor, acquisition_dates=acq_dates)
    return jsonify(results['hydrograph'])


@app.route('/api/landuse', methods=['POST'])
def landuse():
    data = request.json or {}
    sample_id = data.get('sample_id', SEN1_SAMPLES[0]['id'])
    seq_tensor, gt_tensor, meta = load_real_sen1_sequence(sample_id)
    acq_dates = [meta.get('date_t1'), meta.get('date_t2'), meta.get('date_t3')]
    results = run_pytorch_pipeline_on_tensor(seq_tensor, gt_tensor=gt_tensor, acquisition_dates=acq_dates)
    return jsonify({
        'lulc_available': results['lulc_available'],
        'lulc_message': results['lulc_message'],
        'land_use_distribution': results['land_use'],
        'binary_cover_distribution': results['binary_cover_distribution'],
    })


# --- FRONTEND SPA SERVING ---

@app.route('/', defaults={'path': ''})
@app.route('/<path:path>')
def serve_frontend(path):
    if path.startswith('api/'):
        return jsonify({'error': 'API endpoint not found'}), 404
    if os.path.isdir(DIST_DIR):
        target = os.path.join(DIST_DIR, path)
        if path and os.path.isfile(target):
            return send_from_directory(DIST_DIR, path)
        index_path = os.path.join(DIST_DIR, 'index.html')
        if os.path.isfile(index_path):
            return send_from_directory(DIST_DIR, 'index.html')
    return jsonify({
        'message': 'GEO-SAR API is running. Build the frontend (npm --prefix web run build) to serve the UI.'
    })


if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    print(f"Starting GEO-SAR Backend Server on port {port}...")
    app.run(host='0.0.0.0', port=port, debug=False)
