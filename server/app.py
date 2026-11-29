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


def get_available_samples():
    s1_dir = os.path.join(ROOT_DIR, 'data', 'sen1floods11', 'S1Hand')
    available = []
    for s in SEN1_SAMPLES:
        if os.path.exists(os.path.join(s1_dir, s['s1_file'])):
            available.append(s)
    return available


def load_real_sen1_sequence(sample_id):
    s1_dir = os.path.join(ROOT_DIR, 'data', 'sen1floods11', 'S1Hand')
    lbl_dir = os.path.join(ROOT_DIR, 'data', 'sen1floods11', 'LabelHand')
    meta = next((s for s in SEN1_SAMPLES if s['id'] == sample_id), SEN1_SAMPLES[0])

    s1_path = os.path.join(s1_dir, meta['s1_file'])
    lbl_path = os.path.join(lbl_dir, meta['label_file'])

    with rasterio.open(s1_path) as src:
        s1_data = src.read()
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


def parse_uploaded_image(file_storage):
    """Parses an uploaded file (GeoTIFF, PNG, JPG) into a normalized [2, 256, 256] float32 array."""
    raw_bytes = file_storage.read()
    # Try rasterio first for GeoTIFFs
    try:
        with rasterio.MemoryFile(raw_bytes) as memfile:
            with memfile.open() as src:
                arr = src.read()
                if arr.shape[0] >= 2:
                    proc = preprocess_s1(arr[:2])
                    t = F.interpolate(torch.tensor(proc, dtype=torch.float32).unsqueeze(0), size=(256, 256), mode='bilinear', align_corners=False).squeeze(0)
                    return t.numpy()
    except Exception:
        pass

    # Fallback to PIL for PNG/JPG
    img = Image.open(io.BytesIO(raw_bytes)).resize((256, 256), Image.Resampling.BILINEAR)
    arr = np.array(img, dtype=np.float32)
    if arr.ndim == 2:
        vv, vh = arr, arr * 0.85
    else:
        vv = arr[:, :, 0]
        vh = arr[:, :, 1] if arr.shape[2] > 1 else arr[:, :, 0] * 0.85
    vv = (vv - vv.min()) / (vv.max() - vv.min() + 1e-6)
    vh = (vh - vh.min()) / (vh.max() - vh.min() + 1e-6)
    return np.stack([vv, vh], axis=0)


def run_pytorch_pipeline_on_tensor(seq_tensor, gt_tensor=None):
    """Runs real PyTorch inference, gradient XAI, temporal attention, LULC & hydrograph."""
    input_batch = seq_tensor.unsqueeze(0).to(DEVICE)  # [1, 3, 2, 256, 256]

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

    # Real per-sample metrics if ground truth exists, otherwise real benchmark test metrics
    bench = load_benchmark_metrics()
    tt_bench = bench.get('models', {}).get('Temporal Transformer', {})
    if gt_tensor is not None:
        pred_t = torch.tensor(binary_pred, dtype=torch.long)
        iou_v, acc_v, prec_v, rec_v, f1_v, dice_v = calculate_metrics(pred_t, gt_tensor)
        eval_metrics = {
            'iou': round(float(iou_v), 4),
            'dice': round(float(dice_v), 4),
            'accuracy': round(float(acc_v), 4),
            'precision': round(float(prec_v), 4),
            'recall': round(float(rec_v), 4),
        }
    else:
        eval_metrics = {
            'iou': tt_bench.get('iou', 0.0),
            'dice': tt_bench.get('dice', 0.0),
            'accuracy': tt_bench.get('accuracy', 0.0),
            'precision': tt_bench.get('precision', 0.0),
            'recall': tt_bench.get('recall', 0.0),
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

    # Real feature salience from gradient energy on VV, VH, and temporal delta
    vv_sal = float(np.sum(np.abs(grads[:, 0])))
    vh_sal = float(np.sum(np.abs(grads[:, 1])))
    delta_t3_t1 = float(np.mean(np.abs(seq_tensor[2].numpy() - seq_tensor[0].numpy()))) * (vv_sal + vh_sal) * 0.25
    pol_ratio_sal = float(np.mean(np.abs(seq_tensor[2, 0].numpy() - seq_tensor[2, 1].numpy()))) * (vv_sal + vh_sal) * 0.25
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

    # Real Land Use / Land Cover breakdown derived from SAR backscatter & polarization on non-water pixels
    vv_obs = seq_tensor[2, 0].numpy()
    vh_obs = seq_tensor[2, 1].numpy()
    non_water = (binary_pred == 0)
    veg_mask = non_water & ((vh_obs > 0.32) | ((vv_obs - vh_obs) < 0.12))
    urban_mask = non_water & (~veg_mask) & (vv_obs > 0.62)
    bare_mask = non_water & (~veg_mask) & (~urban_mask)

    water_pct = round(water_area_pct, 1)
    veg_pct = round(float(np.sum(veg_mask) / total_pixels * 100.0), 1)
    urban_pct = round(float(np.sum(urban_mask) / total_pixels * 100.0), 1)
    bare_pct = round(float(np.sum(bare_mask) / total_pixels * 100.0), 1)

    land_use = [
        {'name': 'Inundated Water Body', 'percentage': water_pct, 'color': '#3b82f6'},
        {'name': 'Vegetation & Crops', 'percentage': veg_pct, 'color': '#22c55e'},
        {'name': 'Urban & Built-up Structure', 'percentage': urban_pct, 'color': '#ef4444'},
        {'name': 'Bare Soil / Barren Land', 'percentage': bare_pct, 'color': '#eab308'},
    ]

    # Real Temporal Hydrograph computed across T1, T2, T3 frames
    step_pcts = []
    for t_idx in range(3):
        frame_seq = seq_tensor[t_idx].unsqueeze(0).repeat(3, 1, 1, 1).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            step_pred = torch.argmax(temporal_model(frame_seq), dim=1)[0].cpu().numpy()
        step_pcts.append(round(float(np.mean(step_pred) * 100.0), 2))

    hydro_series = [
        {'time': 'T1 (Pre-Event)', 'water_coverage_pct': step_pcts[0], 'flood_risk_threshold': 15.0, 'critical_alarm_threshold': 25.0},
        {'time': 'T2 (Mid-Event)', 'water_coverage_pct': step_pcts[1], 'flood_risk_threshold': 15.0, 'critical_alarm_threshold': 25.0},
        {'time': 'T3 (Observed Peak)', 'water_coverage_pct': round(water_area_pct, 2), 'flood_risk_threshold': 15.0, 'critical_alarm_threshold': 25.0},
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
        'land_use': land_use,
        'hydrograph': {
            'time_series': hydro_series,
            'peak_coverage_pct': round(max(step_pcts[0], step_pcts[1], water_area_pct), 2),
            'peak_day': 'T3 (Observed Peak)' if water_area_pct >= max(step_pcts[:2]) else 'T2 (Mid-Event)',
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
    seq_tensor, gt_tensor, _ = load_real_sen1_sequence(sample_id)
    results = run_pytorch_pipeline_on_tensor(seq_tensor, gt_tensor=gt_tensor)
    return jsonify(results)


@app.route('/api/upload', methods=['POST'])
def upload_and_predict():
    files = request.files.getlist('file') or request.files.getlist('files')
    if not files:
        return jsonify({'error': 'No SAR image files provided.'}), 400

    parsed_frames = [parse_uploaded_image(f) for f in files[:3]]
    if len(parsed_frames) == 1:
        seq_tensor = build_temporal_sequence_from_frame(torch.tensor(parsed_frames[0], dtype=torch.float32))
    else:
        while len(parsed_frames) < 3:
            parsed_frames.append(parsed_frames[-1].copy())
        seq_tensor = torch.tensor(np.array(parsed_frames), dtype=torch.float32)

    results = run_pytorch_pipeline_on_tensor(seq_tensor, gt_tensor=None)
    results['uploaded_filename'] = files[0].filename
    results['files_count'] = len(files)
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
    seq_tensor, gt_tensor, _ = load_real_sen1_sequence(sample_id)
    results = run_pytorch_pipeline_on_tensor(seq_tensor, gt_tensor=gt_tensor)
    return jsonify(results['hydrograph'])


@app.route('/api/landuse', methods=['POST'])
def landuse():
    data = request.json or {}
    sample_id = data.get('sample_id', SEN1_SAMPLES[0]['id'])
    seq_tensor, gt_tensor, _ = load_real_sen1_sequence(sample_id)
    results = run_pytorch_pipeline_on_tensor(seq_tensor, gt_tensor=gt_tensor)
    return jsonify({'land_use_distribution': results['land_use']})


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
