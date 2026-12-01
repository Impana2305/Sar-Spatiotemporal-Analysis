import React, { useState, useEffect } from 'react';
import axios from 'axios';
import { Eye, Zap, Layers, Activity, HelpCircle, BarChart2, AlertCircle } from 'lucide-react';
import { API_BASE } from '../config';

export default function ExplainableAI({ selectedSample, predictionData }) {
  const [xaiData, setXaiData] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  useEffect(() => {
    setError(null);
    if (predictionData?.xai) {
      setXaiData(predictionData.xai);
    } else if (selectedSample?.id && selectedSample.id !== 'uploaded_raster') {
      fetchExplainability();
    } else {
      setXaiData(null);
    }
  }, [selectedSample, predictionData]);

  const fetchExplainability = async () => {
    if (!selectedSample?.id || selectedSample.id === 'uploaded_raster') {
      if (predictionData?.xai) {
        setXaiData(predictionData.xai);
      } else {
        setError('No sample selected or uploaded SAR sequence available for XAI.');
      }
      return;
    }

    setLoading(true);
    setError(null);
    try {
      const res = await axios.post(`${API_BASE}/explainability`, {
        sample_id: selectedSample.id,
      });
      setXaiData(res.data);
    } catch (err) {
      const msg = err?.response?.data?.error || err?.message || 'Failed to compute XAI explanations.';
      setError(msg);
      setXaiData(null);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-6">
      {/* Banner */}
      <div className="glass-panel p-6 bg-gradient-to-r from-slate-900 via-slate-900 to-indigo-950/60 flex flex-wrap items-center justify-between gap-4">
        <div>
          <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-indigo-500/10 border border-indigo-500/30 text-indigo-400 text-xs font-mono mb-2">
            <Eye className="w-3.5 h-3.5" /> Model Transparency & Trust Audit
          </div>
          <h2 className="text-2xl font-bold text-white">Explainable AI (XAI) Diagnostics</h2>
          <p className="text-slate-300 text-sm mt-1">
            Inspecting <strong>Input-Gradient Spatial Saliency</strong>, <strong>Temporal Attribution</strong>, and <strong>SAR Change Detection</strong> for{' '}
            {selectedSample?.name || 'No region or upload selected'}.
          </p>
        </div>

        <button
          onClick={fetchExplainability}
          disabled={loading || !selectedSample || selectedSample?.id === 'uploaded_raster'}
          className="px-4 py-2 rounded-xl bg-indigo-600/30 hover:bg-indigo-600/50 text-indigo-300 border border-indigo-500/40 text-xs font-mono flex items-center gap-2 transition-all disabled:opacity-50"
        >
          {loading ? <Activity className="w-4 h-4 animate-spin" /> : <Eye className="w-4 h-4" />}
          <span>Refresh XAI Gradient Maps</span>
        </button>
      </div>

      {error && (
        <div className="p-4 rounded-xl bg-rose-950/60 border border-rose-500/50 text-rose-200 text-xs font-mono flex items-center gap-2">
          <AlertCircle className="w-4 h-4 text-rose-400 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {/* Main Grid: 3 Visual XAI Columns */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
        {/* Column 1: Spatial Gradient Saliency */}
        <div className="glass-panel p-5 space-y-4">
          <div className="flex items-center justify-between border-b border-slate-800 pb-3">
            <h3 className="text-sm font-bold text-white flex items-center gap-2">
              <Zap className="w-4 h-4 text-amber-400" /> Spatial Gradient Saliency
            </h3>
            <span className="text-[11px] font-mono px-2 py-0.5 rounded bg-amber-500/10 text-amber-400 border border-amber-500/20">
              Temporal Transformer
            </span>
          </div>

          <div className="aspect-square rounded-xl overflow-hidden border border-slate-800 bg-slate-950 relative">
            {xaiData?.gradcam_heatmap ? (
              <img src={xaiData.gradcam_heatmap} alt="Spatial Saliency" className="w-full h-full object-cover" />
            ) : (
              <div className="w-full h-full flex items-center justify-center text-slate-400 font-mono text-xs p-4 text-center">
                {loading ? 'Computing gradient saliency...' : 'No spatial saliency map available. Select a region or upload 3 SAR GeoTIFFs.'}
              </div>
            )}
            <div className="absolute bottom-2 left-2 right-2 p-2 rounded bg-slate-950/80 backdrop-blur-sm text-[11px] text-slate-300 font-mono border border-slate-800">
              High intensity (Red/Yellow) indicates strong pixel gradient attribution for inundated surface water.
            </div>
          </div>
        </div>

        {/* Column 2: SAR Temporal Change Detection */}
        <div className="glass-panel p-5 space-y-4">
          <div className="flex items-center justify-between border-b border-slate-800 pb-3">
            <h3 className="text-sm font-bold text-white flex items-center gap-2">
              <Layers className="w-4 h-4 text-cyan-400" /> Temporal Change Δ (T3 - T1)
            </h3>
            <span className="text-[11px] font-mono px-2 py-0.5 rounded bg-cyan-500/10 text-cyan-400 border border-cyan-500/20">
              Backscatter Difference
            </span>
          </div>

          <div className="aspect-square rounded-xl overflow-hidden border border-slate-800 bg-slate-950 relative">
            {xaiData?.change_detection_heatmap ? (
              <img src={xaiData.change_detection_heatmap} alt="Change Detection" className="w-full h-full object-cover" />
            ) : (
              <div className="w-full h-full flex items-center justify-center text-slate-400 font-mono text-xs p-4 text-center">
                {loading ? 'Computing change map...' : 'No temporal change map available.'}
              </div>
            )}
            <div className="absolute bottom-2 left-2 right-2 p-2 rounded bg-slate-950/80 backdrop-blur-sm text-[11px] text-slate-300 font-mono border border-slate-800">
              Highlights backscatter magnitude changes between T1 and T3 acquisitions.
            </div>
          </div>
        </div>

        {/* Column 3: Temporal Attribution Weights */}
        <div className="glass-panel p-5 space-y-4 flex flex-col justify-between">
          <div className="space-y-4">
            <div className="flex items-center justify-between border-b border-slate-800 pb-3">
              <h3 className="text-sm font-bold text-white flex items-center gap-2">
                <BarChart2 className="w-4 h-4 text-purple-400" /> Temporal Attribution
              </h3>
              <span className="text-[11px] font-mono px-2 py-0.5 rounded bg-purple-500/10 text-purple-400 border border-purple-500/20">
                Gradient Energy
              </span>
            </div>

            <div className="space-y-3 font-mono text-xs">
              {xaiData?.attention_weights?.length > 0 ? (
                xaiData.attention_weights.map((item, idx) => (
                  <div key={idx} className="bg-slate-900/60 p-3 rounded-lg border border-slate-800 space-y-2">
                    <div className="flex justify-between font-bold text-slate-200">
                      <span>{item.time_step}</span>
                      <span className="text-purple-400">{(item.weight * 100).toFixed(1)}% Attribution</span>
                    </div>
                    <div className="w-full h-2 rounded-full bg-slate-800 overflow-hidden">
                      <div
                        className="h-full bg-gradient-to-r from-purple-500 to-indigo-500 rounded-full transition-all duration-500"
                        style={{ width: `${item.weight * 100}%` }}
                      />
                    </div>
                    <p className="text-[10px] text-slate-400 font-sans">{item.contribution}</p>
                  </div>
                ))
              ) : (
                <div className="p-4 rounded-lg bg-slate-900/60 border border-slate-800 text-slate-400 text-center">
                  Temporal attribution unavailable. Run inference on a region or uploaded SAR sequence.
                </div>
              )}
            </div>
          </div>

          <div className="p-3 rounded-xl bg-slate-900/80 border border-slate-800 text-xs space-y-2">
            <div className="flex items-center gap-2 text-cyan-400 font-bold">
              <HelpCircle className="w-4 h-4" /> Why is this important?
            </div>
            <p className="text-slate-300 text-[11px] leading-relaxed">
              Attribution weights are computed directly from model gradients with respect to T1, T2, and T3 SAR inputs.
            </p>
          </div>
        </div>
      </div>

      {/* Feature Salience Breakdown Table */}
      <div className="glass-panel p-5 space-y-4">
        <h3 className="text-base font-bold text-white">Feature Salience & Physical Predictors Importance</h3>
        {xaiData?.feature_salience?.length > 0 ? (
          <div className="grid grid-cols-1 md:grid-cols-4 gap-4">
            {xaiData.feature_salience.map((feat, i) => (
              <div key={i} className="p-4 rounded-xl bg-slate-900/60 border border-slate-800 space-y-2 font-mono text-xs">
                <span className="text-slate-400 block">{feat.feature}</span>
                <div className="flex items-end justify-between">
                  <span className="text-xl font-extrabold text-cyan-400">{feat.importance}%</span>
                  <span className="text-[10px] text-slate-400">Salience Weight</span>
                </div>
                <div className="w-full h-1.5 rounded-full bg-slate-800 overflow-hidden">
                  <div
                    className="h-full bg-cyan-400 rounded-full"
                    style={{ width: `${feat.importance}%` }}
                  />
                </div>
              </div>
            ))}
          </div>
        ) : (
          <div className="p-4 rounded-xl bg-slate-900/60 border border-slate-800 text-slate-400 font-mono text-xs">
            Feature salience unavailable until model inference completes.
          </div>
        )}
      </div>
    </div>
  );
}
