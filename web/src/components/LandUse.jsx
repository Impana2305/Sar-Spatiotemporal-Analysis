import React, { useState, useEffect } from 'react';
import axios from 'axios';
import { PieChart as RePie, Pie, Cell, ResponsiveContainer, Tooltip, Legend } from 'recharts';
import { PieChart, Trees, Droplets, AlertTriangle, AlertCircle } from 'lucide-react';
import { API_BASE } from '../config';

export default function LandUse({ selectedSample, predictionData }) {
  const [landData, setLandData] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  useEffect(() => {
    setError(null);
    if (predictionData && ('lulc_available' in predictionData || predictionData.binary_cover_distribution)) {
      setLandData({
        lulc_available: Boolean(predictionData.lulc_available),
        lulc_message: predictionData.lulc_message,
        land_use_distribution: predictionData.land_use || [],
        binary_cover_distribution: predictionData.binary_cover_distribution || [],
      });
    } else if (selectedSample?.id && selectedSample.id !== 'uploaded_raster') {
      fetchLandUse();
    } else {
      setLandData(null);
    }
  }, [selectedSample, predictionData]);

  const fetchLandUse = async () => {
    if (!selectedSample?.id || selectedSample.id === 'uploaded_raster') return;
    setLoading(true);
    setError(null);
    try {
      const res = await axios.post(`${API_BASE}/landuse`, {
        sample_id: selectedSample.id,
      });
      setLandData(res.data);
    } catch (err) {
      setError(err?.response?.data?.error || err?.message || 'Failed to load land cover data.');
      setLandData(null);
    } finally {
      setLoading(false);
    }
  };

  const COLORS = ['#3b82f6', '#22c55e', '#ef4444', '#eab308'];
  const activeDistribution = landData?.lulc_available
    ? landData.land_use_distribution
    : landData?.binary_cover_distribution || [];

  return (
    <div className="space-y-6">
      {/* Banner */}
      <div className="glass-panel p-6 bg-gradient-to-r from-slate-900 via-slate-900 to-blue-950/60 flex items-center justify-between">
        <div>
          <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-blue-500/10 border border-blue-500/30 text-blue-400 text-xs font-mono mb-2">
            <PieChart className="w-3.5 h-3.5" /> SAR Terrain & Flood Exposure Categorization
          </div>
          <h2 className="text-2xl font-bold text-white">Land Use / Land Cover (LULC) Classification</h2>
          <p className="text-slate-300 text-sm mt-1">
            Analyzing model-predicted surface cover for{' '}
            <strong>{selectedSample?.name || 'No region or upload selected'}</strong>.
          </p>
        </div>
      </div>

      {error && (
        <div className="p-4 rounded-xl bg-rose-950/60 border border-rose-500/50 text-rose-200 text-xs font-mono flex items-center gap-2">
          <AlertCircle className="w-4 h-4 text-rose-400 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {landData && !landData.lulc_available && landData.lulc_message && (
        <div className="p-4 rounded-xl bg-amber-950/50 border border-amber-500/40 text-amber-200 text-xs font-mono flex items-start gap-3">
          <AlertTriangle className="w-4 h-4 text-amber-400 shrink-0 mt-0.5" />
          <div>
            <span className="font-bold block text-amber-300 mb-1">4-Class LULC Classifier Unavailable</span>
            <span>{landData.lulc_message} Displaying the verified 2-class model segmentation below.</span>
          </div>
        </div>
      )}

      {/* Main Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Pie Chart Card */}
        <div className="glass-panel p-6 space-y-4">
          <div className="flex items-center justify-between border-b border-slate-800 pb-3">
            <h3 className="text-base font-bold text-white">
              {landData?.lulc_available ? '4-Class LULC Distribution (%)' : '2-Class Flood vs. Terrain Distribution (%)'}
            </h3>
            <span className="text-xs font-mono text-slate-400">
              {landData?.lulc_available ? 'Trained LULC Classifier' : 'Temporal Transformer (2-Class)'}
            </span>
          </div>

          <div className="h-72 w-full">
            {activeDistribution.length > 0 ? (
              <ResponsiveContainer width="100%" height="100%">
                <RePie>
                  <Pie
                    data={activeDistribution}
                    cx="50%"
                    cy="50%"
                    innerRadius={60}
                    outerRadius={100}
                    paddingAngle={5}
                    dataKey="percentage"
                    nameKey="name"
                  >
                    {activeDistribution.map((entry, index) => (
                      <Cell key={`cell-${index}`} fill={entry.color || COLORS[index % COLORS.length]} />
                    ))}
                  </Pie>
                  <Tooltip
                    contentStyle={{ backgroundColor: '#0f172a', borderColor: '#38bdf8', borderRadius: '8px', color: '#f8fafc' }}
                  />
                  <Legend />
                </RePie>
              </ResponsiveContainer>
            ) : (
              <div className="h-full flex items-center justify-center text-slate-400 font-mono text-sm text-center p-4">
                {loading ? 'Computing surface cover distribution...' : 'No model prediction available. Select a region or upload 3 SAR GeoTIFFs.'}
              </div>
            )}
          </div>
        </div>

        {/* Category Breakdown Cards */}
        <div className="space-y-4">
          {activeDistribution.length > 0 ? (
            activeDistribution.map((item, idx) => {
              const icons = [Droplets, Trees];
              const Icon = icons[idx % icons.length];
              return (
                <div key={idx} className="glass-panel p-4 flex items-center justify-between">
                  <div className="flex items-center gap-3">
                    <div
                      className="p-3 rounded-xl flex items-center justify-center text-white"
                      style={{ backgroundColor: `${item.color}20`, border: `1px solid ${item.color}50` }}
                    >
                      <Icon className="w-5 h-5" style={{ color: item.color }} />
                    </div>
                    <div>
                      <h4 className="font-bold text-sm text-slate-100">{item.name}</h4>
                      <p className="text-xs text-slate-400">Model-Predicted Coverage Share</p>
                    </div>
                  </div>

                  <div className="text-right font-mono">
                    <span className="text-2xl font-extrabold" style={{ color: item.color }}>
                      {item.percentage}%
                    </span>
                  </div>
                </div>
              );
            })
          ) : (
            <div className="glass-panel p-6 text-slate-400 font-mono text-xs">
              Surface cover breakdown will appear after running inference on a region or uploaded GeoTIFF sequence.
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
