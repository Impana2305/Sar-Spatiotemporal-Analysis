import React, { useState, useEffect } from 'react';
import axios from 'axios';
import { AreaChart, Area, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, ReferenceLine } from 'recharts';
import { Activity, TrendingUp, AlertCircle } from 'lucide-react';
import { API_BASE } from '../config';

export default function Hydrograph({ selectedSample, predictionData }) {
  const [hydroData, setHydroData] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  useEffect(() => {
    setError(null);
    if (predictionData?.hydrograph) {
      setHydroData(predictionData.hydrograph);
    } else if (selectedSample?.id && selectedSample.id !== 'uploaded_raster') {
      fetchHydrograph();
    } else {
      setHydroData(null);
    }
  }, [selectedSample, predictionData]);

  const fetchHydrograph = async () => {
    if (!selectedSample?.id || selectedSample.id === 'uploaded_raster') return;
    setLoading(true);
    setError(null);
    try {
      const res = await axios.post(`${API_BASE}/hydrograph`, {
        sample_id: selectedSample.id,
      });
      setHydroData(res.data);
    } catch (err) {
      setError(err?.response?.data?.error || err?.message || 'Failed to compute temporal hydrograph.');
      setHydroData(null);
    } finally {
      setLoading(false);
    }
  };

  const series = hydroData?.time_series || [];
  const delta = hydroData?.delta_t3_t1_pct;

  return (
    <div className="space-y-6">
      {/* Banner */}
      <div className="glass-panel p-6 bg-gradient-to-r from-slate-900 via-slate-900 to-cyan-950/60 flex flex-wrap items-center justify-between gap-4">
        <div>
          <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-cyan-500/10 border border-cyan-500/30 text-cyan-400 text-xs font-mono mb-2">
            <Activity className="w-3.5 h-3.5" /> Spatio-Temporal Hydrological Trajectory
          </div>
          <h2 className="text-2xl font-bold text-white">Temporal Inundation Hydrograph</h2>
          <p className="text-slate-300 text-sm mt-1">
            Tracking predicted surface water coverage across T1, T2, and T3 for{' '}
            {selectedSample?.name || 'No region or upload selected'}.
          </p>
        </div>

        {hydroData && (
          <div className="hidden md:flex items-center gap-4 font-mono text-xs text-right">
            <div className="bg-slate-900/80 px-4 py-2 rounded-xl border border-slate-800">
              <span className="text-slate-400 block">PEAK WATER COVERAGE</span>
              <span className="text-lg font-bold text-cyan-400">{hydroData.peak_coverage_pct}%</span>
            </div>
            <div className="bg-slate-900/80 px-4 py-2 rounded-xl border border-slate-800">
              <span className="text-slate-400 block">PEAK STAGE</span>
              <span className="text-lg font-bold text-rose-400">{hydroData.peak_day}</span>
            </div>
          </div>
        )}
      </div>

      {error && (
        <div className="p-4 rounded-xl bg-rose-950/60 border border-rose-500/50 text-rose-200 text-xs font-mono flex items-center gap-2">
          <AlertCircle className="w-4 h-4 text-rose-400 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {/* Main Hydrograph Recharts Visualization */}
      <div className="glass-panel p-6 space-y-4">
        <div className="flex items-center justify-between border-b border-slate-800 pb-3">
          <h3 className="text-base font-bold text-white flex items-center gap-2">
            <TrendingUp className="w-4 h-4 text-cyan-400" /> Surface Water Area Progression (%) vs Time
          </h3>
          <span className="text-xs font-mono text-slate-400">
            {delta !== undefined && delta !== null
              ? `Net Change (T3 - T1): ${delta >= 0 ? '+' : ''}${delta}%`
              : 'Sentinel-1 Radar Sequence'}
          </span>
        </div>

        <div className="w-full pt-4" style={{ height: '320px', minHeight: '320px' }}>
          {series.length > 0 ? (
            <ResponsiveContainer width="100%" height={300} minWidth={0}>
              <AreaChart data={series} margin={{ top: 15, right: 35, left: 10, bottom: 5 }}>
                <defs>
                  <linearGradient id="waterColor" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#38bdf8" stopOpacity={0.6} />
                    <stop offset="95%" stopColor="#38bdf8" stopOpacity={0.05} />
                  </linearGradient>
                </defs>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis
                  dataKey="time"
                  stroke="#94a3b8"
                  padding={{ left: 28, right: 28 }}
                  tick={{ fill: '#94a3b8', fontSize: 11 }}
                />
                <YAxis
                  stroke="#94a3b8"
                  domain={[0, (dataMax) => Math.ceil(Math.max(dataMax * 1.15, 5))]}
                  tick={{ fill: '#94a3b8', fontSize: 12 }}
                  unit="%"
                />
                <Tooltip
                  contentStyle={{ backgroundColor: '#0f172a', borderColor: '#38bdf8', borderRadius: '8px', color: '#f8fafc' }}
                />
                <ReferenceLine y={15} label={{ value: 'Flood Risk Warning Threshold (15%)', fill: '#eab308', fontSize: 11 }} stroke="#eab308" strokeDasharray="4 4" />
                <ReferenceLine y={25} label={{ value: 'Critical Emergency Threshold (25%)', fill: '#f43f5e', fontSize: 11 }} stroke="#f43f5e" strokeDasharray="4 4" />
                <Area
                  type="monotone"
                  dataKey="water_coverage_pct"
                  stroke="#38bdf8"
                  strokeWidth={3}
                  dot={{ r: 5, fill: '#38bdf8', stroke: '#0f172a', strokeWidth: 2 }}
                  activeDot={{ r: 7, fill: '#7dd3fc' }}
                  fillOpacity={1}
                  fill="url(#waterColor)"
                />
              </AreaChart>
            </ResponsiveContainer>
          ) : (
            <div className="h-full flex items-center justify-center text-slate-400 font-mono text-sm">
              {loading ? 'Computing temporal flood masks across T1, T2, T3...' : 'No hydrograph data available. Select a region or upload 3 SAR GeoTIFFs.'}
            </div>
          )}
        </div>
      </div>

      {/* Dynamic Flood Stage Breakdown Cards */}
      {series.length > 0 && (
        <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
          {series.map((step, idx) => {
            const isPeak = hydroData?.peak_stage === step.stage;
            const borderClass = isPeak
              ? 'border-l-rose-500'
              : idx === 0
              ? 'border-l-blue-500'
              : 'border-l-emerald-500';
            return (
              <div key={step.stage} className={`glass-panel p-5 space-y-2 border-l-4 ${borderClass}`}>
                <span className={`text-xs font-mono block ${isPeak ? 'text-rose-400 font-bold' : 'text-slate-400'}`}>
                  {step.stage}: {step.date} {isPeak ? '(PEAK)' : ''}
                </span>
                <h4 className="font-bold text-slate-100 text-lg font-mono">
                  {step.water_coverage_pct}% Surface Water
                </h4>
                <p className="text-xs text-slate-400 leading-relaxed">
                  Predicted from Temporal Transformer flood mask for acquisition {step.date}.
                </p>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
