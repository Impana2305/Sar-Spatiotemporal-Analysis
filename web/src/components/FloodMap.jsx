import React, { useState, useEffect } from 'react';
import { MapContainer, TileLayer, Marker, Popup, ImageOverlay, useMap } from 'react-leaflet';
import L from 'leaflet';
import { Layers, Sliders, MapPin, AlertTriangle, Activity } from 'lucide-react';

// Fix Leaflet default icon paths in React
delete L.Icon.Default.prototype._getIconUrl;
L.Icon.Default.mergeOptions({
  iconRetinaUrl: 'https://cdnjs.cloudflare.com/ajax/libs/leaflet/1.7.1/images/marker-icon-2x.png',
  iconUrl: 'https://cdnjs.cloudflare.com/ajax/libs/leaflet/1.7.1/images/marker-icon.png',
  shadowUrl: 'https://cdnjs.cloudflare.com/ajax/libs/leaflet/1.7.1/images/marker-shadow.png',
});

function MapViewUpdater({ bounds, center }) {
  const map = useMap();
  useEffect(() => {
    const timer = setTimeout(() => {
      map.invalidateSize();
      if (bounds && bounds.length === 2) {
        map.fitBounds(bounds, { padding: [24, 24] });
      } else if (center && center.length === 2) {
        map.setView(center, 11);
      }
    }, 100);
    return () => clearTimeout(timer);
  }, [map, bounds, center]);
  return null;
}

export default function FloodMap({ selectedSample, predictionData, samples, setSelectedSample }) {
  const [activeStep, setActiveStep] = useState(2); // 0: T1, 1: T2, 2: T3
  const [opacity, setOpacity] = useState(0.75);
  const [mapMode, setMapMode] = useState('probability'); // 'probability' | 'binary' | 'sar'

  const center = predictionData?.coordinates || selectedSample?.coordinates || null;
  const bounds = predictionData?.bounds || selectedSample?.bounds || null;
  const acqDates = predictionData?.acquisition_dates || [
    selectedSample?.date_t1,
    selectedSample?.date_t2,
    selectedSample?.date_t3,
  ];

  const getOverlayUrl = () => {
    if (!predictionData?.visualizations) return null;
    if (mapMode === 'probability') return predictionData.visualizations.prediction_mask;
    if (mapMode === 'binary') return predictionData.visualizations.binary_mask;
    const sarKeys = ['sar_t1', 'sar_t2', 'sar_t3'];
    return predictionData.visualizations[sarKeys[activeStep]] || predictionData.visualizations.sar_t3;
  };

  const overlayUrl = getOverlayUrl();

  return (
    <div className="space-y-6">
      {/* Header controls bar */}
      <div className="glass-panel p-4 flex flex-wrap items-center justify-between gap-4">
        <div className="flex items-center gap-3">
          <div className="p-2 rounded-lg bg-cyan-500/10 text-cyan-400 border border-cyan-500/30">
            <Layers className="w-5 h-5" />
          </div>
          <div>
            <h2 className="text-lg font-bold text-white">GIS Interactive Sentinel-1 Flood Overlay</h2>
            <p className="text-xs text-slate-400">
              Coordinates:{' '}
              {center ? (
                <span className="font-mono text-cyan-300">
                  {center[0].toFixed(4)}°, {center[1].toFixed(4)}°
                </span>
              ) : (
                <span className="font-mono text-amber-300">No georeferenced coordinates available</span>
              )}
            </p>
          </div>
        </div>

        {/* Map View Mode Toggles */}
        <div className="flex items-center gap-2 bg-slate-900/80 p-1 rounded-xl border border-slate-800 text-xs font-medium">
          <button
            onClick={() => setMapMode('probability')}
            className={`px-3 py-1.5 rounded-lg transition-all ${
              mapMode === 'probability' ? 'bg-cyan-500 text-slate-950 font-bold shadow' : 'text-slate-400 hover:text-slate-200'
            }`}
          >
            Probability Heatmap
          </button>
          <button
            onClick={() => setMapMode('binary')}
            className={`px-3 py-1.5 rounded-lg transition-all ${
              mapMode === 'binary' ? 'bg-blue-500 text-white font-bold shadow' : 'text-slate-400 hover:text-slate-200'
            }`}
          >
            Binary Water Mask
          </button>
          <button
            onClick={() => setMapMode('sar')}
            className={`px-3 py-1.5 rounded-lg transition-all ${
              mapMode === 'sar' ? 'bg-purple-500 text-white font-bold shadow' : 'text-slate-400 hover:text-slate-200'
            }`}
          >
            SAR VV/VH Composite
          </button>
        </div>

        {/* Opacity slider */}
        <div className="flex items-center gap-3 text-xs font-mono text-slate-300">
          <Sliders className="w-4 h-4 text-cyan-400" />
          <span>Overlay Opacity: {(opacity * 100).toFixed(0)}%</span>
          <input
            type="range"
            min="0.1"
            max="1.0"
            step="0.05"
            value={opacity}
            onChange={(e) => setOpacity(parseFloat(e.target.value))}
            className="w-24 accent-cyan-400 cursor-pointer"
          />
        </div>
      </div>

      {/* Main Map Container & Right Overlay Telemetry */}
      <div className="grid grid-cols-1 lg:grid-cols-4 gap-6">
        {/* Leaflet Map (Left 3 cols) */}
        <div className="lg:col-span-3 glass-panel p-2 relative h-[550px] overflow-hidden rounded-2xl">
          {center ? (
            <MapContainer
              center={center}
              zoom={11}
              scrollWheelZoom={true}
              style={{ height: '100%', width: '100%', borderRadius: '12px' }}
            >
              <MapViewUpdater bounds={bounds} center={center} />
              <TileLayer
                attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'
                url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png"
              />

              {/* Region Markers for available benchmark samples */}
              {samples.map((s) => (
                <Marker
                  key={s.id}
                  position={s.coordinates}
                  eventHandlers={{
                    click: () => setSelectedSample(s),
                  }}
                >
                  <Popup className="bg-slate-900 text-slate-100">
                    <div className="p-1">
                      <strong className="text-sm font-bold text-cyan-400">{s.name}</strong>
                      <p className="text-xs text-slate-300 mt-1">{s.description}</p>
                    </div>
                  </Popup>
                </Marker>
              ))}

              {/* Active uploaded location marker */}
              {selectedSample?.id === 'uploaded_raster' && center && (
                <Marker position={center}>
                  <Popup className="bg-slate-900 text-slate-100">
                    <div className="p-1">
                      <strong className="text-sm font-bold text-cyan-400">{selectedSample.name}</strong>
                      <p className="text-xs text-slate-300 mt-1">{selectedSample.description}</p>
                    </div>
                  </Popup>
                </Marker>
              )}

              {/* Georeferenced Model Prediction / SAR Composite Overlay */}
              {overlayUrl && bounds && (
                <ImageOverlay
                  key={`${mapMode}-${activeStep}-${bounds.flat().join(',')}`}
                  url={overlayUrl}
                  bounds={bounds}
                  opacity={opacity}
                  zIndex={400}
                />
              )}
            </MapContainer>
          ) : (
            <div className="h-full w-full flex flex-col items-center justify-center text-slate-400 font-mono text-xs p-6 text-center space-y-2">
              <MapPin className="w-8 h-8 text-amber-400/70" />
              <p className="text-sm text-slate-200 font-semibold">No georeferenced SAR coordinates available</p>
              <p>Select a Sen1Floods11 region or upload georeferenced T1, T2, T3 GeoTIFF files to render the map overlay.</p>
            </div>
          )}

          {center && !bounds && (
            <div className="absolute top-4 left-4 right-4 z-[1000] p-3 rounded-xl bg-amber-950/90 border border-amber-500/40 text-amber-200 text-xs font-mono">
              Georeferenced bounding box unavailable for this raster; spatial overlay cannot be projected onto the map.
            </div>
          )}

          {/* Floating Time Slider Overlay on Map */}
          <div className="absolute bottom-6 left-6 right-6 z-[1000] glass-panel p-3 bg-slate-950/85 backdrop-blur-md border border-cyan-500/30 flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-3">
              <Activity className="w-4 h-4 text-cyan-400 animate-pulse" />
              <span className="text-xs font-mono text-cyan-300 font-semibold">TEMPORAL TIMELINE:</span>
            </div>

            <div className="flex flex-wrap items-center gap-2 text-xs font-mono">
              {['T1', 'T2', 'T3'].map((prefix, idx) => (
                <button
                  key={prefix}
                  onClick={() => setActiveStep(idx)}
                  title={`${prefix}: ${acqDates[idx] || 'Unavailable'}`}
                  className={`px-3 py-1.5 rounded-lg border transition-all max-w-[220px] truncate ${
                    activeStep === idx
                      ? 'bg-cyan-500/20 text-cyan-300 border-cyan-500/60 font-bold'
                      : 'bg-slate-900/60 text-slate-400 border-slate-800 hover:text-slate-200'
                  }`}
                >
                  {prefix}: {acqDates[idx] || 'Unavailable'}
                </button>
              ))}
            </div>
          </div>
        </div>

        {/* Right Telemetry Controls */}
        <div className="glass-panel p-5 space-y-5 flex flex-col justify-between">
          <div className="space-y-4">
            <div className="flex items-center justify-between border-b border-slate-800 pb-3">
              <h3 className="text-sm font-bold text-white flex items-center gap-2">
                <MapPin className="w-4 h-4 text-cyan-400" /> Geographic Info
              </h3>
            </div>

            <div className="space-y-3 text-xs font-mono">
              <div className="bg-slate-900/60 p-3 rounded-lg border border-slate-800">
                <span className="text-slate-400 block mb-1">TARGET LOCATION</span>
                <span className="text-sm font-bold text-slate-100">
                  {selectedSample?.name || 'No region or upload selected'}
                </span>
              </div>

              <div className="bg-slate-900/60 p-3 rounded-lg border border-slate-800 space-y-1.5 overflow-hidden">
                <span className="text-slate-400 block mb-1">ACQUISITION DATES</span>
                <span className="text-slate-200 block break-all">T1: {acqDates[0] || 'Unavailable'}</span>
                <span className="text-slate-200 block break-all">T2: {acqDates[1] || 'Unavailable'}</span>
                <span className="text-cyan-300 font-bold block break-all">T3: {acqDates[2] || 'Unavailable'}</span>
              </div>

              {predictionData ? (
                <div className="bg-slate-900/60 p-3 rounded-lg border border-slate-800 space-y-2">
                  <span className="text-slate-400 block">PREDICTED METRICS</span>
                  <div className="flex justify-between">
                    <span>Water Coverage:</span>
                    <span className="text-cyan-400 font-bold">{predictionData.water_area_pct}%</span>
                  </div>
                  <div className="flex justify-between">
                    <span>Flood Risk:</span>
                    <span className={`font-bold ${predictionData.risk_level === 'CRITICAL' ? 'text-rose-400' : 'text-emerald-400'}`}>
                      {predictionData.risk_level}
                    </span>
                  </div>
                  <div className="flex justify-between">
                    <span>Confidence:</span>
                    <span className="text-emerald-400 font-bold">{predictionData.metrics.confidence}%</span>
                  </div>
                </div>
              ) : (
                <div className="bg-slate-900/60 p-3 rounded-lg border border-slate-800 text-slate-400">
                  Run model inference or upload 3 SAR GeoTIFFs to view predicted flood metrics.
                </div>
              )}
            </div>
          </div>

          <div className="p-3 rounded-xl bg-cyan-950/30 border border-cyan-500/20 text-xs text-slate-300 space-y-1">
            <div className="flex items-center gap-1.5 font-bold text-cyan-400">
              <AlertTriangle className="w-3.5 h-3.5" /> Sentinel-1 SAR Note
            </div>
            <p className="text-[11px] leading-relaxed text-slate-400">
              Synthetic Aperture Radar penetrates cloud cover and darkness. Dark backscatter regions represent smooth open water surfaces.
            </p>
          </div>
        </div>
      </div>
    </div>
  );
}
