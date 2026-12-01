import React, { useState, useEffect } from 'react';
import axios from 'axios';
import Navbar from './components/Navbar';
import Dashboard from './components/Dashboard';
import FloodMap from './components/FloodMap';
import ExplainableAI from './components/ExplainableAI';
import Hydrograph from './components/Hydrograph';
import LandUse from './components/LandUse';
import UploadPipeline from './components/UploadPipeline';
import { API_BASE } from './config';

export default function App() {
  const [activeTab, setActiveTab] = useState('dashboard');
  const [healthInfo, setHealthInfo] = useState(null);
  const [stats, setStats] = useState(null);
  const [samples, setSamples] = useState([]);
  const [selectedSample, setSelectedSample] = useState(null);
  const [predictionData, setPredictionData] = useState(null);
  const [loading, setLoading] = useState(false);
  const [uploadError, setUploadError] = useState(null);
  const [apiError, setApiError] = useState(null);

  useEffect(() => {
    fetchInitialData();
  }, []);

  const fetchInitialData = async () => {
    try {
      setApiError(null);
      const [hRes, sRes, sampleRes] = await Promise.all([
        axios.get(`${API_BASE}/health`),
        axios.get(`${API_BASE}/stats`),
        axios.get(`${API_BASE}/samples`),
      ]);
      setHealthInfo(hRes.data);
      setStats(sRes.data);
      setSamples(sampleRes.data);
      if (sampleRes.data.length > 0) {
        setSelectedSample(sampleRes.data[0]);
      }
    } catch (err) {
      console.error('Backend API connection failed:', err);
      setHealthInfo({ status: 'offline', device: 'unavailable' });
      setSamples([]);
      setSelectedSample(null);
      setApiError('Unable to reach backend API. Ensure the Flask server is running.');
    }
  };

  useEffect(() => {
    if (selectedSample && selectedSample.id !== 'uploaded_raster') {
      runInference();
    }
  }, [selectedSample]);

  const runInference = async () => {
    setLoading(true);
    try {
      const res = await axios.post(`${API_BASE}/predict`, {
        sample_id: selectedSample?.id,
      });
      setPredictionData(res.data);
    } catch (err) {
      console.error('Inference error:', err);
    } finally {
      setLoading(false);
    }
  };

  const handleFileUpload = async (files, polarization = 'dual') => {
    setUploadError(null);
    if (!files || files.length !== 3) {
      setUploadError('Please select exactly 3 genuine GeoTIFF SAR files (T1, T2, T3).');
      return;
    }
    setLoading(true);
    try {
      const formData = new FormData();
      files.forEach((f) => formData.append('files', f));
      formData.append('polarization', polarization);

      const res = await axios.post(`${API_BASE}/upload`, formData, {
        headers: { 'Content-Type': 'multipart/form-data' }
      });

      setPredictionData(res.data);
      setSelectedSample({
        id: 'uploaded_raster',
        name: `Uploaded SAR Sequence (${polarization.toUpperCase()})`,
        coordinates: res.data.coordinates || [0, 0],
        date_t1: files[0].name,
        date_t2: files[1].name,
        date_t3: files[2].name,
        region: `Uploaded GeoTIFF (${polarization.toUpperCase()})`,
        description: `Processed 3 genuine SAR acquisitions (${files.map((f) => f.name).join(', ')}) through ConvAutoencoder + Temporal Transformer.`,
      });

      setActiveTab('dashboard');
    } catch (err) {
      const msg = err?.response?.data?.error || err?.message || 'Failed to process uploaded SAR files.';
      setUploadError(msg);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 flex flex-col font-sans">
      <Navbar activeTab={activeTab} setActiveTab={setActiveTab} healthInfo={healthInfo} />

      <main className="flex-1 max-w-7xl w-full mx-auto p-4 sm:p-6 space-y-6">
        {apiError && (
          <div className="p-4 rounded-xl bg-rose-950/60 border border-rose-500/50 text-rose-200 text-xs font-mono">
            {apiError}
          </div>
        )}

        {activeTab === 'dashboard' && (
          <Dashboard
            stats={stats}
            samples={samples}
            selectedSample={selectedSample}
            setSelectedSample={setSelectedSample}
            predictionData={predictionData}
            runInference={runInference}
            loading={loading}
            setActiveTab={setActiveTab}
          />
        )}

        {activeTab === 'upload' && (
          <UploadPipeline
            handleFileUpload={handleFileUpload}
            loading={loading}
            predictionData={predictionData}
            uploadError={uploadError}
            setUploadError={setUploadError}
          />
        )}

        {activeTab === 'map' && (
          <FloodMap
            selectedSample={selectedSample}
            predictionData={predictionData}
            samples={samples}
            setSelectedSample={setSelectedSample}
          />
        )}

        {activeTab === 'xai' && (
          <ExplainableAI selectedSample={selectedSample} predictionData={predictionData} />
        )}

        {activeTab === 'hydrograph' && (
          <Hydrograph selectedSample={selectedSample} predictionData={predictionData} />
        )}

        {activeTab === 'landuse' && (
          <LandUse selectedSample={selectedSample} predictionData={predictionData} />
        )}
      </main>

      <footer className="glass-header border-t border-slate-800/80 py-4 text-center text-xs text-slate-400 font-mono">
        <p>GEO-SAR System Architecture — Spatio-Temporal ConvAutoencoder + Transformer Flood Monitoring</p>
      </footer>
    </div>
  );
}
