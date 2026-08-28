import { useCallback, useEffect, useRef, useState } from 'react';
import * as tf from '@tensorflow/tfjs';
import { Upload, BarChart3, History, Info, ScanEye } from 'lucide-react';

import Header from '@/components/Header';
import UploadArea from '@/components/UploadArea';
import ResultOverview from '@/components/ResultOverview';
import IssueList from '@/components/IssueList';
import StatisticsPanel from '@/components/StatisticsPanel';
import HistoryPanel from '@/components/HistoryPanel';
import ModelInfoPanel from '@/components/ModelInfoPanel';
import ErrorState from '@/components/ErrorState';

import type { AnalysisResult, EvaluationMetrics, FeatureImportance, TrainingProgress } from '@/components/types';

import { loadImageToPixels } from '@/ml/features';
import { predict, MODEL_VERSION } from '@/ml/model';
import { analyzeImage } from '@/ml/pipeline';
import {
  loadOrTrainModel,
  retrainModel,
  computeFeatureImportance,
} from '@/services/modelTraining';
import {
  saveAnalysis,
  fetchAnalyses,
  deleteAnalysis as dbDeleteAnalysis,
  checkDatabaseConnection,
} from '@/services/storage';

type Tab = 'analyze' | 'history' | 'model';

export default function App() {
  // --- Model state ---
  const [model, setModel] = useState<tf.Sequential | null>(null);
  const [modelLoaded, setModelLoaded] = useState(false);
  const [metrics, setMetrics] = useState<EvaluationMetrics | null>(null);
  const [featureImportance, setFeatureImportance] = useState<FeatureImportance[]>([]);
  const [isTraining, setIsTraining] = useState(false);
  const [trainingProgress, setTrainingProgress] = useState<TrainingProgress | null>(null);
  const [trainedJustNow, setTrainedJustNow] = useState(false);
  const [modelError, setModelError] = useState<string | null>(null);

  // --- DB state ---
  const [dbConnected, setDbConnected] = useState(false);

  // --- Upload/analysis state ---
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [analysisResult, setAnalysisResult] = useState<AnalysisResult | null>(null);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [analysisError, setAnalysisError] = useState<string | null>(null);

  // --- History state ---
  const [history, setHistory] = useState<AnalysisResult[]>([]);
  const [historyLoading, setHistoryLoading] = useState(false);

  // --- UI state ---
  const [activeTab, setActiveTab] = useState<Tab>('analyze');
  const resultRef = useRef<HTMLDivElement>(null);

  // --- Initialize: load/train model, check DB ---
  useEffect(() => {
    (async () => {
      try {
        setDbConnected(await checkDatabaseConnection());
      } catch {
        setDbConnected(false);
      }

      try {
        const { model: m, metrics: evalMetrics, trained } = await loadOrTrainModel((p) => {
          setTrainingProgress(p);
        });
        setModel(m);
        setModelLoaded(true);
        setFeatureImportance(computeFeatureImportance(m));
        if (evalMetrics) {
          setMetrics(evalMetrics);
          setTrainedJustNow(true);
        }
      } catch (err) {
        setModelError(err instanceof Error ? err.message : 'Failed to initialize model');
      } finally {
        setTrainingProgress(null);
      }
    })();
  }, []);

  // --- Load history when switching to history tab ---
  useEffect(() => {
    if (activeTab === 'history' && history.length === 0) {
      loadHistory();
    }
  }, [activeTab]);

  const loadHistory = useCallback(async () => {
    setHistoryLoading(true);
    const analyses = await fetchAnalyses(50);
    setHistory(analyses);
    setHistoryLoading(false);
  }, []);

  // --- File handling ---
  const handleFileSelected = useCallback((file: File) => {
    setSelectedFile(file);
    setAnalysisResult(null);
    setAnalysisError(null);
    const reader = new FileReader();
    reader.onload = () => setPreviewUrl(reader.result as string);
    reader.readAsDataURL(file);
  }, []);

  const handleClear = useCallback(() => {
    setSelectedFile(null);
    setPreviewUrl(null);
    setAnalysisResult(null);
    setAnalysisError(null);
  }, []);

  // --- Analyze ---
  const handleAnalyze = useCallback(async () => {
    if (!selectedFile || !model) return;

    setIsAnalyzing(true);
    setAnalysisError(null);

    try {
      // Load and decode image
      const pixels = await loadImageToPixels(selectedFile);

      // Get preview data URL for storage (downscaled)
      const thumbUrl = await createThumbnail(selectedFile, 200);

      // Run ML prediction
      const features = (await import('@/ml/features')).extractFeatures(pixels);
      const prediction = predict(model, features);

      // Run full pipeline
      const result = analyzeImage(selectedFile.name, pixels, thumbUrl, prediction);

      // Save to database
      const saved = await saveAnalysis(result);
      if (saved) {
        result.id = saved.id;
        result.createdAt = saved.created_at;
      }

      setAnalysisResult(result);
      setActiveTab('analyze');

      // Scroll to results
      setTimeout(() => {
        resultRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' });
      }, 100);
    } catch (err) {
      setAnalysisError(
        err instanceof Error ? err.message : 'Failed to analyze image. Please try a different file.'
      );
    } finally {
      setIsAnalyzing(false);
    }
  }, [selectedFile, model]);

  // --- Retrain ---
  const handleRetrain = useCallback(async () => {
    setIsTraining(true);
    setTrainedJustNow(false);
    setTrainingProgress(null);
    try {
      const result = await retrainModel((p) => setTrainingProgress(p));
      if (result.success && result.model) {
        setModel(result.model);
        setModelLoaded(true);
        setMetrics(result.metrics);
        setFeatureImportance(computeFeatureImportance(result.model));
        setTrainedJustNow(true);
      } else {
        setModelError(result.error ?? 'Training failed');
      }
    } catch (err) {
      setModelError(err instanceof Error ? err.message : 'Training failed');
    } finally {
      setIsTraining(false);
      setTrainingProgress(null);
    }
  }, []);

  // --- Delete from history ---
  const handleDelete = useCallback(async (id: string) => {
    const success = await dbDeleteAnalysis(id);
    if (success) {
      setHistory((prev) => prev.filter((a) => a.id !== id));
    }
  }, []);

  // --- Select from history ---
  const handleSelectFromHistory = useCallback((analysis: AnalysisResult) => {
    setAnalysisResult(analysis);
    setSelectedFile(null);
    setPreviewUrl(analysis.imageData || null);
    setActiveTab('analyze');
    setTimeout(() => {
      resultRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }, 100);
  }, []);

  return (
    <div className="min-h-screen bg-gray-50">
      <Header modelLoaded={modelLoaded} dbConnected={dbConnected} />

      <main className="max-w-6xl mx-auto px-4 sm:px-6 py-6">
        {/* Tabs */}
        <div className="flex items-center gap-1 mb-6 border-b border-gray-200">
          <TabButton active={activeTab === 'analyze'} onClick={() => setActiveTab('analyze')} icon={Upload} label="Analyze" />
          <TabButton active={activeTab === 'history'} onClick={() => setActiveTab('history')} icon={History} label="History" />
          <TabButton active={activeTab === 'model'} onClick={() => setActiveTab('model')} icon={Info} label="Model Info" />
        </div>

        {/* Analyze Tab */}
        {activeTab === 'analyze' && (
          <div className="space-y-6">
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
              {/* Left: Upload + preview */}
              <div className="space-y-4">
                <div className="bg-white rounded-xl border border-gray-200 p-5">
                  <h2 className="text-base font-semibold text-gray-800 mb-4 flex items-center gap-2">
                    <Upload className="w-4 h-4 text-gray-400" />
                    Upload Image
                  </h2>
                  <UploadArea
                    onFileSelected={handleFileSelected}
                    selectedFile={selectedFile}
                    previewUrl={previewUrl}
                    onClear={handleClear}
                    onAnalyze={handleAnalyze}
                    isAnalyzing={isAnalyzing}
                    error={analysisError}
                  />
                </div>

                {/* Image preview (larger) */}
                {previewUrl && (
                  <div className="bg-white rounded-xl border border-gray-200 p-5">
                    <h3 className="text-sm font-semibold text-gray-700 mb-3 flex items-center gap-2">
                      <ScanEye className="w-4 h-4 text-gray-400" />
                      Uploaded Image
                    </h3>
                    <div className="rounded-lg overflow-hidden border border-gray-200 bg-gray-50 flex items-center justify-center">
                      <img
                        src={previewUrl}
                        alt={selectedFile?.name ?? 'Uploaded'}
                        className="max-w-full max-h-80 object-contain"
                      />
                    </div>
                    <p className="text-xs text-gray-400 mt-2">
                      The original image is never modified. Analysis runs entirely in your browser.
                    </p>
                  </div>
                )}
              </div>

              {/* Right: Results */}
              <div ref={resultRef} className="space-y-4">
                {isAnalyzing && (
                  <div className="bg-white rounded-xl border border-gray-200 p-8 flex flex-col items-center justify-center">
                    <svg className="animate-spin h-10 w-10 text-blue-600 mb-4" viewBox="0 0 24 24">
                      <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" fill="none" />
                      <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4z" />
                    </svg>
                    <p className="text-sm font-medium text-gray-600">Analyzing image...</p>
                    <p className="text-xs text-gray-400 mt-1">Extracting features and running ML model</p>
                  </div>
                )}

                {!isAnalyzing && !analysisResult && !analysisError && (
                  <div className="bg-white rounded-xl border border-gray-200 p-8 flex flex-col items-center justify-center text-center">
                    <div className="w-12 h-12 rounded-full bg-gray-100 flex items-center justify-center mb-3">
                      <BarChart3 className="w-6 h-6 text-gray-300" />
                    </div>
                    <p className="text-sm font-medium text-gray-500">No analysis yet</p>
                    <p className="text-xs text-gray-400 mt-1">Upload an image and click "Analyze Image" to see results</p>
                  </div>
                )}

                {!isAnalyzing && analysisError && !analysisResult && (
                  <div className="bg-white rounded-xl border border-gray-200">
                    <ErrorState
                      title="Analysis Failed"
                      message={analysisError}
                      onRetry={() => setAnalysisError(null)}
                    />
                  </div>
                )}

                {analysisResult && !isAnalyzing && (
                  <>
                    <ResultOverview result={analysisResult} />

                    <div className="bg-white rounded-xl border border-gray-200 p-5">
                      <h3 className="text-sm font-semibold text-gray-700 mb-3">Detected Issues</h3>
                      <IssueList issues={analysisResult.issues} />
                    </div>

                    <div className="bg-white rounded-xl border border-gray-200 p-5">
                      <h3 className="text-sm font-semibold text-gray-700 mb-3">Image Statistics</h3>
                      <StatisticsPanel stats={analysisResult.statistics} />
                    </div>

                    <div className="bg-white rounded-xl border border-gray-200 p-5">
                      <h3 className="text-sm font-semibold text-gray-700 mb-2">Explanation</h3>
                      <p className="text-sm text-gray-600 leading-relaxed">{analysisResult.explanation}</p>
                    </div>
                  </>
                )}
              </div>
            </div>
          </div>
        )}

        {/* History Tab */}
        {activeTab === 'history' && (
          <div className="bg-white rounded-xl border border-gray-200 p-5">
            <div className="flex items-center justify-between mb-4">
              <h2 className="text-base font-semibold text-gray-800 flex items-center gap-2">
                <History className="w-4 h-4 text-gray-400" />
                Analysis History
              </h2>
              <button
                onClick={loadHistory}
                className="text-sm text-blue-600 hover:text-blue-700"
              >
                Refresh
              </button>
            </div>
            <HistoryPanel
              analyses={history}
              onSelect={handleSelectFromHistory}
              onDelete={handleDelete}
              isLoading={historyLoading}
            />
          </div>
        )}

        {/* Model Info Tab */}
        {activeTab === 'model' && (
          <div className="bg-white rounded-xl border border-gray-200 p-5 max-w-3xl mx-auto">
            <h2 className="text-base font-semibold text-gray-800 mb-4 flex items-center gap-2">
              <Info className="w-4 h-4 text-gray-400" />
              Model Information
            </h2>

            {modelError && (
              <div className="mb-4">
                <ErrorState title="Model Error" message={modelError} onRetry={() => window.location.reload()} />
              </div>
            )}

            <ModelInfoPanel
              modelVersion={MODEL_VERSION}
              modelLoaded={modelLoaded}
              dbConnected={dbConnected}
              metrics={metrics}
              featureImportance={featureImportance}
              isTraining={isTraining}
              trainingProgress={trainingProgress}
              onRetrain={handleRetrain}
              trainedJustNow={trainedJustNow}
            />
          </div>
        )}
      </main>

      <footer className="border-t border-gray-200 mt-12 py-6">
        <div className="max-w-6xl mx-auto px-4 sm:px-6 text-center">
          <p className="text-xs text-gray-400">
            AI Image Quality & Defect Detection — Built with React, TensorFlow.js, and Supabase.
            All analysis runs locally in the browser. No external AI APIs used.
          </p>
        </div>
      </footer>
    </div>
  );
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

function TabButton({
  active,
  onClick,
  icon: Icon,
  label,
}: {
  active: boolean;
  onClick: () => void;
  icon: typeof Upload;
  label: string;
}) {
  return (
    <button
      onClick={onClick}
      className={`
        flex items-center gap-2 px-4 py-2.5 text-sm font-medium border-b-2 transition-colors
        ${active
          ? 'border-blue-600 text-blue-600'
          : 'border-transparent text-gray-500 hover:text-gray-700 hover:border-gray-300'
        }
      `}
    >
      <Icon className="w-4 h-4" />
      {label}
    </button>
  );
}

async function createThumbnail(file: File, maxDim: number): Promise<string> {
  const dataUrl = await new Promise<string>((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result as string);
    reader.onerror = () => reject(new Error('Failed to read file'));
    reader.readAsDataURL(file);
  });

  const img = await new Promise<HTMLImageElement>((resolve, reject) => {
    const i = new Image();
    i.onload = () => resolve(i);
    i.onerror = () => reject(new Error('Failed to load image'));
    i.src = dataUrl;
  });

  let { width, height } = img;
  if (width > maxDim || height > maxDim) {
    const scale = maxDim / Math.max(width, height);
    width = Math.round(width * scale);
    height = Math.round(height * scale);
  }

  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d')!;
  ctx.drawImage(img, 0, 0, width, height);
  return canvas.toDataURL('image/jpeg', 0.7);
}
