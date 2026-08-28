import { Brain, Cpu, Database, Activity, BarChart3, RefreshCw, CheckCircle2, XCircle } from 'lucide-react';
import { useState } from 'react';
import type { EvaluationMetrics, FeatureImportance, TrainingProgress } from './types';

interface ModelInfoPanelProps {
  modelVersion: string;
  modelLoaded: boolean;
  dbConnected: boolean;
  metrics: EvaluationMetrics | null;
  featureImportance: FeatureImportance[];
  isTraining: boolean;
  trainingProgress: TrainingProgress | null;
  onRetrain: () => void;
  trainedJustNow: boolean;
}

export default function ModelInfoPanel({
  modelVersion,
  modelLoaded,
  dbConnected,
  metrics,
  featureImportance,
  isTraining,
  trainingProgress,
  onRetrain,
  trainedJustNow,
}: ModelInfoPanelProps) {
  const [showDetails, setShowDetails] = useState(false);

  return (
    <div className="space-y-4">
      {/* Status badges */}
      <div className="flex flex-wrap gap-2">
        <div className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium ${modelLoaded ? 'bg-emerald-50 text-emerald-700 border border-emerald-200' : 'bg-gray-100 text-gray-500 border border-gray-200'}`}>
          {modelLoaded ? <CheckCircle2 className="w-3.5 h-3.5" /> : <XCircle className="w-3.5 h-3.5" />}
          Model {modelLoaded ? 'Loaded' : 'Not Loaded'}
        </div>
        <div className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium ${dbConnected ? 'bg-emerald-50 text-emerald-700 border border-emerald-200' : 'bg-red-50 text-red-700 border border-red-200'}`}>
          <Database className="w-3.5 h-3.5" />
          Database {dbConnected ? 'Connected' : 'Disconnected'}
        </div>
        <div className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium bg-blue-50 text-blue-700 border border-blue-200">
          <Cpu className="w-3.5 h-3.5" />
          {modelVersion}
        </div>
      </div>

      {/* Architecture summary */}
      <div className="p-4 rounded-lg bg-gray-50 border border-gray-200">
        <div className="flex items-center gap-2 mb-3">
          <Brain className="w-4 h-4 text-gray-600" />
          <h4 className="text-sm font-semibold text-gray-700">Model Architecture</h4>
        </div>
        <div className="space-y-1 text-xs text-gray-600">
          <p><span className="font-medium">Type:</span> Feedforward Neural Network (TensorFlow.js)</p>
          <p><span className="font-medium">Input:</span> 11 normalized image-quality features</p>
          <p><span className="font-medium">Layers:</span> Dense(32, ReLU) → BatchNorm → Dropout(0.2) → Dense(16, ReLU) → BatchNorm → Dropout(0.2) → Dense(3, Softmax)</p>
          <p><span className="font-medium">Output:</span> 3 classes — ACCEPTABLE, DEGRADED, DEFECTIVE</p>
          <p><span className="font-medium">Training:</span> Adam optimizer, categorical crossentropy, 40 epochs</p>
          <p><span className="font-medium">Dataset:</span> Synthetic — procedurally generated base images with 16 degradation variants</p>
        </div>
      </div>

      {/* Training progress */}
      {isTraining && trainingProgress && (
        <div className="p-4 rounded-lg bg-blue-50 border border-blue-200">
          <div className="flex items-center gap-2 mb-3">
            <Activity className="w-4 h-4 text-blue-600 animate-pulse" />
            <h4 className="text-sm font-semibold text-blue-700">Training in Progress</h4>
          </div>
          <div className="space-y-2">
            <div className="flex items-center justify-between text-xs text-blue-600">
              <span>Epoch {trainingProgress.epoch} / {trainingProgress.totalEpochs}</span>
              <span>{(trainingProgress.accuracy * 100).toFixed(1)}% acc</span>
            </div>
            <div className="h-2 bg-blue-200 rounded-full overflow-hidden">
              <div
                className="h-full bg-blue-600 rounded-full transition-all duration-300"
                style={{ width: `${(trainingProgress.epoch / trainingProgress.totalEpochs) * 100}%` }}
              />
            </div>
            <div className="flex justify-between text-xs text-blue-500">
              <span>Loss: {trainingProgress.loss.toFixed(4)}</span>
              <span>Val Loss: {trainingProgress.valLoss.toFixed(4)}</span>
            </div>
          </div>
        </div>
      )}

      {/* Evaluation metrics */}
      {metrics && (
        <div className="p-4 rounded-lg bg-white border border-gray-200">
          <div className="flex items-center gap-2 mb-3">
            <BarChart3 className="w-4 h-4 text-gray-600" />
            <h4 className="text-sm font-semibold text-gray-700">Evaluation Results {trainedJustNow && '(Fresh)'}</h4>
          </div>
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 mb-4">
            <MetricCard label="Accuracy" value={metrics.accuracy} color="text-emerald-600" />
            <MetricCard label="Precision" value={metrics.precision} color="text-blue-600" />
            <MetricCard label="Recall" value={metrics.recall} color="text-amber-600" />
            <MetricCard label="F1 Score" value={metrics.f1Score} color="text-purple-600" />
          </div>

          {/* Confusion matrix */}
          <div className="mb-4">
            <p className="text-xs font-medium text-gray-500 mb-2">Confusion Matrix (rows: true, columns: predicted)</p>
            <div className="overflow-x-auto">
              <table className="text-xs">
                <thead>
                  <tr>
                    <th className="px-2 py-1"></th>
                    <th className="px-3 py-1 font-medium text-gray-500">Acc.</th>
                    <th className="px-3 py-1 font-medium text-gray-500">Deg.</th>
                    <th className="px-3 py-1 font-medium text-gray-500">Def.</th>
                  </tr>
                </thead>
                <tbody>
                  {['ACCEPTABLE', 'DEGRADED', 'DEFECTIVE'].map((label, i) => (
                    <tr key={label}>
                      <td className="px-2 py-1 font-medium text-gray-500 text-right">{label.slice(0, 3)}.</td>
                      {metrics.confusionMatrix[i].map((val, j) => (
                        <td key={j} className="px-3 py-1">
                          <span className={`inline-block w-8 text-center py-1 rounded font-semibold ${
                            i === j ? 'bg-emerald-100 text-emerald-700' : val > 0 ? 'bg-red-50 text-red-600' : 'bg-gray-50 text-gray-400'
                          }`}>
                            {val}
                          </span>
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          {/* Per-class metrics */}
          <div className="space-y-1.5">
            <p className="text-xs font-medium text-gray-500 mb-1">Per-Class Metrics</p>
            {['ACCEPTABLE', 'DEGRADED', 'DEFECTIVE'].map((label, i) => (
              <div key={label} className="flex items-center gap-3 text-xs">
                <span className="w-20 font-medium text-gray-600">{label}</span>
                <span className="text-gray-500">P: {(metrics.perClassPrecision[i] * 100).toFixed(0)}%</span>
                <span className="text-gray-500">R: {(metrics.perClassRecall[i] * 100).toFixed(0)}%</span>
                <span className="text-gray-500">F1: {(metrics.perClassF1[i] * 100).toFixed(0)}%</span>
                <span className="text-gray-400">({metrics.support[i]} samples)</span>
              </div>
            ))}
          </div>

          <p className="text-xs text-gray-400 mt-3">
            Evaluated on {metrics.totalSamples} unseen test samples. Metrics are computed from actual model predictions — not fabricated.
          </p>
        </div>
      )}

      {/* Feature importance */}
      {featureImportance.length > 0 && (
        <div className="p-4 rounded-lg bg-white border border-gray-200">
          <div className="flex items-center gap-2 mb-3">
            <BarChart3 className="w-4 h-4 text-gray-600" />
            <h4 className="text-sm font-semibold text-gray-700">Feature Importance</h4>
          </div>
          <div className="space-y-2">
            {featureImportance.map((fi) => (
              <div key={fi.feature}>
                <div className="flex items-center justify-between text-xs mb-0.5">
                  <span className="text-gray-600">{fi.feature}</span>
                  <span className="text-gray-400">{(fi.importance * 100).toFixed(0)}%</span>
                </div>
                <div className="h-1.5 bg-gray-200 rounded-full overflow-hidden">
                  <div
                    className="h-full bg-gradient-to-r from-blue-400 to-blue-600 rounded-full"
                    style={{ width: `${fi.importance * 100}%` }}
                  />
                </div>
              </div>
            ))}
          </div>
          <p className="text-xs text-gray-400 mt-2">
            Importance estimated from input-layer weight magnitudes (L1 norm).
          </p>
        </div>
      )}

      {/* Retrain button */}
      <div className="flex items-center gap-3">
        <button
          onClick={onRetrain}
          disabled={isTraining}
          className="inline-flex items-center gap-2 px-4 py-2 text-sm font-medium text-blue-600 bg-blue-50 border border-blue-200 rounded-lg hover:bg-blue-100 disabled:opacity-50 transition-colors"
        >
          <RefreshCw className={`w-4 h-4 ${isTraining ? 'animate-spin' : ''}`} />
          {isTraining ? 'Training...' : 'Retrain Model'}
        </button>
        <button
          onClick={() => setShowDetails(!showDetails)}
          className="text-sm text-gray-500 hover:text-gray-700"
        >
          {showDetails ? 'Hide' : 'Show'} pipeline details
        </button>
      </div>

      {showDetails && (
        <div className="p-4 rounded-lg bg-gray-50 border border-gray-200 text-xs text-gray-600 space-y-1">
          <p className="font-semibold text-gray-700 mb-1">Analysis Pipeline:</p>
          <p>1. Validate file (type, size, decode)</p>
          <p>2. Preprocess image (downscale to 256px max)</p>
          <p>3. Extract 11 image-quality features (sharpness, brightness, contrast, noise, etc.)</p>
          <p>4. Run TensorFlow.js model → class probabilities</p>
          <p>5. Rule-based issue detection (blur, exposure, noise, corruption, defect)</p>
          <p>6. Calculate quality score (50% ML + 50% rule-based)</p>
          <p>7. Generate human-readable explanation</p>
          <p>8. Save result to Supabase database</p>
          <p>9. Return structured JSON response</p>
        </div>
      )}
    </div>
  );
}

function MetricCard({ label, value, color }: { label: string; value: number; color: string }) {
  return (
    <div className="p-3 rounded-lg bg-gray-50 border border-gray-200 text-center">
      <p className="text-xs text-gray-500 mb-1">{label}</p>
      <p className={`text-lg font-bold ${color}`}>{(value * 100).toFixed(1)}%</p>
    </div>
  );
}
