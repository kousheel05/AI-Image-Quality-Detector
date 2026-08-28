import { CheckCircle, AlertTriangle, XCircle } from 'lucide-react';
import type { AnalysisResult } from './types';

interface ResultOverviewProps {
  result: AnalysisResult;
}

const LABEL_CONFIG = {
  ACCEPTABLE: {
    icon: CheckCircle,
    color: 'text-emerald-600',
    bg: 'bg-emerald-50',
    border: 'border-emerald-200',
    ring: 'ring-emerald-500',
    label: 'ACCEPTABLE',
  },
  DEGRADED: {
    icon: AlertTriangle,
    color: 'text-amber-600',
    bg: 'bg-amber-50',
    border: 'border-amber-200',
    ring: 'ring-amber-500',
    label: 'DEGRADED',
  },
  DEFECTIVE: {
    icon: XCircle,
    color: 'text-red-600',
    bg: 'bg-red-50',
    border: 'border-red-200',
    ring: 'ring-red-500',
    label: 'DEFECTIVE',
  },
};

export default function ResultOverview({ result }: ResultOverviewProps) {
  const config = LABEL_CONFIG[result.qualityLabel] ?? LABEL_CONFIG.DEFECTIVE;
  const Icon = config.icon;
  const score = result.qualityScore;

  // Determine score color
  const scoreColor =
    score >= 75 ? 'text-emerald-600' : score >= 50 ? 'text-amber-600' : 'text-red-600';

  // Circular progress
  const circumference = 2 * Math.PI * 54;
  const offset = circumference - (score / 100) * circumference;
  const strokeColor = score >= 75 ? '#10b981' : score >= 50 ? '#f59e0b' : '#ef4444';

  return (
    <div className={`p-6 rounded-xl border-2 ${config.border} ${config.bg}`}>
      <div className="flex flex-col md:flex-row items-center gap-6">
        {/* Circular score */}
        <div className="relative flex-shrink-0">
          <svg width="128" height="128" className="transform -rotate-90">
            <circle
              cx="64" cy="64" r="54"
              fill="none"
              stroke="#e5e7eb"
              strokeWidth="8"
            />
            <circle
              cx="64" cy="64" r="54"
              fill="none"
              stroke={strokeColor}
              strokeWidth="8"
              strokeLinecap="round"
              strokeDasharray={circumference}
              strokeDashoffset={offset}
              style={{ transition: 'stroke-dashoffset 0.8s ease-in-out' }}
            />
          </svg>
          <div className="absolute inset-0 flex flex-col items-center justify-center">
            <span className={`text-3xl font-bold ${scoreColor}`}>{score}</span>
            <span className="text-xs text-gray-500">/ 100</span>
          </div>
        </div>

        {/* Label + confidence */}
        <div className="flex-1 text-center md:text-left">
          <div className="flex items-center justify-center md:justify-start gap-2 mb-2">
            <Icon className={`w-6 h-6 ${config.color}`} />
            <span className={`text-2xl font-bold ${config.color}`}>
              {config.label}
            </span>
          </div>
          <p className="text-sm text-gray-600 mb-3">
            {result.explanation.split('.')[0]}.
          </p>
          <div className="flex flex-wrap items-center justify-center md:justify-start gap-3">
            <span className="px-3 py-1 text-xs font-medium bg-white border border-gray-200 rounded-full text-gray-600">
              Model: {result.modelVersion}
            </span>
            <span className="px-3 py-1 text-xs font-medium bg-white border border-gray-200 rounded-full text-gray-600">
              Confidence: {(result.modelPrediction.confidence * 100).toFixed(0)}%
            </span>
            <span className="px-3 py-1 text-xs font-medium bg-white border border-gray-200 rounded-full text-gray-600">
              {result.issues.length} issue{result.issues.length !== 1 ? 's' : ''} detected
            </span>
          </div>
        </div>
      </div>
    </div>
  );
}
