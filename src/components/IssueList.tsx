import { Focus, Sun, SunDim, Waves, FileWarning, AlertOctagon, Check } from 'lucide-react';
import type { DetectedIssue, IssueType } from './types';

interface IssueListProps {
  issues: DetectedIssue[];
}

const ISSUE_CONFIG: Record<
  IssueType,
  { icon: typeof Blur; label: string; color: string; bg: string; border: string }
> = {
  blur: { icon: Focus, label: 'Blur', color: 'text-blue-600', bg: 'bg-blue-50', border: 'border-blue-200' },
  underexposure: { icon: SunDim, label: 'Underexposure', color: 'text-indigo-600', bg: 'bg-indigo-50', border: 'border-indigo-200' },
  overexposure: { icon: Sun, label: 'Overexposure', color: 'text-orange-600', bg: 'bg-orange-50', border: 'border-orange-200' },
  noise: { icon: Waves, label: 'Noise', color: 'text-purple-600', bg: 'bg-purple-50', border: 'border-purple-200' },
  corruption: { icon: FileWarning, label: 'Corruption', color: 'text-red-600', bg: 'bg-red-50', border: 'border-red-200' },
  potential_defect: { icon: AlertOctagon, label: 'Potential Defect', color: 'text-rose-600', bg: 'bg-rose-50', border: 'border-rose-200' },
};

const SEVERITY_CONFIG = {
  LOW: { label: 'Low', color: 'bg-yellow-100 text-yellow-800' },
  MEDIUM: { label: 'Medium', color: 'bg-orange-100 text-orange-800' },
  HIGH: { label: 'High', color: 'bg-red-100 text-red-800' },
};

const ALL_ISSUES: IssueType[] = ['blur', 'underexposure', 'overexposure', 'noise', 'corruption', 'potential_defect'];

export default function IssueList({ issues }: IssueListProps) {
  const detectedTypes = new Set(issues.map((i) => i.type));
  const passedIssues = ALL_ISSUES.filter((t) => !detectedTypes.has(t));

  return (
    <div className="space-y-3">
      {issues.length > 0 && (
        <div className="space-y-3">
          <h4 className="text-sm font-semibold text-gray-700">Detected Issues</h4>
          {issues.map((issue, idx) => {
            const config = ISSUE_CONFIG[issue.type];
            const Icon = config.icon;
            const sev = SEVERITY_CONFIG[issue.severity];
            return (
              <div
                key={`${issue.type}-${idx}`}
                className={`p-4 rounded-lg border ${config.border} ${config.bg}`}
              >
                <div className="flex items-start gap-3">
                  <Icon className={`w-5 h-5 ${config.color} flex-shrink-0 mt-0.5`} />
                  <div className="flex-1 min-w-0">
                    <div className="flex items-center justify-between gap-2 mb-1">
                      <span className="font-semibold text-gray-800">{config.label}</span>
                      <div className="flex items-center gap-2">
                        <span className={`px-2 py-0.5 text-xs font-medium rounded-full ${sev.color}`}>
                          {sev.label}
                        </span>
                        <span className="text-xs text-gray-500">
                          {(issue.confidence * 100).toFixed(0)}% confidence
                        </span>
                      </div>
                    </div>
                    <div className="flex items-center gap-3 text-xs text-gray-500 mb-1.5">
                      <span>Measured value: {issue.value}</span>
                    </div>
                    <p className="text-sm text-gray-600">{issue.explanation}</p>
                  </div>
                </div>
              </div>
            );
          })}
        </div>
      )}

      {passedIssues.length > 0 && (
        <div className="space-y-2">
          <h4 className="text-sm font-semibold text-gray-500">Passed Checks</h4>
          <div className="grid grid-cols-2 md:grid-cols-3 gap-2">
            {passedIssues.map((type) => {
              const config = ISSUE_CONFIG[type];
              return (
                <div
                  key={type}
                  className="flex items-center gap-2 p-2.5 rounded-lg bg-gray-50 border border-gray-200"
                >
                  <Check className="w-4 h-4 text-emerald-500 flex-shrink-0" />
                  <span className="text-sm text-gray-500">{config.label}</span>
                </div>
              );
            })}
          </div>
        </div>
      )}

      {issues.length === 0 && passedIssues.length === ALL_ISSUES.length && (
        <div className="p-6 rounded-lg bg-emerald-50 border border-emerald-200 text-center">
          <Check className="w-8 h-8 text-emerald-500 mx-auto mb-2" />
          <p className="text-sm font-medium text-emerald-700">
            No quality issues detected. The image passed all checks.
          </p>
        </div>
      )}
    </div>
  );
}
