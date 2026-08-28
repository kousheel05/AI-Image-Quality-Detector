import { Clock, Search, Trash2, Eye, ImageOff } from 'lucide-react';
import { useState } from 'react';
import type { AnalysisResult } from './types';

interface HistoryPanelProps {
  analyses: AnalysisResult[];
  onSelect: (analysis: AnalysisResult) => void;
  onDelete: (id: string) => void;
  isLoading: boolean;
}

const LABEL_BADGE = {
  ACCEPTABLE: 'bg-emerald-100 text-emerald-700',
  DEGRADED: 'bg-amber-100 text-amber-700',
  DEFECTIVE: 'bg-red-100 text-red-700',
};

function formatDate(iso: string): string {
  const d = new Date(iso);
  return d.toLocaleDateString('en-US', { month: 'short', day: 'numeric' }) +
    ' ' + d.toLocaleTimeString('en-US', { hour: '2-digit', minute: '2-digit' });
}

export default function HistoryPanel({ analyses, onSelect, onDelete, isLoading }: HistoryPanelProps) {
  const [search, setSearch] = useState('');
  const [filter, setFilter] = useState<string>('ALL');

  const filtered = analyses.filter((a) => {
    const matchesSearch = a.filename.toLowerCase().includes(search.toLowerCase());
    const matchesFilter = filter === 'ALL' || a.qualityLabel === filter;
    return matchesSearch && matchesFilter;
  });

  return (
    <div className="space-y-4">
      <div className="flex flex-col sm:flex-row gap-3">
        <div className="relative flex-1">
          <Search className="absolute left-3 top-1/2 -translate-y-1/2 w-4 h-4 text-gray-400" />
          <input
            type="text"
            placeholder="Search by filename..."
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            className="w-full pl-10 pr-4 py-2 text-sm border border-gray-200 rounded-lg focus:outline-none focus:ring-2 focus:ring-blue-500"
          />
        </div>
        <select
          value={filter}
          onChange={(e) => setFilter(e.target.value)}
          className="px-3 py-2 text-sm border border-gray-200 rounded-lg focus:outline-none focus:ring-2 focus:ring-blue-500 bg-white"
        >
          <option value="ALL">All Labels</option>
          <option value="ACCEPTABLE">Acceptable</option>
          <option value="DEGRADED">Degraded</option>
          <option value="DEFECTIVE">Defective</option>
        </select>
      </div>

      {isLoading ? (
        <div className="flex items-center justify-center py-12">
          <div className="flex items-center gap-2 text-gray-500">
            <svg className="animate-spin h-5 w-5" viewBox="0 0 24 24">
              <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" fill="none" />
              <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4z" />
            </svg>
            Loading history...
          </div>
        </div>
      ) : filtered.length === 0 ? (
        <div className="flex flex-col items-center justify-center py-16 text-center">
          <ImageOff className="w-12 h-12 text-gray-300 mb-3" />
          <p className="text-sm font-medium text-gray-500">
            {analyses.length === 0 ? 'No analyses yet' : 'No results match your filters'}
          </p>
          <p className="text-xs text-gray-400 mt-1">
            {analyses.length === 0 ? 'Upload an image to get started' : 'Try a different search or filter'}
          </p>
        </div>
      ) : (
        <div className="overflow-x-auto">
          <table className="w-full text-sm">
            <thead>
              <tr className="border-b border-gray-200 text-left">
                <th className="px-3 py-2 font-medium text-gray-500">Image</th>
                <th className="px-3 py-2 font-medium text-gray-500">Filename</th>
                <th className="px-3 py-2 font-medium text-gray-500 hidden md:table-cell">Date</th>
                <th className="px-3 py-2 font-medium text-gray-500">Score</th>
                <th className="px-3 py-2 font-medium text-gray-500">Label</th>
                <th className="px-3 py-2 font-medium text-gray-500 hidden sm:table-cell">Issues</th>
                <th className="px-3 py-2 font-medium text-gray-500 text-right">Actions</th>
              </tr>
            </thead>
            <tbody>
              {filtered.map((a) => (
                <tr
                  key={a.id}
                  className="border-b border-gray-100 hover:bg-gray-50 transition-colors"
                >
                  <td className="px-3 py-2">
                    {a.imageData ? (
                      <img
                        src={a.imageData}
                        alt={a.filename}
                        className="w-10 h-10 object-cover rounded border border-gray-200"
                      />
                    ) : (
                      <div className="w-10 h-10 rounded bg-gray-100 flex items-center justify-center">
                        <ImageOff className="w-4 h-4 text-gray-300" />
                      </div>
                    )}
                  </td>
                  <td className="px-3 py-2 max-w-[160px] truncate font-medium text-gray-700">
                    {a.filename}
                  </td>
                  <td className="px-3 py-2 text-gray-500 hidden md:table-cell whitespace-nowrap">
                    {a.createdAt ? formatDate(a.createdAt) : '—'}
                  </td>
                  <td className="px-3 py-2">
                    <span className="font-semibold text-gray-800">{a.qualityScore}</span>
                    <span className="text-gray-400 text-xs">/100</span>
                  </td>
                  <td className="px-3 py-2">
                    <span className={`px-2 py-0.5 text-xs font-medium rounded-full ${LABEL_BADGE[a.qualityLabel] ?? 'bg-gray-100 text-gray-700'}`}>
                      {a.qualityLabel}
                    </span>
                  </td>
                  <td className="px-3 py-2 text-gray-500 hidden sm:table-cell">
                    {a.issues.length}
                  </td>
                  <td className="px-3 py-2">
                    <div className="flex items-center justify-end gap-1">
                      <button
                        onClick={() => onSelect(a)}
                        title="View details"
                        className="p-1.5 rounded text-gray-400 hover:text-blue-600 hover:bg-blue-50 transition-colors"
                      >
                        <Eye className="w-4 h-4" />
                      </button>
                      <button
                        onClick={() => a.id && onDelete(a.id)}
                        title="Delete"
                        className="p-1.5 rounded text-gray-400 hover:text-red-600 hover:bg-red-50 transition-colors"
                      >
                        <Trash2 className="w-4 h-4" />
                      </button>
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
