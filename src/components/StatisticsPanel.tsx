import type { ImageStatistics } from './types';

interface StatisticsPanelProps {
  stats: ImageStatistics;
}

interface StatBarProps {
  label: string;
  value: number;
  max: number;
  unit?: string;
  displayValue?: string;
  color: string;
}

function StatBar({ label, value, max, unit, displayValue, color }: StatBarProps) {
  const pct = Math.min(100, (value / max) * 100);
  return (
    <div>
      <div className="flex items-center justify-between mb-1">
        <span className="text-sm font-medium text-gray-600">{label}</span>
        <span className="text-sm font-semibold text-gray-800">
          {displayValue ?? value.toFixed(2)}{unit && ` ${unit}`}
        </span>
      </div>
      <div className="h-2 bg-gray-200 rounded-full overflow-hidden">
        <div
          className={`h-full rounded-full ${color} transition-all duration-700 ease-out`}
          style={{ width: `${pct}%` }}
        />
      </div>
    </div>
  );
}

export default function StatisticsPanel({ stats }: StatisticsPanelProps) {
  return (
    <div className="space-y-4">
      <div className="grid grid-cols-2 gap-3">
        <div className="p-3 rounded-lg bg-gray-50 border border-gray-200">
          <p className="text-xs text-gray-500 mb-0.5">Resolution</p>
          <p className="text-sm font-semibold text-gray-800">{stats.resolution}</p>
        </div>
        <div className="p-3 rounded-lg bg-gray-50 border border-gray-200">
          <p className="text-xs text-gray-500 mb-0.5">Edge Density</p>
          <p className="text-sm font-semibold text-gray-800">
            {(stats.edgeDensity * 100).toFixed(1)}%
          </p>
        </div>
        <div className="p-3 rounded-lg bg-gray-50 border border-gray-200">
          <p className="text-xs text-gray-500 mb-0.5">Texture</p>
          <p className="text-sm font-semibold text-gray-800">{stats.texture.toFixed(2)}</p>
        </div>
        <div className="p-3 rounded-lg bg-gray-50 border border-gray-200">
          <p className="text-xs text-gray-500 mb-0.5">Saturation</p>
          <p className="text-sm font-semibold text-gray-800">
            {(stats.saturation * 100).toFixed(1)}%
          </p>
        </div>
      </div>

      <div className="space-y-3 pt-2">
        <StatBar
          label="Sharpness"
          value={stats.sharpness}
          max={500}
          displayValue={stats.sharpness.toFixed(1)}
          color="bg-blue-500"
        />
        <StatBar
          label="Brightness"
          value={stats.brightness}
          max={1}
          displayValue={`${(stats.brightness * 100).toFixed(1)}%`}
          color="bg-amber-500"
        />
        <StatBar
          label="Contrast"
          value={stats.contrast}
          max={1}
          displayValue={`${(stats.contrast * 100).toFixed(1)}%`}
          color="bg-emerald-500"
        />
        <StatBar
          label="Noise Level"
          value={stats.noise}
          max={30}
          displayValue={stats.noise.toFixed(2)}
          color="bg-purple-500"
        />
      </div>
    </div>
  );
}
