import { ScanEye, Github, Activity } from 'lucide-react';

interface HeaderProps {
  modelLoaded: boolean;
  dbConnected: boolean;
}

export default function Header({ modelLoaded, dbConnected }: HeaderProps) {
  return (
    <header className="border-b border-gray-200 bg-white/80 backdrop-blur-sm sticky top-0 z-10">
      <div className="max-w-6xl mx-auto px-4 sm:px-6 py-4">
        <div className="flex items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <div className="w-10 h-10 rounded-xl bg-gradient-to-br from-blue-600 to-cyan-500 flex items-center justify-center shadow-lg shadow-blue-600/20">
              <ScanEye className="w-6 h-6 text-white" />
            </div>
            <div>
              <h1 className="text-lg sm:text-xl font-bold text-gray-900 leading-tight">
                AI Image Quality & Defect Detection
              </h1>
              <p className="text-xs sm:text-sm text-gray-500 hidden sm:block">
                Upload an image to automatically evaluate its visual quality.
              </p>
            </div>
          </div>

          <div className="flex items-center gap-3">
            <div className="flex items-center gap-1.5">
              <span className={`w-2 h-2 rounded-full ${modelLoaded ? 'bg-emerald-500' : 'bg-gray-300'} ${modelLoaded ? 'animate-pulse' : ''}`} />
              <span className="text-xs text-gray-500 hidden sm:inline">AI Model</span>
            </div>
            <div className="flex items-center gap-1.5">
              <span className={`w-2 h-2 rounded-full ${dbConnected ? 'bg-emerald-500' : 'bg-red-400'}`} />
              <span className="text-xs text-gray-500 hidden sm:inline">Database</span>
            </div>
            <a
              href="https://github.com"
              target="_blank"
              rel="noopener noreferrer"
              className="p-2 rounded-lg text-gray-400 hover:text-gray-600 hover:bg-gray-100 transition-colors"
            >
              <Github className="w-5 h-5" />
            </a>
          </div>
        </div>
      </div>
    </header>
  );
}
