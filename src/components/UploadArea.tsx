import { Upload, Image as ImageIcon, AlertCircle, X } from 'lucide-react';
import { useCallback, useRef, useState } from 'react';

interface UploadAreaProps {
  onFileSelected: (file: File) => void;
  selectedFile: File | null;
  previewUrl: string | null;
  onClear: () => void;
  onAnalyze: () => void;
  isAnalyzing: boolean;
  error: string | null;
}

const MAX_FILE_SIZE = 10 * 1024 * 1024; // 10 MB
const ACCEPTED_TYPES = ['image/jpeg', 'image/png', 'image/webp', 'image/bmp', 'image/gif'];

export default function UploadArea({
  onFileSelected,
  selectedFile,
  previewUrl,
  onClear,
  onAnalyze,
  isAnalyzing,
  error,
}: UploadAreaProps) {
  const [isDragging, setIsDragging] = useState(false);
  const [localError, setLocalError] = useState<string | null>(null);
  const inputRef = useRef<HTMLInputElement>(null);

  const validateFile = useCallback((file: File): string | null => {
    if (!ACCEPTED_TYPES.includes(file.type)) {
      return `Unsupported file type: ${file.type || 'unknown'}. Please use JPEG, PNG, WebP, BMP, or GIF.`;
    }
    if (file.size > MAX_FILE_SIZE) {
      return `File too large (${(file.size / 1024 / 1024).toFixed(1)} MB). Maximum size is 10 MB.`;
    }
    if (file.size === 0) {
      return 'File appears to be empty.';
    }
    return null;
  }, []);

  const handleFile = useCallback(
    (file: File) => {
      setLocalError(null);
      const err = validateFile(file);
      if (err) {
        setLocalError(err);
        return;
      }
      onFileSelected(file);
    },
    [onFileSelected, validateFile]
  );

  const handleDrop = useCallback(
    (e: React.DragEvent) => {
      e.preventDefault();
      setIsDragging(false);
      const file = e.dataTransfer.files[0];
      if (file) handleFile(file);
    },
    [handleFile]
  );

  const handleDragOver = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    setIsDragging(true);
  }, []);

  const handleDragLeave = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    setIsDragging(false);
  }, []);

  const formatSize = (bytes: number) => {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / 1024 / 1024).toFixed(1)} MB`;
  };

  const displayError = error || localError;

  return (
    <div className="space-y-4">
      {!selectedFile ? (
        <div
          onDrop={handleDrop}
          onDragOver={handleDragOver}
          onDragLeave={handleDragLeave}
          onClick={() => inputRef.current?.click()}
          className={`
            relative border-2 border-dashed rounded-xl p-12 text-center cursor-pointer
            transition-all duration-200
            ${isDragging
              ? 'border-blue-500 bg-blue-50 scale-[1.01]'
              : 'border-gray-300 bg-gray-50 hover:border-blue-400 hover:bg-blue-50/50'
            }
          `}
        >
          <input
            ref={inputRef}
            type="file"
            accept={ACCEPTED_TYPES.join(',')}
            className="hidden"
            onChange={(e) => {
              const file = e.target.files?.[0];
              if (file) handleFile(file);
            }}
          />
          <div className="flex flex-col items-center gap-3">
            <div className="w-16 h-16 rounded-full bg-blue-100 flex items-center justify-center">
              <Upload className="w-8 h-8 text-blue-600" />
            </div>
            <div>
              <p className="text-lg font-semibold text-gray-800">
                Drag and drop an image here
              </p>
              <p className="text-sm text-gray-500 mt-1">
                or click to browse files
              </p>
            </div>
            <div className="flex flex-wrap items-center justify-center gap-2 mt-2">
              {['JPEG', 'PNG', 'WebP', 'BMP', 'GIF'].map((fmt) => (
                <span
                  key={fmt}
                  className="px-2 py-0.5 text-xs font-medium bg-gray-200 text-gray-600 rounded"
                >
                  {fmt}
                </span>
              ))}
              <span className="px-2 py-0.5 text-xs font-medium bg-gray-200 text-gray-600 rounded">
                Max 10 MB
              </span>
            </div>
          </div>
        </div>
      ) : (
        <div className="space-y-4">
          <div className="flex items-start gap-4 p-4 bg-white border border-gray-200 rounded-xl">
            {previewUrl && (
              <img
                src={previewUrl}
                alt="Preview"
                className="w-24 h-24 object-cover rounded-lg border border-gray-200"
              />
            )}
            <div className="flex-1 min-w-0">
              <div className="flex items-center gap-2">
                <ImageIcon className="w-4 h-4 text-gray-400 flex-shrink-0" />
                <p className="text-sm font-medium text-gray-800 truncate">
                  {selectedFile.name}
                </p>
              </div>
              <p className="text-xs text-gray-500 mt-1">
                {formatSize(selectedFile.size)} · {selectedFile.type}
              </p>
              <button
                onClick={onClear}
                disabled={isAnalyzing}
                className="mt-2 inline-flex items-center gap-1 text-xs text-gray-500 hover:text-red-600 disabled:opacity-50"
              >
                <X className="w-3 h-3" />
                Remove
              </button>
            </div>
          </div>

          <button
            onClick={onAnalyze}
            disabled={isAnalyzing}
            className={`
              w-full py-3 px-6 rounded-xl font-semibold text-white
              transition-all duration-200
              ${isAnalyzing
                ? 'bg-gray-400 cursor-not-allowed'
                : 'bg-blue-600 hover:bg-blue-700 active:scale-[0.98] shadow-lg shadow-blue-600/20'
              }
            `}
          >
            {isAnalyzing ? (
              <span className="flex items-center justify-center gap-2">
                <svg className="animate-spin h-5 w-5" viewBox="0 0 24 24">
                  <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" fill="none" />
                  <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4z" />
                </svg>
                Analyzing image...
              </span>
            ) : (
              'Analyze Image'
            )}
          </button>
        </div>
      )}

      {displayError && (
        <div className="flex items-start gap-2 p-3 bg-red-50 border border-red-200 rounded-lg">
          <AlertCircle className="w-5 h-5 text-red-600 flex-shrink-0 mt-0.5" />
          <p className="text-sm text-red-700">{displayError}</p>
        </div>
      )}
    </div>
  );
}
