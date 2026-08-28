/**
 * Image Quality Feature Extraction
 *
 * Extracts a comprehensive set of image-quality features from raw pixel data
 * using the Canvas API. These features serve as inputs to the ML model and
 * the rule-based issue detection layer.
 *
 * All features are designed to be deterministic — the same image always
 * produces the same feature vector.
 */

export interface ImageFeatures {
  // Sharpness / focus
  sharpness: number;       // Laplacian variance — higher = sharper
  edgeDensity: number;     // Fraction of edge pixels (Sobel) — 0..1

  // Exposure / brightness
  brightness: number;     // Mean luminance — 0..255
  brightnessNorm: number; // Mean luminance normalized — 0..1
  darkPixelRatio: number;  // Fraction of pixels below 50 brightness — 0..1
  brightPixelRatio: number;// Fraction of pixels above 205 brightness — 0..1

  // Contrast
  contrast: number;       // Std dev of luminance — 0..127
  contrastNorm: number;   // Std dev normalized — 0..1

  // Noise
  noiseEstimate: number;  // Estimated noise via local difference — 0..255
  noiseNorm: number;      // Noise normalized — 0..1

  // Saturation / color
  saturation: number;     // Mean saturation (HSV) — 0..1
  saturationSpread: number; // Std dev of saturation — 0..1

  // Texture
  texture: number;         // Local binary pattern variance — proxy for texture complexity

  // Compression / degradation
  blockiness: number;     // JPEG block artifact estimate — 0..1
  compressionScore: number;// Overall compression/degradation indicator — 0..1

  // Dimensions
  width: number;
  height: number;
  aspectRatio: number;
  totalPixels: number;
}

export interface PixelData {
  data: Uint8ClampedArray;
  width: number;
  height: number;
}

/**
 * Load an image File into an offscreen canvas and extract raw RGBA pixel data.
 * The image is downscaled to a max dimension of 256 for consistent feature
 * extraction regardless of original resolution.
 */
export async function loadImageToPixels(
  file: File,
  maxDim = 256
): Promise<PixelData> {
  const dataUrl = await fileToDataUrl(file);
  const img = await loadImage(dataUrl);

  let { width, height } = img;
  if (width > maxDim || height > maxDim) {
    const scale = maxDim / Math.max(width, height);
    width = Math.round(width * scale);
    height = Math.round(height * scale);
  }

  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  if (!ctx) throw new Error('Canvas 2D context unavailable');
  ctx.drawImage(img, 0, 0, width, height);
  const imageData = ctx.getImageData(0, 0, width, height);
  return { data: imageData.data, width, height };
}

/**
 * Load image pixels from a base64 data URL (used for history thumbnails / re-analysis).
 */
export async function loadImageFromDataUrl(
  dataUrl: string,
  maxDim = 256
): Promise<PixelData> {
  const img = await loadImage(dataUrl);
  let { width, height } = img;
  if (width > maxDim || height > maxDim) {
    const scale = maxDim / Math.max(width, height);
    width = Math.round(width * scale);
    height = Math.round(height * scale);
  }
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  if (!ctx) throw new Error('Canvas 2D context unavailable');
  ctx.drawImage(img, 0, 0, width, height);
  const imageData = ctx.getImageData(0, 0, width, height);
  return { data: imageData.data, width, height };
}

function fileToDataUrl(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result as string);
    reader.onerror = () => reject(new Error('Failed to read file'));
    reader.readAsDataURL(file);
  });
}

function loadImage(src: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error('Failed to decode image — the file may be corrupted or unsupported'));
    img.src = src;
  });
}

/**
 * Extract all image quality features from raw pixel data.
 */
export function extractFeatures(pixels: PixelData): ImageFeatures {
  const { data, width, height } = pixels;
  const numPixels = width * height;

  // --- Extract channels ---
  const lum = new Float32Array(numPixels);
  const sat = new Float32Array(numPixels);

  let sumLum = 0;
  let sumSat = 0;

  for (let i = 0; i < numPixels; i++) {
    const r = data[i * 4];
    const g = data[i * 4 + 1];
    const b = data[i * 4 + 2];

    const l = 0.299 * r + 0.587 * g + 0.114 * b;
    lum[i] = l;
    sumLum += l;

    // Saturation from HSV
    const mx = Math.max(r, g, b);
    const mn = Math.min(r, g, b);
    const delta = mx - mn;
    const s = mx === 0 ? 0 : delta / mx;
    sat[i] = s;
    sumSat += s;
  }

  const meanLum = sumLum / numPixels;
  const meanSat = sumSat / numPixels;

  // --- Standard deviation of luminance (contrast) ---
  let sumLumSq = 0;
  let sumSatSq = 0;
  let darkCount = 0;
  let brightCount = 0;

  for (let i = 0; i < numPixels; i++) {
    sumLumSq += (lum[i] - meanLum) ** 2;
    sumSatSq += (sat[i] - meanSat) ** 2;
    if (lum[i] < 50) darkCount++;
    if (lum[i] > 205) brightCount++;
  }

  const stdLum = Math.sqrt(sumLumSq / numPixels);
  const stdSat = Math.sqrt(sumSatSq / numPixels);

  // --- Laplacian variance (sharpness) ---
  // Laplacian kernel: [0,1,0; 1,-4,1; 0,1,0]
  const laplacian = computeLaplacian(lum, width, height);
  const lapMean = mean(laplacian);
  let lapVar = 0;
  for (let i = 0; i < laplacian.length; i++) {
    lapVar += (laplacian[i] - lapMean) ** 2;
  }
  const sharpness = lapVar / laplacian.length;

  // --- Edge density via Sobel ---
  const edges = computeSobel(lum, width, height);
  const edgeThreshold = 100;
  let edgeCount = 0;
  for (let i = 0; i < edges.length; i++) {
    if (edges[i] > edgeThreshold) edgeCount++;
  }
  const edgeDensity = edgeCount / numPixels;

  // --- Noise estimate ---
  // Use a high-pass filter (3x3) and measure the residual energy
  const noiseResidual = computeHighPass(lum, width, height);
  let noiseSum = 0;
  for (let i = 0; i < noiseResidual.length; i++) {
    noiseSum += Math.abs(noiseResidual[i]);
  }
  const noiseEstimate = noiseSum / noiseResidual.length;

  // --- Texture (local binary pattern variance proxy) ---
  const texture = computeTexture(lum, width, height);

  // --- Blockiness / compression artifacts ---
  const blockiness = computeBlockiness(lum, width, height);

  // --- Compression score: combines blockiness + low sharpness + high noise ---
  const compressionScore = Math.min(
    1,
    blockiness * 0.5 + Math.min(1, noiseEstimate / 30) * 0.3 + (1 - Math.min(1, sharpness / 500)) * 0.2
  );

  const features: ImageFeatures = {
    sharpness,
    edgeDensity,
    brightness: meanLum,
    brightnessNorm: meanLum / 255,
    darkPixelRatio: darkCount / numPixels,
    brightPixelRatio: brightCount / numPixels,
    contrast: stdLum,
    contrastNorm: Math.min(1, stdLum / 64),
    noiseEstimate,
    noiseNorm: Math.min(1, noiseEstimate / 30),
    saturation: meanSat,
    saturationSpread: stdSat,
    texture,
    blockiness,
    compressionScore,
    width,
    height,
    aspectRatio: width / height,
    totalPixels: numPixels,
  };

  return features;
}

// ---------------------------------------------------------------------------
// Helper image-processing kernels
// ---------------------------------------------------------------------------

function mean(arr: Float32Array): number {
  let s = 0;
  for (let i = 0; i < arr.length; i++) s += arr[i];
  return s / arr.length;
}

function computeLaplacian(lum: Float32Array, w: number, h: number): Float32Array {
  const result = new Float32Array(lum.length);
  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const idx = y * w + x;
      const v =
        lum[idx - w] + lum[idx + w] + lum[idx - 1] + lum[idx + 1] - 4 * lum[idx];
      result[idx] = v;
    }
  }
  return result;
}

function computeSobel(lum: Float32Array, w: number, h: number): Float32Array {
  const result = new Float32Array(lum.length);
  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const idx = y * w + x;
      const gx =
        -lum[idx - w - 1] - 2 * lum[idx - 1] - lum[idx + w - 1] +
        lum[idx - w + 1] + 2 * lum[idx + 1] + lum[idx + w + 1];
      const gy =
        -lum[idx - w - 1] - 2 * lum[idx - w] - lum[idx - w + 1] +
        lum[idx + w - 1] + 2 * lum[idx + w] + lum[idx + w + 1];
      result[idx] = Math.sqrt(gx * gx + gy * gy);
    }
  }
  return result;
}

function computeHighPass(lum: Float32Array, w: number, h: number): Float32Array {
  // 3x3 high-pass: center * 8 - neighbors
  const result = new Float32Array(lum.length);
  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const idx = y * w + x;
      const neighbors =
        lum[idx - w - 1] + lum[idx - w] + lum[idx - w + 1] +
        lum[idx - 1] + lum[idx + 1] +
        lum[idx + w - 1] + lum[idx + w] + lum[idx + w + 1];
      result[idx] = lum[idx] - neighbors / 8;
    }
  }
  return result;
}

function computeTexture(lum: Float32Array, w: number, h: number): number {
  // Local binary pattern — compare each pixel to 8 neighbors
  let totalTransitions = 0;
  let count = 0;
  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const idx = y * w + x;
      const center = lum[idx];
      const neighbors = [
        lum[idx - w - 1], lum[idx - w], lum[idx - w + 1],
        lum[idx - 1], lum[idx + 1],
        lum[idx + w - 1], lum[idx + w], lum[idx + w + 1],
      ];
      let transitions = 0;
      for (let i = 0; i < 8; i++) {
        if ((neighbors[i] >= center) !== (neighbors[(i + 1) % 8] >= center)) {
          transitions++;
        }
      }
      totalTransitions += transitions;
      count++;
    }
  }
  return count > 0 ? totalTransitions / count : 0;
}

function computeBlockiness(lum: Float32Array, w: number, h: number): number {
  // Measure discontinuities at 8-pixel boundaries (JPEG block size)
  let diffSum = 0;
  let diffCount = 0;
  const blockSize = 8;

  // Horizontal boundaries
  for (let bx = blockSize; bx < w; bx += blockSize) {
    for (let y = 0; y < h; y++) {
      const diff = Math.abs(lum[y * w + bx] - lum[y * w + bx - 1]);
      diffSum += diff;
      diffCount++;
    }
  }
  // Vertical boundaries
  for (let by = blockSize; by < h; by += blockSize) {
    for (let x = 0; x < w; x++) {
      const diff = Math.abs(lum[by * w + x] - lum[(by - 1) * w + x]);
      diffSum += diff;
      diffCount++;
    }
  }

  // Compare with average non-boundary differences
  let nonBoundaryDiff = 0;
  let nonBoundaryCount = 0;
  for (let y = 0; y < h; y++) {
    for (let x = 1; x < w; x++) {
      if (x % blockSize !== 0) {
        nonBoundaryDiff += Math.abs(lum[y * w + x] - lum[y * w + x - 1]);
        nonBoundaryCount++;
      }
    }
  }

  const boundaryAvg = diffCount > 0 ? diffSum / diffCount : 0;
  const nonBoundaryAvg = nonBoundaryCount > 0 ? nonBoundaryDiff / nonBoundaryCount : 0;

  if (nonBoundaryAvg === 0) return 0;
  const ratio = boundaryAvg / nonBoundaryAvg;
  // If boundary diffs are much higher than non-boundary, there's blockiness
  return Math.max(0, Math.min(1, (ratio - 1) / 2));
}
