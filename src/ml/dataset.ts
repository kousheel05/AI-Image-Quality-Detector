/**
 * Synthetic Dataset Generation
 *
 * Generates controlled degraded versions of base images to create a labeled
 * training/test dataset for the image quality ML model. Each generated sample
 * has a quality label (ACCEPTABLE, DEGRADED, DEFECTIVE) and a set of issue labels.
 *
 * This runs entirely in the browser using Canvas — no external APIs.
 */

import { extractFeatures, ImageFeatures, PixelData } from './features';

export type QualityLabel = 'ACCEPTABLE' | 'DEGRADED' | 'DEFECTIVE';
export type IssueType = 'blur' | 'underexposure' | 'overexposure' | 'noise' | 'corruption' | 'potential_defect';

export interface DatasetSample {
  features: ImageFeatures;
  label: QualityLabel;
  issues: IssueType[];
}

export interface Dataset {
  samples: DatasetSample[];
  labels: QualityLabel[];
}

export interface GeneratedImage {
  pixels: PixelData;
  label: QualityLabel;
  issues: IssueType[];
  transformation: string;
}

// ---------------------------------------------------------------------------
// Degradation transformations
// ---------------------------------------------------------------------------

/**
 * Apply Gaussian blur using a simple separable box blur approximation.
 */
function applyBlur(pixels: PixelData, radius: number): PixelData {
  const { data, width, height } = pixels;
  const result = new Uint8ClampedArray(data.length);
  const r = Math.max(1, Math.round(radius));

  // Horizontal pass
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      let sumR = 0, sumG = 0, sumB = 0, count = 0;
      for (let dx = -r; dx <= r; dx++) {
        const nx = Math.min(width - 1, Math.max(0, x + dx));
        const idx = (y * width + nx) * 4;
        sumR += data[idx];
        sumG += data[idx + 1];
        sumB += data[idx + 2];
        count++;
      }
      const idx = (y * width + x) * 4;
      result[idx] = sumR / count;
      result[idx + 1] = sumG / count;
      result[idx + 2] = sumB / count;
      result[idx + 3] = data[idx + 3];
    }
  }

  // Vertical pass
  const final = new Uint8ClampedArray(data.length);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      let sumR = 0, sumG = 0, sumB = 0, count = 0;
      for (let dy = -r; dy <= r; dy++) {
        const ny = Math.min(height - 1, Math.max(0, y + dy));
        const idx = (ny * width + x) * 4;
        sumR += result[idx];
        sumG += result[idx + 1];
        sumB += result[idx + 2];
        count++;
      }
      const idx = (y * width + x) * 4;
      final[idx] = sumR / count;
      final[idx + 1] = sumG / count;
      final[idx + 2] = sumB / count;
      final[idx + 3] = data[idx + 3];
    }
  }

  return { data: final, width, height };
}

/**
 * Adjust brightness by a multiplier (1.0 = no change).
 */
function applyBrightness(pixels: PixelData, factor: number): PixelData {
  const { data, width, height } = pixels;
  const result = new Uint8ClampedArray(data);
  for (let i = 0; i < data.length; i += 4) {
    result[i] = Math.min(255, data[i] * factor);
    result[i + 1] = Math.min(255, data[i + 1] * factor);
    result[i + 2] = Math.min(255, data[i + 2] * factor);
  }
  return { data: result, width, height };
}

/**
 * Add Gaussian noise with given standard deviation.
 */
function applyGaussianNoise(pixels: PixelData, sigma: number): PixelData {
  const { data, width, height } = pixels;
  const result = new Uint8ClampedArray(data);
  for (let i = 0; i < data.length; i += 4) {
    result[i] = clamp(data[i] + gaussianRandom() * sigma);
    result[i + 1] = clamp(data[i + 1] + gaussianRandom() * sigma);
    result[i + 2] = clamp(data[i + 2] + gaussianRandom() * sigma);
  }
  return { data: result, width, height };
}

/**
 * Add salt-and-pepper noise with given probability.
 */
function applySaltPepper(pixels: PixelData, prob: number): PixelData {
  const { data, width, height } = pixels;
  const result = new Uint8ClampedArray(data);
  for (let i = 0; i < data.length; i += 4) {
    if (Math.random() < prob) {
      const val = Math.random() < 0.5 ? 0 : 255;
      result[i] = val;
      result[i + 1] = val;
      result[i + 2] = val;
    }
  }
  return { data: result, width, height };
}

/**
 * Simulate compression degradation by block-averaging and quantization.
 */
function applyCompression(pixels: PixelData, quality: number): PixelData {
  const { data, width, height } = pixels;
  const result = new Uint8ClampedArray(data);
  const blockSize = 8;
  const quantLevels = Math.max(2, Math.round(256 * quality));

  // Block averaging + quantization
  for (let by = 0; by < height; by += blockSize) {
    for (let bx = 0; bx < width; bx += blockSize) {
      let sumR = 0, sumG = 0, sumB = 0, count = 0;
      for (let y = by; y < Math.min(by + blockSize, height); y++) {
        for (let x = bx; x < Math.min(bx + blockSize, width); x++) {
          const idx = (y * width + x) * 4;
          sumR += data[idx];
          sumG += data[idx + 1];
          sumB += data[idx + 2];
          count++;
        }
      }
      const avgR = Math.round((sumR / count) / quantLevels) * quantLevels;
      const avgG = Math.round((sumG / count) / quantLevels) * quantLevels;
      const avgB = Math.round((sumB / count) / quantLevels) * quantLevels;
      for (let y = by; y < Math.min(by + blockSize, height); y++) {
        for (let x = bx; x < Math.min(bx + blockSize, width); x++) {
          const idx = (y * width + x) * 4;
          result[idx] = avgR;
          result[idx + 1] = avgG;
          result[idx + 2] = avgB;
          result[idx + 3] = data[idx + 3];
        }
      }
    }
  }
  return { data: result, width, height };
}

/**
 * Apply severe degradation — combines multiple heavy degradations.
 */
function applySevereDegradation(pixels: PixelData): PixelData {
  let result = applyBlur(pixels, 4);
  result = applyGaussianNoise(result, 40);
  result = applyCompression(result, 0.15);
  result = applySaltPepper(result, 0.05);
  return result;
}

/**
 * Apply motion blur (horizontal streak).
 */
function applyMotionBlur(pixels: PixelData, length: number): PixelData {
  const { data, width, height } = pixels;
  const result = new Uint8ClampedArray(data);
  const l = Math.max(1, Math.round(length));
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      let sumR = 0, sumG = 0, sumB = 0, count = 0;
      for (let dx = -l; dx <= l; dx++) {
        const nx = Math.min(width - 1, Math.max(0, x + dx));
        const idx = (y * width + nx) * 4;
        sumR += data[idx];
        sumG += data[idx + 1];
        sumB += data[idx + 2];
        count++;
      }
      const idx = (y * width + x) * 4;
      result[idx] = sumR / count;
      result[idx + 1] = sumG / count;
      result[idx + 2] = sumB / count;
      result[idx + 3] = data[idx + 3];
    }
  }
  return { data: result, width, height };
}

// ---------------------------------------------------------------------------
// Utilities
// ---------------------------------------------------------------------------

function clamp(v: number): number {
  return Math.min(255, Math.max(0, v));
}

function gaussianRandom(): number {
  // Box-Muller transform
  let u = 0, v = 0;
  while (u === 0) u = Math.random();
  while (v === 0) v = Math.random();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

// ---------------------------------------------------------------------------
// Base image generation (procedural — no external images needed)
// ---------------------------------------------------------------------------

/**
 * Generate a set of clean base images procedurally using Canvas.
 * These serve as the "clean" source images from which degraded variants are created.
 */
export function generateBaseImages(count: number, size = 128): PixelData[] {
  const images: PixelData[] = [];
  const patterns = [
    generateGradient,
    generateGeometricShapes,
    generateNoisePattern,
    generateStripes,
    generateCircles,
    generateCheckerboard,
    generateRadialGradient,
    generateRandomShapes,
  ];

  for (let i = 0; i < count; i++) {
    const pattern = patterns[i % patterns.length];
    images.push(pattern(size, size, i));
  }
  return images;
}

function createCanvas(w: number, h: number): [HTMLCanvasElement, CanvasRenderingContext2D] {
  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d', { willReadFrequently: true })!;
  return [canvas, ctx];
}

function pixelsFromCanvas(canvas: HTMLCanvasElement): PixelData {
  const ctx = canvas.getContext('2d', { willReadFrequently: true })!;
  const imageData = ctx.getImageData(0, 0, canvas.width, canvas.height);
  return { data: imageData.data, width: canvas.width, height: canvas.height };
}

function generateGradient(w: number, h: number, _seed: number): PixelData {
  const [canvas, ctx] = createCanvas(w, h);
  const grad = ctx.createLinearGradient(0, 0, w, h);
  const hue1 = Math.floor(Math.random() * 360);
  const hue2 = (hue1 + 60 + Math.floor(Math.random() * 180)) % 360;
  grad.addColorStop(0, `hsl(${hue1}, 60%, 50%)`);
  grad.addColorStop(1, `hsl(${hue2}, 60%, 50%)`);
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, w, h);
  return pixelsFromCanvas(canvas);
}

function generateGeometricShapes(w: number, h: number, _seed: number): PixelData {
  const [canvas, ctx] = createCanvas(w, h);
  ctx.fillStyle = `hsl(${Math.random() * 360}, 40%, 70%)`;
  ctx.fillRect(0, 0, w, h);
  for (let i = 0; i < 8; i++) {
    ctx.fillStyle = `hsl(${Math.random() * 360}, 70%, 50%)`;
    ctx.beginPath();
    if (Math.random() < 0.5) {
      ctx.arc(Math.random() * w, Math.random() * h, 10 + Math.random() * 30, 0, Math.PI * 2);
    } else {
      ctx.rect(Math.random() * w, Math.random() * h, 10 + Math.random() * 40, 10 + Math.random() * 40);
    }
    ctx.fill();
  }
  return pixelsFromCanvas(canvas);
}

function generateNoisePattern(w: number, h: number, _seed: number): PixelData {
  const [canvas, ctx] = createCanvas(w, h);
  const imageData = ctx.createImageData(w, h);
  for (let i = 0; i < imageData.data.length; i += 4) {
    const v = 100 + Math.random() * 100;
    imageData.data[i] = v;
    imageData.data[i + 1] = v + Math.random() * 50;
    imageData.data[i + 2] = v + Math.random() * 30;
    imageData.data[i + 3] = 255;
  }
  ctx.putImageData(imageData, 0, 0);
  return pixelsFromCanvas(canvas);
}

function generateStripes(w: number, h: number, _seed: number): PixelData {
  const [canvas, ctx] = createCanvas(w, h);
  const stripeWidth = 8 + Math.floor(Math.random() * 16);
  for (let x = 0; x < w; x += stripeWidth) {
    ctx.fillStyle = `hsl(${Math.random() * 360}, 50%, 60%)`;
    ctx.fillRect(x, 0, stripeWidth, h);
  }
  return pixelsFromCanvas(canvas);
}

function generateCircles(w: number, h: number, _seed: number): PixelData {
  const [canvas, ctx] = createCanvas(w, h);
  ctx.fillStyle = `hsl(${Math.random() * 360}, 30%, 80%)`;
  ctx.fillRect(0, 0, w, h);
  for (let i = 0; i < 12; i++) {
    ctx.strokeStyle = `hsl(${Math.random() * 360}, 70%, 40%)`;
    ctx.lineWidth = 2 + Math.random() * 4;
    ctx.beginPath();
    ctx.arc(Math.random() * w, Math.random() * h, 5 + Math.random() * 35, 0, Math.PI * 2);
    ctx.stroke();
  }
  return pixelsFromCanvas(canvas);
}

function generateCheckerboard(w: number, h: number, _seed: number): PixelData {
  const [canvas, ctx] = createCanvas(w, h);
  const size = 16;
  for (let y = 0; y < h; y += size) {
    for (let x = 0; x < w; x += size) {
      ctx.fillStyle = ((x / size + y / size) % 2 === 0) ? '#e0e0e0' : '#404040';
      ctx.fillRect(x, y, size, size);
    }
  }
  return pixelsFromCanvas(canvas);
}

function generateRadialGradient(w: number, h: number, _seed: number): PixelData {
  const [canvas, ctx] = createCanvas(w, h);
  const grad = ctx.createRadialGradient(w / 2, h / 2, 10, w / 2, h / 2, w / 2);
  const hue = Math.floor(Math.random() * 360);
  grad.addColorStop(0, `hsl(${hue}, 80%, 60%)`);
  grad.addColorStop(1, `hsl(${(hue + 180) % 360}, 80%, 30%)`);
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, w, h);
  return pixelsFromCanvas(canvas);
}

function generateRandomShapes(w: number, h: number, _seed: number): PixelData {
  const [canvas, ctx] = createCanvas(w, h);
  ctx.fillStyle = `hsl(${Math.random() * 360}, 40%, 60%)`;
  ctx.fillRect(0, 0, w, h);
  for (let i = 0; i < 15; i++) {
    ctx.fillStyle = `hsla(${Math.random() * 360}, 70%, 50%, 0.7)`;
    ctx.beginPath();
    ctx.moveTo(Math.random() * w, Math.random() * h);
    ctx.lineTo(Math.random() * w, Math.random() * h);
    ctx.lineTo(Math.random() * w, Math.random() * h);
    ctx.closePath();
    ctx.fill();
  }
  return pixelsFromCanvas(canvas);
}

// ---------------------------------------------------------------------------
// Dataset generation — creates degraded variants from base images
// ---------------------------------------------------------------------------

interface DegradationConfig {
  name: string;
  transform: (p: PixelData) => PixelData;
  label: QualityLabel;
  issues: IssueType[];
}

const DEGRADATIONS: DegradationConfig[] = [
  // Clean (no degradation) — ACCEPTABLE
  { name: 'clean', transform: (p) => p, label: 'ACCEPTABLE', issues: [] },
  // Mild blur — DEGRADED
  { name: 'mild_blur', transform: (p) => applyBlur(p, 1.5), label: 'DEGRADED', issues: ['blur'] },
  // Strong blur — DEFECTIVE
  { name: 'strong_blur', transform: (p) => applyBlur(p, 4), label: 'DEFECTIVE', issues: ['blur'] },
  // Motion blur — DEGRADED
  { name: 'motion_blur', transform: (p) => applyMotionBlur(p, 5), label: 'DEGRADED', issues: ['blur'] },
  // Underexposure — DEGRADED
  { name: 'underexposed', transform: (p) => applyBrightness(p, 0.4), label: 'DEGRADED', issues: ['underexposure'] },
  // Severe underexposure — DEFECTIVE
  { name: 'severe_underexposed', transform: (p) => applyBrightness(p, 0.15), label: 'DEFECTIVE', issues: ['underexposure'] },
  // Overexposure — DEGRADED
  { name: 'overexposed', transform: (p) => applyBrightness(p, 1.8), label: 'DEGRADED', issues: ['overexposure'] },
  // Severe overexposure — DEFECTIVE
  { name: 'severe_overexposed', transform: (p) => applyBrightness(p, 2.5), label: 'DEFECTIVE', issues: ['overexposure'] },
  // Gaussian noise — DEGRADED
  { name: 'gaussian_noise', transform: (p) => applyGaussianNoise(p, 20), label: 'DEGRADED', issues: ['noise'] },
  // Heavy noise — DEFECTIVE
  { name: 'heavy_noise', transform: (p) => applyGaussianNoise(p, 50), label: 'DEFECTIVE', issues: ['noise'] },
  // Salt & pepper — DEGRADED
  { name: 'salt_pepper', transform: (p) => applySaltPepper(p, 0.03), label: 'DEGRADED', issues: ['noise'] },
  // Compression — DEGRADED
  { name: 'compression', transform: (p) => applyCompression(p, 0.3), label: 'DEGRADED', issues: ['corruption'] },
  // Heavy compression — DEFECTIVE
  { name: 'heavy_compression', transform: (p) => applyCompression(p, 0.1), label: 'DEFECTIVE', issues: ['corruption'] },
  // Severe degradation — DEFECTIVE
  { name: 'severe_degradation', transform: (p) => applySevereDegradation(p), label: 'DEFECTIVE', issues: ['corruption', 'potential_defect'] },
  // Combined blur + noise — DEFECTIVE
  { name: 'blur_noise', transform: (p) => applyGaussianNoise(applyBlur(p, 2), 30), label: 'DEFECTIVE', issues: ['blur', 'noise'] },
  // Combined underexposure + noise — DEFECTIVE
  { name: 'dark_noise', transform: (p) => applyGaussianNoise(applyBrightness(p, 0.3), 25), label: 'DEFECTIVE', issues: ['underexposure', 'noise'] },
];

/**
 * Generate the full dataset from base images.
 * Each base image gets all degradation variants applied.
 */
export function generateDataset(baseImages: PixelData[]): GeneratedImage[] {
  const samples: GeneratedImage[] = [];
  for (const base of baseImages) {
    for (const deg of DEGRADATIONS) {
      const pixels = deg.transform(base);
      samples.push({
        pixels,
        label: deg.label,
        issues: [...deg.issues],
        transformation: deg.name,
      });
    }
  }
  return samples;
}

/**
 * Extract features from all generated images and return a dataset ready for training.
 */
export function buildDatasetFromImages(images: GeneratedImage[]): Dataset {
  const samples: DatasetSample[] = images.map((img) => ({
    features: extractFeatures(img.pixels),
    label: img.label,
    issues: img.issues,
  }));
  return { samples, labels: samples.map((s) => s.label) };
}

/**
 * Shuffle and split dataset into train and test sets.
 */
export function splitDataset(
  dataset: Dataset,
  testRatio = 0.2,
  seed = 42
): { train: Dataset; test: Dataset } {
  const indices = dataset.samples.map((_, i) => i);
  // Seeded shuffle (Fisher-Yates with LCG)
  let rng = seed;
  for (let i = indices.length - 1; i > 0; i--) {
    rng = (rng * 1103515245 + 12345) & 0x7fffffff;
    const j = rng % (i + 1);
    [indices[i], indices[j]] = [indices[j], indices[i]];
  }

  const testSize = Math.floor(indices.length * testRatio);
  const testIdx = new Set(indices.slice(0, testSize));

  const trainSamples: DatasetSample[] = [];
  const testSamples: DatasetSample[] = [];
  indices.forEach((idx, pos) => {
    if (pos < testSize) {
      testSamples.push(dataset.samples[idx]);
    } else {
      trainSamples.push(dataset.samples[idx]);
    }
  });

  return {
    train: { samples: trainSamples, labels: trainSamples.map((s) => s.label) },
    test: { samples: testSamples, labels: testSamples.map((s) => s.label) },
  };
}
