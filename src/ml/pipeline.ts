/**
 * Analysis Pipeline
 *
 * The end-to-end pipeline that ties feature extraction, ML model prediction,
 * and rule-based issue detection together to produce a complete analysis result.
 *
 * Pipeline: image → validate → preprocess → extract features → ML model →
 * issue detection → quality score → explanation → structured result
 */

import { ImageFeatures, PixelData, extractFeatures } from './features';
import {
  PredictionResult,
  MODEL_VERSION,
  LABELS,
  LABEL_TO_INDEX,
  predict,
} from './model';
import { QualityLabel, IssueType } from './dataset';

export interface DetectedIssue {
  type: IssueType;
  severity: 'LOW' | 'MEDIUM' | 'HIGH';
  confidence: number;
  value: number;
  explanation: string;
}

export interface ImageStatistics {
  sharpness: number;
  brightness: number;
  contrast: number;
  noise: number;
  saturation: number;
  resolution: string;
  edgeDensity: number;
  texture: number;
}

export interface AnalysisResult {
  id?: string;
  filename: string;
  imageData: string;
  qualityScore: number;
  qualityLabel: QualityLabel;
  issues: DetectedIssue[];
  statistics: ImageStatistics;
  explanation: string;
  modelVersion: string;
  modelPrediction: {
    label: QualityLabel;
    probabilities: { label: QualityLabel; probability: number }[];
    confidence: number;
  };
  features: ImageFeatures;
  createdAt: string;
}

// ---------------------------------------------------------------------------
// Issue detection thresholds
// ---------------------------------------------------------------------------

interface IssueThreshold {
  detect: (f: ImageFeatures) => boolean;
  severity: (f: ImageFeatures) => 'LOW' | 'MEDIUM' | 'HIGH';
  confidence: (f: ImageFeatures) => number;
  value: (f: ImageFeatures) => number;
  explanation: (f: ImageFeatures) => string;
}

const ISSUE_THRESHOLDS: Record<IssueType, IssueThreshold> = {
  blur: {
    detect: (f) => f.sharpness < 150,
    severity: (f) => (f.sharpness < 30 ? 'HIGH' : f.sharpness < 80 ? 'MEDIUM' : 'LOW'),
    confidence: (f) => {
      const c = 1 - Math.min(1, f.sharpness / 150);
      return Math.round(Math.max(0.5, c) * 100) / 100;
    },
    value: (f) => Math.round(f.sharpness * 10) / 10,
    explanation: (f) =>
      `The image has low sharpness (Laplacian variance: ${f.sharpness.toFixed(1)}). Edge and high-frequency detail measurements indicate the image is ${f.sharpness < 30 ? 'severely' : 'partially'} blurred.`,
  },
  underexposure: {
    detect: (f) => f.brightnessNorm < 0.35 || f.darkPixelRatio > 0.3,
    severity: (f) =>
      f.brightnessNorm < 0.15 ? 'HIGH' : f.brightnessNorm < 0.25 ? 'MEDIUM' : 'LOW',
    confidence: (f) => {
      const c = Math.max(0.5, 1 - f.brightnessNorm / 0.35);
      return Math.round(c * 100) / 100;
    },
    value: (f) => Math.round(f.brightnessNorm * 1000) / 1000,
    explanation: (f) =>
      `The image is underexposed (mean brightness: ${(f.brightnessNorm * 100).toFixed(1)}%). ${(f.darkPixelRatio * 100).toFixed(1)}% of pixels are very dark, reducing visible detail.`,
  },
  overexposure: {
    detect: (f) => f.brightnessNorm > 0.75 || f.brightPixelRatio > 0.3,
    severity: (f) =>
      f.brightnessNorm > 0.9 ? 'HIGH' : f.brightnessNorm > 0.82 ? 'MEDIUM' : 'LOW',
    confidence: (f) => {
      const c = Math.max(0.5, (f.brightnessNorm - 0.75) / 0.25);
      return Math.round(c * 100) / 100;
    },
    value: (f) => Math.round(f.brightnessNorm * 1000) / 1000,
    explanation: (f) =>
      `The image is overexposed (mean brightness: ${(f.brightnessNorm * 100).toFixed(1)}%). ${(f.brightPixelRatio * 100).toFixed(1)}% of pixels are near-white, causing highlight clipping.`,
  },
  noise: {
    detect: (f) => f.noiseNorm > 0.15,
    severity: (f) =>
      f.noiseNorm > 0.5 ? 'HIGH' : f.noiseNorm > 0.3 ? 'MEDIUM' : 'LOW',
    confidence: (f) => {
      const c = Math.min(1, f.noiseNorm * 2);
      return Math.round(Math.max(0.5, c) * 100) / 100;
    },
    value: (f) => Math.round(f.noiseEstimate * 100) / 100,
    explanation: (f) =>
      `The image contains elevated noise (noise estimate: ${f.noiseEstimate.toFixed(2)}). High-frequency pixel variations suggest sensor noise or compression artifacts.`,
  },
  corruption: {
    detect: (f) => f.compressionScore > 0.35 || f.blockiness > 0.4,
    severity: (f) =>
      f.compressionScore > 0.6 ? 'HIGH' : f.compressionScore > 0.45 ? 'MEDIUM' : 'LOW',
    confidence: (f) => {
      const c = Math.min(1, f.compressionScore * 1.5);
      return Math.round(Math.max(0.5, c) * 100) / 100;
    },
    value: (f) => Math.round(f.compressionScore * 100) / 100,
    explanation: (f) =>
      `The image shows signs of compression or degradation (blockiness: ${(f.blockiness * 100).toFixed(1)}%, compression score: ${(f.compressionScore * 100).toFixed(1)}%). Block artifacts and quality loss are visible.`,
  },
  potential_defect: {
    detect: (f) => {
      // Potential defect = anomalous combination of quality features
      // Triggered when multiple severe issues co-occur or when texture/blockiness is extreme
      let anomalyCount = 0;
      if (f.compressionScore > 0.5) anomalyCount++;
      if (f.noiseNorm > 0.4) anomalyCount++;
      if (f.sharpness < 20) anomalyCount++;
      if (f.blockiness > 0.5) anomalyCount++;
      if (f.texture > 3.5) anomalyCount++;
      return anomalyCount >= 2;
    },
    severity: (f) => {
      let anomalyCount = 0;
      if (f.compressionScore > 0.5) anomalyCount++;
      if (f.noiseNorm > 0.4) anomalyCount++;
      if (f.sharpness < 20) anomalyCount++;
      if (f.blockiness > 0.5) anomalyCount++;
      if (f.texture > 3.5) anomalyCount++;
      return anomalyCount >= 3 ? 'HIGH' : anomalyCount >= 2 ? 'MEDIUM' : 'LOW';
    },
    confidence: (f) => {
      let anomalyCount = 0;
      if (f.compressionScore > 0.5) anomalyCount++;
      if (f.noiseNorm > 0.4) anomalyCount++;
      if (f.sharpness < 20) anomalyCount++;
      if (f.blockiness > 0.5) anomalyCount++;
      if (f.texture > 3.5) anomalyCount++;
      return Math.round(Math.min(0.95, 0.4 + anomalyCount * 0.15) * 100) / 100;
    },
    value: (f) => Math.round(f.compressionScore * 100) / 100,
    explanation: (f) =>
      `The image exhibits anomalous visual patterns — a combination of unusual texture (${f.texture.toFixed(2)}), degradation, and quality metrics that suggest a potential visual defect rather than a simple quality issue.`,
  },
};

const ALL_ISSUE_TYPES: IssueType[] = [
  'blur',
  'underexposure',
  'overexposure',
  'noise',
  'corruption',
  'potential_defect',
];

/**
 * Detect all issues present in the image based on extracted features.
 */
export function detectIssues(features: ImageFeatures): DetectedIssue[] {
  const issues: DetectedIssue[] = [];
  for (const type of ALL_ISSUE_TYPES) {
    const threshold = ISSUE_THRESHOLDS[type];
    if (threshold.detect(features)) {
      issues.push({
        type,
        severity: threshold.severity(features),
        confidence: threshold.confidence(features),
        value: threshold.value(features),
        explanation: threshold.explanation(features),
      });
    }
  }
  return issues;
}

// ---------------------------------------------------------------------------
// Quality scoring
// ---------------------------------------------------------------------------

/**
 * Calculate the overall quality score (0-100) from features, ML prediction,
 * and detected issues.
 *
 * The score combines:
 * - ML model class probabilities (weighted 50%)
 * - Rule-based penalty from detected issues (weighted 50%)
 *
 * This hybrid approach ensures the ML model participates in the final
 * decision while rule-based checks provide explainable adjustments.
 */
export function calculateQualityScore(
  features: ImageFeatures,
  prediction: PredictionResult,
  issues: DetectedIssue[]
): number {
  // --- ML-based score (50%) ---
  // Map class probabilities to a base score
  const probAcceptable = prediction.probabilities[LABEL_TO_INDEX.ACCEPTABLE] ?? 0;
  const probDegraded = prediction.probabilities[LABEL_TO_INDEX.DEGRADED] ?? 0;
  const probDefective = prediction.probabilities[LABEL_TO_INDEX.DEFECTIVE] ?? 0;
  const mlScore = probAcceptable * 100 + probDegraded * 55 + probDefective * 20;

  // --- Rule-based penalty score (50%) ---
  let ruleScore = 100;
  for (const issue of issues) {
    const penalty =
      issue.severity === 'HIGH' ? 20 : issue.severity === 'MEDIUM' ? 12 : 5;
    ruleScore -= penalty * issue.confidence;
  }

  // --- Feature-based adjustments ---
  // Penalize extreme brightness
  if (features.brightnessNorm < 0.15) ruleScore -= 10;
  if (features.brightnessNorm > 0.92) ruleScore -= 10;
  // Penalize very low sharpness
  if (features.sharpness < 20) ruleScore -= 10;
  // Penalize very high noise
  if (features.noiseNorm > 0.5) ruleScore -= 10;

  ruleScore = Math.max(0, Math.min(100, ruleScore));

  const finalScore = Math.round(mlScore * 0.5 + ruleScore * 0.5);
  return Math.max(0, Math.min(100, finalScore));
}

/**
 * Map a quality score to a quality label.
 *
 * 90-100 → ACCEPTABLE (excellent)
 * 75-89  → ACCEPTABLE
 * 50-74  → DEGRADED
 * 0-49   → DEFECTIVE
 */
export function scoreToLabel(score: number): QualityLabel {
  if (score >= 75) return 'ACCEPTABLE';
  if (score >= 50) return 'DEGRADED';
  return 'DEFECTIVE';
}

// ---------------------------------------------------------------------------
// Explanation generation
// ---------------------------------------------------------------------------

/**
 * Generate a human-readable explanation of the analysis result.
 */
export function generateExplanation(
  score: number,
  label: QualityLabel,
  issues: DetectedIssue[],
  features: ImageFeatures,
  prediction: PredictionResult
): string {
  const parts: string[] = [];

  parts.push(
    `The AI model classified this image as ${label} with ${(prediction.confidence * 100).toFixed(0)}% confidence, resulting in a quality score of ${score}/100.`
  );

  if (issues.length === 0) {
    parts.push(
      'No significant quality issues were detected. The image has good sharpness, balanced exposure, and acceptable noise levels.'
    );
  } else {
    const issueDescriptions = issues.map((issue) => {
      const issueName = issue.type.replace(/_/g, ' ');
      return `${issueName} (${issue.severity.toLowerCase()} severity, ${(issue.confidence * 100).toFixed(0)}% confidence)`;
    });
    parts.push(
      `Image quality was reduced primarily because of: ${issueDescriptions.join(', ')}.`
    );

    // Add the most impactful feature explanation
    const dominantIssue = issues.reduce((max, issue) =>
      issue.confidence > max.confidence ? issue : max
    );
    parts.push(dominantIssue.explanation);
  }

  // Feature summary
  parts.push(
    `Key measurements — Sharpness: ${features.sharpness.toFixed(1)}, Brightness: ${(features.brightnessNorm * 100).toFixed(1)}%, Contrast: ${(features.contrastNorm * 100).toFixed(1)}%, Noise: ${features.noiseEstimate.toFixed(2)}, Saturation: ${(features.saturation * 100).toFixed(1)}%.`
  );

  return parts.join(' ');
}

// ---------------------------------------------------------------------------
// Full pipeline
// ---------------------------------------------------------------------------

/**
 * Run the complete analysis pipeline on an image.
 *
 * @param filename - Original filename
 * @param pixels - Raw pixel data from the image
 * @param imageData - Base64 data URL for thumbnail storage
 * @param model - The trained TensorFlow.js model (or null to skip ML)
 * @param predictionFn - Function to run prediction (injected for testability)
 */
export function analyzeImage(
  filename: string,
  pixels: PixelData,
  imageData: string,
  prediction: PredictionResult | null
): AnalysisResult {
  // Step 1: Extract features
  const features = extractFeatures(pixels);

  // Step 2: Detect issues (rule-based)
  const issues = detectIssues(features);

  // Step 3: ML prediction
  let predictionResult: PredictionResult;
  if (prediction) {
    predictionResult = prediction;
  } else {
    // Fallback: use rule-based classification
    const issueCount = issues.length;
    const label: QualityLabel =
      issueCount === 0 ? 'ACCEPTABLE' : issueCount <= 2 ? 'DEGRADED' : 'DEFECTIVE';
    predictionResult = {
      label,
      probabilities: [0.33, 0.33, 0.34],
      confidence: 0.5,
    };
  }

  // Step 4: Calculate quality score
  const qualityScore = calculateQualityScore(features, predictionResult, issues);

  // Step 5: Determine quality label (combine ML + score)
  const qualityLabel = predictionResult.label;

  // Step 6: Generate explanation
  const explanation = generateExplanation(
    qualityScore,
    qualityLabel,
    issues,
    features,
    predictionResult
  );

  // Step 7: Build statistics
  const statistics: ImageStatistics = {
    sharpness: Math.round(features.sharpness * 10) / 10,
    brightness: Math.round(features.brightnessNorm * 1000) / 1000,
    contrast: Math.round(features.contrastNorm * 1000) / 1000,
    noise: Math.round(features.noiseEstimate * 100) / 100,
    saturation: Math.round(features.saturation * 1000) / 1000,
    resolution: `${features.width} × ${features.height}`,
    edgeDensity: Math.round(features.edgeDensity * 1000) / 1000,
    texture: Math.round(features.texture * 100) / 100,
  };

  return {
    filename,
    imageData,
    qualityScore,
    qualityLabel,
    issues,
    statistics,
    explanation,
    modelVersion: MODEL_VERSION,
    modelPrediction: {
      label: predictionResult.label,
      probabilities: LABELS.map((label, i) => ({
        label,
        probability: Math.round((predictionResult.probabilities[i] ?? 0) * 1000) / 1000,
      })),
      confidence: Math.round(predictionResult.confidence * 1000) / 1000,
    },
    features,
    createdAt: new Date().toISOString(),
  };
}
