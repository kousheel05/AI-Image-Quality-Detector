/**
 * TensorFlow.js Model — Image Quality Classifier
 *
 * A lightweight feedforward neural network that takes the extracted image
 * features (sharpness, brightness, contrast, noise, etc.) and predicts a
 * quality label (ACCEPTABLE, DEGRADED, DEFECTIVE).
 *
 * The model also produces per-class probabilities used for confidence scoring.
 *
 * Model architecture:
 *   Input(11 normalized features)
 *   → Dense(32, ReLU) → BatchNorm → Dropout(0.2)
 *   → Dense(16, ReLU) → BatchNorm → Dropout(0.2)
 *   → Dense(3, Softmax)
 *
 * This is intentionally lightweight for fast in-browser training and inference.
 */

import * as tf from '@tensorflow/tfjs';
import { ImageFeatures } from './features';
import { Dataset, DatasetSample, QualityLabel } from './dataset';

export const MODEL_VERSION = 'image-quality-model-v1';
export const LABELS: QualityLabel[] = ['ACCEPTABLE', 'DEGRADED', 'DEFECTIVE'];
export const LABEL_TO_INDEX: Record<QualityLabel, number> = {
  ACCEPTABLE: 0,
  DEGRADED: 1,
  DEFECTIVE: 2,
};

/**
 * The 11 features used as model input, normalized to roughly [0, 1] range.
 * Order matters — must match between training and inference.
 */
export const FEATURE_KEYS: (keyof ImageFeatures)[] = [
  'sharpness',
  'edgeDensity',
  'brightnessNorm',
  'darkPixelRatio',
  'brightPixelRatio',
  'contrastNorm',
  'noiseNorm',
  'saturation',
  'texture',
  'blockiness',
  'compressionScore',
];

/**
 * Normalize a raw feature vector to [0,1]-ish range using fixed scaling factors
 * derived from empirical analysis of the synthetic dataset.
 */
const FEATURE_SCALES: Record<string, number> = {
  sharpness: 1000,
  edgeDensity: 0.3,
  brightnessNorm: 1,
  darkPixelRatio: 0.5,
  brightPixelRatio: 0.5,
  contrastNorm: 1,
  noiseNorm: 1,
  saturation: 1,
  texture: 4,
  blockiness: 1,
  compressionScore: 1,
};

export function normalizeFeatures(features: ImageFeatures): number[] {
  return FEATURE_KEYS.map((key) => {
    const val = features[key] as number;
    const scale = FEATURE_SCALES[key] || 1;
    return Math.min(1, Math.max(0, val / scale));
  });
}

/**
 * Build the TensorFlow.js model architecture.
 */
export function buildModel(): tf.Sequential {
  const model = tf.sequential();

  model.add(
    tf.layers.dense({
      inputShape: [FEATURE_KEYS.length],
      units: 32,
      activation: 'relu',
      kernelInitializer: 'glorotUniform',
    })
  );
  model.add(tf.layers.batchNormalization());
  model.add(tf.layers.dropout({ rate: 0.2 }));

  model.add(
    tf.layers.dense({
      units: 16,
      activation: 'relu',
      kernelInitializer: 'glorotUniform',
    })
  );
  model.add(tf.layers.batchNormalization());
  model.add(tf.layers.dropout({ rate: 0.2 }));

  model.add(
    tf.layers.dense({
      units: LABELS.length,
      activation: 'softmax',
    })
  );

  model.compile({
    optimizer: tf.train.adam(0.001),
    loss: 'categoricalCrossentropy',
    metrics: ['accuracy'],
  });

  return model;
}

/**
 * Train the model on a dataset.
 * Returns the training history.
 */
export async function trainModel(
  model: tf.Sequential,
  dataset: Dataset,
  epochs = 40,
  batchSize = 16,
  onEpoch?: (epoch: number, logs: tf.Logs) => void
): Promise<tf.History> {
  const xs = tf.tensor2d(
    dataset.samples.map((s) => normalizeFeatures(s.features))
  );
  const ys = tf.oneHot(
    tf.tensor1d(
      dataset.samples.map((s) => LABEL_TO_INDEX[s.label]),
      'int32'
    ),
    LABELS.length
  );

  const history = await model.fit(xs, ys, {
    epochs,
    batchSize,
    shuffle: true,
    validationSplit: 0.15,
    callbacks: {
      onEpochEnd: (epoch, logs) => {
        if (onEpoch) onEpoch(epoch, logs ?? {});
      },
    },
  });

  xs.dispose();
  ys.dispose();
  return history;
}

export interface PredictionResult {
  label: QualityLabel;
  probabilities: number[];
  confidence: number;
}

/**
 * Run inference on a single feature vector.
 */
export function predict(model: tf.Sequential, features: ImageFeatures): PredictionResult {
  const input = tf.tensor2d([normalizeFeatures(features)]);
  const output = model.predict(input) as tf.Tensor;
  const probs = Array.from(output.dataSync()) as number[];

  const maxIdx = probs.indexOf(Math.max(...probs));
  const label = LABELS[maxIdx];
  const confidence = probs[maxIdx];

  input.dispose();
  output.dispose();

  return { label, probabilities: probs, confidence };
}

/**
 * Run inference on a batch of feature vectors (used for evaluation).
 */
export function predictBatch(model: tf.Sequential, samples: DatasetSample[]): PredictionResult[] {
  const input = tf.tensor2d(samples.map((s) => normalizeFeatures(s.features)));
  const output = model.predict(input) as tf.Tensor;
  const probsData = output.dataSync();

  const results: PredictionResult[] = [];
  for (let i = 0; i < samples.length; i++) {
    const probs = Array.from(probsData.slice(i * LABELS.length, (i + 1) * LABELS.length));
    const maxIdx = probs.indexOf(Math.max(...probs));
    results.push({
      label: LABELS[maxIdx],
      probabilities: probs,
      confidence: probs[maxIdx],
    });
  }

  input.dispose();
  output.dispose();
  return results;
}

// ---------------------------------------------------------------------------
// Evaluation
// ---------------------------------------------------------------------------

export interface EvaluationMetrics {
  accuracy: number;
  precision: number;
  recall: number;
  f1Score: number;
  confusionMatrix: number[][];
  perClassPrecision: number[];
  perClassRecall: number[];
  perClassF1: number[];
  support: number[];
  totalSamples: number;
}

/**
 * Evaluate the model on a test dataset.
 * Computes accuracy, precision, recall, F1-score, and confusion matrix.
 */
export function evaluateModel(
  model: tf.Sequential,
  dataset: Dataset
): EvaluationMetrics {
  const predictions = predictBatch(model, dataset.samples);
  const trueLabels = dataset.samples.map((s) => LABEL_TO_INDEX[s.label]);
  const predLabels = predictions.map((p) => LABEL_TO_INDEX[p.label]);

  const numClasses = LABELS.length;
  const confusion: number[][] = Array.from({ length: numClasses }, () =>
    new Array(numClasses).fill(0)
  );

  for (let i = 0; i < trueLabels.length; i++) {
    confusion[trueLabels[i]][predLabels[i]]++;
  }

  const support = trueLabels.map((_, i) =>
    trueLabels.filter((t) => t === i).length
  );

  const perClassPrecision: number[] = [];
  const perClassRecall: number[] = [];
  const perClassF1: number[] = [];

  for (let c = 0; c < numClasses; c++) {
    const tp = confusion[c][c];
    const fp = confusion.reduce((sum, row, i) => (i !== c ? sum + row[c] : sum), 0);
    const fn = confusion[c].reduce((sum, val, i) => (i !== c ? sum + val : sum), 0);

    const precision = tp + fp > 0 ? tp / (tp + fp) : 0;
    const recall = tp + fn > 0 ? tp / (tp + fn) : 0;
    const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;

    perClassPrecision.push(precision);
    perClassRecall.push(recall);
    perClassF1.push(f1);
  }

  const totalSamples = trueLabels.length;
  const correct = trueLabels.filter((t, i) => t === predLabels[i]).length;
  const accuracy = correct / totalSamples;

  // Macro averages
  const precision = perClassPrecision.reduce((a, b) => a + b, 0) / numClasses;
  const recall = perClassRecall.reduce((a, b) => a + b, 0) / numClasses;
  const f1Score = perClassF1.reduce((a, b) => a + b, 0) / numClasses;

  return {
    accuracy,
    precision,
    recall,
    f1Score,
    confusionMatrix: confusion,
    perClassPrecision,
    perClassRecall,
    perClassF1,
    support,
    totalSamples,
  };
}

// ---------------------------------------------------------------------------
// Model persistence (IndexedDB)
// ---------------------------------------------------------------------------

const MODEL_STORAGE_KEY = 'indexeddb://image-quality-model';

/**
 * Save the trained model to IndexedDB so it persists across sessions.
 */
export async function saveModel(model: tf.Sequential): Promise<void> {
  await model.save(MODEL_STORAGE_KEY);
}

/**
 * Load a previously trained model from IndexedDB.
 * Returns null if no saved model exists.
 */
export async function loadSavedModel(): Promise<tf.Sequential | null> {
  try {
    const models = await tf.io.listModels();
    if (!(MODEL_STORAGE_KEY in models)) return null;
    const loaded = await tf.loadLayersModel(MODEL_STORAGE_KEY);
    loaded.compile({
      optimizer: tf.train.adam(0.001),
      loss: 'categoricalCrossentropy',
      metrics: ['accuracy'],
    });
    return loaded as tf.Sequential;
  } catch {
    return null;
  }
}

/**
 * Check whether a saved model exists in IndexedDB.
 */
export async function hasSavedModel(): Promise<boolean> {
  try {
    const models = await tf.io.listModels();
    return MODEL_STORAGE_KEY in models;
  } catch {
    return false;
  }
}

/**
 * Delete the saved model from IndexedDB (for re-training).
 */
export async function deleteSavedModel(): Promise<void> {
  try {
    await tf.io.removeModel(MODEL_STORAGE_KEY);
  } catch {
    // ignore
  }
}
