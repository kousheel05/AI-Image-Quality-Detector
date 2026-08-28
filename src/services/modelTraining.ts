/**
 * Model Training Service
 *
 * Orchestrates the full ML lifecycle in the browser:
 * 1. Generate synthetic base images
 * 2. Create degraded variants (dataset)
 * 3. Extract features
 * 4. Split into train/test
 * 5. Train the TensorFlow.js model
 * 6. Evaluate on the test set
 * 7. Save the trained model to IndexedDB
 *
 * This runs entirely client-side — no external AI APIs.
 */

import * as tf from '@tensorflow/tfjs';
import {
  buildModel,
  trainModel,
  evaluateModel,
  saveModel,
  loadSavedModel,
  hasSavedModel,
  deleteSavedModel,
  normalizeFeatures,
  EvaluationMetrics,
  MODEL_VERSION,
} from '@/ml/model';
import {
  generateBaseImages,
  generateDataset,
  buildDatasetFromImages,
  splitDataset,
  Dataset,
} from '@/ml/dataset';
import { ImageFeatures } from '@/ml/features';

export interface TrainingProgress {
  epoch: number;
  totalEpochs: number;
  loss: number;
  accuracy: number;
  valLoss: number;
  valAccuracy: number;
}

export interface TrainingResult {
  success: boolean;
  metrics: EvaluationMetrics | null;
  model: tf.Sequential | null;
  trainSize: number;
  testSize: number;
  durationMs: number;
  error?: string;
}

export interface FeatureImportance {
  feature: string;
  importance: number;
}

const FEATURE_NAMES = [
  'Sharpness',
  'Edge Density',
  'Brightness',
  'Dark Pixel Ratio',
  'Bright Pixel Ratio',
  'Contrast',
  'Noise',
  'Saturation',
  'Texture',
  'Blockiness',
  'Compression Score',
];

/**
 * Train the model from scratch using synthetic data.
 * Reports progress via the callback.
 */
export async function trainNewModel(
  onProgress?: (progress: TrainingProgress) => void,
  baseImageCount = 12,
  epochs = 40
): Promise<TrainingResult> {
  const startTime = Date.now();

  try {
    await tf.ready();

    // 1. Generate base images
    const baseImages = generateBaseImages(baseImageCount, 128);

    // 2. Create degraded variants
    const generatedImages = generateDataset(baseImages);

    // 3. Extract features and build dataset
    const dataset = buildDatasetFromImages(generatedImages);

    // 4. Split into train/test (80/20)
    const { train, test } = splitDataset(dataset, 0.2, 42);

    // 5. Build and train model
    const model = buildModel();

    await trainModel(model, train, epochs, 16, (epoch, logs) => {
      if (onProgress) {
        onProgress({
          epoch: epoch + 1,
          totalEpochs: epochs,
          loss: logs.loss ?? 0,
          accuracy: logs.acc ?? 0,
          valLoss: logs.val_loss ?? 0,
          valAccuracy: logs.val_acc ?? 0,
        });
      }
    });

    // 6. Evaluate on test set
    const metrics = evaluateModel(model, test);

    // 7. Save model to IndexedDB
    await saveModel(model);

    const durationMs = Date.now() - startTime;

    return {
      success: true,
      metrics,
      model,
      trainSize: train.samples.length,
      testSize: test.samples.length,
      durationMs,
    };
  } catch (err) {
    return {
      success: false,
      metrics: null,
      model: null,
      trainSize: 0,
      testSize: 0,
      durationMs: Date.now() - startTime,
      error: err instanceof Error ? err.message : 'Unknown training error',
    };
  }
}

/**
 * Load the saved model from IndexedDB, or train a new one if none exists.
 */
export async function loadOrTrainModel(
  onProgress?: (progress: TrainingProgress) => void
): Promise<{ model: tf.Sequential; metrics: EvaluationMetrics | null; trained: boolean }> {
  await tf.ready();

  const saved = await loadSavedModel();
  if (saved) {
    // Model exists — we don't re-evaluate on load (would need to regenerate test data)
    // The metrics from the last training are displayed in the UI state
    return { model: saved, metrics: null, trained: false };
  }

  // No saved model — train one now
  const result = await trainNewModel(onProgress);
  if (result.success && result.model) {
    return { model: result.model, metrics: result.metrics, trained: true };
  }

  throw new Error(result.error ?? 'Failed to train model');
}

/**
 * Compute feature importance using the trained model's weights.
 * Measures the L1 norm of the input-layer weights for each feature.
 */
export function computeFeatureImportance(model: tf.Sequential): FeatureImportance[] {
  try {
    const inputLayer = model.layers[0] as tf.layers.Layer;
    const weights = inputLayer.getWeights();
    if (!weights || weights.length === 0) return [];

    const weightMatrix = weights[0] as tf.Tensor2D; // [numFeatures, numUnits]
    const data = weightMatrix.dataSync();
    const numFeatures = weightMatrix.shape[0];
    const numUnits = weightMatrix.shape[1];

    const importances: FeatureImportance[] = [];
    for (let f = 0; f < numFeatures; f++) {
      let l1Sum = 0;
      for (let u = 0; u < numUnits; u++) {
        l1Sum += Math.abs(data[f * numUnits + u]);
      }
      importances.push({
        feature: FEATURE_NAMES[f] ?? `Feature ${f}`,
        importance: l1Sum / numUnits,
      });
    }

    // Normalize to 0-1
    const max = Math.max(...importances.map((i) => i.importance), 0.001);
    return importances.map((i) => ({
      feature: i.feature,
      importance: i.importance / max,
    }));
  } catch {
    return FEATURE_NAMES.map((name) => ({ feature: name, importance: 0 }));
  }
}

/**
 * Retrain the model (delete old, train new).
 */
export async function retrainModel(
  onProgress?: (progress: TrainingProgress) => void
): Promise<TrainingResult> {
  await deleteSavedModel();
  return trainNewModel(onProgress);
}

export { hasSavedModel, deleteSavedModel, normalizeFeatures, MODEL_VERSION };
export type { EvaluationMetrics, Dataset, ImageFeatures };
