/**
 * Supabase Storage Layer
 *
 * Handles saving and retrieving analysis results from the Supabase database.
 * The frontend talks directly to Supabase using the anon key (single-tenant,
 * no-auth app — all analyses are publicly viewable).
 */

import { createClient, SupabaseClient } from '@supabase/supabase-js';
import { AnalysisResult, DetectedIssue, ImageStatistics } from '@/ml/pipeline';

const supabaseUrl = import.meta.env.VITE_SUPABASE_URL;
const supabaseAnonKey = import.meta.env.VITE_SUPABASE_ANON_KEY;

let client: SupabaseClient | null = null;

function getClient(): SupabaseClient {
  if (!client) {
    client = createClient(supabaseUrl, supabaseAnonKey);
  }
  return client;
}

/**
 * Row shape in the `analyses` table.
 */
interface AnalysisRow {
  id: string;
  filename: string;
  image_data: string | null;
  quality_score: number;
  quality_label: string;
  issues: DetectedIssue[];
  image_statistics: ImageStatistics;
  explanation: string;
  model_version: string;
  created_at: string;
}

/**
 * Save an analysis result to the database.
 * Returns the saved row with its generated id.
 */
export async function saveAnalysis(
  result: AnalysisResult
): Promise<{ id: string; created_at: string } | null> {
  const supabase = getClient();
  const { data, error } = await supabase
    .from('analyses')
    .insert({
      filename: result.filename,
      image_data: result.imageData,
      quality_score: result.qualityScore,
      quality_label: result.qualityLabel,
      issues: result.issues,
      image_statistics: result.statistics,
      explanation: result.explanation,
      model_version: result.modelVersion,
    })
    .select('id, created_at')
    .single();

  if (error) {
    console.error('Failed to save analysis:', error.message);
    return null;
  }

  return { id: data.id, created_at: data.created_at };
}

/**
 * Fetch all analyses, ordered by most recent first.
 */
export async function fetchAnalyses(limit = 50): Promise<AnalysisResult[]> {
  const supabase = getClient();
  const { data, error } = await supabase
    .from('analyses')
    .select('*')
    .order('created_at', { ascending: false })
    .limit(limit);

  if (error) {
    console.error('Failed to fetch analyses:', error.message);
    return [];
  }

  return (data as AnalysisRow[]).map(rowToResult);
}

/**
 * Fetch a single analysis by id.
 */
export async function fetchAnalysisById(id: string): Promise<AnalysisResult | null> {
  const supabase = getClient();
  const { data, error } = await supabase
    .from('analyses')
    .select('*')
    .eq('id', id)
    .maybeSingle();

  if (error || !data) {
    console.error('Failed to fetch analysis:', error?.message ?? 'Not found');
    return null;
  }

  return rowToResult(data as AnalysisRow);
}

/**
 * Delete an analysis by id.
 */
export async function deleteAnalysis(id: string): Promise<boolean> {
  const supabase = getClient();
  const { error } = await supabase.from('analyses').delete().eq('id', id);
  if (error) {
    console.error('Failed to delete analysis:', error.message);
    return false;
  }
  return true;
}

/**
 * Check database connectivity by counting rows.
 */
export async function checkDatabaseConnection(): Promise<boolean> {
  try {
    const supabase = getClient();
    const { count, error } = await supabase
      .from('analyses')
      .select('*', { count: 'exact', head: true });
    return !error;
  } catch {
    return false;
  }
}

function rowToResult(row: AnalysisRow): AnalysisResult {
  return {
    id: row.id,
    filename: row.filename,
    imageData: row.image_data ?? '',
    qualityScore: row.quality_score,
    qualityLabel: row.quality_label as AnalysisResult['qualityLabel'],
    issues: row.issues ?? [],
    statistics: row.image_statistics ?? ({} as ImageStatistics),
    explanation: row.explanation,
    modelVersion: row.model_version,
    modelPrediction: {
      label: row.quality_label as AnalysisResult['qualityLabel'],
      probabilities: [],
      confidence: 0,
    },
    features: {} as AnalysisResult['features'],
    createdAt: row.created_at,
  };
}
