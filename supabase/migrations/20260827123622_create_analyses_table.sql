/*
# Create analyses table for Image Quality Detection

## Overview
Creates the `analyses` table to persist image quality analysis results from the AI/ML pipeline.
This is a single-tenant application (no user authentication) — all analyses are publicly viewable.

## New Tables
- `analyses`
  - `id` (uuid, primary key)
  - `filename` (text) — original uploaded filename
  - `image_data` (text, base64 data URL thumbnail) — small preview stored for history
  - `quality_score` (integer, 0-100) — overall quality score
  - `quality_label` (text) — ACCEPTABLE | DEGRADED | DEFECTIVE
  - `issues` (jsonb) — array of detected issues with severity/confidence
  - `image_statistics` (jsonb) — extracted image features
  - `explanation` (text) — human-readable explanation
  - `model_version` (text) — ML model version used
  - `created_at` (timestamptz) — analysis timestamp

## Security
- RLS enabled on `analyses`.
- All CRUD operations allowed for anon + authenticated (single-tenant, no-auth app).
- Data is intentionally public/shared — anyone can view analysis history and create new analyses.
*/

CREATE TABLE IF NOT EXISTS analyses (
  id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  filename text NOT NULL,
  image_data text,
  quality_score integer NOT NULL,
  quality_label text NOT NULL,
  issues jsonb NOT NULL DEFAULT '[]'::jsonb,
  image_statistics jsonb NOT NULL DEFAULT '{}'::jsonb,
  explanation text NOT NULL,
  model_version text NOT NULL,
  created_at timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_analyses_created_at ON analyses (created_at DESC);

ALTER TABLE analyses ENABLE ROW LEVEL SECURITY;

DROP POLICY IF EXISTS "anon_select_analyses" ON analyses;
CREATE POLICY "anon_select_analyses" ON analyses FOR SELECT
  TO anon, authenticated USING (true);

DROP POLICY IF EXISTS "anon_insert_analyses" ON analyses;
CREATE POLICY "anon_insert_analyses" ON analyses FOR INSERT
  TO anon, authenticated WITH CHECK (true);

DROP POLICY IF EXISTS "anon_update_analyses" ON analyses;
CREATE POLICY "anon_update_analyses" ON analyses FOR UPDATE
  TO anon, authenticated USING (true) WITH CHECK (true);

DROP POLICY IF EXISTS "anon_delete_analyses" ON analyses;
CREATE POLICY "anon_delete_analyses" ON analyses FOR DELETE
  TO anon, authenticated USING (true);
