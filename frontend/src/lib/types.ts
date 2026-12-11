// Mirrors backend/app/schemas (Pydantic). Keep in sync when the API changes.

export type MatchStatus = "Matched" | "Needs Verification" | "Unmatched";
export type JobState = "queued" | "running" | "completed" | "failed";
export type StageState = "pending" | "running" | "done" | "failed" | "skipped";

export interface StatusCounts {
  matched: number;
  needs_verification: number;
  unmatched: number;
}

export interface JobStage {
  key: string;
  label: string;
  state: StageState;
  detail: string | null;
  progress: number | null;
  started_at: string | null;
  finished_at: string | null;
}

export interface JobStatus {
  id: string;
  state: JobState;
  created_at: string;
  started_at: string | null;
  finished_at: string | null;
  prescription_name: string;
  strip_names: string[];
  prescription_file: string | null;
  strip_files: string[];
  stages: JobStage[];
  current_stage: string | null;
  error: string | null;
  counts: StatusCounts | null;
  duration_seconds: number | null;
}

export interface AnalysisSummary {
  id: string;
  state: JobState;
  created_at: string;
  finished_at: string | null;
  prescription_name: string;
  strip_count: number;
  counts: StatusCounts | null;
  error: string | null;
  duration_seconds: number | null;
}

export interface QualityReport {
  width: number;
  height: number;
  sharpness: number;
  edge_density: number;
  brightness: number;
  contrast: number;
  status: "ok" | "warning" | "rejected";
  issues: string[];
  warnings: string[];
}

export interface IngredientEvidence {
  ingredient: string;
  count: number;
  tier: "strict" | "relaxed" | "partner" | "brand" | "llm";
  samples: string[];
}

export interface StripProfile {
  image_name: string;
  stored_name: string;
  oriented_name: string | null;
  status: "ok" | "rejected" | "ocr_failed" | "error";
  messages: string[];
  quality: QualityReport | null;
  rotations_read: number[];
  ocr_texts: Record<string, string>;
  ocr_quality: number;
  ingredients: string[];
  ingredient_evidence: IngredientEvidence[];
  composition_source: string;
  composition_in_database: boolean;
  brand: string | null;
  brand_products: string[];
  strengths: string[];
  dosage_form: string | null;
  llm_used: boolean;
  processing_seconds: number;
}

export interface PrescriptionItem {
  record_number: number;
  medicine_name: string;
  dosage_form: string | null;
  strength_text: string | null;
  strengths: string[];
  dose_pattern: string | null;
  dose_pattern_meaning: string | null;
  frequency: string | null;
  frequency_meaning: string | null;
  duration: string | null;
  instructions: string | null;
  ingredients: string[];
  resolution_source: string;
  resolution_verified: boolean;
  matched_product: string | null;
  ambiguous: boolean;
  notes: string[];
  raw_text: string | null;
}

export interface PrescriptionResult {
  source_file: string;
  input_type: "pdf_text" | "pdf_ocr" | "image_ocr";
  quality: QualityReport | null;
  ocr_text: string;
  items: PrescriptionItem[];
  messages: string[];
  llm_used: boolean;
}

export interface ScoreBreakdown {
  ingredients: number | null;
  name: number | null;
  strength: number | null;
  dosage_form: number | null;
  total: number;
}

export interface CandidateScore {
  record_number: number;
  medicine_name: string;
  compatible: boolean;
  rejection_reason: string | null;
  scores: ScoreBreakdown;
  strength_verdict: string;
  form_verdict: string;
  ingredient_relation: string;
}

export interface MatchResult {
  image_name: string;
  stored_name: string;
  oriented_name: string | null;
  extracted_text: string;
  strip_ingredients: string[];
  strip_strengths: string[];
  strip_dosage_form: string | null;
  strip_brand: string | null;
  record_number: number | null;
  prescription_medicine: string | null;
  prescription_ingredients: string[];
  prescription_strength: string | null;
  prescription_dosage_form: string | null;
  prescription_frequency: string | null;
  prescription_duration: string | null;
  prescription_instructions: string | null;
  scores: ScoreBreakdown;
  confidence: number;
  confidence_label: "High" | "Medium" | "Low" | "None";
  status: MatchStatus;
  reasons: string[];
  second_best: CandidateScore | null;
  candidates: CandidateScore[];
}

export interface PrescriptionItemStatus {
  record_number: number;
  medicine_name: string;
  ingredients: string[];
  strength: string | null;
  status: "Matched" | "Needs Verification" | "No Strip";
  matched_strips: string[];
  notes: string[];
}

export interface AnalysisResult {
  id: string;
  created_at: string;
  finished_at: string;
  duration_seconds: number;
  prescription: PrescriptionResult | null;
  strips: StripProfile[];
  matches: MatchResult[];
  item_statuses: PrescriptionItemStatus[];
  counts: StatusCounts;
  messages: string[];
  llm_calls: number;
  settings_snapshot: Record<string, unknown>;
}

export interface DashboardStats {
  total_analyses: number;
  completed_analyses: number;
  failed_analyses: number;
  running_analyses: number;
  strips_processed: number;
  matched: number;
  needs_verification: number;
  unmatched: number;
  average_duration_seconds: number | null;
  recent: AnalysisSummary[];
}

export interface HealthResponse {
  status: "ok" | "degraded";
  app: string;
  medicine_database: Record<string, number>;
  tesseract: string | null;
  ocr_models_loaded: boolean;
  llm_configured: boolean;
  llm_provider: string;
  llm_model: string | null;
  issues: string[];
}
