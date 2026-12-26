export interface RegionBox {
  x: number;
  y: number;
  w: number;
  h: number;
  peak_intensity?: number;
  mean_intensity?: number;
  area_ratio?: number;
}

export interface DetectorResult {
  id: number;
  detector_name: string;
  model_version: string;
  status: 'completed' | 'unavailable' | 'error';
  predicted_label: string | null;
  score: number | null;
  probabilities: Record<string, number> | null;
  heatmap_url: string | null;
  heatmap_type: string | null;
  explanation: string;
  limitations: string[];
  inference_ms: number | null;
}

export interface ForensicResult {
  id: number;
  test_name: string;
  status: string;
  signal_score: number | null;
  indicator_level: 'low' | 'moderate' | 'elevated' | 'info' | 'unavailable';
  summary: string;
  metrics: Record<string, any>;
  overlay_url: string | null;
  map_type: string | null;
  suspicious_regions: RegionBox[];
  limitations: string[];
}

export interface CrossExamTransform {
  id: string;
  name: string;
  category: string;
  params: Record<string, any>;
  status: string;
  predicted_label?: string;
  prob?: number;
  delta_prob?: number;
  consistent_with_baseline?: boolean;
  heatmap_cosine_similarity?: number | null;
  limitation: string;
  error?: string;
}

export interface CrossExamRun {
  id?: number;
  detector_name: string;
  model_version: string;
  baseline_label: string;
  baseline_prob: number;
  stability_score: number;
  stability_band?: string;
  consistency_rate: number;
  mean_abs_delta: number;
  max_abs_delta: number;
  localization_stability: number | null;
  prediction_flips: number;
  summary: string;
  transforms: CrossExamTransform[];
  limitations: string[];
  created_at?: string;
}

export interface CounterfactualComparison {
  mask_method: string;
  masked_label: string;
  masked_prob: number;
  delta_prob: number;
  label_changed: boolean;
}

export interface CounterfactualRun {
  id?: number;
  detector_name: string;
  mask_method: string;
  region: RegionBox;
  original_label: string;
  original_prob: number;
  masked_label: string;
  masked_prob: number;
  delta_prob: number;
  overlay_url: string | null;
  comparisons: CounterfactualComparison[];
  explanation: string;
  created_at?: string;
}

export interface GraphNode {
  id: string;
  label: string;
  type: 'image' | 'detector' | 'family' | 'forensic' | 'region' | 'experiment' | 'verdict';
  x: number;
  y: number;
  data: {
    evidence_source: string;
    detection_result: string;
    related_region: RegionBox | null;
    polarity: 'supporting' | 'contradictory' | 'neutral' | 'warning';
    limitations: string;
    model_version: string;
    score: number | null;
  };
}

export interface GraphEdge {
  id: string;
  source: string;
  target: string;
  label: string;
  polarity: string;
}

export interface Investigation {
  id: string;
  filename: string;
  sha256: string;
  perceptual_hash: string | null;
  mime_type: string;
  image_format: string;
  width: number;
  height: number;
  file_size_bytes: number;
  source_type: 'user_upload' | 'dataset_sample' | 'sandbox_generated';
  sandbox_action: string | null;
  image_url: string;
  thumbnail_url: string;
  status: string;
  final_verdict: string;
  verdict_summary: string;
  metadata: Record<string, any>;
  provenance: Record<string, any>;
  localization?: LocalizationSummary;
  fusion: {
    final_verdict?: string;
    reasoning?: string;
    manipulation_finding?: {
      status?: string;
      score?: number | null;
      domain_status?: string;
      model_version?: string | null;
      summary?: string;
    };
    score_breakdown?: Record<string, any>;
    evidence_families?: any[];
    supporting_evidence?: any[];
    contradictory_evidence?: any[];
    neutral_notes?: any[];
    probability_policy?: string;
  };
  uncertainty: {
    level?: string;
    is_inconclusive?: boolean;
    flag_count?: number;
    flags?: { code: string; severity: string; title: string; detail: string }[];
    recommendation?: string;
  };
  graph: {
    nodes: GraphNode[];
    edges: GraphEdge[];
    node_count?: number;
    edge_count?: number;
  };
  detectors: DetectorResult[];
  forensics: ForensicResult[];
  cross_exams: CrossExamRun[];
  counterfactuals: CounterfactualRun[];
  reports: { id: number; format: string; download_url: string; created_at: string }[];
  created_at: string;
  ground_truth_mask_url?: string;
  sample_true_label?: string;
}

export interface HistorySummary {
  id: string;
  filename: string;
  sha256: string;
  width: number;
  height: number;
  image_format: string;
  source_type: string;
  sandbox_action: string | null;
  final_verdict: string;
  ai_score?: number | null;
  ai_label?: string | null;
  ai_detector?: string | null;
  forgery_score: number | null;
  forgery_label: string | null;
  thumbnail_url: string;
  created_at: string;
  cross_exam_count: number;
  counterfactual_count: number;
}

export interface DemoSample {
  id: string;
  filename: string;
  true_label: string;
  source: string;
  has_gt_mask: boolean;
  image_url: string;
  gt_mask_url?: string;
}

export interface LocalizationSummary {
  localization_type: string;
  supervised_segmentation_available: boolean;
  supervised_segmentation_note: string;
  region_count: number;
  regions: (RegionBox & { weighted_score?: number; sources?: string[]; support_count?: number })[];
}

export interface MultimodalCase {
  id: string;
  modality: 'generator_attribution' | 'video' | 'audio';
  filename: string;
  sha256: string;
  file_size_bytes: number;
  media_url: string | null;
  status: string;
  final_verdict: string;
  primary_score: number | null;
  model_version: string | null;
  summary: string | null;
  retention_days?: number;
  result: Record<string, any>;
  report_download_url: string;
  json_download_url: string;
  created_at: string;
}

export interface RegistryModel {
  id: string;
  model_name: string;
  task: string;
  modality: string;
  role: string;
  architecture: string;
  version: string;
  weight_source: string;
  license: string;
  supported_formats: string[];
  preprocessing: string;
  hardware_requirements: string;
  memory_requirements?: {
    weights_mb: number | null;
    estimated_runtime_delta_mb: number | null;
    recommended_container_mb: number | null;
  };
  model_status?: string;
  runtime_status?: string;
  loaded: boolean;
  inference_ready?: boolean;
  inference_status: string;
  spatiotemporal_architecture?: boolean;
  error: string | null;
  limitations: string[];
}

export interface RuntimeTelemetry {
  process_rss_mb: number | null;
  container_limit_mb: number | null;
  headroom_mb: number | null;
  recommended_v2_cloud_ram_mb: number;
  v2_lazy_models_enabled: boolean;
  onnx_subprocess_v2_enabled?: boolean;
}

export type PageId =
  | 'command'
  | 'scanner'
  | 'attribution'
  | 'video'
  | 'audio'
  | 'pixeldna'
  | 'xray'
  | 'graph'
  | 'crossexam'
  | 'counterfactual'
  | 'sandbox'
  | 'fusion'
  | 'uncertainty'
  | 'passport'
  | 'registry'
  | 'history'
  | 'reports';
