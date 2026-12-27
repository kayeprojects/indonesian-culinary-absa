export type ThemeMode = 'light' | 'dark';
export type Sentiment = 'positive' | 'neutral' | 'negative' | 'others';
export type Aspect = 'food_taste' | 'ambience' | 'price' | 'service' | 'cleanliness';
export type NavTab = 'peta' | 'benchmark' | 'korpus';

export interface Place {
  place_id: string;
  place_name: string;
  lat: number;
  lon: number;
  coord_source: 'raw_csv' | 'kml_fallback' | string;
  address: string;
  category: string;
  avg_rating: number | null;
  google_maps_url: string;
  review_count: number;
  annotation_count: number;
  test_review_count: number;
  contrast_review_count: number;
  strict_pos_neg_count: number;
  counts: Record<Sentiment, number>;
  positive_ratio: number;
  dominant_sentiment: Sentiment;
  composite_score: number;
  aspect_scores: Record<Aspect, number | null>;
  aspect_counts: Record<Aspect, number>;
  aspects_present: Aspect[];
  tags: string[];
}

export interface ReviewItem {
  id: string;
  a: Aspect;
  s: Sentiment;
  t: string;
  o: string;
  sp: 'train' | 'val' | 'test';
  p?: {
    E07?: Sentiment | null;
    E26?: Sentiment | null;
    E31?: Sentiment | null;
    E32?: Sentiment | null;
  };
}

export interface TestPredictionRow {
  id: string;
  pid: string;
  place_name: string;
  a: Aspect;
  s: Sentiment;
  t: string;
  o: string;
  E07?: Sentiment | null;
  E16?: Sentiment | null;
  E21?: Sentiment | null;
  E26?: Sentiment | null;
  E31?: Sentiment | null;
  E32?: Sentiment | null;
}

export interface ContrastExample {
  review_id: string;
  place_id: string;
  place_name: string;
  review_text: string;
  n_aspects: number;
  items: Array<{
    aspect: Aspect;
    sentiment: Sentiment;
    opinion_span: string;
  }>;
}

export interface ExperimentRow {
  experiment_id: string;
  keluarga: string;
  model: string;
  approach: string;
  representasi: string;
  augmentasi: string;
  train_size_before_aug: number;
  train_size_after_aug: number;
  val_size: number;
  test_size: number;
  accuracy: number | null;
  macro_f1: number | null;
  weighted_f1: number | null;
  f1_positive?: number | null;
  f1_neutral?: number | null;
  f1_negative?: number | null;
  f1_others?: number | null;
  delta_macro_f1?: number | null;
  best_epoch?: number | null;
  epochs_run?: number | null;
  best_val_f1?: number | null;
  trainable_params?: number | null;
  total_params?: number | null;
  trainable_percentage?: number | null;
  training_time_seconds?: number | null;
  adapter_size_mib?: number | null;
}

export interface RegistryRow {
  experiment_id: string;
  keluarga: string;
  model: string;
  representasi: string;
  augmentasi: string;
  status: string;
  benchmark_accuracy: number | null;
  benchmark_macro_f1: number | null;
  benchmark_weighted_f1: number | null;
  deployment_accuracy: number | null;
  deployment_macro_f1: number | null;
  deployment_weighted_f1: number | null;
}

export interface BenchmarksPayload {
  labels: Sentiment[];
  aspects: Aspect[];
  experiments: ExperimentRow[];
  registry: RegistryRow[];
  full_vs_lora: Array<{
    experiment_id_full: string;
    augmentasi: string;
    accuracy_full: number;
    macro_f1_full: number;
    weighted_f1_full: number;
    experiment_id_lora: string;
    accuracy_lora: number;
    macro_f1_lora: number;
    weighted_f1_lora: number;
    delta_macro_f1: number;
  }>;
  lora_efficiency: Array<{
    experiment_id: string;
    augmentasi: string;
    total_params: number;
    trainable_params: number;
    trainable_percentage: number;
    training_time_seconds: number;
    adapter_size_mib: number;
    best_epoch: number;
    frozen_params: number;
    training_time_minutes: number;
  }>;
  lora_tuning: Array<{
    trial: string;
    learning_rate: number;
    max_epochs: number;
    best_epoch: number;
    validation_macro_f1: number;
    training_time_seconds: number;
    selected: boolean;
  }>;
  lora_history: Array<{
    experiment_id: string;
    augmentasi: string;
    epoch: number;
    train_loss: number;
    val_accuracy: number;
    val_macro_f1: number;
  }>;
  e32_trials?: Array<{
    trial_name: string;
    r: number;
    alpha: number;
    target_modules: string[];
    lr: number;
    best_epoch: number;
    epochs_run: number;
    best_val_acc: number;
    best_val_f1: number;
    trainable_percentage: number;
    training_time_minutes: number;
    stop_reason: string;
    selected: boolean;
  }>;
  e31_trials: Array<{
    trial_id: string;
    condition: string;
    max_length: number;
    epochs: number;
    best_epoch: number;
    learning_rate: number;
    accuracy: number;
    macro_f1: number;
    weighted_f1: number;
    training_time_minutes: number;
    selected: boolean;
  }>;
  e31_history: Array<{
    trial_id: string;
    condition: string;
    epochs_max: number;
    epoch: number;
    train_loss: number;
    val_accuracy: number;
    val_macro_f1: number;
  }>;
  confusion_matrices: Record<string, { label: string; matrix: number[][] }>;
  per_aspect: Array<{
    aspect: Aspect;
    support: number;
    E21_acc: number;
    E21_mf1: number;
    E26_acc: number;
    E26_mf1: number;
    E31_acc: number;
    E31_mf1: number;
    E32_acc?: number;
    E32_mf1?: number;
  }>;
  augmentation_sizes: Array<{
    condition: string;
    train_before: number;
    train_after: number;
    synthetic_added: number;
    val: number;
    test: number;
  }>;
  augmentation_examples: Array<{
    method: string;
    review_id: string;
    aspect: string;
    label: string;
    original_text: string;
    augmented_text: string;
    check_status: string;
  }>;
  multi_aspect_stats: {
    total_reviews: number;
    multi_aspect_reviews: number;
    contrast_reviews: number;
    strict_pos_neg_reviews: number;
    contrast_places: number;
  };
  contrast_examples: ContrastExample[];
  corpus_stats: {
    raw_rows: number;
    clean_rows: number;
    duplicates_removed: number;
    unique_reviews: number;
    unique_places: number;
    sentiment_counts: Record<Sentiment, number>;
    aspect_counts: Record<Aspect, number>;
    truncation_128_pct: number;
    truncation_256_pct: number;
  };
  split_summary: Array<{
    split: string;
    rows: number;
    unique_reviews: number;
    proportion: number;
    positive: number;
    neutral: number;
    negative: number;
    others: number;
  }>;
}

export interface PredictResult {
  experiment_id: string;
  prediction: Sentiment;
  confidence: number;
  probabilities: Record<Sentiment, number>;
  inference_time_ms: number;
  loading_time_seconds: number;
}
