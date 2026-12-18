export interface FeatureContribution {
  feature: string;
  value: number;
  contribution: number;
  abs_contribution: number;
  direction: 'supports' | 'opposes';
}

export interface PredictionExplanation {
  method: string;
  target_class: string;
  baseline_probability: number;
  predicted_probability: number;
  top_features: FeatureContribution[];
  all_features?: FeatureContribution[];
}

export interface PredictionResult {
  prediction: string;
  confidence: number;
  is_attack: boolean;
  gateway?: string;
  probabilities: Record<string, number>;
  explanation: PredictionExplanation;
}

export interface GlobalFeatureRow {
  feature: string;
  ig_rank: number;
  rf_importance: number;
  rf_rank: number;
}

export interface ElbowPoint {
  k: number;
  ig_threshold_bits: number;
  cv_accuracy: number;
  cv_macro_f1: number;
  combined_score: number;
  fit_time_s: number;
}

export interface ElbowReport {
  method: string;
  selection_metric: string;
  optimal_k: number;
  learned_ig_threshold_bits: number;
  selected_features: string[];
  paper_baseline: { ig_threshold_bits: number; feature_count: number };
  elbow_point: ElbowPoint;
  curve: ElbowPoint[];
}

export interface AnalysisResponse {
  test_accuracy: number | null;
  selection_mode: string;
  n_features: number;
  classes: string[];
  global_feature_profile: GlobalFeatureRow[];
  ig_elbow_report: ElbowReport | null;
}

interface CompactTree {
  f: number[];
  t: number[];
  l: number[];
  r: number[];
  v: number[][];
}

interface WebModelPayload {
  features: string[];
  classes: string[];
  test_accuracy: number | null;
  selection_mode: string;
  rf_importances: number[];
  mean: number[] | null;
  scale: number[] | null;
  ig_elbow_report?: ElbowReport | null;
  trees: CompactTree[];
}

let cachedModel: Promise<WebModelPayload> | null = null;

export function loadWebModel(): Promise<WebModelPayload> {
  if (!cachedModel) {
    cachedModel = fetch('model-web.json').then((res) => {
      if (!res.ok) throw new Error('Unable to load model-web.json');
      return res.json() as Promise<WebModelPayload>;
    });
  }
  return cachedModel;
}

function normalizeNode(vals: number[]): number[] {
  const sum = vals.reduce((acc, x) => acc + x, 0);
  return sum > 0 ? vals.map((x) => x / sum) : vals;
}

export async function predictInBrowser(
  values: Record<string, number>,
  topK = 5
): Promise<PredictionResult> {
  const model = await loadWebModel();
  const nFeatures = model.features.length;
  const nClasses = model.classes.length;
  const nTrees = model.trees.length;

  const xScaled = model.features.map((feat, idx) => {
    const raw = Number(values[feat]);
    if (!Number.isFinite(raw)) {
      throw new Error(`Feature "${feat}" must be numeric`);
    }
    if (model.mean && model.scale) {
      const s = model.scale[idx] === 0 ? 1 : model.scale[idx];
      return (raw - model.mean[idx]) / s;
    }
    return raw;
  });

  const bias = new Array<number>(nClasses).fill(0);
  const contribs = Array.from({ length: nFeatures }, () => new Array<number>(nClasses).fill(0));
  const proba = new Array<number>(nClasses).fill(0);

  for (const tree of model.trees) {
    let node = 0;
    let prevProbs = normalizeNode(tree.v[node]);
    for (let c = 0; c < nClasses; c++) bias[c] += prevProbs[c];

    while (tree.l[node] !== -1 && tree.r[node] !== -1) {
      const featIdx = tree.f[node];
      const nextNode = xScaled[featIdx] <= tree.t[node] ? tree.l[node] : tree.r[node];
      const childProbs = normalizeNode(tree.v[nextNode]);
      for (let c = 0; c < nClasses; c++) {
        contribs[featIdx][c] += childProbs[c] - prevProbs[c];
      }
      prevProbs = childProbs;
      node = nextNode;
    }

    for (let c = 0; c < nClasses; c++) proba[c] += prevProbs[c];
  }

  for (let c = 0; c < nClasses; c++) {
    bias[c] /= nTrees;
    proba[c] /= nTrees;
    for (let f = 0; f < nFeatures; f++) {
      contribs[f][c] /= nTrees;
    }
  }

  let predIdx = 0;
  for (let c = 1; c < nClasses; c++) {
    if (proba[c] > proba[predIdx]) predIdx = c;
  }
  const predClass = model.classes[predIdx];

  const items: FeatureContribution[] = model.features.map((feat, idx) => {
    const val = contribs[idx][predIdx];
    return {
      feature: feat,
      value: Number(values[feat]),
      contribution: Number(val.toFixed(6)),
      abs_contribution: Number(Math.abs(val).toFixed(6)),
      direction: val >= 0 ? 'supports' : 'opposes',
    };
  });
  items.sort((a, b) => b.abs_contribution - a.abs_contribution);

  const probabilities: Record<string, number> = {};
  model.classes.forEach((cls, idx) => {
    probabilities[cls] = Number(proba[idx].toFixed(4));
  });

  return {
    prediction: predClass,
    confidence: Number(proba[predIdx].toFixed(4)),
    is_attack: predClass !== 'BENIGN',
    probabilities,
    explanation: {
      method: 'Browser Edge RF Tree-Path Attribution',
      target_class: predClass,
      baseline_probability: Number(bias[predIdx].toFixed(6)),
      predicted_probability: Number(proba[predIdx].toFixed(6)),
      top_features: items.slice(0, topK),
      all_features: items,
    },
  };
}

export async function getBrowserAnalysis(): Promise<AnalysisResponse> {
  const model = await loadWebModel();
  const rows: GlobalFeatureRow[] = model.features.map((feat, idx) => ({
    feature: feat,
    ig_rank: idx + 1,
    rf_importance: model.rf_importances[idx] ?? 0,
    rf_rank: idx + 1,
  }));
  const sorted = [...rows].sort((a, b) => b.rf_importance - a.rf_importance);
  sorted.forEach((row, idx) => {
    row.rf_rank = idx + 1;
  });

  return {
    test_accuracy: model.test_accuracy,
    selection_mode: model.selection_mode,
    n_features: model.features.length,
    classes: model.classes,
    global_feature_profile: rows,
    ig_elbow_report: model.ig_elbow_report ?? null,
  };
}
