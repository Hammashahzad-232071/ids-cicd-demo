import { Component, OnInit, signal } from '@angular/core';
import { DecimalPipe } from '@angular/common';
import { FormsModule } from '@angular/forms';
import { FEATURES, SAMPLES } from './model-schema';
import {
  AnalysisResponse,
  ElbowPoint,
  FeatureContribution,
  GlobalFeatureRow,
  PredictionResult,
  getBrowserAnalysis,
  predictInBrowser,
} from './edge-inference';

@Component({
  selector: 'app-root',
  imports: [FormsModule, DecimalPipe],
  templateUrl: './app.html',
  styleUrl: './app.css',
})
export class App implements OnInit {
  features = FEATURES;
  sampleNames = Object.keys(SAMPLES);
  values: Record<string, number> = { ...SAMPLES['BENIGN'] };
  result = signal<PredictionResult | null>(null);
  analysis = signal<AnalysisResponse | null>(null);
  inferenceSource = signal<'PHP API + Flask ML' | 'Flask API' | 'Browser Edge RF' | null>(null);
  message = signal('');
  loading = signal(false);
  isStaticHost = window.location.hostname.endsWith('github.io');

  ngOnInit() {
    void this.loadAnalysis();
  }

  loadSample(name: string) {
    this.values = { ...SAMPLES[name] };
    this.result.set(null);
    this.inferenceSource.set(null);
    this.message.set('');
  }

  async loadAnalysis() {
    if (!this.isStaticHost) {
      try {
        const res = await fetch('/api/analysis');
        if (res.ok) {
          this.analysis.set((await res.json()) as AnalysisResponse);
          return;
        }
      } catch {
        // Fall through to browser model profile
      }
    }
    try {
      this.analysis.set(await getBrowserAnalysis());
    } catch {
      // Optional panel; ignore if static asset unavailable during unit tests
    }
  }

  async predict() {
    this.loading.set(true);
    this.result.set(null);
    this.inferenceSource.set(null);
    this.message.set('');
    try {
      if (!this.isStaticHost) {
        try {
          const res = await fetch('/api/predict', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(this.values),
          });
          if (res.ok) {
            const payload = (await res.json()) as PredictionResult;
            this.result.set(payload);
            this.inferenceSource.set(payload.gateway === 'php-8' ? 'PHP API + Flask ML' : 'Flask API');
            return;
          }
        } catch {
          // Local Flask offline — fall back to browser edge RF
        }
      }

      const edgeResult = await predictInBrowser(this.values, 5);
      this.result.set(edgeResult);
      this.inferenceSource.set('Browser Edge RF');
    } catch {
      this.message.set(
        'Inference unavailable. Start Flask locally (python backend/app.py) or verify model-web.json.'
      );
    } finally {
      this.loading.set(false);
    }
  }

  probs() {
    const r = this.result();
    return r ? Object.entries(r.probabilities).sort((a, b) => b[1] - a[1]) : [];
  }

  topFeatureRows(): GlobalFeatureRow[] {
    const rows = this.analysis()?.global_feature_profile ?? [];
    return [...rows].sort((a, b) => a.rf_rank - b.rf_rank).slice(0, 8);
  }

  contribBarWidth(item: FeatureContribution): number {
    const top = this.result()?.explanation?.top_features ?? [];
    const maxAbs = Math.max(...top.map((f) => f.abs_contribution), 0.001);
    return Math.min(100, Math.round((item.abs_contribution / maxAbs) * 100));
  }

  formatSigned(val: number): string {
    return (val >= 0 ? '+' : '') + val.toFixed(3);
  }

  elbowPolyline(curve: ElbowPoint[], key: 'cv_accuracy' | 'cv_macro_f1'): string {
    if (!curve.length) return '';
    const minK = curve[0].k;
    const maxK = Math.max(curve[curve.length - 1].k, minK + 1);
    const minY = Math.min(...curve.map((c) => Math.min(c.cv_accuracy, c.cv_macro_f1)), 0.8);
    const spanY = Math.max(1.0 - minY, 0.01);
    return curve
      .map((pt) => {
        const x = 40 + ((pt.k - minK) / (maxK - minK)) * 380;
        const y = 150 - ((pt[key] - minY) / spanY) * 120;
        return `${x.toFixed(1)},${y.toFixed(1)}`;
      })
      .join(' ');
  }

  elbowPointX(curve: ElbowPoint[], k: number): number {
    if (!curve.length) return 40;
    const minK = curve[0].k;
    const maxK = Math.max(curve[curve.length - 1].k, minK + 1);
    return 40 + ((k - minK) / (maxK - minK)) * 380;
  }
}
