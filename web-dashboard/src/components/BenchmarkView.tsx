import { useMemo, useState } from 'react';
import { Download, MapPin } from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import {
  APPROACH_ORDER,
  ASPECT_FULL_NAME,
  AUG_NAME,
  AUG_ORDER,
  formatPct,
  getApproachHex,
  getSentimentHex,
  LABELS,
  SENTIMENT_NAME,
} from '../constants';
import type { BenchmarksPayload, Sentiment, TestPredictionRow, ThemeMode } from '../types';

interface BenchmarkViewProps {
  data: BenchmarksPayload;
  testPreds: TestPredictionRow[];
  testPredsLoading: boolean;
  onJumpToPlace: (placeId: string) => void;
  theme: ThemeMode;
}

type MetricKey = 'macro_f1' | 'accuracy' | 'weighted_f1';
type SubTab = 'compare' | 'lora' | 'e31' | 'table';
type ErrorPreset = 'all_err' | 'e31_vs_e07' | 'e31_vs_e26' | 'e26_vs_e31' | 'e32_vs_e26';

const METRIC_LABEL: Record<MetricKey, string> = {
  macro_f1: 'Macro-F1',
  accuracy: 'Accuracy',
  weighted_f1: 'Weighted-F1',
};

export function BenchmarkView({
  data,
  testPreds,
  testPredsLoading,
  onJumpToPlace,
  theme,
}: BenchmarkViewProps) {
  const [source, setSource] = useState<'benchmark' | 'deployment'>('benchmark');
  const [metric, setMetric] = useState<MetricKey>('macro_f1');
  const [subTab, setSubTab] = useState<SubTab>('compare');
  const [loraExpPick, setLoraExpPick] = useState<string>('E26');
  const [cmPick, setCmPick] = useState<string>('E31');
  const [selectedCell, setSelectedCell] = useState<{ actual: Sentiment; pred: Sentiment } | null>(null);
  const [errorPreset, setErrorPreset] = useState<ErrorPreset | null>(null);
  const [tblFilter, setTblFilter] = useState<string>('all');

  const isDark = theme === 'dark';
  const gridCol = isDark ? '#212A3C' : '#E6E8EC';
  const tickCol = isDark ? '#96A1B4' : '#4E5663';
  const cobalt = isDark ? '#5E8BFF' : '#264E98';
  const vermilion = isDark ? '#F05D48' : '#D63E2A';
  const positiveCol = isDark ? '#34D399' : '#15803D';

  const tooltipStyle = {
    backgroundColor: isDark ? '#121722' : '#FFFFFF',
    border: `1px solid ${isDark ? '#263044' : '#E2E5EB'}`,
    borderRadius: 8,
    fontSize: 12,
    color: isDark ? '#F1F4F9' : '#111317',
  };

  const rows = useMemo(() => {
    if (source === 'benchmark') return data.experiments;
    const regMap = new Map(data.registry.map((r) => [r.experiment_id, r]));
    return data.experiments.map((e) => {
      const reg = regMap.get(e.experiment_id);
      return {
        ...e,
        accuracy: reg?.deployment_accuracy ?? null,
        macro_f1: reg?.deployment_macro_f1 ?? null,
        weighted_f1: reg?.deployment_weighted_f1 ?? null,
      };
    });
  }, [data, source]);

  const validRows = useMemo(
    () => rows.filter((r) => r.macro_f1 != null && r.accuracy != null),
    [rows]
  );

  const e31Exp = useMemo(
    () => data.experiments.find((e) => e.experiment_id === 'E31'),
    [data.experiments]
  );
  const e26Exp = useMemo(
    () => data.experiments.find((e) => e.experiment_id === 'E26'),
    [data.experiments]
  );
  const e32Exp = useMemo(
    () => data.experiments.find((e) => e.experiment_id === 'E32'),
    [data.experiments]
  );
  const bestLoraExp = e32Exp || e26Exp;

  const bestByApproach = useMemo(() => {
    const map = new Map<string, (typeof validRows)[number]>();
    for (const r of validRows) {
      const cur = map.get(r.approach);
      if (!cur || (r[metric] ?? -1) > (cur[metric] ?? -1)) {
        map.set(r.approach, r);
      }
    }
    return [...map.values()]
      .sort((a, b) => (a[metric] ?? 0) - (b[metric] ?? 0))
      .map((r) => ({
        name: r.approach.replace('IndoBERTweet', 'BERT'),
        approach: r.approach,
        id: r.experiment_id,
        aug: AUG_NAME[r.augmentasi] || r.augmentasi,
        value: Number(((r[metric] ?? 0) * 100).toFixed(2)),
      }));
  }, [validRows, metric]);

  const augTrendData = useMemo(() => {
    const activeApps = APPROACH_ORDER.filter(
      (a) => !a.includes('Optimized') && validRows.some((r) => r.approach === a)
    );
    return AUG_ORDER.map((aug) => {
      const entry: Record<string, string | number | null> = {
        condition: AUG_NAME[aug] || aug,
      };
      activeApps.forEach((app) => {
        const match = validRows.find((r) => r.approach === app && r.augmentasi === aug);
        entry[app] = match ? Number(((match[metric] ?? 0) * 100).toFixed(2)) : null;
      });
      return entry;
    });
  }, [validRows, metric]);

  const activeLineApproaches = useMemo(
    () => APPROACH_ORDER.filter((a) => !a.includes('Optimized') && validRows.some((r) => r.approach === a)),
    [validRows]
  );

  const loraChartData = useMemo(
    () =>
      data.full_vs_lora.map((r) => ({
        condition: AUG_NAME[r.augmentasi] || r.augmentasi,
        full: Number((r.macro_f1_full * 100).toFixed(2)),
        lora: Number((r.macro_f1_lora * 100).toFixed(2)),
      })),
    [data.full_vs_lora]
  );

  const loraHistIds = useMemo(
    () => [...new Set(data.lora_history.map((h) => h.experiment_id))],
    [data.lora_history]
  );
  const loraHistFiltered = useMemo(
    () =>
      data.lora_history
        .filter((h) => h.experiment_id === loraExpPick)
        .map((h) => ({
          epoch: h.epoch,
          loss: Number(h.train_loss.toFixed(4)),
          valF1: Number((h.val_macro_f1 * 100).toFixed(2)),
        })),
    [data.lora_history, loraExpPick]
  );

  const e31EpochData = useMemo(() => {
    const epochs = [...new Set(data.e31_history.map((h) => h.epoch))].sort((a, b) => a - b);
    return epochs.map((ep) => {
      const obj: Record<string, number | null> = { epoch: ep };
      ['BERT_Trial_01', 'BERT_Trial_02', 'BERT_Trial_03'].forEach((tid) => {
        const hit = data.e31_history.find((h) => h.trial_id === tid && h.epoch === ep);
        obj[`${tid}_f1`] = hit ? Number((hit.val_macro_f1 * 100).toFixed(2)) : null;
        obj[`${tid}_loss`] = hit ? hit.train_loss : null;
      });
      return obj;
    });
  }, [data.e31_history]);

  const loraEff = data.lora_efficiency[0];
  const cmObj = data.confusion_matrices[cmPick];
  const cmMax = cmObj ? Math.max(...cmObj.matrix.flat(), 1) : 1;

  // Filtered Error Analysis reviews linked to clicked Confusion Matrix cell or preset
  const errorReviews = useMemo(() => {
    if (testPreds.length === 0) return [];
    if (errorPreset === 'all_err') {
      return testPreds.filter((r) => r.E31 !== r.s);
    }
    if (errorPreset === 'e31_vs_e07') {
      return testPreds.filter((r) => r.E31 === r.s && r.E07 !== r.s);
    }
    if (errorPreset === 'e31_vs_e26') {
      return testPreds.filter((r) => r.E31 === r.s && r.E26 !== r.s);
    }
    if (errorPreset === 'e26_vs_e31') {
      return testPreds.filter((r) => r.E26 === r.s && r.E31 !== r.s);
    }
    if (errorPreset === 'e32_vs_e26') {
      return testPreds.filter((r) => r.E32 === r.s && r.E26 !== r.s);
    }
    if (selectedCell) {
      return testPreds.filter((r) => {
        const pv = r[cmPick as keyof TestPredictionRow] as Sentiment | null | undefined;
        return r.s === selectedCell.actual && pv === selectedCell.pred;
      });
    }
    return testPreds.filter((r) => r.s === 'others' && r.E31 === 'positive');
  }, [testPreds, selectedCell, errorPreset, cmPick]);

  const filteredTableRows = useMemo(
    () =>
      [...rows]
        .filter((r) => tblFilter === 'all' || r.approach === tblFilter)
        .sort((a, b) => (b.macro_f1 ?? -1) - (a.macro_f1 ?? -1)),
    [rows, tblFilter]
  );

  const contrastPct = (
    (data.multi_aspect_stats.contrast_reviews / Math.max(1, data.multi_aspect_stats.total_reviews)) *
    100
  ).toFixed(1);

  const handleDownloadCsv = () => {
    const header = ['experiment_id', 'approach', 'augmentasi', 'accuracy', 'macro_f1', 'weighted_f1', 'train_size_after_aug'];
    const lines = [
      header.join(','),
      ...rows.map((r) =>
        [
          r.experiment_id,
          `"${r.approach}"`,
          r.augmentasi,
          r.accuracy ?? '',
          r.macro_f1 ?? '',
          r.weighted_f1 ?? '',
          r.train_size_after_aug,
        ].join(',')
      ),
    ];
    const blob = new Blob([lines.join('\n')], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `absa_benchmark_${source}.csv`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="space-y-6">
      {/* High-Contrast Editorial Research Thesis Band */}
      <section className="overflow-hidden rounded-2xl bg-[#1E3F80] text-white shadow-sm dark:bg-[#132242] dark:border dark:border-[#283B66]">
        <div className="grid grid-cols-1 gap-6 p-6 sm:p-8 lg:grid-cols-[1.45fr_1fr] lg:items-center">
          <div className="space-y-3">
            <h2 className="font-display text-[30px] leading-[1.08] font-bold tracking-[-0.03em] sm:text-[36px]">
              Memperpanjang konteks lebih berdampak daripada augmentasi.
            </h2>
            <p className="max-w-[60ch] text-[13.5px] leading-relaxed text-white/80">
              Pada partisi pengujian yang identik (<span className="font-mono-tech">n=1.727</span>, zero leakage),
              menaikkan panjang token dari <span className="font-mono-tech">128</span> ke{' '}
              <span className="font-mono-tech">256</span> mendorong <strong>E31</strong> melampaui target 80% akurasi,
              sementara{' '}
              {e32Exp ? (
                <>
                  <strong>E32 (LoRA)</strong> mencapai{' '}
                  <span className="font-mono-tech">{formatPct(e32Exp.accuracy, 1)}</span> test /{' '}
                  <span className="font-mono-tech">80.3%</span> val dengan hanya{' '}
                  <span className="font-mono-tech">
                    {e32Exp.trainable_percentage != null
                      ? `${e32Exp.trainable_percentage.toFixed(2)}%`
                      : '0.80%'}
                  </span>{' '}
                  parameter dilatih ({e32Exp.adapter_size_mib != null ? `${e32Exp.adapter_size_mib.toFixed(2)} MiB` : '3.40 MiB'} adapter).
                </>
              ) : (
                <>
                  <strong>LoRA</strong> mempertahankan performa sangat dekat dengan hanya 0,27% parameter dilatih.
                </>
              )}
            </p>
          </div>

          <div className="grid grid-cols-3 gap-4 border-t border-white/15 pt-5 lg:border-t-0 lg:border-l lg:pt-0 lg:pl-7">
            <div>
              <div className="font-display text-[28px] leading-none font-bold tabular-nums sm:text-[34px]">
                {formatPct(e31Exp?.accuracy, 1)}
              </div>
              <div className="mt-1.5 text-[11px] text-white/75">Akurasi E31 (Full FT)</div>
            </div>
            <div>
              <div className="font-display text-[28px] leading-none font-bold tabular-nums text-[#FCD34D] sm:text-[34px]">
                {bestLoraExp?.trainable_percentage != null
                  ? `${bestLoraExp.trainable_percentage.toFixed(2)}%`
                  : loraEff
                  ? `${loraEff.trainable_percentage.toFixed(2)}%`
                  : '0.27%'}
              </div>
              <div className="mt-1.5 text-[11px] text-white/75">
                Parameter {bestLoraExp?.experiment_id ?? 'LoRA'} dilatih
              </div>
            </div>
            <div>
              <div className="font-display text-[28px] leading-none font-bold tabular-nums text-[#6EE7B7] sm:text-[34px]">
                {contrastPct}%
              </div>
              <div className="mt-1.5 text-[11px] text-white/75">Ulasan multi-aspek kontras</div>
            </div>
          </div>
        </div>
      </section>

      {/* Full FT vs LoRA Tradeoff Card */}
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <div className="research-card p-5">
          <div className="flex items-start justify-between gap-2">
            <div>
              <div className="font-mono-tech text-[11px] font-semibold text-[var(--sent-positive)]">
                FULL FINE-TUNING · E31
              </div>
              <div className="mt-0.5 font-display text-[21px] font-bold">IndoBERTweet Optimized</div>
            </div>
            <span className="rounded-full bg-[var(--accent-cobalt-soft)] px-2.5 py-0.5 font-mono-tech text-[10.5px] font-semibold text-[var(--accent-cobalt)]">
              max_len 256
            </span>
          </div>
          <div className="mt-4 grid grid-cols-4 gap-2 border-t border-[var(--border-hairline)] pt-3 text-[12px] tabular-nums">
            <div>
              <div className="text-[10.5px] text-[var(--text-muted)]">Accuracy</div>
              <div className="font-mono-tech font-bold text-[var(--sent-positive)]">{formatPct(e31Exp?.accuracy)}</div>
            </div>
            <div>
              <div className="text-[10.5px] text-[var(--text-muted)]">Macro-F1</div>
              <div className="font-mono-tech font-bold">{formatPct(e31Exp?.macro_f1)}</div>
            </div>
            <div>
              <div className="text-[10.5px] text-[var(--text-muted)]">Ukuran bobot</div>
              <div className="font-mono-tech font-bold">~422 MB</div>
            </div>
            <div>
              <div className="text-[10.5px] text-[var(--text-muted)]">Parameter</div>
              <div className="font-mono-tech font-bold">100%</div>
            </div>
          </div>
        </div>

        <div className="research-card p-5">
          <div className="flex items-start justify-between gap-2">
            <div>
              <div className="font-mono-tech text-[11px] font-semibold text-[#C27803] dark:text-[#FBBF24]">
                ADAPTASI LoRA · {bestLoraExp?.experiment_id ?? 'E26'}
              </div>
              <div className="mt-0.5 font-display text-[21px] font-bold">
                {e32Exp ? 'IndoBERTweet + LoRA Optimized' : 'IndoBERTweet + LoRA (r=8)'}
              </div>
            </div>
            <span className="rounded-full bg-[#C27803]/12 px-2.5 py-0.5 font-mono-tech text-[10.5px] font-semibold text-[#C27803] dark:bg-[#FBBF24]/15 dark:text-[#FBBF24]">
              {e32Exp ? 'max_len 256 · r=16 · FP32' : 'E32 pending Colab'}
            </span>
          </div>
          <div className="mt-4 grid grid-cols-4 gap-2 border-t border-[var(--border-hairline)] pt-3 text-[12px] tabular-nums">
            <div>
              <div className="text-[10.5px] text-[var(--text-muted)]">Accuracy</div>
              <div className="font-mono-tech font-bold">{formatPct(bestLoraExp?.accuracy)}</div>
            </div>
            <div>
              <div className="text-[10.5px] text-[var(--text-muted)]">Macro-F1</div>
              <div className="font-mono-tech font-bold">{formatPct(bestLoraExp?.macro_f1)}</div>
            </div>
            <div>
              <div className="text-[10.5px] text-[var(--text-muted)]">Adapter</div>
              <div className="font-mono-tech font-bold text-[var(--accent-cobalt)]">
                {bestLoraExp?.adapter_size_mib != null
                  ? `${bestLoraExp.adapter_size_mib.toFixed(2)} MiB`
                  : loraEff
                  ? `${loraEff.adapter_size_mib.toFixed(2)} MiB`
                  : '1.14 MiB'}
              </div>
            </div>
            <div>
              <div className="text-[10.5px] text-[var(--text-muted)]">Parameter</div>
              <div className="font-mono-tech font-bold">
                {bestLoraExp?.trainable_percentage
                  ? `${bestLoraExp.trainable_percentage.toFixed(2)}%`
                  : '0.27%'}
              </div>
            </div>
          </div>
        </div>
      </div>

      {/* Controls & Sub-tabs */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--border-hairline)]">
        <div className="flex flex-wrap gap-1">
          {[
            { id: 'compare', label: 'Perbandingan & Matriks' },
            { id: 'lora', label: 'Analisis LoRA' },
            { id: 'e31', label: 'Optimasi E31/E32 & Error Analysis' },
            { id: 'table', label: 'Seluruh Eksperimen' },
          ].map((t) => (
            <button
              key={t.id}
              type="button"
              onClick={() => setSubTab(t.id as SubTab)}
              className={`border-b-2 px-3.5 py-2.5 text-[13px] font-medium transition ${
                subTab === t.id
                  ? 'border-[var(--accent-cobalt)] text-[var(--text-primary)]'
                  : 'border-transparent text-[var(--text-muted)] hover:text-[var(--text-primary)]'
              }`}
            >
              {t.label}
            </button>
          ))}
        </div>

        <div className="flex items-center gap-2 pb-2">
          <div className="flex rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-0.5 text-[12px]">
            <button
              type="button"
              onClick={() => setSource('benchmark')}
              className={`rounded-md px-2.5 py-1 font-medium transition ${
                source === 'benchmark' ? 'bg-[var(--text-primary)] text-[var(--bg-surface)]' : 'text-[var(--text-secondary)]'
              }`}
            >
              Benchmark
            </button>
            <button
              type="button"
              onClick={() => setSource('deployment')}
              className={`rounded-md px-2.5 py-1 font-medium transition ${
                source === 'deployment' ? 'bg-[var(--text-primary)] text-[var(--bg-surface)]' : 'text-[var(--text-secondary)]'
              }`}
            >
              Deployment
            </button>
          </div>
          <select
            value={metric}
            onChange={(e) => setMetric(e.target.value as MetricKey)}
            className="rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2.5 py-1.5 text-[12px] font-medium"
          >
            <option value="macro_f1">Macro-F1</option>
            <option value="accuracy">Accuracy</option>
            <option value="weighted_f1">Weighted-F1</option>
          </select>
        </div>
      </div>

      {/* Sub-Tab 1: Comparison & Augmentation Matrix */}
      {subTab === 'compare' && (
        <div className="space-y-6">
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
            <div className="research-card p-5">
              <div className="mb-3 text-[13.5px] font-semibold text-[var(--text-primary)]">
                {METRIC_LABEL[metric]} terbaik per pendekatan (%)
              </div>
              <div className="h-[320px] w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={bestByApproach} layout="vertical" margin={{ top: 22, right: 26, left: 10, bottom: 6 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke={gridCol} horizontal={false} />
                    <XAxis type="number" domain={[0, 100]} tick={{ fill: tickCol, fontSize: 11 }} unit="%" />
                    <YAxis type="category" dataKey="name" width={132} tick={{ fill: tickCol, fontSize: 11 }} />
                    <Tooltip
                      contentStyle={tooltipStyle}
                      formatter={(val: number) => [`${val.toFixed(2)}%`, METRIC_LABEL[metric]]}
                      labelFormatter={(lbl) => {
                        const hit = bestByApproach.find((x) => x.name === lbl);
                        return hit ? `${hit.id} · ${hit.approach} (${hit.aug})` : lbl;
                      }}
                    />
                    {metric === 'accuracy' && (
                      <ReferenceLine
                        x={80}
                        stroke={vermilion}
                        strokeDasharray="4 4"
                        strokeWidth={1.6}
                        label={{ value: 'Target 80%', fill: vermilion, fontSize: 11, position: 'top', offset: 6 }}
                      />
                    )}
                    <Bar dataKey="value" barSize={20} radius={[0, 4, 4, 0]}>
                      {bestByApproach.map((entry) => (
                        <Cell key={entry.id} fill={getApproachHex(entry.approach, theme)} />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="research-card p-5">
              <div className="mb-3 text-[13.5px] font-semibold text-[var(--text-primary)]">
                Pengaruh kondisi augmentasi ({METRIC_LABEL[metric]} %)
              </div>
              <div className="h-[320px] w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={augTrendData} margin={{ top: 10, right: 20, left: 4, bottom: 6 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke={gridCol} />
                    <XAxis dataKey="condition" tick={{ fill: tickCol, fontSize: 11 }} />
                    <YAxis domain={[45, 84]} tick={{ fill: tickCol, fontSize: 11 }} unit="%" />
                    <Tooltip contentStyle={tooltipStyle} formatter={(val: number) => `${val.toFixed(2)}%`} />
                    <Legend wrapperStyle={{ fontSize: 11 }} />
                    {activeLineApproaches.map((app) => (
                      <Line
                        key={app}
                        type="monotone"
                        dataKey={app}
                        name={app.replace('IndoBERTweet', 'BERT')}
                        stroke={getApproachHex(app, theme)}
                        strokeWidth={2.2}
                        dot={{ r: 3.5 }}
                        connectNulls
                      />
                    ))}
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>

          <div className="research-card overflow-x-auto">
            <table className="w-full border-collapse text-left text-[12.5px] tabular-nums">
              <thead className="border-b border-[var(--border-hairline)] bg-[var(--bg-subtle)] text-[11px] font-semibold text-[var(--text-secondary)]">
                <tr>
                  <th className="px-4 py-2.5">Pendekatan</th>
                  {AUG_ORDER.map((aug) => (
                    <th key={aug} className="px-3.5 py-2.5 text-right">{AUG_NAME[aug]}</th>
                  ))}
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--border-hairline)]">
                {APPROACH_ORDER.filter((a) => validRows.some((r) => r.approach === a)).map((app) => (
                  <tr key={app} className="hover:bg-[var(--bg-subtle)]/60">
                    <td className="px-4 py-2 font-medium text-[var(--text-primary)]">{app}</td>
                    {AUG_ORDER.map((aug) => {
                      const hit = validRows.find((r) => r.approach === app && r.augmentasi === aug);
                      const v = hit?.[metric];
                      return (
                        <td key={aug} className="px-3.5 py-2 text-right font-mono-tech text-[12px] text-[var(--text-secondary)]">
                          {v != null ? `${(v * 100).toFixed(2)}%` : '—'}
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Sub-Tab 2: LoRA Analysis */}
      {subTab === 'lora' && (
        <div className="space-y-6">
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-[1.2fr_1fr]">
            <div className="research-card p-5">
              <div className="mb-3 text-[13.5px] font-semibold">
                Full Fine-Tuning (E21–E25) vs LoRA r=8 (E26–E30) — Macro-F1 (%)
              </div>
              <div className="h-[300px] w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={loraChartData} margin={{ top: 8, right: 16, left: 0, bottom: 6 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke={gridCol} />
                    <XAxis dataKey="condition" tick={{ fill: tickCol, fontSize: 11 }} />
                    <YAxis domain={[55, 80]} tick={{ fill: tickCol, fontSize: 11 }} unit="%" />
                    <Tooltip contentStyle={tooltipStyle} formatter={(v: number) => `${v.toFixed(2)}%`} />
                    <Legend wrapperStyle={{ fontSize: 11 }} />
                    <Bar dataKey="full" name="Full Fine-Tuning" fill={cobalt} radius={[4, 4, 0, 0]} />
                    <Bar dataKey="lora" name="LoRA (r=8)" fill={isDark ? '#FBBF24' : '#C27803'} radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="research-card space-y-3 p-5">
              <div className="text-[13.5px] font-semibold">Progresi tuning learning rate &amp; epoch LoRA</div>
              <div className="overflow-x-auto">
                <table className="w-full border-collapse text-left text-[12px] tabular-nums">
                  <thead className="border-b border-[var(--border-hairline)] text-[10.5px] font-semibold text-[var(--text-muted)]">
                    <tr>
                      <th className="py-2 pr-2">Trial</th>
                      <th className="px-2 py-2 text-right">LR</th>
                      <th className="px-2 py-2 text-right">Ep</th>
                      <th className="px-2 py-2 text-right">Val F1</th>
                      <th className="py-2 pl-2 text-right">Waktu</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[var(--border-hairline)]">
                    {data.lora_tuning.map((t) => (
                      <tr key={t.trial} className={t.selected ? 'bg-[var(--accent-cobalt-soft)] font-semibold' : ''}>
                        <td className="py-2 pr-2 font-mono-tech text-[11px]">{t.trial}</td>
                        <td className="px-2 py-2 text-right font-mono-tech text-[11px]">{t.learning_rate}</td>
                        <td className="px-2 py-2 text-right">{t.best_epoch}/{t.max_epochs}</td>
                        <td className="px-2 py-2 text-right">{formatPct(t.validation_macro_f1)}</td>
                        <td className="py-2 pl-2 text-right">{(t.training_time_seconds / 60).toFixed(2)} m</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>

          {data.e32_trials && data.e32_trials.length > 0 && (
            <div className="research-card space-y-3 p-5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="text-[13.5px] font-semibold">
                  Progresi trial E32 LoRA v2 (max_length=256, FP32, standard LoRA)
                </div>
                <span className="rounded-full bg-[var(--accent-cobalt-soft)] px-2.5 py-0.5 font-mono-tech text-[10.5px] font-semibold text-[var(--accent-cobalt)]">
                  terpilih berdasarkan validation Macro-F1
                </span>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full border-collapse text-left text-[12px] tabular-nums">
                  <thead className="border-b border-[var(--border-hairline)] text-[10.5px] font-semibold text-[var(--text-muted)]">
                    <tr>
                      <th className="py-2 pr-3">Trial</th>
                      <th className="px-2 py-2">Rank / Target</th>
                      <th className="px-2 py-2 text-right">LR</th>
                      <th className="px-2 py-2 text-right">Best Ep</th>
                      <th className="px-2 py-2 text-right">Val Acc</th>
                      <th className="px-2 py-2 text-right">Val Macro-F1</th>
                      <th className="px-2 py-2 text-right">Params</th>
                      <th className="py-2 pl-2 text-right">Waktu</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[var(--border-hairline)]">
                    {data.e32_trials.map((t) => (
                      <tr key={t.trial_name} className={t.selected ? 'bg-[var(--accent-cobalt-soft)] font-semibold' : ''}>
                        <td className="py-2 pr-3 font-mono-tech text-[11px]">{t.trial_name}</td>
                        <td className="px-2 py-2 font-mono-tech text-[11px]">
                          r={t.r} · {t.target_modules.join(', ')}
                        </td>
                        <td className="px-2 py-2 text-right font-mono-tech text-[11px]">{t.lr}</td>
                        <td className="px-2 py-2 text-right">{t.best_epoch}/{t.epochs_run}</td>
                        <td className="px-2 py-2 text-right font-mono-tech">{formatPct(t.best_val_acc)}</td>
                        <td className="px-2 py-2 text-right font-mono-tech">{formatPct(t.best_val_f1)}</td>
                        <td className="px-2 py-2 text-right font-mono-tech">{t.trainable_percentage.toFixed(2)}%</td>
                        <td className="py-2 pl-2 text-right">{t.training_time_minutes.toFixed(2)} m</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          <div className="research-card p-5">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <span className="text-[13.5px] font-semibold">Kurva training &amp; validasi per epoch</span>
              <select
                value={loraExpPick}
                onChange={(e) => setLoraExpPick(e.target.value)}
                className="rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-canvas)] px-2.5 py-1 text-[12px] font-medium"
              >
                {loraHistIds.map((id) => (
                  <option key={id} value={id}>{id}</option>
                ))}
              </select>
            </div>
            <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
              <div className="h-[230px]">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={loraHistFiltered}>
                    <CartesianGrid strokeDasharray="3 3" stroke={gridCol} />
                    <XAxis dataKey="epoch" tick={{ fill: tickCol, fontSize: 11 }} />
                    <YAxis tick={{ fill: tickCol, fontSize: 11 }} />
                    <Tooltip contentStyle={tooltipStyle} />
                    <Line type="monotone" dataKey="loss" name="Train Loss" stroke={vermilion} strokeWidth={2} dot={{ r: 3 }} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
              <div className="h-[230px]">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={loraHistFiltered}>
                    <CartesianGrid strokeDasharray="3 3" stroke={gridCol} />
                    <XAxis dataKey="epoch" tick={{ fill: tickCol, fontSize: 11 }} />
                    <YAxis domain={[35, 80]} tick={{ fill: tickCol, fontSize: 11 }} unit="%" />
                    <Tooltip contentStyle={tooltipStyle} formatter={(v: number) => `${v.toFixed(2)}%`} />
                    <Line type="monotone" dataKey="valF1" name="Val Macro-F1" stroke={positiveCol} strokeWidth={2} dot={{ r: 3 }} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Sub-Tab 3: E31 Optimization & Interactive Clickable Confusion Matrix Error Analysis */}
      {subTab === 'e31' && (
        <div className="space-y-6">
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-[1.1fr_1fr]">
            <div className="research-card p-5">
              <div className="mb-1 text-[13.5px] font-semibold">Kurva Validation Macro-F1 (max_length=256)</div>
              <p className="mb-3 text-[11.5px] text-[var(--text-muted)]">
                Pemotongan token turun dari {data.corpus_stats.truncation_128_pct}% (128) ke{' '}
                {data.corpus_stats.truncation_256_pct}% (256).
              </p>
              <div className="h-[270px]">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={e31EpochData}>
                    <CartesianGrid strokeDasharray="3 3" stroke={gridCol} />
                    <XAxis dataKey="epoch" tick={{ fill: tickCol, fontSize: 11 }} />
                    <YAxis domain={[40, 80]} tick={{ fill: tickCol, fontSize: 11 }} unit="%" />
                    <Tooltip contentStyle={tooltipStyle} formatter={(v: number) => `${v.toFixed(2)}%`} />
                    <Legend wrapperStyle={{ fontSize: 11 }} />
                    <Line type="monotone" dataKey="BERT_Trial_01_f1" name="Trial 01 (Orig, 6ep)" stroke={cobalt} strokeWidth={2} />
                    <Line type="monotone" dataKey="BERT_Trial_02_f1" name="Trial 02 (Relabel, 6ep)" stroke={vermilion} strokeWidth={2} />
                    <Line type="monotone" dataKey="BERT_Trial_03_f1" name="Trial 03 (Orig, 8ep)" stroke={positiveCol} strokeWidth={2.4} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>

            {/* Interactive Clickable Confusion Matrix */}
            <div className="research-card p-5">
              <div className="mb-2 flex items-center justify-between gap-2">
                <div>
                  <div className="text-[13.5px] font-semibold">Matriks Konfusi Interaktif (Test Set)</div>
                  <div className="text-[11px] text-[var(--text-muted)]">
                    Klik sel mana pun untuk memeriksa ulasan asli pada sel tersebut.
                  </div>
                </div>
                <select
                  value={cmPick}
                  onChange={(e) => {
                    setCmPick(e.target.value);
                    setErrorPreset(null);
                  }}
                  className="rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-canvas)] px-2 py-1 text-[12px]"
                >
                  {Object.entries(data.confusion_matrices).map(([id, obj]) => (
                    <option key={id} value={id}>
                      {id} — {obj.label.split(' · ')[1]}
                    </option>
                  ))}
                </select>
              </div>
              {cmObj && (
                <div className="overflow-x-auto pt-1">
                  <table className="w-full border-collapse text-center text-[12px] tabular-nums">
                    <thead>
                      <tr className="text-[10.5px] font-semibold text-[var(--text-muted)]">
                        <th className="p-2 text-left">Aktual \ Pred</th>
                        {LABELS.map((l) => (
                          <th key={l} className="p-2">{SENTIMENT_NAME[l]}</th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {cmObj.matrix.map((rowArr, ri) => (
                        <tr key={LABELS[ri]}>
                          <td className="p-2 text-left text-[11px] font-semibold text-[var(--text-secondary)]">
                            {SENTIMENT_NAME[LABELS[ri]]}
                          </td>
                          {rowArr.map((cnt, ci) => {
                            const alpha = 0.08 + (cnt / cmMax) * 0.72;
                            const isDiag = ri === ci;
                            const isSel =
                              !errorPreset &&
                              selectedCell?.actual === LABELS[ri] &&
                              selectedCell?.pred === LABELS[ci];
                            const bg = isDiag
                              ? isDark
                                ? `rgba(52, 211, 153, ${alpha})`
                                : `rgba(21, 128, 61, ${alpha})`
                              : isDark
                              ? `rgba(240, 93, 72, ${Math.min(0.45, alpha * 0.9)})`
                              : `rgba(214, 62, 42, ${Math.min(0.45, alpha * 0.9)})`;
                            return (
                              <td
                                key={ci}
                                onClick={() => {
                                  setErrorPreset(null);
                                  setSelectedCell({ actual: LABELS[ri], pred: LABELS[ci] });
                                }}
                                title={`Klik untuk lihat ${cnt} ulasan (${SENTIMENT_NAME[LABELS[ri]]} → ${SENTIMENT_NAME[LABELS[ci]]})`}
                                className={`cursor-pointer border p-2.5 font-mono-tech font-semibold transition hover:opacity-85 ${
                                  isSel
                                    ? 'border-2 border-[var(--accent-cobalt)] ring-2 ring-[var(--accent-cobalt)]/35'
                                    : 'border-[var(--bg-surface)]'
                                }`}
                                style={{
                                  backgroundColor: bg,
                                  color: alpha > 0.48 && isDiag && !isDark ? '#FFFFFF' : 'var(--text-primary)',
                                }}
                              >
                                {cnt}
                              </td>
                            );
                          })}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          </div>

          {/* Live Error Analysis Drilldown Panel */}
          <div className="research-card p-5">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border-hairline)] pb-3">
              <div>
                <h3 className="font-display text-[19px] font-bold">
                  Error Analysis Live ({errorReviews.length} baris test set)
                </h3>
                <p className="text-[11.5px] text-[var(--text-muted)]">
                  {errorPreset === 'all_err' && 'Seluruh ulasan di mana E31 meleset dari label aktual.'}
                  {errorPreset === 'e31_vs_e07' && 'Kasus di mana E31 (IndoBERTweet 256) benar tetapi E07 (Decision Tree) salah.'}
                  {errorPreset === 'e31_vs_e26' && 'Kasus di mana E31 (Full FT 256) benar tetapi E26 (LoRA 128) salah.'}
                  {errorPreset === 'e26_vs_e31' && 'Kasus di mana E26 (LoRA 128) benar tetapi E31 (Full FT 256) salah.'}
                  {errorPreset === 'e32_vs_e26' && 'Kasus di mana E32 (LoRA 256) benar tetapi E26 (LoRA 128) salah.'}
                  {!errorPreset &&
                    (selectedCell
                      ? `Filter sel ${cmPick}: Aktual "${SENTIMENT_NAME[selectedCell.actual]}" → Prediksi "${SENTIMENT_NAME[selectedCell.pred]}".`
                      : 'Default: kesalahan tersering E31 — Aktual "Lainnya" → Prediksi "Positif". Klik sel matriks di atas untuk mengganti.')}
                </p>
              </div>
              <div className="flex flex-wrap gap-1.5">
                {[
                  { id: 'all_err', label: 'Semua Salah E31' },
                  { id: 'e31_vs_e07', label: 'E31 Benar · E07 Salah' },
                  { id: 'e31_vs_e26', label: 'E31 Benar · E26 Salah' },
                  { id: 'e26_vs_e31', label: 'E26 Benar · E31 Salah' },
                  ...(e32Exp ? [{ id: 'e32_vs_e26', label: 'E32 Benar · E26 Salah' }] : []),
                ].map((pr) => (
                  <button
                    key={pr.id}
                    type="button"
                    onClick={() => {
                      setErrorPreset(pr.id as ErrorPreset);
                      setSelectedCell(null);
                    }}
                    className={`rounded-full border px-2.5 py-1 text-[11px] font-medium transition ${
                      errorPreset === pr.id
                        ? 'border-[var(--accent-cobalt)] bg-[var(--accent-cobalt)] text-white'
                        : 'border-[var(--border-hairline)] bg-[var(--bg-canvas)] text-[var(--text-secondary)] hover:border-[var(--text-primary)]'
                    }`}
                  >
                    {pr.label}
                  </button>
                ))}
              </div>
            </div>

            {testPredsLoading ? (
              <div className="shimmer h-28 rounded-lg" />
            ) : errorReviews.length === 0 ? (
              <div className="p-4 text-sm text-[var(--text-muted)]">
                Tidak ada ulasan yang cocok dengan filter error ini.
              </div>
            ) : (
              <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
                {errorReviews.slice(0, 8).map((rv, i) => (
                  <div
                    key={`${rv.id}-${rv.a}-${i}`}
                    className="flex flex-col justify-between gap-2.5 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-canvas)] p-3.5"
                  >
                    <div>
                      <div className="mb-1.5 flex items-center justify-between gap-2 text-[11px]">
                        <span className="truncate font-semibold text-[var(--text-primary)]">
                          {rv.place_name} · {ASPECT_FULL_NAME[rv.a]}
                        </span>
                        <span className="font-mono-tech text-[10px] text-[var(--text-muted)]">{rv.id}</span>
                      </div>
                      <p className="text-[12.5px] leading-relaxed text-[var(--text-secondary)]">
                        “{rv.t.length > 210 ? `${rv.t.slice(0, 210)}…` : rv.t}”
                      </p>
                    </div>
                    <div className="flex flex-wrap items-center justify-between gap-2 border-t border-[var(--border-hairline)] pt-2 text-[11px]">
                      <div className="flex flex-wrap items-center gap-2 font-mono-tech text-[10.5px]">
                        <span>
                          Asli:{' '}
                          <strong style={{ color: getSentimentHex(rv.s, theme) }}>
                            {SENTIMENT_NAME[rv.s]}
                          </strong>
                        </span>
                        {(['E07', 'E26', 'E31', 'E32'] as const).map((mid) => {
                          const pv = rv[mid];
                          if (!pv) return null;
                          return (
                            <span key={mid}>
                              {mid}:{' '}
                              <strong style={{ color: getSentimentHex(pv, theme) }}>
                                {SENTIMENT_NAME[pv]}
                              </strong>
                            </span>
                          );
                        })}
                      </div>
                      <button
                        type="button"
                        onClick={() => onJumpToPlace(rv.pid)}
                        className="inline-flex items-center gap-1 font-semibold text-[var(--accent-cobalt)] hover:underline"
                      >
                        <MapPin className="h-3 w-3" /> Peta
                      </button>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>

          {/* Per-Aspect Table */}
          {(() => {
            const hasE32Asp = data.per_aspect.some((p) => p.E32_acc != null);
            return (
              <div className="research-card overflow-x-auto">
                <div className="border-b border-[var(--border-hairline)] px-4 py-2.5 text-[13.5px] font-semibold">
                  Evaluasi per aspek — E21 (Full FT 128) vs E26 (LoRA 128) vs E31 (Optimized 256)
                  {hasE32Asp ? ' vs E32 (LoRA 256)' : ''}
                </div>
                <table className="w-full border-collapse text-left text-[12.5px] tabular-nums">
                  <thead className="border-b border-[var(--border-hairline)] bg-[var(--bg-subtle)] text-[11px] font-semibold text-[var(--text-secondary)]">
                    <tr>
                      <th className="px-4 py-2">Aspek</th>
                      <th className="px-3 py-2 text-right">Support</th>
                      <th className="px-3 py-2 text-right">E21 Acc</th>
                      <th className="px-3 py-2 text-right">E26 Acc</th>
                      <th className="px-3 py-2 text-right">E31 Acc</th>
                      {hasE32Asp && <th className="px-3 py-2 text-right">E32 Acc</th>}
                      <th className="px-3 py-2 text-right">E21 M-F1</th>
                      <th className="px-3 py-2 text-right">E26 M-F1</th>
                      <th className="px-3 py-2 text-right">E31 M-F1</th>
                      {hasE32Asp && <th className="px-3 py-2 text-right">E32 M-F1</th>}
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[var(--border-hairline)]">
                    {data.per_aspect.map((p) => (
                      <tr key={p.aspect} className="hover:bg-[var(--bg-subtle)]/60">
                        <td className="px-4 py-2 font-medium text-[var(--text-primary)]">{ASPECT_FULL_NAME[p.aspect]}</td>
                        <td className="px-3 py-2 text-right font-mono-tech text-[var(--text-muted)]">{p.support}</td>
                        <td className="px-3 py-2 text-right font-mono-tech">{formatPct(p.E21_acc)}</td>
                        <td className="px-3 py-2 text-right font-mono-tech">{formatPct(p.E26_acc)}</td>
                        <td className="px-3 py-2 text-right font-mono-tech font-semibold text-[var(--sent-positive)]">{formatPct(p.E31_acc)}</td>
                        {hasE32Asp && <td className="px-3 py-2 text-right font-mono-tech font-semibold text-[#C27803] dark:text-[#FBBF24]">{formatPct(p.E32_acc)}</td>}
                        <td className="px-3 py-2 text-right font-mono-tech">{formatPct(p.E21_mf1)}</td>
                        <td className="px-3 py-2 text-right font-mono-tech">{formatPct(p.E26_mf1)}</td>
                        <td className="px-3 py-2 text-right font-mono-tech font-semibold text-[var(--accent-cobalt)]">{formatPct(p.E31_mf1)}</td>
                        {hasE32Asp && <td className="px-3 py-2 text-right font-mono-tech font-semibold text-[#C27803] dark:text-[#FBBF24]">{formatPct(p.E32_mf1)}</td>}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            );
          })()}
        </div>
      )}

      {/* Sub-Tab 4: Full Table */}
      {subTab === 'table' && (
        <div className="space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <select
              value={tblFilter}
              onChange={(e) => setTblFilter(e.target.value)}
              className="rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2.5 py-1.5 text-[12.5px]"
            >
              <option value="all">Semua pendekatan ({rows.length})</option>
              {APPROACH_ORDER.filter((a) => rows.some((r) => r.approach === a)).map((a) => (
                <option key={a} value={a}>{a}</option>
              ))}
            </select>
            <button
              type="button"
              onClick={handleDownloadCsv}
              className="inline-flex items-center gap-1.5 rounded-lg border border-[var(--border-strong)] bg-[var(--bg-surface)] px-3 py-1.5 text-[12px] font-medium text-[var(--text-primary)] hover:bg-[var(--text-primary)] hover:text-[var(--bg-surface)]"
            >
              <Download className="h-3.5 w-3.5" />
              Unduh CSV
            </button>
          </div>
          <div className="research-card overflow-x-auto">
            <table className="w-full border-collapse text-left text-[12.5px] tabular-nums">
              <thead className="border-b border-[var(--border-hairline)] bg-[var(--bg-subtle)] text-[11px] font-semibold text-[var(--text-secondary)]">
                <tr>
                  <th className="px-3.5 py-2.5">ID</th>
                  <th className="px-3.5 py-2.5">Pendekatan</th>
                  <th className="px-3.5 py-2.5">Kondisi</th>
                  <th className="px-3.5 py-2.5 text-right">Train</th>
                  <th className="px-3.5 py-2.5 text-right">Accuracy</th>
                  <th className="px-3.5 py-2.5 text-right">Macro-F1</th>
                  <th className="px-3.5 py-2.5 text-right">Weighted-F1</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--border-hairline)]">
                {filteredTableRows.map((r) => (
                  <tr
                    key={r.experiment_id}
                    className={`hover:bg-[var(--bg-subtle)]/60 ${
                      r.experiment_id === 'E31'
                        ? 'bg-[var(--accent-cobalt-soft)]/50'
                        : r.experiment_id === 'E32'
                        ? 'bg-[#C27803]/10 dark:bg-[#FBBF24]/10'
                        : ''
                    }`}
                  >
                    <td className="px-3.5 py-2 font-mono-tech font-semibold">{r.experiment_id}</td>
                    <td className="px-3.5 py-2 font-medium">{r.approach}</td>
                    <td className="px-3.5 py-2 text-[var(--text-secondary)]">{AUG_NAME[r.augmentasi] || r.augmentasi}</td>
                    <td className="px-3.5 py-2 text-right font-mono-tech text-[var(--text-muted)]">
                      {r.train_size_after_aug.toLocaleString('id-ID')}
                    </td>
                    <td className="px-3.5 py-2 text-right font-mono-tech">{formatPct(r.accuracy)}</td>
                    <td className="px-3.5 py-2 text-right font-mono-tech font-semibold">{formatPct(r.macro_f1)}</td>
                    <td className="px-3.5 py-2 text-right font-mono-tech">{formatPct(r.weighted_f1)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
