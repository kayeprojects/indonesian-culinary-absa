import { useMemo, useState } from 'react';
import { MapPin } from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import {
  ASPECT_FULL_NAME,
  ASPECTS,
  AUG_NAME,
  getSentimentHex,
  LABELS,
  preprocessClient,
  SENTIMENT_NAME,
} from '../constants';
import type { Aspect, BenchmarksPayload, Sentiment, ThemeMode } from '../types';

interface KorpusViewProps {
  data: BenchmarksPayload;
  onJumpToPlace: (placeId: string) => void;
  theme: ThemeMode;
}

export function KorpusView({ data, onJumpToPlace, theme }: KorpusViewProps) {
  const [augMethod, setAugMethod] = useState<string>('EDA_Semantic');
  const [demoText, setDemoText] = useState('Satenya ENAK banget, tapi tempatnya agak sempit!');
  const [demoAspect, setDemoAspect] = useState<Aspect>('food_taste');

  const isDark = theme === 'dark';
  const gridCol = isDark ? '#212A3C' : '#E6E8EC';
  const tickCol = isDark ? '#96A1B4' : '#4E5663';
  const cobalt = isDark ? '#5E8BFF' : '#264E98';
  const tooltipStyle = {
    backgroundColor: isDark ? '#121722' : '#FFFFFF',
    border: `1px solid ${isDark ? '#263044' : '#E2E5EB'}`,
    borderRadius: 8,
    fontSize: 12,
    color: isDark ? '#F1F4F9' : '#111317',
  };

  const cs = data.corpus_stats;
  const ms = data.multi_aspect_stats;
  const sentData = LABELS.map((l) => ({
    key: l,
    label: SENTIMENT_NAME[l],
    count: cs.sentiment_counts[l],
  }));
  const aspData = ASPECTS.map((a) => ({
    key: a,
    label: ASPECT_FULL_NAME[a],
    count: cs.aspect_counts[a],
  })).sort((a, b) => a.count - b.count);

  const examples = useMemo(
    () => data.augmentation_examples.filter((e) => e.method === augMethod),
    [data.augmentation_examples, augMethod]
  );

  const contrastPct = ((ms.contrast_reviews / Math.max(1, ms.total_reviews)) * 100).toFixed(1);

  return (
    <div className="space-y-7">
      {/* Header */}
      <div className="max-w-[72ch] space-y-2">
        <h2 className="font-display text-[30px] leading-[1.08] font-bold text-[var(--text-primary)]">
          Audit korpus, bukti multi-aspek, dan augmentasi teks
        </h2>
        <p className="text-[13.5px] leading-relaxed text-[var(--text-secondary)]">
          Dataset awal berjumlah <strong>{cs.raw_rows.toLocaleString('id-ID')}</strong> baris anotasi.
          Setelah penghapusan <strong>{cs.duplicates_removed.toLocaleString('id-ID')}</strong> duplikat,
          diperoleh <strong>{cs.clean_rows.toLocaleString('id-ID')}</strong> pasangan ulasan–aspek dari{' '}
          <strong>{cs.unique_reviews.toLocaleString('id-ID')}</strong> ulasan unik di{' '}
          <strong>{cs.unique_places}</strong> lokasi kuliner Malang Raya.
        </p>
      </div>

      {/* KPI Strip */}
      <div className="grid grid-cols-2 gap-4 md:grid-cols-4">
        {[
          { label: 'Baris bersih', val: cs.clean_rows.toLocaleString('id-ID') },
          { label: 'Ulasan unik', val: cs.unique_reviews.toLocaleString('id-ID') },
          { label: 'Lokasi terpetakan', val: String(cs.unique_places) },
          { label: 'Truncation 128 → 256', val: `${cs.truncation_128_pct}% → ${cs.truncation_256_pct}%`, accent: true },
        ].map((k) => (
          <div key={k.label} className="research-card p-4">
            <div className="text-[11.5px] text-[var(--text-muted)]">{k.label}</div>
            <div className={`mt-1 font-display text-[24px] font-bold tabular-nums ${k.accent ? 'text-[var(--sent-positive)]' : ''}`}>
              {k.val}
            </div>
          </div>
        ))}
      </div>

      {/* Distribution charts */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="research-card p-5">
          <div className="mb-3 text-[13.5px] font-semibold">Distribusi empat kelas sentimen</div>
          <div className="h-[260px]">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={sentData} margin={{ top: 8, right: 16, left: 0, bottom: 4 }}>
                <CartesianGrid strokeDasharray="3 3" stroke={gridCol} />
                <XAxis dataKey="label" tick={{ fill: tickCol, fontSize: 11 }} />
                <YAxis tick={{ fill: tickCol, fontSize: 11 }} />
                <Tooltip contentStyle={tooltipStyle} />
                <Bar dataKey="count" barSize={44} radius={[4, 4, 0, 0]}>
                  {sentData.map((entry) => (
                    <Cell key={entry.key} fill={getSentimentHex(entry.key, theme)} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="research-card p-5">
          <div className="mb-3 text-[13.5px] font-semibold">Distribusi lima aspek kuliner</div>
          <div className="h-[260px]">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={aspData} layout="vertical" margin={{ top: 6, right: 20, left: 10, bottom: 4 }}>
                <CartesianGrid strokeDasharray="3 3" stroke={gridCol} horizontal={false} />
                <XAxis type="number" tick={{ fill: tickCol, fontSize: 11 }} />
                <YAxis type="category" dataKey="label" width={110} tick={{ fill: tickCol, fontSize: 11 }} />
                <Tooltip contentStyle={tooltipStyle} />
                <Bar dataKey="count" fill={cobalt} barSize={22} radius={[0, 4, 4, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Multi-Aspect Contrast Showcase (Why ABSA Matters!) */}
      <section className="space-y-4">
        <div className="flex flex-wrap items-end justify-between gap-3">
          <div className="max-w-[68ch] space-y-1">
            <h3 className="font-display text-[24px] leading-tight font-bold">
              Mengapa ABSA dibutuhkan? Bukti {contrastPct}% ulasan kontras
            </h3>
            <p className="text-[13px] text-[var(--text-secondary)]">
              Sebanyak <strong>{ms.contrast_reviews.toLocaleString('id-ID')}</strong> dari{' '}
              <strong>{ms.total_reviews.toLocaleString('id-ID')}</strong> ulasan memiliki sentimen berbeda pada
              aspek berbeda (<strong>{ms.strict_pos_neg_reviews}</strong> ulasan bahkan memuji sekaligus mengkritik
              secara tegas dalam satu kalimat). Klasifikasi sentimen biasa akan menghapus sinyal ini.
            </p>
          </div>
        </div>

        <div className="grid grid-cols-1 gap-4 md:grid-cols-2 lg:grid-cols-3">
          {data.contrast_examples.slice(0, 6).map((ex) => (
            <div key={ex.review_id} className="research-card flex flex-col justify-between gap-3 p-4">
              <div className="space-y-2">
                <div className="flex items-center justify-between gap-2 text-[11px]">
                  <span className="truncate font-semibold text-[var(--text-primary)]">{ex.place_name}</span>
                  <span className="font-mono-tech text-[10px] text-[var(--text-muted)]">{ex.review_id}</span>
                </div>
                <p className="text-[12.5px] leading-relaxed text-[var(--text-secondary)]">
                  “{ex.review_text}”
                </p>
              </div>
              <div className="space-y-2 border-t border-[var(--border-hairline)] pt-2.5">
                <div className="flex flex-wrap gap-1.5">
                  {ex.items.map((it) => (
                    <span
                      key={`${ex.review_id}-${it.aspect}`}
                      className="inline-flex items-center gap-1 rounded-full border border-[var(--border-hairline)] bg-[var(--bg-canvas)] px-2 py-0.5 text-[10.5px]"
                    >
                      <span className="font-medium text-[var(--text-primary)]">{ASPECT_FULL_NAME[it.aspect]}</span>
                      <span className="font-bold" style={{ color: getSentimentHex(it.sentiment, theme) }}>
                        {SENTIMENT_NAME[it.sentiment]}
                      </span>
                    </span>
                  ))}
                </div>
                <button
                  type="button"
                  onClick={() => onJumpToPlace(ex.place_id)}
                  className="inline-flex items-center gap-1 text-[11.5px] font-semibold text-[var(--accent-cobalt)] hover:underline"
                >
                  <MapPin className="h-3 w-3" /> Lihat di Peta
                </button>
              </div>
            </div>
          ))}
        </div>
      </section>

      {/* Zero-leakage split & Preprocessing inspector */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-[1.35fr_1fr]">
        <div className="research-card overflow-x-auto">
          <div className="border-b border-[var(--border-hairline)] px-4 py-2.5 text-[13.5px] font-semibold">
            Partisi StratifiedGroupKFold (20-fold, zero overlap review_id)
          </div>
          <table className="w-full border-collapse text-left text-[12.5px] tabular-nums">
            <thead className="border-b border-[var(--border-hairline)] bg-[var(--bg-subtle)] text-[11px] font-semibold text-[var(--text-secondary)]">
              <tr>
                <th className="px-3.5 py-2">Partisi</th>
                <th className="px-3 py-2 text-right">Baris</th>
                <th className="px-3 py-2 text-right">Proporsi</th>
                <th className="px-3 py-2 text-right">Ulasan</th>
                <th className="px-3 py-2 text-right">Pos</th>
                <th className="px-3 py-2 text-right">Neu</th>
                <th className="px-3 py-2 text-right">Neg</th>
                <th className="px-3 py-2 text-right">Lain</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[var(--border-hairline)]">
              {data.split_summary.map((s) => (
                <tr key={s.split}>
                  <td className="px-3.5 py-2 font-semibold">{s.split}</td>
                  <td className="px-3 py-2 text-right font-mono-tech">{s.rows.toLocaleString('id-ID')}</td>
                  <td className="px-3 py-2 text-right font-mono-tech">{s.proportion}%</td>
                  <td className="px-3 py-2 text-right font-mono-tech">{s.unique_reviews.toLocaleString('id-ID')}</td>
                  <td className="px-3 py-2 text-right font-mono-tech">{s.positive}</td>
                  <td className="px-3 py-2 text-right font-mono-tech">{s.neutral}</td>
                  <td className="px-3 py-2 text-right font-mono-tech">{s.negative}</td>
                  <td className="px-3 py-2 text-right font-mono-tech">{s.others}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <div className="research-card space-y-2.5 p-5">
          <div className="text-[13.5px] font-semibold">Inspektor format input model</div>
          <input
            type="text"
            value={demoText}
            onChange={(e) => setDemoText(e.target.value)}
            className="w-full rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-canvas)] px-3 py-1.5 text-[12.5px]"
          />
          <select
            value={demoAspect}
            onChange={(e) => setDemoAspect(e.target.value as Aspect)}
            className="w-full rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-canvas)] px-3 py-1.5 text-[12.5px]"
          >
            {ASPECTS.map((a) => (
              <option key={a} value={a}>{ASPECT_FULL_NAME[a]}</option>
            ))}
          </select>
          <div className="rounded-lg border-l-3 border-[var(--accent-cobalt)] bg-[var(--bg-subtle)] px-3 py-2 font-mono-tech text-[11px] leading-relaxed">
            [ASPECT: {demoAspect}] {preprocessClient(demoText)}
          </div>
          <p className="text-[11px] text-[var(--text-muted)]">
            Kata negasi tetap dipertahankan; seluruh model menerima prefix aspek yang sama.
          </p>
        </div>
      </div>

      {/* Augmentation Before-After */}
      <div className="space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h3 className="font-display text-[22px] font-bold">Sampel before–after augmentasi (train-only)</h3>
          <div className="flex flex-wrap gap-1.5">
            {['EDA_Semantic', 'EDA_Insertion', 'BT_JP', 'BT_RU'].map((m) => (
              <button
                key={m}
                type="button"
                onClick={() => setAugMethod(m)}
                className={`rounded-full border px-3 py-1 text-[12px] font-medium transition ${
                  augMethod === m
                    ? 'border-[var(--accent-cobalt)] bg-[var(--accent-cobalt)] text-white'
                    : 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)]'
                }`}
              >
                {AUG_NAME[m]}
              </button>
            ))}
          </div>
        </div>

        <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
          {examples.slice(0, 4).map((ex, i) => (
            <div key={`${ex.review_id}-${i}`} className="research-card space-y-2 p-4">
              <div className="flex items-center justify-between text-[11px]">
                <span className="font-mono-tech text-[var(--text-muted)]">{ex.review_id} · {ex.aspect}</span>
                <span
                  className="font-semibold"
                  style={{ color: getSentimentHex(ex.label as Sentiment, theme) }}
                >
                  {SENTIMENT_NAME[ex.label as Sentiment] || ex.label}
                </span>
              </div>
              <div className="text-[12px] text-[var(--text-muted)]">
                <span className="font-semibold text-[var(--text-secondary)]">Sebelum: </span>
                {ex.original_text}
              </div>
              <div className="border-l-2 border-[var(--accent-cobalt)] pl-2.5 text-[12.5px] text-[var(--text-primary)]">
                <span className="font-semibold">Sesudah: </span>
                {ex.augmented_text}
              </div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
