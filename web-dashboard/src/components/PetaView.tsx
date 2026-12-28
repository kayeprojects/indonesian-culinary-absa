import { useEffect, useMemo, useState } from 'react';
import {
  ChevronLeft,
  ChevronRight,
  ExternalLink,
  Layers,
  MapPin,
  Search,
  Sparkles,
  Zap,
} from 'lucide-react';
import {
  ASPECT_FULL_NAME,
  ASPECTS,
  formatPct,
  getSentimentHex,
  LABELS,
  preprocessClient,
  SENTIMENT_NAME,
} from '../constants';
import type { Aspect, Place, PredictResult, ReviewItem, ThemeMode } from '../types';
import { type BasemapStyle, InteractiveMap } from './InteractiveMap';
import { RadarPentagon } from './RadarPentagon';

interface PetaViewProps {
  places: Place[];
  reviewsByPlace: Record<string, ReviewItem[]>;
  reviewsLoading: boolean;
  selectedPlaceId: string | null;
  onSelectPlace: (placeId: string) => void;
  theme: ThemeMode;
  apiOnline: boolean;
  apiWaking?: boolean;
  readyModels: string[];
  onRunLivePredict: (reviewText: string, aspect: Aspect, modelIds: string[]) => Promise<PredictResult[]>;
}

const INTENT_CHIPS = [
  { id: 'all', label: 'Semua' },
  { id: 'kontras_aspek', label: 'Kontras Aspek' },
  { id: 'test_pred', label: 'Ada Prediksi Test' },
  { id: 'rasa_terbaik', label: 'Rasa Terbaik' },
  { id: 'harga_ramah', label: 'Harga Ramah' },
  { id: 'ramai', label: 'Paling Ramai' },
  { id: 'kontroversial', label: 'Kontroversial' },
  { id: 'kritis', label: 'Perlu Evaluasi' },
] as const;

function highlightSpan(text: string, span: string) {
  if (!span || !span.trim()) return text;
  const idx = text.toLowerCase().indexOf(span.trim().toLowerCase());
  if (idx === -1) return text;
  const before = text.slice(0, idx);
  const match = text.slice(idx, idx + span.trim().length);
  const after = text.slice(idx + span.trim().length);
  return (
    <>
      {before}
      <mark className="rounded-[3px] bg-[var(--highlight-bg)] px-1 py-0.5 text-[var(--text-primary)]">
        {match}
      </mark>
      {after}
    </>
  );
}

export function PetaView({
  places,
  reviewsByPlace,
  reviewsLoading,
  selectedPlaceId,
  onSelectPlace,
  theme,
  apiOnline,
  apiWaking = false,
  readyModels,
  onRunLivePredict,
}: PetaViewProps) {
  const [search, setSearch] = useState('');
  const [intent, setIntent] = useState<string>('all');
  const [aspectFilter, setAspectFilter] = useState<string>('all');
  const [basemap, setBasemap] = useState<BasemapStyle>('minimal');
  const [hoverAspect, setHoverAspect] = useState<Aspect | null>(null);

  const [selectedReviewIdx, setSelectedReviewIdx] = useState<number>(0);
  const [onlyTestSplit, setOnlyTestSplit] = useState(false);
  const [onlyContrastRev, setOnlyContrastRev] = useState(false);

  // Table sub-filters
  const [tblAspect, setTblAspect] = useState<string>('all');
  const [tblSent, setTblSent] = useState<string>('all');

  // Live inference state
  const [liveResults, setLiveResults] = useState<PredictResult[] | null>(null);
  const [liveLoading, setLiveLoading] = useState(false);
  const [liveError, setLiveError] = useState<string | null>(null);
  const [pickedModels, setPickedModels] = useState<string[]>(['E07', 'E26', 'E31']);

  // Free-text sandbox
  const [sandboxOpen, setSandboxOpen] = useState(false);
  const [sandboxText, setSandboxText] = useState(
    'Makanannya gurih dan porsinya pas, tapi pelayanan agak lama saat ramai.'
  );
  const [sandboxAspect, setSandboxAspect] = useState<Aspect>('service');
  const [sandboxResults, setSandboxResults] = useState<PredictResult[] | null>(null);
  const [sandboxLoading, setSandboxLoading] = useState(false);

  useEffect(() => {
    if (readyModels.length > 0) {
      const preferred = ['E07', 'E26', 'E31', 'E32'].filter((m) => readyModels.includes(m));
      if (preferred.length > 0) setPickedModels(preferred);
    }
  }, [readyModels]);

  const chipCounts = useMemo(() => {
    const counts: Record<string, number> = { all: places.length };
    INTENT_CHIPS.slice(1).forEach((c) => {
      counts[c.id] = places.filter((p) => p.tags.includes(c.id)).length;
    });
    return counts;
  }, [places]);

  const filteredPlaces = useMemo(() => {
    const q = search.trim().toLowerCase();
    return places.filter((p) => {
      if (intent !== 'all' && !p.tags.includes(intent)) return false;
      if (aspectFilter !== 'all' && !p.aspects_present.includes(aspectFilter as Aspect)) return false;
      if (q && !p.place_name.toLowerCase().includes(q) && !p.address.toLowerCase().includes(q)) {
        return false;
      }
      return true;
    });
  }, [places, search, intent, aspectFilter]);

  const activePlace = useMemo(() => {
    return filteredPlaces.find((p) => p.place_id === selectedPlaceId) || filteredPlaces[0] || null;
  }, [filteredPlaces, selectedPlaceId]);

  const activePlaceIdx = activePlace
    ? filteredPlaces.findIndex((p) => p.place_id === activePlace.place_id)
    : -1;

  const placeReviews = useMemo(() => {
    if (!activePlace) return [];
    return reviewsByPlace[activePlace.place_id] || [];
  }, [activePlace, reviewsByPlace]);

  // Identify multi-aspect contrast review_ids inside the current venue
  const venueContrastIds = useMemo(() => {
    const byId = new Map<string, Set<string>>();
    placeReviews.forEach((r) => {
      const set = byId.get(r.id) || new Set<string>();
      set.add(r.s);
      byId.set(r.id, set);
    });
    const res = new Set<string>();
    byId.forEach((sents, rid) => {
      if (sents.size >= 2) res.add(rid);
    });
    return res;
  }, [placeReviews]);

  const pickerReviews = useMemo(() => {
    return placeReviews.filter((r) => {
      if (onlyTestSplit && r.sp !== 'test') return false;
      if (onlyContrastRev && !venueContrastIds.has(r.id)) return false;
      return true;
    });
  }, [placeReviews, onlyTestSplit, onlyContrastRev, venueContrastIds]);

  const activeReview = pickerReviews[selectedReviewIdx] || pickerReviews[0] || placeReviews[0] || null;

  // All sibling annotations sharing the same review_id (for Multi-Aspect showcase)
  const siblingAnnotations = useMemo(() => {
    if (!activeReview) return [];
    return placeReviews.filter((r) => r.id === activeReview.id);
  }, [activeReview, placeReviews]);

  const filteredReviews = useMemo(() => {
    return placeReviews.filter((r) => {
      if (tblAspect !== 'all' && r.a !== tblAspect) return false;
      if (tblSent !== 'all' && r.s !== tblSent) return false;
      return true;
    });
  }, [placeReviews, tblAspect, tblSent]);

  const handleSelectPlace = (pid: string) => {
    onSelectPlace(pid);
    setSelectedReviewIdx(0);
    setLiveResults(null);
    setLiveError(null);
    setTblAspect('all');
    setTblSent('all');
    setOnlyTestSplit(false);
    setOnlyContrastRev(false);
  };

  const handleStepPlace = (dir: -1 | 1) => {
    if (filteredPlaces.length === 0) return;
    const nextIdx = (activePlaceIdx + dir + filteredPlaces.length) % filteredPlaces.length;
    handleSelectPlace(filteredPlaces[nextIdx].place_id);
  };

  const toggleModelChip = (mid: string) => {
    setPickedModels((prev) =>
      prev.includes(mid) ? (prev.length > 1 ? prev.filter((x) => x !== mid) : prev) : [...prev, mid]
    );
  };

  const handlePredictActive = async () => {
    if (!activeReview) return;
    setLiveLoading(true);
    setLiveError(null);
    try {
      const res = await onRunLivePredict(activeReview.t, activeReview.a, pickedModels);
      setLiveResults(res);
    } catch (e) {
      setLiveError(e instanceof Error ? e.message : 'Gagal menjalankan inferensi live.');
    } finally {
      setLiveLoading(false);
    }
  };

  const handlePredictSandbox = async () => {
    if (!sandboxText.trim()) return;
    setSandboxLoading(true);
    try {
      const res = await onRunLivePredict(sandboxText, sandboxAspect, pickedModels);
      setSandboxResults(res);
    } catch {
      setSandboxResults(null);
    } finally {
      setSandboxLoading(false);
    }
  };

  const nRaw = filteredPlaces.filter((p) => p.coord_source === 'raw_csv').length;
  const nKml = filteredPlaces.filter((p) => p.coord_source === 'kml_fallback').length;
  const availableQuickModels = useMemo(() => {
    const base = ['E07', 'E16', 'E21', 'E26', 'E31', 'E32'];
    if (readyModels.length === 0) return ['E07', 'E26', 'E31'];
    return base.filter((m) => readyModels.includes(m));
  }, [readyModels]);

  return (
    <div className="space-y-6">
      {/* Inline Filter & 1-Click Intent Chip Bar */}
      <div className="research-card p-3.5 sm:p-4">
        <div className="flex flex-wrap items-center gap-2.5">
          <div className="relative min-w-[230px] flex-1 sm:max-w-[340px]">
            <Search className="pointer-events-none absolute top-1/2 left-3 h-3.5 w-3.5 -translate-y-1/2 text-[var(--text-muted)]" />
            <input
              type="text"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Cari tempat kuliner atau nama jalan..."
              className="w-full rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-canvas)] py-1.5 pr-3 pl-8.5 text-[13px] text-[var(--text-primary)] placeholder:text-[var(--text-muted)] focus:border-[var(--accent-cobalt)] focus:outline-none"
            />
          </div>

          <select
            value={aspectFilter}
            onChange={(e) => setAspectFilter(e.target.value)}
            aria-label="Filter aspek"
            className="rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-canvas)] px-3 py-1.5 text-[13px] text-[var(--text-primary)] focus:border-[var(--accent-cobalt)] focus:outline-none"
          >
            <option value="all">Semua aspek</option>
            {ASPECTS.map((a) => (
              <option key={a} value={a}>
                {ASPECT_FULL_NAME[a]}
              </option>
            ))}
          </select>

          <div className="ml-auto flex items-center rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-canvas)] p-0.5 text-[12px]">
            <button
              type="button"
              onClick={() => setBasemap('minimal')}
              className={`rounded-md px-3 py-1 font-medium transition ${
                basemap === 'minimal'
                  ? 'bg-[var(--text-primary)] text-[var(--bg-surface)]'
                  : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]'
              }`}
            >
              Minimal
            </button>
            <button
              type="button"
              onClick={() => setBasemap('osm')}
              className={`rounded-md px-3 py-1 font-medium transition ${
                basemap === 'osm'
                  ? 'bg-[var(--text-primary)] text-[var(--bg-surface)]'
                  : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]'
              }`}
            >
              OSM Detail
            </button>
          </div>
        </div>

        <div className="mt-3 flex flex-wrap items-center gap-1.5">
          {INTENT_CHIPS.map((chip) => {
            const active = intent === chip.id;
            return (
              <button
                key={chip.id}
                type="button"
                onClick={() => setIntent(chip.id)}
                className={`flex items-center gap-1.5 rounded-full border px-3 py-1 text-[12px] font-medium transition ${
                  active
                    ? 'border-[var(--accent-cobalt)] bg-[var(--accent-cobalt)] text-white shadow-sm'
                    : 'border-[var(--border-hairline)] bg-[var(--bg-canvas)] text-[var(--text-secondary)] hover:border-[var(--text-primary)] hover:text-[var(--text-primary)]'
                }`}
              >
                <span>{chip.label}</span>
                <span
                  className={`font-mono-tech text-[10px] ${
                    active ? 'text-white/85' : 'text-[var(--text-muted)]'
                  }`}
                >
                  {chipCounts[chip.id] ?? 0}
                </span>
              </button>
            );
          })}
        </div>
      </div>

      {/* Asymmetric Hero Split: 60% Clustered Map | 40% Airy Venue Dossier */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-[1.48fr_1fr]">
        {/* Left: Clustered OSM Map Canvas */}
        <div className="flex flex-col gap-2">
          <div className="h-[460px] w-full lg:h-[560px]">
            <InteractiveMap
              places={filteredPlaces}
              totalCount={places.length}
              selectedId={activePlace?.place_id ?? null}
              onSelect={handleSelectPlace}
              theme={theme}
              basemap={basemap}
            />
          </div>
          <p className="px-1 text-[11.5px] leading-relaxed text-[var(--text-muted)]">
            <strong className="text-[var(--text-primary)]">{filteredPlaces.length}</strong> tempat makan
            ({filteredPlaces.reduce((acc, p) => acc + p.review_count, 0).toLocaleString('id-ID')} ulasan unik).
            Titik yang berdekatan otomatis dikelompokkan dalam <em>cluster</em> — klik cluster untuk zoom masuk.
            Koordinat offline: <span className="font-mono-tech">{nRaw}</span> raw CSV,{' '}
            <span className="font-mono-tech">{nKml}</span> KML.
          </p>
        </div>

        {/* Right: Clean, Airy Venue Research Dossier */}
        <aside className="research-card flex flex-col justify-between p-5">
          {!activePlace ? (
            <div className="p-6 text-sm text-[var(--text-muted)]">
              Tidak ada lokasi yang cocok dengan filter saat ini.
            </div>
          ) : (
            <div className="space-y-4">
              {/* Place Switcher */}
              <div className="flex items-center gap-1.5">
                <select
                  value={activePlace.place_id}
                  onChange={(e) => handleSelectPlace(e.target.value)}
                  aria-label="Pilih lokasi kuliner"
                  className="min-w-0 flex-1 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-canvas)] px-2.5 py-1.5 text-[12.5px] font-medium text-[var(--text-primary)] focus:border-[var(--accent-cobalt)] focus:outline-none"
                >
                  {filteredPlaces.map((p) => (
                    <option key={p.place_id} value={p.place_id}>
                      {p.place_name} ({p.review_count} ulasan · {p.composite_score})
                    </option>
                  ))}
                </select>
                <button
                  type="button"
                  onClick={() => handleStepPlace(-1)}
                  title="Lokasi sebelumnya"
                  className="rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-canvas)] p-1.5 text-[var(--text-secondary)] hover:border-[var(--text-primary)] hover:text-[var(--text-primary)]"
                >
                  <ChevronLeft className="h-4 w-4" />
                </button>
                <button
                  type="button"
                  onClick={() => handleStepPlace(1)}
                  title="Lokasi berikutnya"
                  className="rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-canvas)] p-1.5 text-[var(--text-secondary)] hover:border-[var(--text-primary)] hover:text-[var(--text-primary)]"
                >
                  <ChevronRight className="h-4 w-4" />
                </button>
              </div>

              {/* Venue Title + Composite 0-100 Score Badge */}
              <div className="flex items-start justify-between gap-3">
                <div className="min-w-0">
                  <h2 className="font-display text-[26px] leading-[1.1] font-bold text-[var(--text-primary)]">
                    {activePlace.place_name}
                  </h2>
                  <div className="mt-1.5 flex flex-wrap items-center gap-x-2 gap-y-1 text-[12px] text-[var(--text-secondary)]">
                    <span className="font-medium">{activePlace.category}</span>
                    <span className="text-[var(--border-hairline)]">|</span>
                    <span className="font-mono-tech text-[11px] text-[var(--text-muted)]">
                      {activePlace.place_id}
                    </span>
                    {activePlace.google_maps_url && (
                      <>
                        <span className="text-[var(--border-hairline)]">|</span>
                        <a
                          href={activePlace.google_maps_url}
                          target="_blank"
                          rel="noreferrer"
                          className="inline-flex items-center gap-1 font-semibold text-[var(--accent-cobalt)] hover:underline"
                        >
                          Maps <ExternalLink className="h-3 w-3" />
                        </a>
                      </>
                    )}
                  </div>
                  <p className="mt-1 flex items-start gap-1 text-[12px] leading-snug text-[var(--text-muted)]">
                    <MapPin className="mt-0.5 h-3.5 w-3.5 shrink-0" />
                    <span>{activePlace.address || 'Alamat belum tercatat di raw CSV (koordinat KML).'}</span>
                  </p>
                </div>

                <div className="flex h-15 w-15 shrink-0 flex-col items-center justify-center rounded-full border-2 border-[var(--accent-cobalt)] bg-[var(--accent-cobalt-soft)]">
                  <span className="font-display text-[22px] leading-none font-bold text-[var(--accent-cobalt)] tabular-nums">
                    {activePlace.composite_score}
                  </span>
                  <span className="font-mono-tech text-[8.5px] text-[var(--text-muted)]">/100</span>
                </div>
              </div>

              {/* Quick venue pills */}
              <div className="flex flex-wrap gap-1.5">
                {activePlace.strict_pos_neg_count > 0 && (
                  <span className="inline-flex items-center gap-1 rounded-full bg-[var(--accent-vermilion-soft)] px-2.5 py-0.5 text-[11px] font-medium text-[var(--accent-vermilion)]">
                    <Layers className="h-3 w-3" />
                    {activePlace.strict_pos_neg_count} ulasan kontras (+/-)
                  </span>
                )}
                {activePlace.test_review_count > 0 && (
                  <span className="rounded-full bg-[var(--accent-cobalt-soft)] px-2.5 py-0.5 font-mono-tech text-[10.5px] font-medium text-[var(--accent-cobalt)]">
                    {activePlace.test_review_count} baris test split
                  </span>
                )}
              </div>

              {/* Interactive 5-Axis Radar + KPI Stats */}
              <div className="grid grid-cols-[198px_1fr] items-center gap-3 border-y border-[var(--border-hairline)] py-3.5">
                <RadarPentagon
                  scores={activePlace.aspect_scores}
                  counts={activePlace.aspect_counts}
                  theme={theme}
                  size={194}
                  highlightedAspect={hoverAspect}
                  onHoverAspect={setHoverAspect}
                />
                <div className="space-y-3 pl-2">
                  <div>
                    <div className="text-[11px] text-[var(--text-muted)]">Ulasan unik</div>
                    <div className="font-display text-[24px] leading-tight font-bold tabular-nums">
                      {activePlace.review_count}
                    </div>
                  </div>
                  <div>
                    <div className="text-[11px] text-[var(--text-muted)]">Anotasi aspek</div>
                    <div className="font-display text-[24px] leading-tight font-bold tabular-nums">
                      {activePlace.annotation_count}
                    </div>
                  </div>
                  <div>
                    <div className="text-[11px] text-[var(--text-muted)]">Rasio positif</div>
                    <div className="font-display text-[24px] leading-tight font-bold tabular-nums text-[var(--sent-positive)]">
                      {formatPct(activePlace.positive_ratio, 1)}
                    </div>
                  </div>
                </div>
              </div>

              {/* Hover-linked 5-Aspect score bars */}
              <div className="space-y-1.5">
                <div className="flex items-center justify-between text-[11px] text-[var(--text-muted)]">
                  <span>Skor kualitas per aspek (hover untuk sorot radar)</span>
                  <span className="font-mono-tech">0–100</span>
                </div>
                {ASPECTS.map((asp) => {
                  const sc = activePlace.aspect_scores[asp];
                  const cnt = activePlace.aspect_counts[asp];
                  const isHi = hoverAspect === asp;
                  return (
                    <div
                      key={asp}
                      onMouseEnter={() => setHoverAspect(asp)}
                      onMouseLeave={() => setHoverAspect(null)}
                      className={`grid grid-cols-[100px_1fr_36px_32px] items-center gap-2 rounded-md px-2 py-1 text-[12px] transition ${
                        isHi ? 'bg-[var(--accent-vermilion-soft)]' : 'hover:bg-[var(--bg-subtle)]/70'
                      }`}
                    >
                      <span className={`font-medium ${isHi ? 'text-[var(--accent-vermilion)]' : 'text-[var(--text-primary)]'}`}>
                        {ASPECT_FULL_NAME[asp]}
                      </span>
                      <div className="h-1.5 w-full overflow-hidden rounded-full bg-[var(--bg-subtle)]">
                        {sc != null && (
                          <div
                            className="h-full rounded-full transition-all duration-300"
                            style={{
                              width: `${sc}%`,
                              backgroundColor: isHi
                                ? 'var(--accent-vermilion)'
                                : sc >= 75
                                ? getSentimentHex('positive', theme)
                                : sc >= 55
                                ? 'var(--accent-cobalt)'
                                : getSentimentHex('negative', theme),
                            }}
                          />
                        )}
                      </div>
                      <span className="text-right font-mono-tech text-[11px] font-semibold">
                        {sc != null ? Math.round(sc) : '—'}
                      </span>
                      <span className="text-right font-mono-tech text-[10px] text-[var(--text-muted)]">
                        n={cnt}
                      </span>
                    </div>
                  );
                })}
              </div>

              {/* 4-segment Sentiment Bar */}
              <div className="pt-1">
                <div className="flex h-2 w-full overflow-hidden rounded-full bg-[var(--bg-subtle)]">
                  {LABELS.map((lbl) => {
                    const cnt = activePlace.counts[lbl];
                    if (cnt <= 0) return null;
                    return (
                      <div
                        key={lbl}
                        style={{
                          width: `${(cnt / Math.max(1, activePlace.annotation_count)) * 100}%`,
                          backgroundColor: getSentimentHex(lbl, theme),
                        }}
                        title={`${SENTIMENT_NAME[lbl]}: ${cnt}`}
                      />
                    );
                  })}
                </div>
                <div className="mt-1.5 flex flex-wrap gap-x-3 gap-y-1 text-[11px] text-[var(--text-secondary)] tabular-nums">
                  {LABELS.map((lbl) => {
                    const cnt = activePlace.counts[lbl];
                    const pct = Math.round((cnt / Math.max(1, activePlace.annotation_count)) * 100);
                    return (
                      <span key={lbl} className="inline-flex items-center gap-1">
                        <span className="h-2 w-2 rounded-full" style={{ backgroundColor: getSentimentHex(lbl, theme) }} />
                        {SENTIMENT_NAME[lbl]} {cnt} ({pct}%)
                      </span>
                    );
                  })}
                </div>
              </div>
            </div>
          )}
        </aside>
      </div>

      {/* Dedicated Full-Width Middle Row: Spacious Scraped Review Inspector & Live Softmax Workbench */}
      {activePlace && (
        <section className="research-card p-5 sm:p-6">
          <div className="mb-4 flex flex-wrap items-center justify-between gap-3 border-b border-[var(--border-hairline)] pb-3">
            <div>
              <h3 className="font-display text-[20px] font-bold text-[var(--text-primary)]">
                Inspeksi ulasan asli &amp; uji prediksi model
              </h3>
              <p className="text-[12px] text-[var(--text-muted)]">
                Lokasi aktif: <strong className="text-[var(--text-primary)]">{activePlace.place_name}</strong> ·
                Pilih ulasan hasil scraping, lihat sorotan frasa opini, dan bandingkan probabilitas prediksi antarmodel.
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-2 text-[12px]">
              <button
                type="button"
                onClick={() => {
                  setOnlyTestSplit((v) => !v);
                  setSelectedReviewIdx(0);
                  setLiveResults(null);
                }}
                className={`rounded-full border px-3 py-1 font-medium transition ${
                  onlyTestSplit
                    ? 'border-[var(--accent-cobalt)] bg-[var(--accent-cobalt)] text-white'
                    : 'border-[var(--border-hairline)] bg-[var(--bg-canvas)] text-[var(--text-secondary)]'
                }`}
              >
                Hanya test split ({placeReviews.filter((r) => r.sp === 'test').length})
              </button>
              <button
                type="button"
                onClick={() => {
                  setOnlyContrastRev((v) => !v);
                  setSelectedReviewIdx(0);
                  setLiveResults(null);
                }}
                className={`rounded-full border px-3 py-1 font-medium transition ${
                  onlyContrastRev
                    ? 'border-[var(--accent-vermilion)] bg-[var(--accent-vermilion)] text-white'
                    : 'border-[var(--border-hairline)] bg-[var(--bg-canvas)] text-[var(--text-secondary)]'
                }`}
              >
                Hanya kontras multi-aspek ({venueContrastIds.size})
              </button>
            </div>
          </div>

          {reviewsLoading ? (
            <div className="grid grid-cols-1 gap-5 lg:grid-cols-[1.15fr_1fr]">
              <div className="shimmer h-36 rounded-lg" />
              <div className="shimmer h-36 rounded-lg" />
            </div>
          ) : !activeReview ? (
            <div className="rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-canvas)] p-4 text-sm text-[var(--text-muted)]">
              Tidak ada ulasan yang cocok dengan filter di atas. Matikan filter untuk melihat semua ulasan.
            </div>
          ) : (
            <div className="grid grid-cols-1 gap-6 lg:grid-cols-[1.18fr_1fr]">
              {/* Left: Spacious Review Reader + Multi-Aspect Sibling Badges */}
              <div className="space-y-3">
                <select
                  value={Math.min(selectedReviewIdx, Math.max(0, pickerReviews.length - 1))}
                  onChange={(e) => {
                    setSelectedReviewIdx(Number(e.target.value));
                    setLiveResults(null);
                    setLiveError(null);
                  }}
                  aria-label="Pilih item ulasan"
                  className="w-full rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-canvas)] px-3 py-2 text-[12.5px] text-[var(--text-primary)] focus:border-[var(--accent-cobalt)] focus:outline-none"
                >
                  {(pickerReviews.length > 0 ? pickerReviews : placeReviews).map((rv, i) => (
                    <option key={`${rv.id}-${rv.a}-${i}`} value={i}>
                      [{SENTIMENT_NAME[rv.s]}] {ASPECT_FULL_NAME[rv.a]} ({rv.sp}) — {rv.t.slice(0, 72)}
                    </option>
                  ))}
                </select>

                <blockquote className="min-h-[116px] rounded-lg border border-[var(--border-hairline)] border-l-4 border-l-[var(--accent-cobalt)] bg-[var(--bg-canvas)] p-4 text-[14px] leading-[1.68] text-[var(--text-primary)]">
                  “{highlightSpan(activeReview.t, activeReview.o)}”
                </blockquote>

                <div className="flex flex-wrap items-center gap-2 text-[11.5px]">
                  <span
                    className="rounded-md px-2.5 py-0.5 font-semibold text-white"
                    style={{ backgroundColor: getSentimentHex(activeReview.s, theme) }}
                  >
                    Label asli: {SENTIMENT_NAME[activeReview.s]}
                  </span>
                  <span className="rounded-md border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-2 py-0.5 font-mono-tech text-[11px] text-[var(--text-secondary)]">
                    [ASPECT: {activeReview.a}]
                  </span>
                  <span className="rounded-md border border-[var(--border-hairline)] bg-[var(--bg-canvas)] px-2 py-0.5 font-mono-tech text-[10.5px] text-[var(--text-muted)]">
                    {activeReview.id} · split: {activeReview.sp}
                  </span>
                </div>

                {/* Sibling multi-aspect annotations on the exact same review_id */}
                {siblingAnnotations.length > 1 && (
                  <div className="rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-subtle)]/55 p-3">
                    <div className="mb-1.5 text-[11px] font-semibold text-[var(--text-secondary)]">
                      Multi-aspek pada ulasan yang sama ({siblingAnnotations.length} aspek):
                    </div>
                    <div className="flex flex-wrap gap-1.5">
                      {siblingAnnotations.map((sib) => (
                        <span
                          key={`${sib.id}-${sib.a}`}
                          className="inline-flex items-center gap-1.5 rounded-full border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2.5 py-0.5 text-[11px]"
                        >
                          <span className="font-medium text-[var(--text-primary)]">
                            {ASPECT_FULL_NAME[sib.a]}
                          </span>
                          <span
                            className="font-semibold"
                            style={{ color: getSentimentHex(sib.s, theme) }}
                          >
                            {SENTIMENT_NAME[sib.s]}
                          </span>
                        </span>
                      ))}
                    </div>
                  </div>
                )}
              </div>

              {/* Right: Saved Benchmark Predictions + Live Softmax 4-Class Probability Bars */}
              <div className="space-y-3.5">
                {activeReview.p && (
                  <div className="space-y-2 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-canvas)] p-3.5">
                    <div className="text-[11.5px] font-semibold text-[var(--text-secondary)]">
                      Prediksi benchmark tersimpan (test split — aktif di CDN)
                    </div>
                    <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
                      {(['E07', 'E26', 'E31', 'E32'] as const)
                        .filter((mid) => activeReview.p?.[mid] != null)
                        .map((mid) => {
                          const pred = activeReview.p?.[mid];
                          const match = pred === activeReview.s;
                        return (
                          <div
                            key={mid}
                            className="rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-2.5"
                          >
                            <div className="flex items-center justify-between">
                              <span className="font-mono-tech text-[11px] font-bold">{mid}</span>
                              <span
                                className="font-mono-tech text-[9.5px] font-semibold"
                                style={{
                                  color: match
                                    ? getSentimentHex('positive', theme)
                                    : getSentimentHex('negative', theme),
                                }}
                              >
                                {match ? 'cocok' : 'beda'}
                              </span>
                            </div>
                            <div
                              className="mt-1 text-[12px] font-semibold"
                              style={{
                                color: pred ? getSentimentHex(pred, theme) : 'var(--text-muted)',
                              }}
                            >
                              {pred ? SENTIMENT_NAME[pred] : '—'}
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  </div>
                )}

                {/* Model Chips + Live Softmax Trigger */}
                <div className="space-y-2.5 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-canvas)] p-3.5">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="text-[11.5px] font-semibold text-[var(--text-secondary)]">
                      Inferensi live (softmax 4 kelas)
                    </span>
                    <div className="flex flex-wrap gap-1">
                      {availableQuickModels.map((mid) => {
                        const on = pickedModels.includes(mid);
                        return (
                          <button
                            key={mid}
                            type="button"
                            onClick={() => toggleModelChip(mid)}
                            className={`rounded-md border px-2 py-0.5 font-mono-tech text-[10.5px] font-semibold transition ${
                              on
                                ? 'border-[var(--accent-cobalt)] bg-[var(--accent-cobalt)] text-white'
                                : 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)]'
                            }`}
                          >
                            {mid}
                          </button>
                        );
                      })}
                    </div>
                  </div>

                  <button
                    type="button"
                    disabled={!apiOnline || liveLoading}
                    onClick={handlePredictActive}
                    className={`inline-flex w-full items-center justify-center gap-1.5 rounded-lg px-3.5 py-2 text-[12.5px] font-semibold transition ${
                      apiOnline
                        ? 'bg-[var(--accent-cobalt)] text-white hover:opacity-90'
                        : 'cursor-not-allowed border border-[var(--border-hairline)] bg-[var(--bg-subtle)] text-[var(--text-muted)]'
                    }`}
                  >
                    <Zap className="h-3.5 w-3.5" />
                    {liveLoading
                      ? 'Menjalankan inferensi…'
                      : apiOnline
                      ? `Jalankan inferensi live (${pickedModels.join(', ')})`
                      : apiWaking
                      ? 'Menghubungkan backend inferensi (cold start Render ~30–50 dtk)…'
                      : 'Mode statis CDN — aktifkan API untuk inferensi live'}
                  </button>

                  {liveError && <p className="text-[11.5px] text-[var(--accent-vermilion)]">{liveError}</p>}

                  {liveLoading && <div className="shimmer h-20 rounded-md" />}

                  {liveResults && !liveLoading && (
                    <div className="space-y-3 pt-1">
                      {liveResults.map((res) => {
                        const ok = res.prediction === activeReview.s;
                        return (
                          <div
                            key={res.experiment_id}
                            className="space-y-1.5 rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-2.5"
                          >
                            <div className="flex items-center justify-between text-[12px]">
                              <span className="font-mono-tech font-bold text-[var(--text-primary)]">
                                {res.experiment_id}
                              </span>
                              <div className="flex items-center gap-2 font-mono-tech text-[10.5px]">
                                <span
                                  className="font-bold"
                                  style={{ color: getSentimentHex(res.prediction, theme) }}
                                >
                                  {SENTIMENT_NAME[res.prediction]} {formatPct(res.confidence, 1)}
                                </span>
                                <span className="text-[var(--text-muted)]">
                                  {res.inference_time_ms.toFixed(0)}ms
                                </span>
                                <span
                                  style={{
                                    color: ok
                                      ? getSentimentHex('positive', theme)
                                      : getSentimentHex('negative', theme),
                                  }}
                                >
                                  {ok ? 'cocok' : 'beda'}
                                </span>
                              </div>
                            </div>
                            {/* 4-Class Softmax Bars */}
                            <div className="space-y-1">
                              {LABELS.map((lbl) => {
                                const pv = res.probabilities[lbl] ?? 0;
                                return (
                                  <div
                                    key={lbl}
                                    className="grid grid-cols-[58px_1fr_42px] items-center gap-2 text-[10.5px]"
                                  >
                                    <span className="text-[var(--text-muted)]">{SENTIMENT_NAME[lbl]}</span>
                                    <div className="h-1.5 w-full overflow-hidden rounded-full bg-[var(--bg-subtle)]">
                                      <div
                                        className="h-full rounded-full transition-all duration-300"
                                        style={{
                                          width: `${Math.max(1, pv * 100)}%`,
                                          backgroundColor: getSentimentHex(lbl, theme),
                                        }}
                                      />
                                    </div>
                                    <span className="text-right font-mono-tech text-[10px] text-[var(--text-secondary)]">
                                      {(pv * 100).toFixed(1)}%
                                    </span>
                                  </div>
                                );
                              })}
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  )}
                </div>
              </div>
            </div>
          )}
        </section>
      )}

      {/* Below the Fold: Editorial Sandbox + Full Clickable Scraped Reviews Table */}
      {activePlace && (
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-[1fr_1.75fr]">
          <div className="research-card space-y-4 p-5">
            <h3 className="font-display text-[20px] leading-tight font-bold text-[var(--text-primary)]">
              Uji teks ulasan bebas
            </h3>
            <p className="text-[12.5px] leading-relaxed text-[var(--text-secondary)]">
              Masukkan kalimat ulasan baru dalam Bahasa Indonesia untuk menguji cara model membaca
              konteks aspek secara terarah menggunakan format{' '}
              <span className="font-mono-tech text-[11px] text-[var(--text-primary)]">
                [ASPECT: ...]
              </span>
              .
            </p>

            <button
              type="button"
              onClick={() => setSandboxOpen((v) => !v)}
              className="flex w-full items-center justify-between rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-canvas)] px-3.5 py-2 text-[12.5px] font-semibold text-[var(--text-primary)] hover:border-[var(--accent-cobalt)]"
            >
              <span className="inline-flex items-center gap-2">
                <Sparkles className="h-3.5 w-3.5 text-[var(--accent-cobalt)]" />
                {sandboxOpen ? 'Sembunyikan sandbox' : 'Buka sandbox teks bebas'}
              </span>
              <span className="font-mono-tech text-[10.5px] text-[var(--text-muted)]">
                {sandboxOpen ? '−' : '+'}
              </span>
            </button>

            {sandboxOpen && (
              <div className="space-y-2.5">
                <textarea
                  value={sandboxText}
                  onChange={(e) => setSandboxText(e.target.value)}
                  rows={3}
                  className="w-full rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-canvas)] p-2.5 text-[12.5px] text-[var(--text-primary)] focus:border-[var(--accent-cobalt)] focus:outline-none"
                />
                <div className="flex items-center gap-2">
                  <select
                    value={sandboxAspect}
                    onChange={(e) => setSandboxAspect(e.target.value as Aspect)}
                    className="flex-1 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-canvas)] px-2.5 py-1.5 text-[12.5px] text-[var(--text-primary)]"
                  >
                    {ASPECTS.map((a) => (
                      <option key={a} value={a}>
                        {ASPECT_FULL_NAME[a]}
                      </option>
                    ))}
                  </select>
                  <button
                    type="button"
                    disabled={!apiOnline || sandboxLoading}
                    onClick={handlePredictSandbox}
                    className={`rounded-lg px-3.5 py-1.5 text-[12px] font-semibold ${
                      apiOnline
                        ? 'bg-[var(--accent-cobalt)] text-white hover:opacity-90'
                        : 'cursor-not-allowed border border-[var(--border-hairline)] bg-[var(--bg-subtle)] text-[var(--text-muted)]'
                    }`}
                  >
                    {sandboxLoading ? '...' : 'Prediksi'}
                  </button>
                </div>
                <div className="rounded-md border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-2.5 py-1.5 font-mono-tech text-[10.5px] text-[var(--text-secondary)]">
                  [ASPECT: {sandboxAspect}] {preprocessClient(sandboxText) || '...'}
                </div>
                {sandboxResults && (
                  <div className="space-y-2 pt-1">
                    {sandboxResults.map((r) => (
                      <div key={r.experiment_id} className="space-y-1 rounded-md border border-[var(--border-hairline)] bg-[var(--bg-canvas)] p-2">
                        <div className="flex justify-between text-[11.5px] tabular-nums">
                          <span className="font-mono-tech font-bold">{r.experiment_id}</span>
                          <span style={{ color: getSentimentHex(r.prediction, theme) }} className="font-semibold">
                            {SENTIMENT_NAME[r.prediction]} ({formatPct(r.confidence, 1)})
                          </span>
                        </div>
                        <div className="flex h-1.5 w-full overflow-hidden rounded-full bg-[var(--bg-subtle)]">
                          {LABELS.map((lbl) => (
                            <div
                              key={lbl}
                              style={{
                                width: `${(r.probabilities[lbl] ?? 0) * 100}%`,
                                backgroundColor: getSentimentHex(lbl, theme),
                              }}
                            />
                          ))}
                        </div>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            )}
          </div>

          <div className="research-card overflow-hidden">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border-hairline)] px-4 py-3">
              <h3 className="font-display text-[19px] font-bold text-[var(--text-primary)]">
                Daftar ulasan di {activePlace.place_name} ({filteredReviews.length})
              </h3>
              <div className="flex items-center gap-2">
                <select
                  value={tblAspect}
                  onChange={(e) => setTblAspect(e.target.value)}
                  className="rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-canvas)] px-2.5 py-1 text-[12px] text-[var(--text-primary)]"
                >
                  <option value="all">Semua aspek</option>
                  {ASPECTS.map((a) => (
                    <option key={a} value={a}>{ASPECT_FULL_NAME[a]}</option>
                  ))}
                </select>
                <select
                  value={tblSent}
                  onChange={(e) => setTblSent(e.target.value)}
                  className="rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-canvas)] px-2.5 py-1 text-[12px] text-[var(--text-primary)]"
                >
                  <option value="all">Semua sentimen</option>
                  {LABELS.map((l) => (
                    <option key={l} value={l}>{SENTIMENT_NAME[l]}</option>
                  ))}
                </select>
              </div>
            </div>

            <div className="max-h-[360px] overflow-auto">
              <table className="w-full border-collapse text-left text-[12.5px]">
                <thead className="sticky top-0 z-10 border-b border-[var(--border-hairline)] bg-[var(--bg-subtle)] text-[11px] font-semibold text-[var(--text-secondary)]">
                  <tr>
                    <th className="px-3.5 py-2">Aspek</th>
                    <th className="px-3 py-2">Sentimen</th>
                    <th className="px-3 py-2">Split</th>
                    <th className="px-3.5 py-2">Teks ulasan</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[var(--border-hairline)]">
                  {filteredReviews.slice(0, 120).map((rv, idx) => {
                    const isSelected = activeReview && rv.id === activeReview.id && rv.a === activeReview.a;
                    return (
                      <tr
                        key={`${rv.id}-${rv.a}-${idx}`}
                        onClick={() => {
                          const targetList = pickerReviews.length > 0 ? pickerReviews : placeReviews;
                          const hitIdx = targetList.indexOf(rv);
                          if (hitIdx >= 0) {
                            setSelectedReviewIdx(hitIdx);
                          } else {
                            setOnlyTestSplit(false);
                            setOnlyContrastRev(false);
                            setSelectedReviewIdx(placeReviews.indexOf(rv));
                          }
                          setLiveResults(null);
                        }}
                        className={`cursor-pointer transition ${
                          isSelected ? 'bg-[var(--accent-cobalt-soft)]' : 'hover:bg-[var(--bg-subtle)]/65'
                        }`}
                      >
                        <td className="whitespace-nowrap px-3.5 py-2 font-medium text-[var(--text-primary)]">
                          {ASPECT_FULL_NAME[rv.a]}
                        </td>
                        <td className="whitespace-nowrap px-3 py-2">
                          <span
                            className="inline-flex items-center gap-1.5 font-semibold"
                            style={{ color: getSentimentHex(rv.s, theme) }}
                          >
                            <span className="h-1.5 w-1.5 rounded-full" style={{ backgroundColor: getSentimentHex(rv.s, theme) }} />
                            {SENTIMENT_NAME[rv.s]}
                          </span>
                        </td>
                        <td className="whitespace-nowrap px-3 py-2 font-mono-tech text-[10.5px] text-[var(--text-muted)]">
                          {rv.sp}
                        </td>
                        <td className="max-w-[460px] px-3.5 py-2 text-[var(--text-secondary)]">
                          {rv.t.length > 125 ? `${rv.t.slice(0, 125)}…` : rv.t}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
