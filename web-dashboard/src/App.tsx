import { lazy, Suspense, useCallback, useEffect, useRef, useState } from 'react';
import { BarChart3, Check, Database, Link2, Map, Moon, Sun } from 'lucide-react';
import { PetaView } from './components/PetaView';
import type {
  Aspect,
  BenchmarksPayload,
  NavTab,
  Place,
  PredictResult,
  ReviewItem,
  TestPredictionRow,
  ThemeMode,
} from './types';

const BASE = import.meta.env.BASE_URL || '/';
const API_BASE = ((import.meta.env.VITE_API_BASE_URL as string | undefined) || '').replace(/\/$/, '');

const BenchmarkView = lazy(() =>
  import('./components/BenchmarkView').then((m) => ({ default: m.BenchmarkView }))
);
const KorpusView = lazy(() =>
  import('./components/KorpusView').then((m) => ({ default: m.KorpusView }))
);

function parseInitialUrl(): { tab: NavTab; place: string | null } {
  const params = new URLSearchParams(window.location.search);
  const rawTab = params.get('tab');
  const tab: NavTab =
    rawTab === 'benchmark' || rawTab === 'korpus' || rawTab === 'peta' ? rawTab : 'peta';
  const place = params.get('place');
  return { tab, place };
}

export default function App() {
  const initial = parseInitialUrl();
  const [theme, setTheme] = useState<ThemeMode>(() =>
    typeof document !== 'undefined' && document.documentElement.classList.contains('dark')
      ? 'dark'
      : 'light'
  );
  const [tab, setTab] = useState<NavTab>(initial.tab);
  const [selectedPlaceId, setSelectedPlaceId] = useState<string | null>(initial.place);
  const [copiedLink, setCopiedLink] = useState(false);

  // Two-stage fast loading
  const [places, setPlaces] = useState<Place[]>([]);
  const [benchmarks, setBenchmarks] = useState<BenchmarksPayload | null>(null);
  const [reviewsByPlace, setReviewsByPlace] = useState<Record<string, ReviewItem[]>>({});
  const [reviewsLoading, setReviewsLoading] = useState(true);
  const [testPreds, setTestPreds] = useState<TestPredictionRow[]>([]);
  const [testPredsLoading, setTestPredsLoading] = useState(false);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  // Optional FastAPI inference bridge status (local PyTorch or Render ONNX INT8)
  const [apiOnline, setApiOnline] = useState(false);
  const [apiWaking, setApiWaking] = useState(Boolean(API_BASE));
  const [readyModels, setReadyModels] = useState<string[]>([]);

  useEffect(() => {
    const root = document.documentElement;
    if (theme === 'dark') root.classList.add('dark');
    else root.classList.remove('dark');
    try {
      localStorage.setItem('absa-theme', theme);
    } catch {
      /* ignore */
    }
  }, [theme]);

  // Sync URL query params for shareable deep links
  useEffect(() => {
    const params = new URLSearchParams(window.location.search);
    params.set('tab', tab);
    if (selectedPlaceId) params.set('place', selectedPlaceId);
    const nextUrl = `${window.location.pathname}?${params.toString()}`;
    window.history.replaceState(null, '', nextUrl);
  }, [tab, selectedPlaceId]);

  // Stage 1: fast load places.json + benchmarks.json (<700 KB total)
  useEffect(() => {
    let active = true;
    async function loadCore() {
      try {
        const [pRes, bRes] = await Promise.all([
          fetch(`${BASE}data/places.json`),
          fetch(`${BASE}data/benchmarks.json`),
        ]);
        if (!pRes.ok || !bRes.ok) throw new Error('Gagal memuat JSON data utama.');
        const [pJson, bJson] = (await Promise.all([pRes.json(), bRes.json()])) as [
          Place[],
          BenchmarksPayload,
        ];
        if (!active) return;
        setPlaces(pJson);
        setBenchmarks(bJson);
        setSelectedPlaceId((prev) =>
          prev && pJson.some((p) => p.place_id === prev) ? prev : pJson[0]?.place_id ?? null
        );
      } catch (err) {
        if (active) setError(err instanceof Error ? err.message : 'Gagal memuat data.');
      } finally {
        if (active) setLoading(false);
      }
    }
    loadCore();

    // Stage 2: background stream reviews_by_place.json (5 MB)
    fetch(`${BASE}data/reviews_by_place.json`)
      .then((r) => (r.ok ? r.json() : {}))
      .then((rj) => {
        if (active) setReviewsByPlace(rj);
      })
      .finally(() => {
        if (active) setReviewsLoading(false);
      });

    // Probe optional FastAPI inference bridge (allows extra time for Render free-tier cold start)
    if (API_BASE) setApiWaking(true);
    fetch(`${API_BASE}/api/health`)
      .then((res) =>
        res.ok && (res.headers.get('content-type') || '').includes('application/json')
          ? res.json()
          : null
      )
      .then((health) => {
        if (active && health?.status === 'ok') {
          setApiOnline(true);
          return fetch(`${API_BASE}/api/models`)
            .then((r) =>
              r.ok && (r.headers.get('content-type') || '').includes('application/json')
                ? r.json()
                : []
            )
            .then((mods: Array<{ experiment_id: string }>) => {
              if (active && Array.isArray(mods)) {
                setReadyModels(mods.map((m) => m.experiment_id));
              }
            });
        }
        return undefined;
      })
      .catch(() => {
        if (active) setApiOnline(false);
      })
      .finally(() => {
        if (active) setApiWaking(false);
      });

    return () => {
      active = false;
    };
  }, []);

  // Stage 3: lazy-load test_predictions.json only when entering Benchmark & LoRA
  const testPredsRequestedRef = useRef(false);
  useEffect(() => {
    if (tab !== 'benchmark' || testPredsRequestedRef.current) return;
    testPredsRequestedRef.current = true;
    setTestPredsLoading(true);
    fetch(`${BASE}data/test_predictions.json`)
      .then((r) => (r.ok ? r.json() : []))
      .then((rows: TestPredictionRow[]) => setTestPreds(rows))
      .catch(() => {
        testPredsRequestedRef.current = false;
      })
      .finally(() => setTestPredsLoading(false));
  }, [tab]);

  const handleJumpToPlace = useCallback((placeId: string) => {
    setSelectedPlaceId(placeId);
    setTab('peta');
    window.scrollTo({ top: 0, behavior: 'smooth' });
  }, []);

  const handleCopyShareLink = async () => {
    try {
      await navigator.clipboard.writeText(window.location.href);
      setCopiedLink(true);
      setTimeout(() => setCopiedLink(false), 1800);
    } catch {
      /* ignore clipboard error */
    }
  };

  const handleRunLivePredict = async (
    reviewText: string,
    aspect: Aspect,
    modelIds: string[]
  ): Promise<PredictResult[]> => {
    const res = await fetch(`${API_BASE}/api/predict`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ review_text: reviewText, aspect, model_ids: modelIds }),
    });
    if (!res.ok) {
      throw new Error((await res.text()) || 'Endpoint /api/predict mengembalikan error.');
    }
    const payload = await res.json();
    return payload.results as PredictResult[];
  };

  return (
    <div className="min-h-screen bg-[var(--bg-canvas)] text-[var(--text-primary)]">
      {/* Sticky Modern Editorial Masthead */}
      <header className="sticky top-0 z-[500] border-b border-[var(--border-hairline)] bg-[var(--bg-canvas)]/90 backdrop-blur-md">
        <div className="mx-auto flex max-w-[1440px] flex-wrap items-center justify-between gap-4 px-5 py-3 lg:px-8">
          <div className="min-w-0">
            <h1 className="font-display text-[21px] leading-none font-bold tracking-[-0.04em] sm:text-[24px]">
              Sentimen Kuliner Malang Raya
            </h1>
            <p className="mt-1 text-[11.5px] text-[var(--text-muted)]">
              Riset ABSA 506 tempat makan · IndoBERTweet, LoRA &amp; perbandingan model
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2 sm:gap-3.5">
            <nav
              className="flex items-center gap-0.5 rounded-full border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-0.5"
              aria-label="Navigasi utama"
            >
              {[
                { id: 'peta', label: 'Peta', Icon: Map },
                { id: 'benchmark', label: 'Benchmark & LoRA', Icon: BarChart3 },
                { id: 'korpus', label: 'Korpus', Icon: Database },
              ].map(({ id, label, Icon }) => {
                const active = tab === id;
                return (
                  <button
                    key={id}
                    type="button"
                    onClick={() => setTab(id as NavTab)}
                    className={`inline-flex items-center gap-1.5 rounded-full px-3 py-1.5 text-[12.5px] font-medium transition ${
                      active
                        ? 'bg-[var(--accent-cobalt)] text-white shadow-sm'
                        : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]'
                    }`}
                  >
                    <Icon className="h-3.5 w-3.5" />
                    <span>{label}</span>
                  </button>
                );
              })}
            </nav>

            <div className="flex items-center gap-1.5">
              <span
                title={
                  apiOnline
                    ? 'FastAPI inferensi live aktif'
                    : apiWaking
                    ? 'Menghubungkan backend inferensi (cold start Render ~30–50 dtk)…'
                    : 'Mode statis CDN (Vercel / Cloudflare Workers)'
                }
                className="hidden items-center gap-1.5 rounded-full border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2.5 py-1.5 font-mono-tech text-[10px] text-[var(--text-secondary)] md:inline-flex"
              >
                <span
                  className={`h-1.5 w-1.5 rounded-full ${
                    apiOnline
                      ? 'bg-[var(--sent-positive)]'
                      : apiWaking
                      ? 'animate-pulse bg-[#C27803] dark:bg-[#FBBF24]'
                      : 'bg-[var(--text-muted)]'
                  }`}
                />
                {apiOnline ? 'API live' : apiWaking ? 'Bangun API…' : 'Statis'}
              </span>

              <button
                type="button"
                onClick={handleCopyShareLink}
                title="Salin tautan posisi & tab saat ini"
                className="inline-flex items-center gap-1 rounded-full border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2.5 py-1.5 text-[11.5px] font-medium text-[var(--text-secondary)] transition hover:border-[var(--text-primary)] hover:text-[var(--text-primary)]"
              >
                {copiedLink ? <Check className="h-3.5 w-3.5 text-[var(--sent-positive)]" /> : <Link2 className="h-3.5 w-3.5" />}
                <span className="hidden lg:inline">{copiedLink ? 'Tersalin' : 'Tautan'}</span>
              </button>

              <button
                type="button"
                onClick={() => setTheme((t) => (t === 'dark' ? 'light' : 'dark'))}
                aria-label="Ganti tema terang atau gelap"
                className="inline-flex items-center gap-1.5 rounded-full border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2.5 py-1.5 text-[11.5px] font-medium text-[var(--text-primary)] transition hover:border-[var(--text-primary)]"
              >
                {theme === 'dark' ? <Sun className="h-3.5 w-3.5" /> : <Moon className="h-3.5 w-3.5" />}
                <span className="hidden sm:inline">{theme === 'dark' ? 'Terang' : 'Gelap'}</span>
              </button>
            </div>
          </div>
        </div>
      </header>

      {/* Main Content */}
      <main className="mx-auto max-w-[1440px] px-5 py-6 lg:px-8">
        {loading && (
          <div className="space-y-4">
            <div className="shimmer h-20 rounded-xl" />
            <div className="grid grid-cols-1 gap-6 lg:grid-cols-[1.48fr_1fr]">
              <div className="shimmer h-[540px] rounded-xl" />
              <div className="shimmer h-[540px] rounded-xl" />
            </div>
          </div>
        )}
        {error && (
          <div className="rounded-xl border border-[var(--accent-vermilion)] bg-[var(--accent-vermilion-soft)] p-6 text-sm text-[var(--accent-vermilion)]">
            {error}
          </div>
        )}
        {!loading && !error && benchmarks && (
          <Suspense fallback={<div className="shimmer h-96 rounded-xl" />}>
            {tab === 'peta' && (
              <PetaView
                places={places}
                reviewsByPlace={reviewsByPlace}
                reviewsLoading={reviewsLoading}
                selectedPlaceId={selectedPlaceId}
                onSelectPlace={setSelectedPlaceId}
                theme={theme}
                apiOnline={apiOnline}
                apiWaking={apiWaking}
                readyModels={readyModels}
                onRunLivePredict={handleRunLivePredict}
              />
            )}
            {tab === 'benchmark' && (
              <BenchmarkView
                data={benchmarks}
                testPreds={testPreds}
                testPredsLoading={testPredsLoading}
                onJumpToPlace={handleJumpToPlace}
                theme={theme}
              />
            )}
            {tab === 'korpus' && (
              <KorpusView
                data={benchmarks}
                onJumpToPlace={handleJumpToPlace}
                theme={theme}
              />
            )}
          </Suspense>
        )}
      </main>

      {/* Footer */}
      <footer className="mt-10 border-t border-[var(--border-hairline)] bg-[var(--bg-surface)]">
        <div className="mx-auto flex max-w-[1440px] flex-wrap items-center justify-between gap-2 px-5 py-4 text-[11.5px] text-[var(--text-muted)] lg:px-8">
          <span>Sentimen Kuliner Malang Raya · Penelitian Aspect-Based Sentiment Analysis (5 aspek, 4 kelas)</span>
          <span className="font-mono-tech">Vercel / Cloudflare Pages Ready · Peta: OpenStreetMap</span>
        </div>
      </footer>
    </div>
  );
}
