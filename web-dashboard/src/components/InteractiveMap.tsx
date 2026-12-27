import { useCallback, useEffect, useRef, useState } from 'react';
import L from 'leaflet';
import { getSentimentHex, LABELS, SENTIMENT_NAME } from '../constants';
import type { Place, Sentiment, ThemeMode } from '../types';

export type BasemapStyle = 'minimal' | 'osm';

interface InteractiveMapProps {
  places: Place[];
  totalCount: number;
  selectedId: string | null;
  onSelect: (placeId: string) => void;
  theme: ThemeMode;
  basemap: BasemapStyle;
}

interface ClusterBucket {
  key: string;
  items: Place[];
  lat: number;
  lon: number;
  dominant: Sentiment;
  avgScore: number;
}

function getTileConfig() {
  return {
    url: 'https://tile.openstreetmap.org/{z}/{x}/{y}.png',
    attribution: '&copy; OpenStreetMap contributors',
  };
}

function computeDominant(items: Place[]): Sentiment {
  const tally: Record<Sentiment, number> = { positive: 0, neutral: 0, negative: 0, others: 0 };
  items.forEach((p) => {
    tally[p.dominant_sentiment] += p.review_count;
  });
  return LABELS.reduce((best, cur) => (tally[cur] > tally[best] ? cur : best), 'positive');
}

export function InteractiveMap({
  places,
  totalCount,
  selectedId,
  onSelect,
  theme,
  basemap,
}: InteractiveMapProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const mapRef = useRef<L.Map | null>(null);
  const tileRef = useRef<L.TileLayer | null>(null);
  const markersLayerRef = useRef<L.LayerGroup | null>(null);
  const highlightLayerRef = useRef<L.LayerGroup | null>(null);
  const lastCenteredIdRef = useRef<string | null>(null);
  const [zoomRev, setZoomRev] = useState(0);

  // Initialize Leaflet map once
  useEffect(() => {
    if (!containerRef.current || mapRef.current) return;
    const map = L.map(containerRef.current, {
      center: [-7.962, 112.628],
      zoom: 12,
      zoomControl: false,
      preferCanvas: true,
    });
    L.control.zoom({ position: 'topright' }).addTo(map);
    const tileCfg = getTileConfig();
    tileRef.current = L.tileLayer(tileCfg.url, {
      attribution: tileCfg.attribution,
      maxZoom: 19,
    }).addTo(map);
    markersLayerRef.current = L.layerGroup().addTo(map);
    highlightLayerRef.current = L.layerGroup().addTo(map);

    map.on('zoomend moveend', () => {
      setZoomRev((n) => n + 1);
    });

    mapRef.current = map;
    return () => {
      map.remove();
      mapRef.current = null;
    };
  }, []);

  // Keep tiles behind markers when theme or basemap toggles
  useEffect(() => {
    tileRef.current?.bringToBack();
  }, [theme, basemap]);

  const drawSingleMarker = useCallback(
    (layer: L.LayerGroup, p: Place, isSelected: boolean, borderCol: string) => {
      const color = getSentimentHex(p.dominant_sentiment, theme);
      const radius = Math.min(11, Math.max(4.8, 3.8 + Math.sqrt(p.review_count) * 1.1));
      const marker = L.circleMarker([p.lat, p.lon], {
        radius: isSelected ? radius + 2.6 : radius,
        fillColor: color,
        fillOpacity: isSelected ? 1 : 0.84,
        color: isSelected ? (theme === 'dark' ? '#F05D48' : '#111317') : borderCol,
        weight: isSelected ? 2.5 : 1.4,
      });
      const safeName = p.place_name.replace(/</g, '&lt;').replace(/>/g, '&gt;');
      marker.bindTooltip(
        `<div style="line-height:1.38;">
          <div style="font-weight:700;font-size:12.5px;">${safeName}</div>
          <div style="font-size:10.5px;opacity:0.82;font-family:'JetBrains Mono',monospace;">
            Skor ${p.composite_score}/100 · ${p.review_count} ulasan · ${SENTIMENT_NAME[p.dominant_sentiment]}
          </div>
        </div>`,
        { direction: 'top', offset: [0, -6], opacity: 1 }
      );
      marker.on('click', () => onSelect(p.place_id));
      marker.addTo(layer);
    },
    [theme, onSelect]
  );

  // Render zoom-aware spatial grid clusters or individual markers
  useEffect(() => {
    const map = mapRef.current;
    const layer = markersLayerRef.current;
    if (!map || !layer) return;
    layer.clearLayers();

    const zoom = map.getZoom();
    const borderCol = theme === 'dark' ? '#0B0E14' : '#FFFFFF';
    const shouldCluster = zoom <= 13 && places.length > 35;

    if (!shouldCluster) {
      places.forEach((p) => drawSingleMarker(layer, p, p.place_id === selectedId, borderCol));
      return;
    }

    const cellPx = zoom <= 10 ? 64 : zoom === 11 ? 56 : zoom === 12 ? 48 : 42;
    const buckets = new Map<string, Place[]>();

    places.forEach((p) => {
      // Keep the actively selected venue unclustered so its pin is always visible
      if (p.place_id === selectedId) {
        drawSingleMarker(layer, p, true, borderCol);
        return;
      }
      const pt = map.latLngToLayerPoint([p.lat, p.lon]);
      const key = `${Math.floor(pt.x / cellPx)}:${Math.floor(pt.y / cellPx)}`;
      const arr = buckets.get(key);
      if (arr) {
        arr.push(p);
      } else {
        buckets.set(key, [p]);
      }
    });

    const clusterList: ClusterBucket[] = [];
    buckets.forEach((items, key) => {
      if (items.length === 1) {
        drawSingleMarker(layer, items[0], false, borderCol);
        return;
      }
      const avgLat = items.reduce((s, x) => s + x.lat, 0) / items.length;
      const avgLon = items.reduce((s, x) => s + x.lon, 0) / items.length;
      const avgScore = Math.round(items.reduce((s, x) => s + x.composite_score, 0) / items.length);
      clusterList.push({
        key,
        items,
        lat: avgLat,
        lon: avgLon,
        dominant: computeDominant(items),
        avgScore,
      });
    });

    const cobaltBg = theme === 'dark' ? '#3B6EF5' : '#264E98';
    clusterList.forEach((c) => {
      const count = c.items.length;
      const diam = count >= 50 ? 44 : count >= 20 ? 38 : count >= 8 ? 33 : 28;
      const fontSize = count >= 50 ? 13 : count >= 20 ? 12 : 11;
      const ringCol = theme === 'dark' ? 'rgba(94,139,255,0.28)' : 'rgba(38,78,152,0.22)';
      const bg =
        c.dominant === 'negative'
          ? getSentimentHex('negative', theme)
          : c.dominant === 'others'
          ? getSentimentHex('others', theme)
          : cobaltBg;

      const icon = L.divIcon({
        className: '',
        html: `<div class="cluster-badge" style="width:${diam}px;height:${diam}px;font-size:${fontSize}px;background:${bg};border:2.5px solid ${borderCol};box-shadow:0 0 0 4px ${ringCol}, 0 6px 14px rgba(0,0,0,0.22);">${count}</div>`,
        iconSize: [diam, diam],
        iconAnchor: [diam / 2, diam / 2],
      });

      const cm = L.marker([c.lat, c.lon], { icon });
      const totalRevs = c.items.reduce((s, x) => s + x.review_count, 0);
      cm.bindTooltip(
        `<div style="line-height:1.35;">
          <div style="font-weight:700;font-size:12px;">Cluster ${count} tempat makan</div>
          <div style="font-size:10.5px;opacity:0.82;font-family:'JetBrains Mono',monospace;">
            ${totalRevs} ulasan · rata-rata skor ${c.avgScore}/100
          </div>
          <div style="font-size:10px;opacity:0.65;margin-top:2px;">Klik untuk zoom masuk</div>
        </div>`,
        { direction: 'top', offset: [0, -diam / 2], opacity: 1 }
      );
      cm.on('click', () => {
        const bounds = L.latLngBounds(c.items.map((x) => [x.lat, x.lon] as [number, number]));
        map.fitBounds(bounds.pad(0.28), { maxZoom: 15, duration: 0.45 });
      });
      cm.addTo(layer);
    });
  }, [places, selectedId, theme, zoomRev, drawSingleMarker]);

  // Render pulsing focus marker & pan when selected venue changes
  useEffect(() => {
    const map = mapRef.current;
    const hl = highlightLayerRef.current;
    if (!map || !hl) return;
    hl.clearLayers();
    if (!selectedId) return;

    const target = places.find((p) => p.place_id === selectedId);
    if (!target) return;

    const ringColor = theme === 'dark' ? '#F05D48' : '#D63E2A';
    const pulseIcon = L.divIcon({
      className: '',
      html: `<div style="position:relative;width:32px;height:32px;display:flex;align-items:center;justify-content:center;">
        <span class="pulse-marker" style="position:absolute;inset:0;border-radius:9999px;border:2px solid ${ringColor};background:${ringColor}28;"></span>
      </div>`,
      iconSize: [32, 32],
      iconAnchor: [16, 16],
    });
    L.marker([target.lat, target.lon], { icon: pulseIcon, interactive: false }).addTo(hl);

    if (lastCenteredIdRef.current !== selectedId) {
      lastCenteredIdRef.current = selectedId;
      const curZoom = map.getZoom();
      map.flyTo([target.lat, target.lon], Math.max(curZoom, 13.5), { duration: 0.45 });
    }
  }, [selectedId, places, theme]);

  const mapFilterClass =
    basemap === 'minimal'
      ? theme === 'dark'
        ? 'map-minimal-dark'
        : 'map-minimal-light'
      : theme === 'dark'
      ? 'map-osm-dark'
      : '';

  return (
    <div
      className={`research-card relative h-full w-full overflow-hidden !rounded-xl ${mapFilterClass}`}
    >
      <div ref={containerRef} className="h-full w-full" />

      {/* Top-left floating frosted HUD counter */}
      <div className="research-hud pointer-events-none absolute top-3 left-3 z-[400] flex items-center gap-2 rounded-full px-3.5 py-1.5">
        <span className="h-2 w-2 rounded-full bg-[var(--accent-cobalt)]" />
        <span className="font-mono-tech text-[11px] font-semibold text-[var(--text-primary)]">
          {places.length} / {totalCount} lokasi
        </span>
        <span className="hidden text-[11px] text-[var(--text-muted)] sm:inline">
          · Zoom untuk pecah cluster
        </span>
      </div>

      {/* Bottom-left compact sentiment legend */}
      <div className="research-hud pointer-events-none absolute bottom-3 left-3 z-[400] flex flex-wrap items-center gap-x-3 gap-y-1 rounded-full px-3 py-1.5">
        {LABELS.map((lbl) => (
          <span key={lbl} className="flex items-center gap-1.5 text-[11px] font-medium text-[var(--text-secondary)]">
            <span
              className="h-2 w-2 rounded-full"
              style={{ backgroundColor: getSentimentHex(lbl, theme) }}
            />
            {SENTIMENT_NAME[lbl]}
          </span>
        ))}
      </div>
    </div>
  );
}
