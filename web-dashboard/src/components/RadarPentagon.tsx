import { ASPECT_NAME, ASPECTS } from '../constants';
import type { Aspect, ThemeMode } from '../types';

interface RadarPentagonProps {
  scores: Record<Aspect, number | null>;
  counts: Record<Aspect, number>;
  theme: ThemeMode;
  size?: number;
  highlightedAspect?: Aspect | null;
  onHoverAspect?: (aspect: Aspect | null) => void;
}

export function RadarPentagon({
  scores,
  counts,
  theme,
  size = 198,
  highlightedAspect = null,
  onHoverAspect,
}: RadarPentagonProps) {
  const cx = size / 2;
  const cy = size / 2 + 4;
  const maxR = size * 0.27;
  const padX = 32;
  const levels = [0.25, 0.5, 0.75, 1.0];

  const isDark = theme === 'dark';
  const strokeGrid = isDark ? '#263044' : '#DFE2E6';
  const accent = isDark ? '#5E8BFF' : '#264E98';
  const vermilion = isDark ? '#F05D48' : '#D63E2A';
  const fillAccent = isDark ? 'rgba(94, 139, 255, 0.24)' : 'rgba(38, 78, 152, 0.16)';
  const labelColor = isDark ? '#B4BED0' : '#434B59';
  const valColor = isDark ? '#F1F4F9' : '#111317';

  const getPoint = (idx: number, ratio: number) => {
    const angle = -Math.PI / 2 + (idx * 2 * Math.PI) / ASPECTS.length;
    return {
      x: cx + Math.cos(angle) * maxR * ratio,
      y: cy + Math.sin(angle) * maxR * ratio,
    };
  };

  const dataPoints = ASPECTS.map((asp, idx) => {
    const raw = scores[asp];
    const hasData = raw != null && counts[asp] > 0;
    const ratio = hasData ? Math.max(0.08, Math.min(1, raw / 100)) : 0.06;
    return { asp, hasData, raw, ...getPoint(idx, ratio) };
  });

  const polygonStr = dataPoints.map((p) => `${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(' ');

  return (
    <svg
      width={size + 20}
      height={size}
      viewBox={`${-padX} 0 ${size + padX * 2} ${size}`}
      role="img"
      aria-label="Grafik radar 5 aspek sentimen kuliner"
      className="shrink-0 select-none overflow-visible"
    >
      {/* Concentric pentagon grid */}
      {levels.map((lvl) => {
        const pts = ASPECTS.map((_, i) => {
          const p = getPoint(i, lvl);
          return `${p.x.toFixed(1)},${p.y.toFixed(1)}`;
        }).join(' ');
        return (
          <polygon
            key={lvl}
            points={pts}
            fill="none"
            stroke={strokeGrid}
            strokeWidth={lvl === 1 ? 1.15 : 0.75}
            strokeDasharray={lvl === 0.5 ? '2 2' : undefined}
          />
        );
      })}

      {/* Radial axis spokes */}
      {ASPECTS.map((asp, i) => {
        const outer = getPoint(i, 1);
        const isHi = highlightedAspect === asp;
        return (
          <line
            key={asp}
            x1={cx}
            y1={cy}
            x2={outer.x}
            y2={outer.y}
            stroke={isHi ? vermilion : strokeGrid}
            strokeWidth={isHi ? 1.5 : 0.75}
          />
        );
      })}

      {/* Data polygon */}
      <polygon
        points={polygonStr}
        fill={fillAccent}
        stroke={accent}
        strokeWidth={1.9}
        strokeLinejoin="round"
        style={{ transition: 'all 220ms ease' }}
      />

      {/* Vertex dots */}
      {dataPoints.map((p) => {
        const isHi = highlightedAspect === p.asp;
        return (
          <g
            key={p.asp}
            className="cursor-pointer"
            onMouseEnter={() => onHoverAspect?.(p.asp)}
            onMouseLeave={() => onHoverAspect?.(null)}
          >
            {isHi && (
              <circle cx={p.x} cy={p.y} r={8.5} fill={`${vermilion}28`} />
            )}
            <circle
              cx={p.x}
              cy={p.y}
              r={isHi ? 4.8 : p.hasData ? 3.4 : 2.3}
              fill={isHi ? vermilion : p.hasData ? accent : 'transparent'}
              stroke={isHi ? vermilion : accent}
              strokeWidth={p.hasData ? 1.3 : 1.1}
              strokeDasharray={p.hasData ? undefined : '1.5 1.5'}
            />
          </g>
        );
      })}

      {/* Aspect labels & score */}
      {ASPECTS.map((asp, i) => {
        const lp = getPoint(i, 1.24);
        const score = scores[asp];
        const isHi = highlightedAspect === asp;
        const txtAnchor = i === 0 ? 'middle' : i <= 2 ? 'start' : 'end';
        const dx = i === 0 ? 0 : i <= 2 ? 4 : -4;
        return (
          <g
            key={`lbl-${asp}`}
            className="cursor-pointer"
            onMouseEnter={() => onHoverAspect?.(asp)}
            onMouseLeave={() => onHoverAspect?.(null)}
          >
            <text
              x={lp.x + dx}
              y={lp.y - 2}
              textAnchor={txtAnchor}
              fontSize={9.8}
              fontWeight={isHi ? 700 : 500}
              fill={isHi ? vermilion : labelColor}
              fontFamily="Plus Jakarta Sans, sans-serif"
            >
              {ASPECT_NAME[asp]}
            </text>
            <text
              x={lp.x + dx}
              y={lp.y + 10}
              textAnchor={txtAnchor}
              fontSize={9.8}
              fontWeight={600}
              fill={isHi ? vermilion : score != null ? valColor : labelColor}
              fontFamily="JetBrains Mono, monospace"
            >
              {score != null ? Math.round(score) : '—'}
            </text>
          </g>
        );
      })}
    </svg>
  );
}
