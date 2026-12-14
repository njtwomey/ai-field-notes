import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  alongAxis,
  chain,
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  ResponsiveChart,
  Toggle,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { summarise, zCeiling } from '../_shared/statistical-outliers'

/** The ten clean measurements of the worked example. */
const CLEAN = [9.8, 10.1, 10.0, 9.9, 10.2, 10.0, 9.7, 10.3, 10.1, 9.9]
const X_RANGE: [number, number] = [8, 24]
/** Vertical lanes: the data, the classical interval above, the robust interval below. */
const LANE = { data: 0, classical: 1, robust: -1 }

/**
 * The worked example's twelve measurements with both outliers draggable: the classical interval mean ± t·s stretches
 * toward them, the robust interval median ± t·1.4826·MAD stays on the bulk.
 */
export function MaskingStrip() {
  const t = useTokens()
  const { values, set } = useParams({ a: 14, b: 15, threshold: 3, second: true as boolean })
  const { a, b, threshold, second } = values
  const fit = useMemo(() => {
    const suspects = second ? [a, b] : [b]
    const sample = [...CLEAN, ...suspects]
    const s = summarise(sample)
    const classical: [number, number] = [s.mean - threshold * s.sd, s.mean + threshold * s.sd]
    const robust: [number, number] = [s.median - threshold * s.robustScale, s.median + threshold * s.robustScale]
    const flaggedBy = ([lo, hi]: [number, number]) => sample.filter((v) => v < lo || v > hi)
    return { suspects, sample, s, classical, robust, flaggedC: flaggedBy(classical), flaggedR: flaggedBy(robust) }
  }, [a, b, second, threshold])
  const { suspects, s } = fit
  const n = fit.sample.length
  const z = (v: number) => (v - s.mean) / s.sd
  const r = (v: number) => (v - s.median) / s.robustScale

  const build = useCallback(
    (fig: Figure) => {
      const interval = (lo: number, hi: number, y: number) => [
        { x: [lo, hi], y: [y, y] },
        { x: [lo, lo], y: [y - 0.12, y + 0.12] },
        { x: [hi, hi], y: [y - 0.12, y + 0.12] },
      ]
      const { classical, robust, flaggedC, flaggedR } = fit
      return cartesian(
        [
          lines([
            ...interval(...classical, LANE.classical).map((c, i) => ({
              ...c,
              name: i === 0 ? 'mean ± t·s' : undefined,
              colour: t.tab1,
              width: 2.5,
            })),
            ...interval(...robust, LANE.robust).map((c, i) => ({
              ...c,
              name: i === 0 ? 'median ± t·1.4826·MAD' : undefined,
              colour: t.tab0,
              width: 2.5,
            })),
          ]),
          points(
            [
              { name: 'clean', x: CLEAN, y: CLEAN.map(() => LANE.data), colour: t.muted, size: 7 },
              { name: 'mean', x: [fit.s.mean], y: [LANE.classical], colour: t.tab1, size: 10, symbol: 'diamond' },
              { name: 'median', x: [fit.s.median], y: [LANE.robust], colour: t.tab0, size: 10, symbol: 'diamond' },
              {
                name: 'flagged by the z-score',
                x: flaggedC,
                y: flaggedC.map(() => LANE.classical),
                colour: t.fg,
                size: 9,
                symbol: 'diamond',
              },
              {
                name: 'flagged by the robust z-score',
                x: flaggedR,
                y: flaggedR.map(() => LANE.robust),
                colour: t.fg,
                size: 9,
                symbol: 'diamond',
              },
              {
                x: [X_RANGE[0] + 0.2, X_RANGE[0] + 0.2, X_RANGE[0] + 0.2],
                y: [LANE.classical + 0.35, LANE.data + 0.35, LANE.robust + 0.35],
                symbol: 'none',
                labels: ['classical: mean ± t·s', 'data (drag the amber points)', 'robust: median ± t·1.4826·MAD'],
                labelPosition: 'right' as const,
              },
            ].filter((p) => p.x.length > 0),
          ),
        ],
        {
          figure: fig,
          x: { label: 'measurement', limits: X_RANGE },
          y: { limits: [-1.7, 1.7], show: false, splitLine: false },
        },
      )
    },
    [t, fit],
  )

  const handles = second
    ? ([
        [a, LANE.data],
        [b, LANE.data],
      ] as [number, number][])
    : ([[b, LANE.data]] as [number, number][])

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Outliers stretch the mean and SD, not the median and MAD"
      caption={`Ten clean measurements near 10 (grey) and ${second ? 'two outliers' : 'one outlier'} (amber). Upper lane: the classical interval (orange), the mean $\\pm\\, t s$; lower lane: the robust interval (blue), the median $\\pm\\, 1.4826\\, t \\cdot \\mathrm{MAD}$. Ink diamonds mark the values each rule flags. Drag the outliers to the right: the mean follows them, $s$ grows with them, and their z-scores stall below the ceiling $(n - 1)/\\sqrt{n}$ = ${formatNumber(zCeiling(n))}, while the robust interval does not move.`}
      controls={
        <>
          <NumberField
            label="threshold t"
            value={threshold}
            onChange={(v) => set({ threshold: v })}
            min={1}
            max={8}
            step={0.1}
            ladder={[2.5, 3, 3.5]}
          />
          <Toggle label="second outlier" value={second} onChange={(v) => set({ second: v })} />
        </>
      }
      readouts={[
        { label: 'mean, s', value: `${formatNumber(s.mean)}, ${formatNumber(s.sd)}` },
        { label: 'z-scores of the outliers', value: suspects.map((v) => formatNumber(z(v))).join(', ') },
        { label: 'median, 1.4826·MAD', value: `${formatNumber(s.median)}, ${formatNumber(s.robustScale)}` },
        { label: 'robust z-scores of the outliers', value: suspects.map((v) => formatNumber(r(v))).join(', ') },
        { label: 'z-score ceiling (n − 1)/√n', value: formatNumber(zCeiling(n)) },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 260}
        build={build}
        overlay={
          <DraggablePoints
            points={handles}
            onChange={(ps) => {
              if (second) set({ a: ps[0]?.[0] ?? a, b: ps[1]?.[0] ?? b })
              else set({ b: ps[0]?.[0] ?? b })
            }}
            constrain={chain(alongAxis('y', LANE.data), inBox([10.5, 23.5], [-1, 1]))}
            colour={t.tab3}
            labels={second ? ['first outlier', 'second outlier'] : ['outlier']}
          />
        }
      />
    </FigureFrame>
  )
}
