import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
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
import {
  caught,
  falseAlarms,
  injectKinds,
  kindDetectors,
  seasonalBase,
  type DetectorTrace,
} from '../_shared/series-anomalies'

/** Ten days of hourly readings: level 10, a daily cycle of amplitude 3 peaking at hour 18, white noise of SD 0.4. */
const N = 240
const PERIOD = 24
const SIGMA = 0.4
const SEED = 36
const Y_BOX: [number, number] = [4, 20]
/** Each panel is about 170 px high at the page width (720 px), and 170 px high on a 340 px narrow screen. */
const WIDE = 720 / 170
const NARROW = 340 / 170

type Kind = 'point' | 'contextual'
type Curve = Parameters<typeof lines>[0][number]
type Label = { x: number; y: number; text: string }

/**
 * Point, contextual and collective anomalies injected into a seasonal series, and three detectors that each see one
 * kind: the value against the range of the whole series, the deviation from the expected daily pattern, and the
 * running median of that deviation over a window.
 */
export function AnomalyKinds() {
  const t = useTokens()
  const { values, set } = useParams({
    point: true as boolean,
    contextual: true as boolean,
    collective: true as boolean,
    pointT: 66,
    pointY: 17.5,
    contextT: 104,
    contextY: 12.9,
    start: 168,
    offset: 1,
    w: 25,
  })
  const { point, contextual, collective, pointT, pointY, contextT, contextY, start, offset } = values
  const w = Math.max(3, Math.round(values.w) | 1)
  const base = useMemo(() => seasonalBase(SEED, { n: N, period: PERIOD, amplitude: 3, noise: SIGMA, phi: 0 }), [])
  const times = useMemo(() => base.y.map((_, i) => i), [base])
  const r = useMemo(() => {
    const inj = injectKinds(base.y, {
      point: point ? { t: pointT, value: pointY } : undefined,
      contextual: contextual ? { t: contextT, value: contextY } : undefined,
      collective: collective ? { start, length: PERIOD, offset: offset * SIGMA } : undefined,
    })
    const d = kindDetectors(inj.y, base.expected, SIGMA, w)
    const span = inj.spans.collective
    const run = inj.y.map((v, i) => (span && i >= span[0] && i < span[1] ? v : NaN))
    const labels: Label[] = [
      ...(point ? [{ x: pointT, y: pointY, text: 'point' }] : []),
      ...(contextual ? [{ x: contextT, y: contextY, text: 'contextual' }] : []),
      ...(span ? [{ x: span[0] + PERIOD / 2, y: Math.max(...inj.y.slice(span[0], span[1])), text: 'collective' }] : []),
    ]
    return { ...inj, d, run, labels }
  }, [base, point, contextual, collective, pointT, pointY, contextT, contextY, start, offset, w])

  /** One detector's panel: its curves, its limits as dashed lines, its flags as ink diamonds and optional labels. */
  const panel = useCallback(
    (
      fig: Figure,
      trace: DetectorTrace,
      title: string,
      label: string,
      curves: Curve[],
      labels: Label[] = [],
      box?: [number, number],
    ) =>
      cartesian(
        [
          lines([
            ...curves,
            {
              name: 'limits',
              x: [0, N - 1, NaN, 0, N - 1],
              y: [trace.lower, trace.lower, NaN, trace.upper, trace.upper],
              colour: t.tab1,
              dash: 'dashed',
              width: 1.5,
            },
          ]),
          points(
            [
              {
                name: 'flagged',
                x: trace.flagged,
                y: trace.flagged.map((i) => trace.stat[i] ?? NaN),
                colour: t.fg,
                symbol: 'diamond',
                size: 9,
              },
              {
                x: labels.map((l) => l.x),
                y: labels.map((l) => l.y + 0.5),
                symbol: 'none',
                labels: labels.map((l) => l.text),
                labelPosition: 'top' as const,
              },
            ].filter((p) => p.x.length > 0),
          ),
        ],
        { figure: fig, title, x: { label: 'hour', limits: [0, N - 1] }, y: { label, ...(box ? { limits: box } : {}) } },
      ),
    [t],
  )

  const buildSeries = useCallback(
    (fig: Figure) =>
      panel(
        fig,
        r.d.global,
        'the value against the range of the whole series',
        'reading y',
        [
          { name: 'expected pattern', x: times, y: base.expected, colour: t.muted, width: 1, dash: 'dotted' },
          { name: 'series', x: times, y: r.y, colour: t.tab0, width: 1.25 },
          ...(r.spans.collective ? [{ name: 'collective run', x: times, y: r.run, colour: t.tab3, width: 2.5 }] : []),
        ],
        r.labels,
        Y_BOX,
      ),
    [panel, r, base, times, t],
  )
  const buildResidual = useCallback(
    (fig: Figure) =>
      panel(fig, r.d.residual, 'the deviation from the expected pattern', 'y − expected', [
        { name: 'deviation', x: times, y: r.d.residual.stat, colour: t.tab0, width: 1.25 },
      ]),
    [panel, r, times, t],
  )
  const buildWindow = useCallback(
    (fig: Figure) =>
      panel(fig, r.d.window, `the running median of the deviation over ${w} hours`, 'median', [
        { name: 'running median', x: times, y: r.d.window.stat, colour: t.tab2, width: 1.5 },
      ]),
    [panel, r, times, w, t],
  )

  const handles: [number, number][] = []
  const handleKinds: Kind[] = []
  if (point) {
    handles.push([pointT, pointY])
    handleKinds.push('point')
  }
  if (contextual) {
    handles.push([contextT, contextY])
    handleKinds.push('contextual')
  }

  const describe = (trace: DetectorTrace) => {
    const hits = caught(trace, r.spans)
    const fa = falseAlarms(trace, r.spans)
    return `${hits.length > 0 ? hits.join(', ') : 'none'}${fa > 0 ? ` (+${fa} other flags)` : ''}`
  }

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Three kinds of anomaly, three detectors"
      caption={`Ten days of hourly readings with a daily cycle (dotted: the expected pattern) and noise of standard deviation $\\sigma = ${SIGMA}$. Drag the point anomaly and the contextual anomaly anywhere on the top panel; the collective anomaly raises ${PERIOD} consecutive readings by a multiple of $\\sigma$. Top: the value against the mean $\\pm$ 3 standard deviations of the whole series finds only values extreme for the whole series. Middle: the deviation from the expected pattern against $\\pm 3\\sigma$ also finds values wrong for their hour. Bottom: the running median of the deviation over a centred window of $w$ hours, against $\\pm 3\\sigma\\sqrt{\\pi/(2w)}$, ignores single values and finds a run of small deviations that no pointwise test sees. Orange dashed lines are the limits and ink diamonds are flags.`}
      controls={
        <>
          <Toggle label="point anomaly" value={point} onChange={(v) => set({ point: v })} />
          <Toggle label="contextual anomaly" value={contextual} onChange={(v) => set({ contextual: v })} />
          <Toggle label="collective anomaly" value={collective} onChange={(v) => set({ collective: v })} />
          <NumberField
            label="collective shift (multiples of σ)"
            value={offset}
            onChange={(v) => set({ offset: v })}
            min={0}
            max={4}
            step={0.1}
            ladder={[0.5, 1, 2]}
          />
          <NumberField
            label="collective start (hour)"
            value={start}
            onChange={(v) => set({ start: Math.round(v) })}
            min={0}
            max={N - PERIOD}
            integer
          />
          <NumberField
            label="median window w (hours, odd)"
            value={w}
            onChange={(v) => set({ w: Math.max(3, Math.round(v) | 1) })}
            min={3}
            max={73}
            step={2}
            integer
            ladder={[9, 25, 49]}
          />
        </>
      }
      readouts={[
        { label: 'range of the series finds', value: describe(r.d.global) },
        { label: 'deviation from the pattern finds', value: describe(r.d.residual) },
        { label: 'running median finds', value: describe(r.d.window) },
        { label: 'median limit 3σ·√(π/2w)', value: formatNumber(r.d.window.upper) },
      ]}
    >
      <div className="flex flex-col gap-2">
        <ResponsiveChart
          aspect={WIDE}
          narrowAspect={NARROW}
          build={buildSeries}
          overlay={
            handles.length > 0 ? (
              <DraggablePoints
                points={handles}
                onChange={(ps) => {
                  const patch: { pointT?: number; pointY?: number; contextT?: number; contextY?: number } = {}
                  ps.forEach(([x, y], i) => {
                    const at = Math.max(0, Math.min(N - 1, Math.round(x)))
                    if (handleKinds[i] === 'point') Object.assign(patch, { pointT: at, pointY: y })
                    if (handleKinds[i] === 'contextual') Object.assign(patch, { contextT: at, contextY: y })
                  })
                  set(patch)
                }}
                constrain={inBox([0, N - 1], [Y_BOX[0] + 0.5, Y_BOX[1] - 0.5])}
                colour={t.tab3}
                labels={handleKinds.map((k) => `${k} anomaly`)}
              />
            ) : undefined
          }
        />
        <ResponsiveChart aspect={WIDE} narrowAspect={NARROW} build={buildResidual} />
        <ResponsiveChart aspect={WIDE} narrowAspect={NARROW} build={buildWindow} />
      </div>
    </FigureFrame>
  )
}
