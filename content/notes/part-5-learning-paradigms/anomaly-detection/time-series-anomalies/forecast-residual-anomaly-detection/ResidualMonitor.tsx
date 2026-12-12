import { useCallback, useMemo } from 'react'
import { band, cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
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
import { fitSeasonalModel, forecastResidualDetector, injectKinds, seasonalBase } from '../_shared/series-anomalies'

/** Fourteen days of hourly readings; the model is fitted to the first seven and monitors the last seven. */
const N = 336
const PERIOD = 24
const TRAIN = 168
const SEED = 26
const FROM = 120
const Y_BOX: [number, number] = [4, 20]
const WIDE = 720 / 200
const NARROW = 340 / 200

type Kind = 'spike' | 'contextual'

/**
 * A Holt-Winters model fitted to a week of clean hourly data monitors the next week: each value is compared with its
 * one-step forecast, and |z| = |y − forecast| / σ̂ above τ raises an alarm. The anomalies are a spike, a value normal
 * for another hour (contextual) and a level shift; with "protect the state" each flagged value is replaced by its
 * forecast before the model updates.
 */
export function ResidualMonitor() {
  const t = useTokens()
  const { values, set } = useParams({
    spike: true as boolean,
    contextual: true as boolean,
    shift: true as boolean,
    protect: false as boolean,
    spikeT: 193,
    spikeY: 15.5,
    contextT: 231,
    contextY: 12,
    shiftT: 280,
    shiftSize: 1.5,
    tau: 3,
  })
  const { spike, contextual, shift, protect, spikeT, spikeY, contextT, contextY, shiftT, shiftSize, tau } = values
  const base = useMemo(() => seasonalBase(SEED, { n: N, period: PERIOD, amplitude: 3, noise: 0.4, phi: 0.5 }), [])
  const fit = useMemo(() => fitSeasonalModel(base.y, TRAIN, PERIOD), [base])
  const sigma = Math.sqrt(fit.sigma2)
  const times = useMemo(() => base.y.map((_, i) => i), [base])

  const r = useMemo(() => {
    const inj = injectKinds(base.y, {
      point: spike ? { t: spikeT, value: spikeY } : undefined,
      contextual: contextual ? { t: contextT, value: contextY } : undefined,
    })
    const y = inj.y.map((v, i) => (shift && i >= shiftT ? v + shiftSize : v))
    const det = forecastResidualDetector(y, fit.spec, fit.params, { start: TRAIN, tau, sigma, protect })
    const at = det.flagged.filter(
      (i) => (spike && i === spikeT) || (contextual && i === contextT) || (shift && i === shiftT),
    )
    const afterShift = shift ? det.flagged.filter((i) => i > shiftT).length : 0
    const others = det.flagged.length - at.length - afterShift
    return { y, det, at: at.length, afterShift, others }
  }, [base, fit, sigma, spike, spikeT, spikeY, contextual, contextT, contextY, shift, shiftT, shiftSize, tau, protect])

  const buildSeries = useCallback(
    (fig: Figure) => {
      const f = r.det.forecast
      const labels = [
        ...(spike ? [{ x: spikeT, y: spikeY + 0.6, text: 'spike' }] : []),
        ...(contextual ? [{ x: contextT, y: contextY + 0.6, text: 'contextual' }] : []),
        ...(shift ? [{ x: shiftT, y: Y_BOX[1] - 1.5, text: 'level shift' }] : []),
      ]
      return cartesian(
        [
          band([
            {
              name: 'forecast ± τσ̂',
              x: times,
              lower: f.map((v) => v - tau * sigma),
              upper: f.map((v) => v + tau * sigma),
              colour: t.tab1,
              opacity: 0.2,
            },
          ]),
          lines([
            { name: 'series', x: times, y: r.y, colour: t.tab0, width: 1.25 },
            { name: 'one-step forecast', x: times, y: f, colour: t.tab1, width: 1.25 },
            {
              name: 'end of training',
              x: [TRAIN - 0.5, TRAIN - 0.5],
              y: Y_BOX,
              colour: t.muted,
              dash: 'dashed',
              width: 1,
            },
          ]),
          points(
            [
              {
                name: 'alarm',
                x: r.det.flagged,
                y: r.det.flagged.map((i) => r.y[i] ?? NaN),
                colour: t.fg,
                symbol: 'diamond',
                size: 9,
              },
              {
                x: labels.map((l) => l.x),
                y: labels.map((l) => l.y),
                symbol: 'none',
                labels: labels.map((l) => l.text),
                labelPosition: 'top' as const,
              },
            ].filter((p) => p.x.length > 0),
          ),
        ],
        {
          figure: fig,
          title: 'series, one-step forecast and band',
          x: { label: 'hour', limits: [FROM, N - 1] },
          y: { label: 'reading y', limits: Y_BOX },
        },
      )
    },
    [r, times, sigma, tau, spike, spikeT, spikeY, contextual, contextT, contextY, shift, shiftT, t],
  )

  const buildZ = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'z', x: times, y: r.det.z, colour: t.tab1, width: 1.25 },
            {
              name: '± τ',
              x: [FROM, N - 1, NaN, FROM, N - 1],
              y: [-tau, -tau, NaN, tau, tau],
              colour: t.tab3,
              dash: 'dashed',
              width: 1.5,
            },
          ]),
          points(
            [
              {
                name: 'alarm',
                x: r.det.flagged,
                y: r.det.flagged.map((i) => r.det.z[i] ?? NaN),
                colour: t.fg,
                symbol: 'diamond',
                size: 9,
              },
            ].filter((p) => p.x.length > 0),
          ),
        ],
        {
          figure: fig,
          title: 'standardised residual z',
          x: { label: 'hour', limits: [FROM, N - 1] },
          y: { label: 'z', limits: [-12, 18] },
        },
      ),
    [r, times, tau, t],
  )

  const handles: [number, number][] = []
  const handleKinds: Kind[] = []
  if (spike) {
    handles.push([spikeT, spikeY])
    handleKinds.push('spike')
  }
  if (contextual) {
    handles.push([contextT, contextY])
    handleKinds.push('contextual')
  }

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Forecast-residual detection on a seasonal series"
      caption={`Hourly readings with a daily cycle. A Holt–Winters model ETS(A, N, A) is fitted by maximum likelihood to the first ${TRAIN / 24} days (left of the dashed line) and then forecasts each hour from the hours before it. Drag the spike and the contextual anomaly (a value normal at another hour) in the top panel, and the threshold τ in the bottom one. Without protection, the spike enters the level, so the forecasts after it are too high and the next residuals are negative: the echo. With protection, a flagged value is replaced by its forecast; the echo vanishes, but after a level shift the model adapts only through values that happen to pass the test, so the alarms run on.`}
      controls={
        <>
          <Toggle label="spike" value={spike} onChange={(v) => set({ spike: v })} />
          <Toggle label="contextual anomaly" value={contextual} onChange={(v) => set({ contextual: v })} />
          <Toggle label="level shift" value={shift} onChange={(v) => set({ shift: v })} />
          <Toggle label="protect the state" value={protect} onChange={(v) => set({ protect: v })} />
          <NumberField
            label="threshold τ"
            value={tau}
            onChange={(v) => set({ tau: v })}
            min={1}
            max={8}
            step={0.05}
            ladder={[3, 3.5, 4.23]}
          />
          <NumberField
            label="level shift size"
            value={shiftSize}
            onChange={(v) => set({ shiftSize: v })}
            min={-4}
            max={4}
            step={0.1}
            ladder={[0.5, 1.5, 3]}
          />
          <NumberField
            label="level shift at hour"
            value={shiftT}
            onChange={(v) => set({ shiftT: Math.round(v) })}
            min={TRAIN}
            max={N - 1}
            integer
            slider={false}
          />
        </>
      }
      readouts={[
        { label: 'fitted α̂, γ̂', value: `${formatNumber(fit.params.alpha)}, ${formatNumber(fit.params.gamma ?? 0)}` },
        { label: 'one-step σ̂', value: formatNumber(sigma) },
        { label: 'alarms at an anomaly', value: String(r.at) },
        { label: 'alarms after the shift', value: String(r.afterShift) },
        { label: 'other alarms (echoes, false)', value: String(r.others) },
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
                  const patch: { spikeT?: number; spikeY?: number; contextT?: number; contextY?: number } = {}
                  ps.forEach(([x, y], i) => {
                    const at = Math.max(TRAIN, Math.min(N - 1, Math.round(x)))
                    if (handleKinds[i] === 'spike') Object.assign(patch, { spikeT: at, spikeY: y })
                    if (handleKinds[i] === 'contextual') Object.assign(patch, { contextT: at, contextY: y })
                  })
                  set(patch)
                }}
                constrain={inBox([TRAIN, N - 1], [Y_BOX[0] + 0.5, Y_BOX[1] - 0.5])}
                colour={t.tab3}
                labels={handleKinds.map((k) => (k === 'spike' ? 'spike' : 'contextual anomaly'))}
              />
            ) : undefined
          }
        />
        <ResponsiveChart
          aspect={WIDE}
          narrowAspect={NARROW}
          build={buildZ}
          overlay={
            <DraggableLine
              axis="y"
              value={tau}
              onChange={(v) => set({ tau: Math.round(v * 20) / 20 })}
              min={1}
              max={8}
              step={0.05}
              label="τ"
              colour={t.tab3}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
