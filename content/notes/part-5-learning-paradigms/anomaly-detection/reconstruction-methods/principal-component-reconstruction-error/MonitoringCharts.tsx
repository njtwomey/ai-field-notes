import { useCallback, useMemo } from 'react'
import { cartesian, histogram, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { FAULTY_SENSOR, pcaMonitor, SENSORS, simulateProcess, type Fault } from '../_shared/pca-monitoring'

const N_TEST = 200
const ONSET = 100
const FAULTS = [
  { value: 'sensor', label: 'sensor 3 bias (breaks the correlations)' },
  { value: 'process', label: 'process shift (along the normal pattern)' },
  { value: 'none', label: 'no fault' },
] as const
const DEFAULT_SIZE: Record<Fault, number> = { sensor: 1.5, process: 3, none: 0 }
const STEPS = Array.from({ length: N_TEST }, (_, i) => i + 1)
const SENSOR_AXIS = Array.from({ length: SENSORS }, (_, j) => j + 1)

/** Whole decades around the positive values, for a log axis. */
function decades(values: readonly number[]): [number, number] {
  const pos = values.filter((v) => v > 0)
  const lo = pos.length > 0 ? Math.min(...pos) : 0.01
  const hi = pos.length > 0 ? Math.max(...pos) : 1
  return [10 ** Math.floor(Math.log10(lo)), 10 ** Math.ceil(Math.log10(hi))]
}

/**
 * PCA process monitoring on eight simulated sensors driven by two latent factors: the engine's PCA fitted to normal
 * rows, then T² and Q charts of a test stream with a fault from step 101, each with its control limit, and the
 * per-sensor contributions to Q at the step under the dashed line.
 */
export function MonitoringCharts() {
  const t = useTokens()
  const { values, set } = useParams({
    k: 2,
    fault: 'sensor' as Fault,
    size: 1.5,
    alpha: 0.01,
    nTrain: 200,
    seed: 1,
    step: 150,
  })
  const { k, fault, size, alpha, nTrain, seed, step } = values

  const run = useMemo(() => simulateProcess(seed, nTrain, N_TEST, ONSET, fault, size), [seed, nTrain, fault, size])
  const monitor = useMemo(() => pcaMonitor(run.train, k), [run, k])
  const scores = useMemo(() => monitor.score(run.test), [monitor, run])
  const normalShare = useMemo(() => {
    const c = monitor.score(run.train).contributions
    return SENSOR_AXIS.map((_, j) => c.reduce((a, r) => a + r[j], 0) / c.length)
  }, [monitor, run])
  const t2Lim = monitor.t2Limit(alpha)
  const qLim = monitor.qLimit(alpha)
  const qBox = monitor.qLimit(alpha, 'box')
  const t2Chi = monitor.t2Limit(alpha, 'chi2')

  const count = (v: number[], lim: number) => v.filter((s) => s > lim).length
  const before = { t2: count(scores.t2.slice(0, ONSET), t2Lim), q: count(scores.q.slice(0, ONSET), qLim) }
  const after = { t2: count(scores.t2.slice(ONSET), t2Lim), q: count(scores.q.slice(ONSET), qLim) }
  const i = Math.min(N_TEST, Math.max(1, Math.round(step))) - 1
  const contrib = scores.contributions[i] ?? new Array<number>(SENSORS).fill(0)
  const top = contrib.indexOf(Math.max(...contrib))

  const chart = useCallback(
    (fig: Figure, v: number[], lim: number, name: string, colour: string) => {
      const range = decades([...v, lim])
      const flagged = STEPS.filter((_, j) => v[j] > lim)
      return cartesian(
        [
          lines([
            { name, x: STEPS, y: v, colour, width: 1.2 },
            { name: 'control limit', x: [1, N_TEST], y: [lim, lim], colour: t.fg, width: 1.5, dash: 'dashed' },
            { name: 'fault onset', x: [ONSET + 0.5, ONSET + 0.5], y: range, colour: t.muted, width: 1 },
          ]),
          ...(flagged.length > 0
            ? [
                points([
                  {
                    name: 'above the limit',
                    x: flagged,
                    y: flagged.map((s) => v[s - 1]),
                    colour: t.fg,
                    symbol: 'diamond',
                    size: 6,
                  },
                ]),
              ]
            : []),
        ],
        {
          figure: fig,
          x: { label: 'step', limits: [1, N_TEST] },
          y: { label: name, scale: 'log', limits: range },
        },
      )
    },
    [t],
  )
  const buildT2 = useCallback((fig: Figure) => chart(fig, scores.t2, t2Lim, 'T²', t.tab0), [chart, scores, t2Lim, t])
  const buildQ = useCallback((fig: Figure) => chart(fig, scores.q, qLim, 'Q', t.tab1), [chart, scores, qLim, t])
  const buildContrib = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          histogram(SENSOR_AXIS, {
            bins: SENSOR_AXIS.flatMap((s) => [s - 0.4, s + 0.4]),
            weights: contrib,
            name: `contribution to Q at step ${i + 1}`,
            colour: t.tab1,
            opacity: 1,
          }),
          points([
            {
              name: 'mean contribution, training rows',
              x: SENSOR_AXIS,
              y: normalShare,
              colour: t.fg,
              symbol: 'diamond',
              size: 8,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'sensor', limits: [0.4, SENSORS + 0.6] },
          y: { label: '(xᵢ − x̂ᵢ)²', limits: [0, Math.max(0.1, ...contrib, ...normalShare) * 1.1] },
        },
      ),
    [contrib, normalShare, i, t],
  )

  const handle = (
    <DraggableLine
      colour={t.tab2}
      axis="x"
      value={i + 1}
      onChange={(x) => set({ step: Math.min(N_TEST, Math.max(1, Math.round(x))) })}
      min={1}
      max={N_TEST}
      step={1}
      label="inspected step"
    />
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="T² and Q charts on a simulated process"
      caption={`Eight sensors driven by two latent factors plus independent noise, standardised by the training rows. The engine's PCA is fitted to ${nTrain} normal rows and keeps $k$ components; steps 1 to ${ONSET} of the test stream are normal and the fault starts at step ${ONSET + 1} (grey line). Ink dashed: the control limits at false-alarm rate $\\alpha$, the F limit for $T^2$ (top) and the Jackson–Mudholkar limit for $Q$ (middle); ink diamonds are rows above them. A sensor bias raises $Q$ and barely moves $T^2$; a process shift along the first factor raises $T^2$ and leaves $Q$ alone. Drag the vertical line to inspect a step: the orange bars split its $Q$ over the sensors, against each sensor's mean contribution on normal rows (ink diamonds). Try $k = 1$, which leaves the second factor in the residual and raises the $Q$ limit, and $k = 5$, which moves part of the sensor fault into $T^2$.`}
      controls={
        <>
          <Select
            label="fault"
            value={fault}
            options={FAULTS}
            onChange={(v) => set({ fault: v, size: DEFAULT_SIZE[v] })}
          />
          <NumberField
            label="fault size (standard deviations)"
            value={size}
            onChange={(v) => set({ size: v })}
            min={0}
            max={10}
            step={0.1}
            ladder={[1, 1.5, 3, 5]}
          />
          <NumberField
            label="components kept k"
            value={k}
            onChange={(v) => set({ k: v })}
            min={1}
            max={SENSORS - 1}
            step={1}
            integer
            ladder={[1, 2, 3, 5]}
          />
          <NumberField
            label="false-alarm rate α"
            value={alpha}
            onChange={(v) => set({ alpha: v })}
            min={0.001}
            max={0.2}
            step={0.001}
            ladder={[0.001, 0.01, 0.05]}
          />
          <NumberField
            label="training rows"
            value={nTrain}
            onChange={(v) => set({ nTrain: v })}
            min={20}
            max={5000}
            step={10}
            integer
            ladder={[30, 200, 1000]}
          />
          <NumberField
            label="seed"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={999}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'T² limit: F (χ²)', value: `${formatNumber(t2Lim)} (${formatNumber(t2Chi)})` },
        { label: 'Q limit: Jackson–Mudholkar (Box)', value: `${formatNumber(qLim)} (${formatNumber(qBox)})` },
        { label: 'false alarms, steps 1–100: T², Q', value: `${before.t2}, ${before.q} of ${ONSET}` },
        { label: 'faulty rows flagged: T², Q', value: `${after.t2}, ${after.q} of ${N_TEST - ONSET}` },
        {
          label: `step ${i + 1}: T², Q`,
          value: `${formatNumber(scores.t2[i] ?? 0)}, ${formatNumber(scores.q[i] ?? 0)}`,
        },
        {
          label: 'largest contribution',
          value: `sensor ${top + 1}${top === FAULTY_SENSOR ? ' (the biased one)' : ''}`,
        },
      ]}
    >
      <ResponsiveChart aspect={720 / 200} build={buildT2} overlay={handle} />
      <ResponsiveChart aspect={720 / 200} build={buildQ} overlay={handle} />
      <ResponsiveChart aspect={720 / 220} build={buildContrib} />
    </FigureFrame>
  )
}
