import { useCallback, useMemo, useState } from 'react'
import { band, cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useJob, useParams, useTokens, Choice } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { CALIBRATION_SIZES, type CqrInput, type CqrResult } from '../_shared/quantile-studies'
import type { FunnelNoise } from '../_shared/robust'

const NOISES: { value: FunnelNoise; label: string }[] = [
  { value: 'gaussian', label: 'Gaussian' },
  { value: 'student-t', label: 'Student t, 3 df' },
]

const mean = (v: readonly number[]) => v.reduce((a, b) => a + b, 0) / Math.max(1, v.length)
const sd = (v: readonly number[]) => Math.sqrt(mean(v.map((x) => (x - mean(v)) ** 2)))

/** Raw and conformalised linear quantile bands: one draw, and coverage over many draws against the calibration size. */
export function CqrCoverage() {
  const t = useTokens()
  const { values, set } = useParams({
    nTrain: 30,
    alpha: 0.1,
    growth: 0.8,
    noise: 'gaussian' as FunnelNoise,
    trials: 100,
    seed: 1,
  })
  const input = useMemo((): CqrInput => ({ ...values }), [values])
  const stages = useMemo(
    () => [
      contentStage<undefined, CqrResult>({
        name: 'repeating the experiment',
        module: 'robust-and-quantile-regression/_shared/quantile-studies',
        fn: 'cqr',
        input: () => input,
      }),
    ],
    [input],
  )
  const job = useJob<CqrResult>({ stages, inputs: [input] })
  const [last, setLast] = useState<CqrResult | undefined>(undefined)
  const finished = job.phase === 'done' ? job.result : undefined
  if (finished !== undefined && finished !== last) setLast(finished)
  const run = finished ?? last
  const target = 1 - values.alpha

  const summary = useMemo(() => {
    if (run === undefined) return undefined
    return {
      raw: mean(run.raw),
      rawSd: sd(run.raw),
      conformal: run.conformal.map(mean),
      conformalSd: run.conformal.map(sd),
    }
  }, [run])

  const buildBand = useCallback(
    (fig: Figure) => {
      const e = run?.example
      if (e === undefined)
        return cartesian([], { figure: fig, x: { label: '$x$', limits: [0, 1] }, y: { label: '$y$', limits: [-1, 6] } })
      return cartesian(
        [
          band([
            { name: 'conformalised band', x: e.grid, lower: e.lower, upper: e.upper, colour: t.tab2, opacity: 0.25 },
          ]),
          lines([
            { name: 'raw quantile band', x: e.grid, y: e.rawLower, colour: t.tab1, width: 2 },
            { x: e.grid, y: e.rawUpper, colour: t.tab1, width: 2 },
          ]),
          points([
            { name: 'calibration points', x: e.calX, y: e.calY, colour: t.muted, size: 4 },
            { name: 'training points', x: e.x, y: e.y, colour: t.tab0, size: 6 },
          ]),
        ],
        { figure: fig, x: { label: '$x$', limits: [0, 1] }, y: { label: '$y$', limits: [-1, 6] } },
      )
    },
    [run, t],
  )

  const buildCoverage = useCallback(
    (fig: Figure) => {
      const xs = CALIBRATION_SIZES
      return cartesian(
        [
          ...(summary
            ? [
                band([
                  {
                    name: 'conformalised, $\\pm 1$ sd over draws',
                    x: xs,
                    lower: summary.conformal.map((m, j) => m - (summary.conformalSd[j] ?? 0)),
                    upper: summary.conformal.map((m, j) => m + (summary.conformalSd[j] ?? 0)),
                    colour: t.tab2,
                    opacity: 0.2,
                  },
                ]),
                lines([
                  {
                    name: 'conformalised, mean',
                    x: xs,
                    y: summary.conformal,
                    colour: t.tab2,
                    width: 2.5,
                    markers: true,
                  },
                  { name: 'raw, mean', x: xs, y: xs.map(() => summary.raw), colour: t.tab1, width: 2 },
                ]),
              ]
            : []),
          lines([
            { name: `target ${formatNumber(target)}`, x: xs, y: xs.map(() => target), colour: t.fg, dash: 'dashed' },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'calibration points', scale: 'log', limits: [8, 600] },
          y: { label: 'test coverage', limits: [Math.max(0, target - 0.3), 1] },
        },
      )
    },
    [summary, target, t],
  )

  const status =
    job.phase === 'running'
      ? ` (running… ${Math.round(100 * job.progress)}%)`
      : job.phase === 'error'
        ? ` (failed: ${String(job.error)})`
        : ''
  const at100 = CALIBRATION_SIZES.indexOf(100)

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Conformalising a quantile band"
      caption={`Funnel data with mean $1 + 2x$ and noise of standard deviation $0.1 + ${formatNumber(values.growth)}x$. Each draw fits linear quantile regressions at ${formatNumber(values.alpha / 2)} and ${formatNumber(1 - values.alpha / 2)} to ${values.nTrain} training points (the raw band, orange lines), then corrects both lines by one conformal quantile of the calibration scores (the conformalised band, shaded green), and measures both bands on 1000 new points. Left: the first draw with 100 calibration points (grey) and the training points (blue). Right: mean test coverage over ${values.trials} draws against the number of calibration points, with a $\\pm 1$ standard deviation band, against the target (dashed ink). The raw band undercovers because its lines are fitted to few points; the conformalised band is on target for every calibration size, and its coverage varies less from draw to draw as the calibration set grows.${status}`}
      controls={
        <>
          <NumberField
            label="training points"
            value={values.nTrain}
            onChange={(v) => set({ nTrain: v })}
            min={10}
            max={60}
            integer
            ladder={[15, 30, 60]}
          />
          <NumberField
            label="miscoverage $\alpha$"
            value={values.alpha}
            onChange={(v) => set({ alpha: v })}
            min={0.02}
            max={0.4}
            step={0.01}
            ladder={[0.05, 0.1, 0.2]}
          />
          <NumberField
            label="noise growth"
            value={values.growth}
            onChange={(v) => set({ growth: v })}
            min={0}
            max={2}
            step={0.1}
            ladder={[0, 0.8, 1.5]}
          />
          <Choice
            label="noise"
            value={values.noise}
            options={NOISES}
            onChange={(v) => set({ noise: v })}
            width="auto"
          />
          <NumberField
            label="draws"
            value={values.trials}
            onChange={(v) => set({ trials: v })}
            min={10}
            max={300}
            integer
            ladder={[20, 100, 300]}
          />
          <NumberField label="seed" value={values.seed} onChange={(v) => set({ seed: v })} min={0} max={999} integer />
        </>
      }
      readouts={[
        {
          label: 'raw coverage, mean ± sd',
          value: summary ? `${formatNumber(summary.raw)} ± ${formatNumber(summary.rawSd)}` : '…',
        },
        {
          label: 'conformalised coverage with 100 calibration points',
          value: summary
            ? `${formatNumber(summary.conformal[at100] ?? 0)} ± ${formatNumber(summary.conformalSd[at100] ?? 0)}`
            : '…',
        },
        {
          label: 'mean width: raw / conformalised (100)',
          value: run ? `${formatNumber(run.rawWidth)} / ${formatNumber(run.conformalWidth[at100] ?? 0)}` : '…',
        },
        { label: 'correction in the first draw', value: run ? formatNumber(run.example.correction) : '…' },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={360 / 280} build={buildBand} />
        <ResponsiveChart className="min-w-0" aspect={360 / 280} build={buildCoverage} />
      </div>
    </FigureFrame>
  )
}
