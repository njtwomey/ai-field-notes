import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines, referenceLines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useJob,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import type { Family, OptimismSweep, SweepInput } from './optimism-sweep.stage'

const FAMILY_OPTIONS: { value: Family; label: string }[] = [
  { value: 'polynomial', label: 'least-squares polynomial' },
  { value: 'ridge', label: 'ridge polynomial' },
  { value: 'knn', label: 'k-nearest neighbours' },
  { value: 'best-of-noise-features', label: 'best of M noise features' },
]
/** The ridge family penalises a degree-9 polynomial: 10 coefficients. */
const RIDGE_DEGREE = 9
const RIDGE = Array.from({ length: 19 }, (_, i) => 10 ** (-6 + i / 2))
const DEGREES = Array.from({ length: 15 }, (_, d) => d)
const NEIGHBOURS = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50, 70, 100, 150, 200]
const CANDIDATES = [1, 2, 3, 5, 7, 10, 15, 20, 30, 50, 70, 100, 150, 200]

/** Each family's swept values (k and M at most n), axis label, log axis and the value the handle opens at. */
const FAMILIES: Record<Family, { values: (n: number) => number[]; label: string; log: boolean; start: number }> = {
  polynomial: { values: () => DEGREES, label: 'polynomial degree d (p = d + 1 coefficients)', log: false, start: 9 },
  ridge: { values: () => RIDGE, label: `ridge penalty λ on a degree-${RIDGE_DEGREE} polynomial`, log: true, start: 1 },
  knn: { values: (n) => NEIGHBOURS.filter((k) => k <= n), label: 'neighbours k', log: true, start: 5 },
  'best-of-noise-features': {
    values: (n) => CANDIDATES.filter((m) => m <= n),
    label: 'candidate noise features M',
    log: true,
    start: 100,
  },
}

const fmt = (v: number | undefined) =>
  v !== undefined && Number.isFinite(v) ? formatNumber(Number(v.toPrecision(3))) : '—'
/** The index of the swept value nearest x (in log units on a log axis). */
const nearest = (values: number[], x: number, log: boolean) => {
  const t = (v: number) => (log ? Math.log(Math.max(v, 1e-300)) : v)
  let best = 0
  values.forEach((v, i) => {
    if (Math.abs(t(v) - t(x)) < Math.abs(t(values[best]) - t(x))) best = i
  })
  return best
}

/** The latest finished result, held while a new one computes. */
function useLastResult<R>(result: R | undefined): R | undefined {
  const [held, setHeld] = useState<R | undefined>(result)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

/**
 * The optimism of the training error by simulation on a fixed design. Left: the mean training, in-sample and
 * extra-sample errors across a family of fits. Right: the optimism measured directly (in-sample minus training error,
 * ±1 Monte Carlo standard error) beside the covariance formula 2σ²·df/n with df from theory (trace S for the linear
 * smoothers, E max of M χ²₁ for the best of M noise features) and the covariance penalty estimated from the repeats.
 * The study runs in the stage worker.
 */
export function OptimismStudy() {
  const t = useTokens()
  const { values: state, set } = useParams({
    family: 'polynomial' as Family,
    n: 50,
    noise: 1,
    repeats: 500,
    seed: 1,
  })
  const { family, n, noise, repeats, seed } = state
  const spec = FAMILIES[family]
  const values = useMemo(() => spec.values(n), [spec, n])
  const stages = useMemo(
    () => [
      contentStage<undefined, OptimismSweep>({
        name: 'simulating',
        module: 'optimism-of-the-training-error/optimism-sweep',
        fn: 'sweep',
        input: (): SweepInput => ({
          seed,
          family,
          values,
          degree: RIDGE_DEGREE,
          target: family === 'best-of-noise-features' ? 'zero' : 'sine',
          noise,
          n,
          repeats,
        }),
      }),
    ],
    [family, values, noise, n, repeats, seed],
  )
  const job = useJob<OptimismSweep>({ stages, inputs: [stages] })
  const r = useLastResult(job.phase === 'done' ? job.result : undefined) ?? null
  const stale = job.phase === 'running'
  const ready = r !== null && r.values.length === values.length && r.values.every((v, i) => v === values[i])
  const sigma2 = noise * noise

  const [picked, setPicked] = useState<{ family: string; value: number } | null>(null)
  const focusValue = picked && picked.family === family ? picked.value : spec.start
  const focus = nearest(values, focusValue, spec.log)

  const view = useMemo(() => {
    if (!ready || r === null) return null
    const formula = Array.from(r.referenceDf, (df) => (2 * sigma2 * df) / n)
    const bars = {
      x: values.flatMap((v) => [v, v, NaN]),
      y: values.flatMap((_, i) => [r.optimism[i] - r.optimismSe[i], r.optimism[i] + r.optimismSe[i], NaN]),
    }
    return { formula, bars }
  }, [ready, r, values, sigma2, n])

  const at = values[focus]
  const isBest = family === 'best-of-noise-features'
  const unit = isBest ? 'M' : family === 'knn' ? 'k' : family === 'ridge' ? 'λ' : 'd'
  // The extra-sample error of a flexible fit grows without bound near the ends of [−1, 1]; the axis keeps the training
  // and in-sample errors in view and clips it.
  const top = r === null ? 1 : 1.25 * Math.max(...r.inSampleError, ...r.trainError, 2 * sigma2)
  const opacity = stale ? 0.4 : 1
  const xAxis = { label: spec.label, ...(spec.log ? { scale: 'log' as const } : {}) }
  const ends = [values[0], values[values.length - 1]]
  const buildErrors = useCallback(
    (fig: Figure) =>
      cartesian(
        ready && r !== null
          ? [
              lines([
                { name: 'noise σ²', x: ends, y: [sigma2, sigma2], colour: t.muted, dash: 'dashed', width: 1 },
                { name: 'training error', x: values, y: r.trainError, colour: t.tab0, markers: true, opacity },
                { name: 'in-sample error', x: values, y: r.inSampleError, colour: t.tab1, markers: true, opacity },
                { name: 'extra-sample error', x: values, y: r.extraSampleError, colour: t.tab2, opacity },
              ]),
              referenceLines(
                { x: [{ value: at, label: `${unit} = ${fmt(at)}` }] },
                { colour: t.muted, dash: 'dashed' },
              ),
            ]
          : [],
        { figure: fig, title: 'errors', x: xAxis, y: { label: 'mean squared error', limits: [0, top] } },
      ),
    [ready, r, values, ends, sigma2, at, unit, top, xAxis, t, opacity],
  )
  const buildOptimism = useCallback(
    (fig: Figure) =>
      cartesian(
        ready && r !== null && view !== null
          ? [
              lines([
                ...(isBest
                  ? [
                      {
                        name: 'one coefficient counted, 2σ²/n',
                        x: ends,
                        y: [(2 * sigma2) / n, (2 * sigma2) / n],
                        colour: t.muted,
                        dash: 'dashed' as const,
                        width: 1,
                      },
                    ]
                  : []),
                {
                  name: '2σ²·df/n, df from theory',
                  x: values,
                  y: view.formula,
                  colour: t.tab0,
                  dash: 'dashed',
                  opacity,
                },
                { name: 'covariance penalty', x: values, y: r.covariancePenalty, colour: t.tab1, opacity },
                { name: '±1 Monte Carlo SE', ...view.bars, colour: t.muted, width: 1 },
                { name: 'optimism measured', x: values, y: r.optimism, colour: t.fg, markers: true, opacity },
              ]),
            ]
          : [],
        { figure: fig, title: 'optimism', x: xAxis, y: { label: 'optimism' } },
      ),
    [ready, r, view, isBest, values, ends, sigma2, n, xAxis, t, opacity],
  )
  const readouts =
    ready && r !== null && view !== null
      ? [
          {
            label: `at ${unit} = ${fmt(at)}: training / in-sample error`,
            value: `${fmt(r.trainError[focus])} / ${fmt(r.inSampleError[focus])}`,
          },
          { label: 'optimism measured', value: `${fmt(r.optimism[focus])} ± ${fmt(r.optimismSe[focus])}` },
          { label: '2σ²·df/n, df from theory', value: fmt(view.formula[focus]) },
          { label: 'covariance penalty', value: fmt(r.covariancePenalty[focus]) },
          {
            label: 'df measured / from theory',
            value: `${fmt(r.df[focus])} ± ${fmt(r.dfSe[focus])} / ${fmt(r.referenceDf[focus])}`,
          },
          { label: 'extra-sample error', value: fmt(r.extraSampleError[focus]) },
        ]
      : [
          {
            label: 'status',
            value: job.phase === 'error' ? String(job.error) : `computing… ${Math.round(100 * job.progress)}%`,
          },
        ]
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Optimism measured against the covariance formula"
      controls={
        <>
          <Select
            label="fitting procedure"
            value={family}
            options={FAMILY_OPTIONS}
            onChange={(f) => set({ family: f })}
          />
          <NumberField
            label="training points n"
            value={n}
            onChange={(x) => set({ n: x })}
            min={10}
            max={200}
            integer
            ladder={[20, 50, 100, 200]}
          />
          <NumberField label="noise σ" value={noise} onChange={(x) => set({ noise: x })} min={0.1} max={2} step={0.1} />
          <NumberField
            label="training sets per value"
            value={repeats}
            onChange={(x) => set({ repeats: x })}
            min={20}
            max={5000}
            integer
            ladder={[100, 500, 2000]}
          />
          <NumberField label="seed" value={seed} onChange={(x) => set({ seed: x })} min={1} max={999} integer />
        </>
      }
      readouts={readouts}
      caption={`Each value of the swept parameter is fitted to ${repeats} training sets of $n = ${n}$ points, with the inputs drawn once on $[-1, 1]$ and fresh noise of standard deviation $\\sigma$ in each set. The target is $y = \\sin(\\pi x) + \\sigma\\varepsilon$, except for the best of $M$ noise features, where $y$ is pure noise and the procedure keeps the one of $M$ orthogonal noise features most correlated with $y$. Left: the mean training error (blue), the in-sample error (orange; fresh targets at the same inputs) and the extra-sample error (green; fresh inputs as well), with the noise variance $\\sigma^2$ grey dashed. Right: the optimism measured as in-sample minus training error (ink), with ±1 Monte Carlo standard error (grey bars), beside $2\\sigma^2 \\mathrm{df}/n$ with df from theory (blue dashed; $\\operatorname{tr} S$ for least squares, ridge and nearest neighbours; the expected maximum of $M$ $\\chi^2_1$ variables for the best of $M$) and the covariance penalty $\\frac{2}{n}\\sum_i \\operatorname{cov}(\\hat{y}_i, y_i)$ (orange) estimated from the same repeats. For the best of $M$, the grey dashed line counts one fitted coefficient, $2\\sigma^2/n$. Drag the vertical line to read off one value. Computed in the background.`}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={720 / 320} narrowAspect={360 / 320} build={buildErrors} />
        <ResponsiveChart
          className="min-w-0"
          aspect={720 / 320}
          narrowAspect={360 / 320}
          build={buildOptimism}
          overlay={
            ready ? (
              <DraggableLine
                colour={t.tab3}
                axis="x"
                value={at}
                onChange={(x) => setPicked({ family, value: values[nearest(values, x, spec.log)] })}
                min={values[0]}
                max={values[values.length - 1]}
                label={`${unit} = ${fmt(at)}`}
              />
            ) : null
          }
        />
      </div>
    </FigureFrame>
  )
}
