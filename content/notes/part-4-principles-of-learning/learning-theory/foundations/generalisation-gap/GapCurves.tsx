import { useCallback, useEffect, useMemo, useState } from 'react'
import { biasVariance } from 'omai-engine/learn'
import { lstsq } from 'omai-engine/numerics/linalg'
import { polyvander } from 'omai-engine/numerics/polynomial'
import { Generator, keyFromPath } from 'omai-engine/random'
import { add, item, linspace, matmul, mean, mul, reshape, sin, square, sub, toFlat } from 'omai-engine/tensor'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'

const fmt = (v: number) => (Number.isFinite(v) ? formatNumber(Number(v.toPrecision(3))) : '—')
const DEGREES = Array.from({ length: 13 }, (_, d) => d)
const SIZES = [10, 12, 16, 20, 25, 30, 40, 50, 60, 80, 100, 130, 160, 200]
const REPEATS = 200
const LOW = 1e-3
const HIGH = 10
const GRID = toFlat(linspace(-1, 1, 101))
const TRUTH = toFlat(sin(mul(GRID, Math.PI)))

type Totals = { error: number; trainError: number }

/**
 * Least-squares polynomials of each degree fitted to the same `repeats` training sets of m points (x uniform on [−1, 1],
 * y = sin(πx) + σε, from the key path `'generalisation-gap', part`). All sets are solved as one batch by lstsq, which
 * gives the minimum-norm fit when a degree has more coefficients than points. The expected test error is the
 * bias–variance decomposition of the fits on a grid of 101 points plus σ²; the training error is the mean squared
 * error of each fit on its own points, averaged over the sets.
 */
function study(part: string, noise: number, m: number, degrees: readonly number[]): Totals[] {
  const g = new Generator(keyFromPath(0, 'generalisation-gap', part))
  const x = g.uniform([REPEATS, m], -1, 1)
  const y = add(sin(mul(x, Math.PI)), g.normal([REPEATS, m], 0, noise))
  const targets = reshape(y, [REPEATS, m, 1])
  return degrees.map((degree) => {
    const design = reshape(polyvander(reshape(x, [REPEATS * m]), degree), [REPEATS, m, degree + 1])
    const w = lstsq(design, targets)
    const onGrid = reshape(matmul(polyvander(GRID, degree), w), [REPEATS, GRID.length])
    const fitted = reshape(matmul(design, w), [REPEATS, m])
    return {
      error: biasVariance(onGrid, TRUTH, noise * noise).expected,
      trainError: item(mean(square(sub(fitted, y)))),
    }
  })
}

/** The value, once it has stopped changing for `ms`: the studies run when a control settles, not on every drag frame. */
function useSettled<T>(value: T, ms = 200): T {
  const [settled, setSettled] = useState(value)
  useEffect(() => {
    const id = setTimeout(() => setSettled(value), ms)
    return () => clearTimeout(id)
  }, [value, ms])
  return settled
}

const clip = (a: ArrayLike<number>) => Array.from(a, (v) => Math.max(LOW, Math.min(HIGH, v)))

/**
 * Training error and expected test error of least-squares polynomials on y = sin(πx) + noise, averaged over many
 * training sets: across the degree at a fixed sample size (left) and across the sample size at a fixed degree (right).
 * The vertical distance between the two curves is the expected generalisation gap.
 */
export function GapCurves() {
  const t = useTokens()
  const { values, set } = useParams({ degree: 5, m: 30, noise: 0.3 })
  const sweepInputs = useMemo(() => ({ noise: values.noise, m: values.m }), [values.noise, values.m])
  const sweepAt = useSettled(sweepInputs)
  const sweep = useMemo(() => {
    const totals = study('degree', sweepAt.noise, sweepAt.m, DEGREES)
    return { values: DEGREES, error: totals.map((r) => r.error), trainError: totals.map((r) => r.trainError) }
  }, [sweepAt])
  const curveInputs = useMemo(() => ({ noise: values.noise, degree: values.degree }), [values.noise, values.degree])
  const curveAt = useSettled(curveInputs)
  // Below three points per coefficient the least-squares fit is close to interpolating, with errors far off the chart.
  const curve = useMemo(() => {
    const sizes = SIZES.filter((m) => m >= 3 * (curveAt.degree + 1))
    return { sizes, totals: sizes.map((m) => study('size', curveAt.noise, m, [curveAt.degree])[0]) }
  }, [curveAt])
  const sweepStale = sweepAt !== sweepInputs
  const curveStale = curveAt !== curveInputs
  const at = Math.min(values.degree, sweep.values.length - 1)
  const train = sweep.trainError[at]
  const test = sweep.error[at]
  const noiseVariance = values.noise ** 2

  const buildDegree = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'Bayes risk σ²',
              x: [0, 12],
              y: [noiseVariance, noiseVariance],
              colour: t.muted,
              width: 1,
              opacity: 0.7,
              dash: 'dashed',
            },
            {
              name: 'training error',
              x: sweep.values,
              y: clip(sweep.trainError),
              colour: t.tab1,
              width: 2,
              markers: true,
              opacity: sweepStale ? 0.4 : 1,
            },
            {
              name: 'expected test error',
              x: sweep.values,
              y: clip(sweep.error),
              colour: t.tab0,
              width: 2,
              markers: true,
              opacity: sweepStale ? 0.4 : 1,
            },
          ]),
        ],
        {
          figure: fig,
          title: `m = ${sweepAt.m}`,
          x: { label: 'polynomial degree', limits: [0, 12] },
          y: { label: 'mean squared error', limits: [LOW, HIGH], scale: 'log' },
        },
      ),
    [sweep, sweepAt, sweepStale, noiseVariance, t],
  )
  const buildSize = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'Bayes risk σ²',
              x: [10, 200],
              y: [noiseVariance, noiseVariance],
              colour: t.muted,
              width: 1,
              opacity: 0.7,
              dash: 'dashed',
            },
            {
              name: 'training error',
              x: curve.sizes,
              y: clip(curve.totals.map((r) => r.trainError)),
              colour: t.tab1,
              width: 2,
              markers: true,
              opacity: curveStale ? 0.4 : 1,
            },
            {
              name: 'expected test error',
              x: curve.sizes,
              y: clip(curve.totals.map((r) => r.error)),
              colour: t.tab0,
              width: 2,
              markers: true,
              opacity: curveStale ? 0.4 : 1,
            },
          ]),
        ],
        {
          figure: fig,
          title: `degree ${curveAt.degree}`,
          x: { label: 'training points m', limits: [10, 200], scale: 'log', format: (v) => String(Math.round(v)) },
          y: { label: 'mean squared error', limits: [LOW, HIGH], scale: 'log' },
        },
      ),
    [curve, curveAt, curveStale, noiseVariance, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Training error, test error and the gap between them"
      caption="Least-squares polynomials fitted to m points with x uniform on [−1, 1] and y = sin(πx) + σε, averaged over 200 training sets. The training error is measured on each fit's own points; the expected test error is its squared error on fresh data, so it includes the noise σ² (dashed line, the Bayes risk). The vertical distance between them is the expected generalisation gap. Left: across the degree at the chosen m; the gap widens as the class grows. Right: across m at the chosen degree; the two curves close in on σ² from either side as m grows, and the gap shrinks roughly in proportion to (degree + 1)/m. Drag the degree on the left chart. Errors are clipped to [0.001, 10]."
      controls={
        <>
          <NumberField
            label="polynomial degree"
            value={values.degree}
            onChange={(v) => set({ degree: v })}
            min={0}
            max={12}
            integer
          />
          <NumberField
            label="training points m"
            value={values.m}
            onChange={(v) => set({ m: v })}
            min={6}
            max={200}
            integer
            ladder={[10, 30, 100]}
          />
          <NumberField
            label="noise σ"
            value={values.noise}
            onChange={(v) => set({ noise: v })}
            min={0.05}
            max={1}
            step={0.05}
          />
        </>
      }
      readouts={[
        { label: 'training error', value: fmt(train) },
        { label: 'expected test error', value: fmt(test) },
        { label: 'gap', value: fmt(test - train) },
        { label: 'noise σ²', value: fmt(noiseVariance) },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          aspect={720 / 280}
          narrowAspect={350 / 280}
          build={buildDegree}
          overlay={
            <DraggableLine
              axis="x"
              value={values.degree}
              onChange={(v) => set({ degree: v })}
              min={0}
              max={12}
              step={1}
              label={`degree ${values.degree}`}
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={720 / 280} narrowAspect={350 / 280} build={buildSize} />
      </div>
    </FigureFrame>
  )
}
