import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure, Range } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  Select,
  useParams,
  useTokens,
  useHeldRange,
  useSettled,
} from 'omai-render/react'
import { crossValPredict, leaveOneOut } from 'omai-engine/learn/model-selection'
import { meanSquaredError } from 'omai-engine/metrics'
import { Generator, keyFromPath } from 'omai-engine/random'
import { add, linspace, mul, reshape, sin, tensor, toFlat } from 'omai-engine/tensor'
import { fmt } from '../_shared/figure'
import { psplineEstimator, psplineFit } from '../_shared/problems'

const LOG_LAMBDAS = Array.from({ length: 29 }, (_, i) => -5 + i * 0.25)
type Spacing = 'even' | 'random' | 'gapped'
const SPACINGS: { value: Spacing; label: string }[] = [
  { value: 'even', label: 'evenly spaced' },
  { value: 'random', label: 'uniform at random' },
  { value: 'gapped', label: 'with a gap' },
]

/**
 * n points of y = sin(πx) + σε on [−1, 1], with x evenly spaced, uniform at random, or with a gap: three quarters of
 * the points uniform on the left 45% of the range and the rest on the right 35%. Random and gapped inputs are sorted.
 */
function draw(path: readonly (string | number)[], n: number, noise: number, spacing: Spacing) {
  let x: number[]
  if (spacing === 'even') x = Array.from(toFlat(linspace(-1, 1, n)))
  else {
    const u = toFlat(new Generator(keyFromPath(0, ...path, 'x')).uniform([n, 2]))
    x = Array.from({ length: n }, (_, i) => {
      const [a, b] = [u[2 * i], u[2 * i + 1]]
      const unit = spacing === 'random' ? a : a < 0.75 ? 0.45 * b : 0.65 + 0.35 * b
      return -1 + 2 * unit
    }).sort((p, q) => p - q)
  }
  const eps = new Generator(keyFromPath(0, ...path, 'noise')).normal([n])
  const y = Array.from(toFlat(add(sin(mul(tensor(x), Math.PI)), mul(eps, noise))))
  return { x, y }
}

/** The smallest range of whole decades that holds the positive values. */
function decades(values: readonly number[]): Range {
  const positive = values.filter((v) => v > 0 && Number.isFinite(v))
  if (positive.length === 0) return [0.01, 1]
  const lo = Math.min(...positive)
  const hi = Math.max(...positive)
  return [10 ** Math.floor(Math.log10(lo)), 10 ** Math.ceil(Math.log10(hi))]
}

type Inputs = { spacing: Spacing; n: number; noise: number; seed: number }

/** GCV, refitted leave-one-out, training and true errors and leverages of the P-spline over the penalties. */
function study({ spacing, n, noise, seed }: Inputs) {
  const data = draw(['gcv', spacing, seed], n, noise, spacing)
  const fresh = draw(['gcv', spacing, 'fresh'], 2000, noise, spacing)
  const omaiData = { x: reshape(tensor(data.x), [n, 1]), y: tensor(data.y) }
  const gcv: number[] = []
  const edf: number[] = []
  const loo: number[] = []
  const trueError: number[] = []
  const train: number[] = []
  const leverage: number[][] = []
  for (const l of LOG_LAMBDAS) {
    const fit = psplineFit(data.x, data.y, 10 ** l)
    const outOfFold = crossValPredict(psplineEstimator(10 ** l), omaiData, { cv: leaveOneOut() })
    gcv.push(fit.gcv)
    edf.push(fit.edf)
    loo.push(meanSquaredError(omaiData.y, outOfFold).estimate.value)
    trueError.push(meanSquaredError(fresh.y, Array.from(fit.predict(fresh.x))).estimate.value)
    train.push(meanSquaredError(data.y, Array.from(fit.fitted)).estimate.value)
    leverage.push(Array.from(fit.leverage))
  }
  return { n, x: data.x, gcv, edf, loo, trueError, train, leverage }
}

const argmin = (a: number[]) => a.reduce((b, val, i) => (val < a[b] ? i : b), 0)

/**
 * GCV, exact leave-one-out (by refitting) and the true error of a P-spline smoother over its penalty, with the
 * leverages at one penalty against their average, for three designs.
 */
export function GcvAgainstLoo() {
  const t = useTokens()
  const { values, set } = useParams({ spacing: 'gapped' as Spacing, n: 40, noise: 0.3, seed: 1, logLambda: -1 })
  const { spacing, n, noise, seed } = values
  const latest = useMemo<Inputs>(() => ({ spacing, n, noise, seed }), [spacing, n, noise, seed])
  const settled = useSettled(latest)
  const stale = settled !== latest
  const v = useMemo(() => study(settled), [settled])
  const j = Math.max(0, Math.min(LOG_LAMBDAS.length - 1, Math.round((values.logLambda + 5) / 0.25)))
  const best = { gcv: argmin(v.gcv), loo: argmin(v.loo), truth: argmin(v.trueError) }
  const meanLeverage = v.edf[j] / v.n
  const errorRange = useHeldRange(
    decades([...v.gcv, ...v.loo, ...v.train, ...v.trueError]),
    `${settled.spacing}/${settled.n}/${settled.noise}/${settled.seed}`,
  )
  const opacity = stale ? 0.4 : 1
  const buildErrors = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'GCV', x: LOG_LAMBDAS, y: v.gcv, colour: t.tab0, opacity },
            { name: 'leave-one-out', x: LOG_LAMBDAS, y: v.loo, colour: t.tab1, opacity },
            { name: 'training error', x: LOG_LAMBDAS, y: v.train, colour: t.tab2, opacity },
            { name: 'true error', x: LOG_LAMBDAS, y: v.trueError, colour: t.fg, dash: 'dashed', opacity },
          ]),
        ],
        {
          figure: fig,
          title: 'error estimates against the penalty',
          x: { label: 'log₁₀ penalty λ', limits: [-5, 2] },
          y: { label: 'mean squared error (log scale)', scale: 'log', limits: errorRange },
        },
      ),
    [v, t, opacity, errorRange],
  )
  const buildLeverage = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([{ name: 'leverage Sᵢᵢ', x: v.x, y: v.leverage[j] ?? [], colour: t.tab1, opacity }]),
          lines([
            {
              name: 'average tr S / n',
              x: [-1.05, 1.05],
              y: [meanLeverage, meanLeverage],
              colour: t.fg,
              dash: 'dashed',
            },
          ]),
        ],
        {
          figure: fig,
          title: 'leverages at the marked penalty',
          x: { label: 'x', limits: [-1.05, 1.05] },
          y: { label: 'leverage Sᵢᵢ', limits: [0, 1] },
        },
      ),
    [v, j, meanLeverage, t, opacity],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Generalised cross-validation against leave-one-out"
      controls={
        <>
          <Select label="inputs" value={spacing} options={SPACINGS} onChange={(s) => set({ spacing: s })} />
          <NumberField
            label="data points n"
            value={n}
            onChange={(x) => set({ n: x })}
            min={10}
            max={120}
            integer
            ladder={[20, 40, 80]}
            slider={false}
          />
          <NumberField
            label="noise σ"
            value={noise}
            onChange={(x) => set({ noise: x })}
            min={0.05}
            max={1}
            step={0.05}
            slider={false}
          />
          <NumberField
            label="dataset"
            value={seed}
            onChange={(x) => set({ seed: x })}
            min={1}
            max={999}
            integer
            slider={false}
          />
          <NumberField
            label="log₁₀ penalty λ shown"
            value={values.logLambda}
            onChange={(x) => set({ logLambda: x })}
            min={-5}
            max={2}
            step={0.25}
            slider={false}
          />
        </>
      }
      readouts={[
        { label: 'effective degrees of freedom', value: fmt(v.edf[j]) },
        { label: 'GCV / LOO / true error', value: `${fmt(v.gcv[j])} / ${fmt(v.loo[j])} / ${fmt(v.trueError[j])}` },
        { label: 'log₁₀ λ chosen by GCV / LOO', value: `${LOG_LAMBDAS[best.gcv]} / ${LOG_LAMBDAS[best.loo]}` },
        { label: 'log₁₀ λ with the smallest true error', value: `${LOG_LAMBDAS[best.truth]}` },
        {
          label: 'true error at the GCV / LOO choice',
          value: `${fmt(v.trueError[best.gcv])} / ${fmt(v.trueError[best.loo])}`,
        },
      ]}
      caption="A P-spline smoother (cubic B-splines on 15 intervals of [−1, 1], second-difference penalty λ) fitted to n points of y = sin(πx) + σε. Left: against the penalty, generalised cross-validation, exact leave-one-out by n refits, the training error and the true error of the fit on 2,000 fresh points from the same design. Right: the leverage Sᵢᵢ of each point at the penalty marked by the vertical line, and their average tr S / n (dashed), which GCV uses in place of each one. With evenly spaced inputs the leverages are nearly equal and GCV and leave-one-out agree. With a gap, points at its edges and at the ends of the range have high leverage; leave-one-out inflates their residuals and GCV does not, and the two curves part where the penalty is light. The error axis is logarithmic. Drag the vertical line to move the penalty."
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          aspect={720 / 280}
          narrowAspect={360 / 280}
          build={buildErrors}
          overlay={
            <DraggableLine
              axis="x"
              value={LOG_LAMBDAS[j]}
              onChange={(x) => set({ logLambda: Math.max(-5, Math.min(2, Math.round(x * 4) / 4)) })}
              min={-5}
              max={2}
              step={0.25}
              label="λ"
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={720 / 280} narrowAspect={360 / 280} build={buildLeverage} />
      </div>
    </FigureFrame>
  )
}
