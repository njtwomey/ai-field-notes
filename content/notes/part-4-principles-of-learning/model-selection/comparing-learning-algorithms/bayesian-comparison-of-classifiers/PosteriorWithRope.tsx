import { useCallback, useMemo, useState } from 'react'
import { band, cartesian, lines, referenceLines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useJob, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { studentT } from 'omai-engine/dists'
import {
  bayesianCorrelatedTTest,
  correctedResampledTTest,
  type BayesianCorrelatedResult,
} from 'omai-engine/learn/model-selection'
import { toFlat } from 'omai-engine/tensor'
import { contentStage } from '@/workers/stage'
import type { Comparison, ComparisonInput } from '../_shared/bayesian-comparison.stage'

const fmt = (v: number) => (Number.isFinite(v) ? formatNumber(Number(v.toPrecision(3))) : '—')
const FOLDS = 10
/** The correlation between fold differences that the correlated t-test assumes: the test fraction 1/K. */
const RHO = 1 / FOLDS
const GRID = 80
const CURVE = 241
const MAX_ROPE = 0.1
/** A posterior can be drawn when its scale is positive (it is 0 when every difference is equal). */
const drawable = (r: BayesianCorrelatedResult) => r.scale > 0 && Number.isFinite(r.scale)

/** The last result a job finished with, kept while a new one runs. */
function useLastResult<R>(result: R | undefined): R | undefined {
  const [held, setHeld] = useState<R | undefined>(result)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

/** A range that only grows while `key` stays the same, and starts again from `fit` when it changes. */
function useHeldRange(fit: readonly [number, number], key: string): [number, number] {
  const [held, setHeld] = useState({ key, range: [fit[0], fit[1]] as [number, number] })
  const next: [number, number] =
    held.key === key ? [Math.min(held.range[0], fit[0]), Math.max(held.range[1], fit[1])] : [fit[0], fit[1]]
  if (held.key !== key || next[0] !== held.range[0] || next[1] !== held.range[1]) setHeld({ key, range: next })
  return next
}

/**
 * The posterior of the mean difference in accuracy from the Bayesian correlated t-test on 10 repeats of 10-fold
 * cross-validation, with a draggable region of practical equivalence and the posterior that ignores the correlation.
 */
export function PosteriorWithRope() {
  const tk = useTokens()
  const [n, setN] = useState(200)
  const [handicap, setHandicap] = useState(0.15)
  const [rope, setRope] = useState(0.01)
  const [seed, setSeed] = useState(2)
  const stages = useMemo(
    () => [
      contentStage<undefined, Comparison>({
        name: 'cross-validating',
        module: 'comparing-learning-algorithms/_shared/bayesian-comparison',
        fn: 'bayesianComparison',
        input: (): ComparisonInput => ({ n, handicap, seed }),
      }),
    ],
    [n, handicap, seed],
  )
  const job = useJob<Comparison>({ stages, inputs: [stages] })
  // The shown differences, with the design they were made with (for the corrected test and the held axis).
  const made = useLastResult(job.phase === 'done' ? job.result : undefined)
  const stale = job.phase === 'running'
  const view = useMemo(() => {
    if (made === undefined) return null
    const { diffs, truth } = made
    const correlated = bayesianCorrelatedTTest(diffs, { rho: RHO, rope })
    const naive = bayesianCorrelatedTTest(diffs, { rho: 0, rope })
    const frequentist = correctedResampledTTest(diffs, {
      nTrain: (made.n * (FOLDS - 1)) / FOLDS,
      nTest: made.n / FOLDS,
    })
    const density = (r: BayesianCorrelatedResult, xs: readonly number[]) =>
      drawable(r) ? Array.from(toFlat(studentT(r.df, r.mean, r.scale).prob([...xs]))) : xs.map(() => 0)
    const xs = Array.from({ length: GRID + 1 }, (_, i) => -rope + (2 * rope * i) / GRID)
    // The curves span the correlated posterior's bulk, the rope and the truth.
    const spread = drawable(correlated) ? 5 * correlated.scale : 0.05
    const lo = Math.min(correlated.mean - spread, -rope, truth) - 0.005
    const hi = Math.max(correlated.mean + spread, rope, truth) + 0.005
    const grid = Array.from({ length: CURVE }, (_, i) => lo + ((hi - lo) * i) / (CURVE - 1))
    const curves = { correlated: density(correlated, grid), naive: density(naive, grid) }
    const peak = Math.max(...curves.correlated, ...curves.naive, 1)
    return {
      correlated,
      naive,
      frequentist,
      xs,
      ys: density(correlated, xs),
      grid,
      curves,
      range: [lo, hi] as const,
      peak,
    }
  }, [made, rope])
  // Held while the rope is dragged, so the axis does not move under the pointer.
  const xRange = useHeldRange(
    view?.range ?? [-0.05, 0.05],
    made === undefined ? '' : `${made.n}/${made.handicap}/${made.seed}`,
  )
  const truth = made?.truth ?? NaN
  const build = useCallback(
    (fig: Figure) => {
      const opacity = stale ? 0.4 : 1
      const layers =
        view === null
          ? []
          : [
              lines([
                ...(drawable(view.correlated)
                  ? [{ name: 'posterior, ρ = 0.1', x: view.grid, y: view.curves.correlated, colour: tk.tab0, opacity }]
                  : []),
                ...(drawable(view.naive)
                  ? [
                      {
                        name: 'posterior, ρ = 0',
                        x: view.grid,
                        y: view.curves.naive,
                        colour: tk.tab1,
                        dash: 'dashed' as const,
                        opacity,
                      },
                    ]
                  : []),
              ]),
              ...(rope > 0
                ? [
                    band([
                      {
                        name: 'mass in the rope',
                        x: view.xs,
                        lower: view.xs.map(() => 0),
                        upper: view.ys,
                        colour: tk.tab0,
                        opacity: 0.3,
                      },
                    ]),
                  ]
                : []),
              referenceLines({ x: [-rope] }, { colour: tk.muted, dash: 'dashed' }),
              referenceLines({ x: [{ value: truth, label: 'truth' }] }, { colour: tk.fg, dash: 'solid' }),
            ]
      return cartesian(layers, {
        figure: fig,
        x: { label: 'mean difference in accuracy, A minus B', limits: xRange },
        y: { label: 'posterior density', limits: [0, (view?.peak ?? 1) * 1.05] },
      })
    },
    [view, rope, truth, stale, xRange, tk],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Posterior probabilities around a region of practical equivalence"
      caption="One simulated data set of n rows from the circle problem: learner A is a depth-4 tree on the inputs, B the same tree on rotated inputs with added noise, so B is worse when the noise is positive and equal to A when it is 0. The solid curve is the posterior of the mean difference in accuracy from the Bayesian correlated t-test on the 100 fold differences of 10 repeats of 10-fold cross-validation, with correlation ρ = 1/10. The shaded area is its mass inside the region of practical equivalence (rope); drag the line at its right edge to resize it. The solid vertical line is the true mean difference, A's minus B's expected accuracy when trained on 9n/10 rows, estimated from 200 fresh training sets scored on 2000 fresh rows (Monte Carlo error about 0.004). The dashed curve sets ρ = 0, treating the 100 differences as independent: it is far narrower than the evidence supports."
      controls={
        <>
          <NumberField
            label="rows n"
            value={n}
            onChange={setN}
            min={60}
            max={600}
            integer
            ladder={[100, 200, 400]}
            slider={false}
          />
          <NumberField
            label="noise on B's inputs"
            value={handicap}
            onChange={setHandicap}
            min={0}
            max={1}
            ladder={[0, 0.15, 0.4]}
            slider={false}
          />
          <NumberField
            label="rope half-width"
            value={rope}
            onChange={setRope}
            min={0}
            max={MAX_ROPE}
            ladder={[0, 0.01, 0.02]}
            slider={false}
          />
          <NumberField label="data set" value={seed} onChange={setSeed} min={1} max={999} integer slider={false} />
        </>
      }
      readouts={[
        { label: 'correlated t-test (ρ = 0.1): P(B practically better)', value: fmt(view?.correlated.left ?? NaN) },
        { label: 'correlated t-test: P(practically equivalent)', value: fmt(view?.correlated.rope ?? NaN) },
        { label: 'correlated t-test: P(A practically better)', value: fmt(view?.correlated.right ?? NaN) },
        { label: 'ignoring the correlation (ρ = 0): P(A practically better)', value: fmt(view?.naive.right ?? NaN) },
        { label: 'corrected resampled t-test: p', value: fmt(view?.frequentist.pValue ?? NaN) },
        { label: 'true mean difference', value: fmt(truth) },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 280}
        narrowAspect={1.3}
        build={build}
        overlay={
          <DraggableLine
            axis="x"
            value={rope}
            onChange={(v) => setRope(Math.min(MAX_ROPE, Math.max(0, v)))}
            min={0}
            max={MAX_ROPE}
            label="rope"
          />
        }
      />
    </FigureFrame>
  )
}
