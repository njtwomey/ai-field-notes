import { useCallback, useMemo } from 'react'
import { cartesian, histogram, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, Toggle, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { BASE_NAMES, SCHEMES, STACK_GRID, STACK_RANGE, stackingStudy, stackTruth } from '../_shared/stacking'

const SHORT = ['linear', '1-NN', '8-NN', 'tree']
const OFFSET = [-0.27, 0, 0.27]
const baseOfTick = (v: number) => SHORT[Math.round(v)] ?? ''

/**
 * Stacking weights for four regression models fitted three ways: on in-sample predictions, on one held-out split
 * (blending) and on K-fold out-of-fold predictions; with non-negative or unconstrained least squares.
 */
export function StackingWeights() {
  const t = useTokens()
  const { values, set } = useParams({
    n: 120,
    noise: 0.3,
    folds: 5,
    holdout: 0.3,
    nonNegative: true as boolean,
    seed: 2,
  })
  const run = useMemo(() => stackingStudy(values), [values])
  const colours = useMemo(() => [t.tab3, t.tab1, t.tab2], [t])

  const buildFit = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([{ name: 'training points', x: run.x, y: run.y, colour: t.muted, size: 3 }]),
          lines([
            {
              name: 'true curve',
              x: STACK_GRID,
              y: STACK_GRID.map(stackTruth),
              colour: t.fg,
              width: 1,
              dash: 'dashed',
            },
            ...SCHEMES.map((s, k) => ({
              name: `stack, ${s}`,
              x: STACK_GRID,
              y: run.curves[k],
              colour: colours[k],
              width: k === 2 ? 2 : 1.2,
            })),
          ]),
        ],
        { figure: fig, x: { label: '$x$', limits: STACK_RANGE }, y: { label: '$y$' } },
      ),
    [run, t, colours],
  )

  const buildWeights = useCallback(
    (fig: Figure) => {
      const all = run.weights.flat()
      const lo = Math.min(0, ...all) - 0.05
      const hi = Math.max(1, ...all) + 0.05
      return cartesian(
        SCHEMES.map((s, k) => {
          const xs = BASE_NAMES.map((_, l) => l + OFFSET[k])
          return histogram(xs, {
            bins: xs.flatMap((x) => [x - 0.12, x + 0.12]),
            weights: run.weights[k],
            name: s,
            colour: colours[k],
            opacity: 0.85,
          })
        }),
        {
          figure: fig,
          x: { label: 'base model', limits: [-0.5, 3.5], format: baseOfTick, ticks: { interval: 1 } },
          y: { label: 'weight', limits: [lo, hi] },
        },
      )
    },
    [run, colours],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Where the meta-model's training data comes from"
      caption={`A linear model, 1- and 8-nearest-neighbour regressors and a depth-2 tree (all omai estimators) fitted to points (grey) from a curve with a trend, a step and a wiggle (dashed ink). Right: least-squares weights of the four models, fitted to the models' in-sample predictions (amber), to their predictions on a held-out ${Math.round(100 * values.holdout)}% (blending, orange), or to their ${values.folds}-fold out-of-fold predictions (crossValPredict, green). In-sample, the 1-nearest-neighbour model reproduces every target, so it takes all the weight, and the stack inherits its noise. Out-of-fold weights go to the models that predict unseen points well. Left: the three stacked curves, in the same colours. Switch off the non-negativity constraint to see correlated models take weights of opposite sign.`}
      controls={
        <>
          <NumberField
            label="training points $n$"
            value={values.n}
            onChange={(v) => set({ n: v })}
            min={30}
            max={400}
            step={1}
            integer
            ladder={[40, 120, 400]}
          />
          <NumberField
            label="noise standard deviation"
            value={values.noise}
            onChange={(v) => set({ noise: v })}
            min={0.05}
            max={1}
            step={0.05}
          />
          <NumberField
            label="folds $K$"
            value={values.folds}
            onChange={(v) => set({ folds: v })}
            min={2}
            max={20}
            step={1}
            integer
            ladder={[2, 5, 10]}
          />
          <NumberField
            label="blending hold-out fraction"
            value={values.holdout}
            onChange={(v) => set({ holdout: v })}
            min={0.1}
            max={0.6}
            step={0.05}
          />
          <Toggle label="non-negative weights" value={values.nonNegative} onChange={(v) => set({ nonNegative: v })} />
          <NumberField
            label="seed"
            value={values.seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={99}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        ...BASE_NAMES.map((name, l) => ({ label: `test MSE, ${name}`, value: formatNumber(run.baseMse[l]) })),
        ...SCHEMES.map((s, k) => ({ label: `test MSE, stack (${s})`, value: formatNumber(run.stackMse[k]) })),
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart aspect={4 / 3} build={buildFit} />
        <ResponsiveChart aspect={4 / 3} build={buildWeights} />
      </div>
    </FigureFrame>
  )
}
