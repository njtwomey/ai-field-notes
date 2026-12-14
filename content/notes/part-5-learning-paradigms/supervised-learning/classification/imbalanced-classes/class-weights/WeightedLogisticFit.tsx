import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, Toggle, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { normal } from 'omai-engine/dists'
import { linearModel } from 'omai-engine/linear'
import { expit } from 'omai-engine/numerics/special'
import { Generator } from 'omai-engine/random'
import { linspace, toFlat } from 'omai-engine/tensor'

const N = 10000
const D = 2
const S = toFlat(linspace(-4, 6, 201))

/** Logistic regression on one feature with weight w on the positives, by the engine's binomial GLM. [slope, intercept]. */
function fitWeighted(rows: number[][], y: number[], weight: number): [number, number] {
  const fit = linearModel({ family: 'binomial', alpha: 0 }).fit({
    x: rows,
    y,
    weights: y.map((label) => (label === 1 ? weight : 1)),
  })
  return [fit.params.coef[0], fit.params.intercept]
}

/** σ(a s + b) on the score grid, one vector call. */
const logisticCurve = (a: number, b: number) => toFlat(expit(S.map((v) => a * v + b)))

/**
 * Logistic regression fitted with and without a weight w on the positive class. Under a well-specified model the
 * weight moves only the intercept, by log w; with unequal class variances the model is misspecified and the slope
 * moves too.
 */
export function WeightedLogisticFit() {
  const t = useTokens()
  const { values: state, set } = useParams({ pi: 0.05, w: 19, misspecified: false as boolean })

  const sdPositive = state.misspecified ? 0.5 : 1
  const data = useMemo(() => {
    const g = new Generator(11)
    const u = toFlat(g.uniform([N]))
    const z = toFlat(g.normal([N]))
    const y = u.map((v): number => (v < state.pi ? 1 : 0))
    const s = z.map((v, i) => (y[i] === 1 ? D + sdPositive * v : v))
    return { s, y, rows: s.map((v) => [v]) }
  }, [state.pi, sdPositive])

  const plain = useMemo(() => fitWeighted(data.rows, data.y, 1), [data])
  const weighted = useMemo(() => fitWeighted(data.rows, data.y, state.w), [data, state.w])
  const shift = Math.log(state.w)

  const truth = useMemo(() => {
    const pos = toFlat(normal(D, sdPositive).prob(S))
    const neg = toFlat(normal(0, 1).prob(S))
    return pos.map((p, i) => (state.pi * p) / (state.pi * p + (1 - state.pi) * neg[i]))
  }, [state.pi, sdPositive])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([
            {
              name: 'data',
              x: data.s,
              y: data.y.map((v) => (v === 1 ? 1.02 : -0.02)),
              colour: t.muted,
              size: 4,
              opacity: 0.7,
            },
          ]),
          lines([
            { name: 'true posterior', x: S, y: truth, dash: 'dashed', colour: t.muted, width: 1, opacity: 0.7 },
            { name: 'unweighted fit', x: S, y: logisticCurve(plain[0], plain[1]), colour: t.tab0 },
            { name: 'weighted fit', x: S, y: logisticCurve(weighted[0], weighted[1]), colour: t.tab1 },
            {
              name: 'weighted, intercept $- \\log w$',
              x: S,
              y: logisticCurve(weighted[0], weighted[1] - shift),
              colour: t.tab2,
              dash: 'dashed',
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'score $s$', limits: [-4, 6] },
          y: { label: '$P(y = 1 \\mid s)$', limits: [-0.05, 1.05] },
        },
      ),
    [data, truth, plain, weighted, shift, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Class weights move the intercept"
      caption={`${N} simulated scores: negatives $\\Gauss(0, 1)$, positives $\\Gauss(2, \\sigma^2)$. Logistic regression is fitted without weights and with weight $w$ on each positive. With $\\sigma = 1$ the true posterior is logistic, the two fits have the same slope, and subtracting $\\log w$ from the weighted intercept recovers the unweighted curve. Switch on the misspecified model ($\\sigma = 0.5$): the true posterior is no longer logistic, and the weight now changes the slope too.`}
      controls={
        <>
          <NumberField
            label="prevalence $\pi$"
            value={state.pi}
            onChange={(v) => set({ pi: v })}
            min={0.01}
            max={0.3}
            step={0.01}
          />
          <NumberField
            label="weight on positives $w$"
            value={state.w}
            onChange={(v) => set({ w: v })}
            min={1}
            max={100}
            step={1}
            integer
          />
          <Toggle
            label="misspecified ($\sigma = 0.5$)"
            value={state.misspecified}
            onChange={(v) => set({ misspecified: v })}
          />
        </>
      }
      readouts={[
        { label: 'positives', value: String(data.y.reduce((a, b) => a + b, 0)) },
        { label: 'unweighted slope, intercept', value: `${formatNumber(plain[0])}, ${formatNumber(plain[1])}` },
        { label: 'weighted slope, intercept', value: `${formatNumber(weighted[0])}, ${formatNumber(weighted[1])}` },
        { label: 'intercept change', value: formatNumber(weighted[1] - plain[1]) },
        { label: '$\\log w$', value: formatNumber(shift) },
      ]}
    >
      <ResponsiveChart aspect={720 / 340} narrowAspect={1.2} build={build} />
    </FigureFrame>
  )
}
