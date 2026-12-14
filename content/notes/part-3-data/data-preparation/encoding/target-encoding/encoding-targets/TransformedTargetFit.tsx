import { useCallback, useMemo } from 'react'
import { band, cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Choice } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { bijectors, gamma } from 'omai-engine/dists'
import type { Bijector } from 'omai-engine/dists/bijectors'
import { transformed } from 'omai-engine/dists/compose'
import { splineFeatures } from 'omai-engine/learn/preprocessing'
import { linearModel } from 'omai-engine/linear'
import { Generator, keyFromPath } from 'omai-engine/random'
import { boxcox } from 'omai-engine/stats'
import { toFlat } from 'omai-engine/tensor'

type TargetMap = 'none' | 'log' | 'box-cox'
const MAPS: { value: TargetMap; label: string }[] = [
  { value: 'none', label: 'none: fit $y$' },
  { value: 'log', label: '$\\log y$' },
  { value: 'box-cox', label: 'Box–Cox' },
]
const GRID = Array.from({ length: 101 }, (_, i) => i / 100)
const average = (v: ArrayLike<number>) => Array.from(v).reduce((a, b) => a + b, 0) / v.length
/** The true mean of y at x: log μ = 0.5 + 0.8x + 0.6 sin 3πx. */
const trueMean = (x: number) => Math.exp(0.5 + 0.8 * x + 0.6 * Math.sin(3 * Math.PI * x))

/**
 * n gamma responses at sorted uniform x on [0, 1], with mean μ(x) and coefficient of variation `noise` (shape
 * 1/noise², rate shape/μ).
 */
function gammaDraws(part: string, n: number, noise: number) {
  const g = new Generator(keyFromPath(0, 'encoding-targets', part))
  const x = Array.from(g.uniform([n]).data).sort((a, b) => a - b)
  const shape = 1 / (noise * noise)
  const y = Array.from(
    toFlat(
      gamma(
        shape,
        x.map((v) => shape / trueMean(v)),
      ).sample(g.nextKey()),
    ),
  )
  return { x, y, f: x.map(trueMean) }
}

/** A regression on a transformed target, mapped back to y: the median, the mean, and the 90% predictive band. */
export function TransformedTargetFit() {
  const { values, set } = useParams({ map: 'log' as TargetMap, noise: 0.6 })
  const { map, noise } = values
  const view = useMemo(() => {
    const train = gammaDraws('train', 300, noise)
    const test = gammaDraws('test', 2000, noise)
    const column = (v: readonly number[]) => v.map((u) => [u])
    // Cubic spline features of x (8 knots), and least squares on the transformed target z = g(y).
    const encoder = splineFeatures({ nKnots: 8, includeBias: false }).fit({ x: column(train.x) })
    let z = train.y
    let inverse: Bijector[] = []
    if (map === 'log') {
      z = train.y.map(Math.log)
      inverse = [bijectors.exp()]
    } else if (map === 'box-cox') {
      // λ by maximum likelihood; the inverse is (1 + λz)^(1/λ), or exp at λ = 0.
      const { transformed: bz, lambda } = boxcox(train.y)
      z = Array.from(toFlat(bz))
      inverse = lambda === 0 ? [bijectors.exp()] : [bijectors.affine(1, lambda), bijectors.power(1 / lambda)]
    }
    const model = linearModel({ alpha: 0 }).fit({ x: encoder.transform(column(train.x)), y: z })
    // The Gaussian predictive of z, pushed back through the inverse transform.
    const predictive = (x: readonly number[]) => {
      const base = model.predictDistribution(encoder.transform(column(x)))
      return inverse.length === 0 ? base : transformed(base, inverse)
    }
    const onGrid = predictive(GRID)
    const onTest = predictive(test.x)
    const median = (law: typeof onGrid) => Array.from(toFlat(law.ppf(0.5)))
    return {
      train,
      truth: GRID.map(trueMean),
      point: median(onGrid),
      expected: Array.from(toFlat(onGrid.mean())),
      lo: Array.from(toFlat(onGrid.ppf(0.05))),
      hi: Array.from(toFlat(onGrid.ppf(0.95))),
      trueMean: average(test.f),
      pointMean: average(median(onTest)),
      expectedMean: average(toFlat(onTest.mean())),
    }
  }, [map, noise])
  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          band([
            { name: '90% predictive band', x: GRID, lower: view.lo, upper: view.hi, colour: t.tab2, opacity: 0.18 },
          ]),
          points([{ name: 'training data', x: view.train.x, y: view.train.y, colour: t.muted }]),
          lines([
            { name: 'true mean', x: GRID, y: view.truth, colour: t.fg, dash: 'dashed' },
            { name: 'point prediction (inverse transform)', x: GRID, y: view.point, colour: t.tab0 },
            { name: 'predictive mean', x: GRID, y: view.expected, colour: t.tab1 },
          ]),
        ],
        { figure: fig, x: { label: '$x$', limits: [0, 1] }, y: { label: '$y$', limits: [-4, 14] } },
      ),
    [view, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Back-transforming a transformed target"
      caption="300 positive, right-skewed responses (grey): gamma-distributed with a mean that varies with $x$ (ink, dashed). A regression on cubic spline features of $x$ is fitted to $y$, to $\log y$, or to a Box–Cox transform of $y$, and mapped back. The point prediction (blue) is the inverse transform of the fitted value: for a log target that is the median of $y$, which lies below the mean. The predictive mean (orange) pushes the whole fitted distribution back through the inverse transform. The green band is the 90% predictive interval: fitting $y$ directly gives a symmetric Gaussian band that runs below zero, which a positive quantity cannot do. Raising the noise widens the gap between median and mean. Averages are over 2000 test points."
      controls={
        <>
          <Choice label="target transform" value={map} options={MAPS} onChange={(v) => set({ map: v })} />
          <NumberField
            label="noise (coefficient of variation)"
            value={noise}
            onChange={(v) => set({ noise: v })}
            min={0.1}
            max={0.8}
            step={0.05}
          />
        </>
      }
      readouts={[
        { label: 'average true mean', value: formatNumber(view.trueMean) },
        { label: 'average point prediction', value: formatNumber(view.pointMean) },
        { label: 'average predictive mean', value: formatNumber(view.expectedMean) },
      ]}
    >
      <ResponsiveChart aspect={2} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
