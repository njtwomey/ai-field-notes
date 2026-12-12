/**
 * The spline figure's helpers: a monotone rational-quadratic spline given by its knots and knot derivatives (as a reader
 * drags them), turned into the unconstrained parameters of the engine's `bijectors.rationalQuadraticSplineMap`
 * (log bin widths and heights for its softmax, inverse-softplus derivatives, no minimum bin size), and evaluated
 * forwards, backwards and as the density of y = g(z) for a standard normal z.
 */
import { bijectors } from 'omai-engine/dists'
import { item, tensor, toFlat } from 'omai-engine/tensor'

/** A knot (x, y). */
export type Knot = readonly [number, number]

/** How the interior knot derivatives are set. */
export type DerivativeRule = 'harmonic' | 'unit'

/**
 * The derivative at each knot: 1 at the two ends (to match the identity tails) and, inside, either 1 or the harmonic
 * mean of the slopes of the two neighbouring bins (the shape-preserving choice of monotone cubic interpolation).
 */
export function knotDerivatives(knots: readonly Knot[], rule: DerivativeRule): number[] {
  const slopes = knots.slice(1).map((k, i) => (k[1] - (knots[i]?.[1] ?? 0)) / (k[0] - (knots[i]?.[0] ?? 0)))
  return knots.map((_, i) => {
    if (i === 0 || i === knots.length - 1 || rule === 'unit') return 1
    const a = slopes[i - 1] ?? 1
    const b = slopes[i] ?? 1
    return (2 * a * b) / (a + b)
  })
}

/** The engine's spline parameters and options for knots on [-bound, bound] (first and last knot at the corners). */
export function splineParameters(knots: readonly Knot[], derivatives: readonly number[]) {
  const bound = knots[knots.length - 1]?.[0] ?? 1
  const widths = knots.slice(1).map((k, i) => Math.log((k[0] - (knots[i]?.[0] ?? 0)) / (2 * bound)))
  const heights = knots.slice(1).map((k, i) => Math.log((k[1] - (knots[i]?.[1] ?? 0)) / (2 * bound)))
  // softplus(r) = d, so r = log(e^d − 1).
  const raw = derivatives.slice(1, -1).map((d) => Math.log(Math.expm1(d)))
  return {
    parameters: { widths: tensor(widths), heights: tensor(heights), derivatives: tensor(raw) },
    options: { bound, minBinSize: 0, minDerivative: 0 },
  }
}

/** The spline g, its log-derivative and the density of g(z), z ~ N(0, 1), on a grid of `n` points over [lo, hi]. */
export function splineCurves(
  knots: readonly Knot[],
  derivatives: readonly number[],
  lo: number,
  hi: number,
  n: number,
) {
  const { parameters, options } = splineParameters(knots, derivatives)
  const xs = Array.from({ length: n }, (_, i) => lo + ((hi - lo) * i) / (n - 1))
  const forward = bijectors.rationalQuadraticSplineMap(tensor(xs), parameters, false, options)
  const backward = bijectors.rationalQuadraticSplineMap(tensor(xs), parameters, true, options)
  const preimage = toFlat(backward.value)
  // p_y(y) = N(g⁻¹(y)) / g′(g⁻¹(y)); the engine returns the forward log-derivative at the preimage.
  const logDerivAtPreimage = toFlat(backward.logDerivative)
  return {
    xs,
    ys: toFlat(forward.value),
    logDerivative: toFlat(forward.logDerivative),
    density: preimage.map((z, i) =>
      Math.exp(-0.5 * z * z - 0.5 * Math.log(2 * Math.PI) - (logDerivAtPreimage[i] ?? 0)),
    ),
  }
}

/** g(x), log g′(x) and the round trip g⁻¹(g(x)) at one point. */
export function splineAt(knots: readonly Knot[], derivatives: readonly number[], x: number) {
  const { parameters, options } = splineParameters(knots, derivatives)
  const f = bijectors.rationalQuadraticSplineMap(x, parameters, false, options)
  const y = item(f.value)
  const back = item(bijectors.rationalQuadraticSplineMap(y, parameters, true, options).value)
  return { y, logDerivative: item(f.logDerivative), back }
}
