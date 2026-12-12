/**
 * The leave-one-out study of the kernel-ridge-regression note, composed from engine calls: a noisy sinc sample from
 * `sincCurve`, kernel ridge regression (`kernelRidge`), its exact leave-one-out predictions and leverages from one
 * inverse (`looPredictions`, `looPress`, `hatDiagonal`), and, at a few penalties, the brute-force check that refits
 * the model n times with one point held out.
 */
import { generate } from 'omai-engine/data'
import { sincCurve } from 'omai-engine/datasets'
import { hatDiagonal, kernelRidge, looPredictions, looPress } from 'omai-engine/kernel-methods'
import { gram, rbfKernel } from 'omai-engine/kernels'
import { keyFromPath } from 'omai-engine/random'
import { linspace, toFlat } from 'omai-engine/tensor'

export const RANGE: [number, number] = [-5, 5]
export const GRID = toFlat(linspace(RANGE[0], RANGE[1], 201))
/** log₁₀ λ of the penalty sweep and of the brute-force checks. */
export const LOG_LAMBDA = toFlat(linspace(-4, 1, 51))
export const CHECKS = [-4, -3, -2, -1, 0, 1]

/** The settings of the study. */
export interface LooSetting {
  readonly n: number
  readonly noise: number
  readonly seed: number
  readonly lengthScale: number
}

/** The data, the Gram matrix and the penalty sweep: leave-one-out and training mean squared errors against λ. */
export function looSweep(s: LooSetting) {
  const { data } = generate(sincCurve, { knobs: { n: s.n, noise: s.noise }, key: keyFromPath(0, s.seed) })
  const x = toFlat(data.x)
  const y = toFlat(data.y)
  const rows = x.map((v) => [v])
  const kernel = rbfKernel({ lengthScale: s.lengthScale })
  const K = gram(kernel, rows)
  const n = x.length
  const loo = LOG_LAMBDA.map((l) => looPress(K, y, 10 ** l) / n)
  const train = LOG_LAMBDA.map((l) => {
    const lambda = 10 ** l
    const h = toFlat(hatDiagonal(K, lambda))
    // y − ŷ = λ (K + λI)⁻¹ y, so the training residual is the leave-one-out residual times 1 − H_ii.
    const looHat = toFlat(looPredictions(K, y, lambda))
    return y.reduce((acc, v, i) => acc + ((v - looHat[i]) * (1 - h[i])) ** 2, 0) / n
  })
  const best = LOG_LAMBDA[loo.indexOf(Math.min(...loo))]
  return { x, y, rows, kernel, K, loo, train, best }
}

/** The fit at one penalty: the curve, the leave-one-out predictions, the leverages and the effective degrees of freedom. */
export function looAt(sweep: ReturnType<typeof looSweep>, lambda: number) {
  const model = kernelRidge.with({ kernel: sweep.kernel, alpha: lambda }).fit({ x: sweep.rows, y: sweep.y })
  const h = toFlat(hatDiagonal(sweep.K, lambda))
  return {
    curve: toFlat(model.predict(GRID.map((v) => [v]))),
    loo: toFlat(looPredictions(sweep.K, sweep.y, lambda)),
    df: h.reduce((a, b) => a + b, 0),
    looMse: looPress(sweep.K, sweep.y, lambda) / sweep.y.length,
  }
}

/** Leave-one-out mean squared error by brute force: n fits, each without one point, at every penalty of CHECKS. */
export function bruteForce(sweep: ReturnType<typeof looSweep>): number[] {
  const n = sweep.y.length
  return CHECKS.map((l) => {
    let sse = 0
    for (let i = 0; i < n; i++) {
      const keep = sweep.rows.flatMap((_, j) => (j === i ? [] : [j]))
      const model = kernelRidge
        .with({ kernel: sweep.kernel, alpha: 10 ** l })
        .fit({ x: keep.map((j) => sweep.rows[j]), y: keep.map((j) => sweep.y[j]) })
      sse += (sweep.y[i] - toFlat(model.predict([sweep.rows[i]]))[0]) ** 2
    }
    return sse / n
  })
}
