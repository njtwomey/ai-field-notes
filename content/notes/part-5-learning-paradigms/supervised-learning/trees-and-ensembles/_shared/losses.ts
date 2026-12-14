/**
 * The loss comparison of the gradient-boosting figures: one noisy sine sample with a fraction of large upward outliers,
 * and omai's gradient boosting fitted to it under the squared, absolute, Huber and quantile losses.
 */
import { gradientBoostingRegressor, type RegressionLoss } from 'omai-engine/ensembles'
import { Generator, keyFromPath } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'

export const LOSS_N = 200
export const LOSS_GRID = Array.from({ length: 201 }, (_, i) => (i / 200) * 2 * Math.PI)
export const lossTruth = (x: number) => Math.sin(x)

export type LossInput = { outliers: number; tau: number; huberAlpha: number; rounds: number; seed: number }

export type LossFit = { loss: RegressionLoss; label: string; curve: number[]; error: number }

export type LossResult = { x: number[]; y: number[]; outlier: boolean[]; fits: LossFit[] }

/**
 * Draw x uniform on [0, 2π] and y = sin x + N(0, 0.3²); a fraction of rows (chosen at random) get 3 to 6 added. Fit
 * gradient boosting (depth-3 trees with at least 10 rows per leaf, learning rate 0.1) under four losses and report each fit's root mean squared
 * distance from sin x on a grid.
 */
export function lossFits(input: LossInput, progress: (f: number) => void = () => {}): LossResult {
  const g = new Generator(keyFromPath(input.seed, 21))
  const u = toFlat(g.uniform([LOSS_N]))
  const e = toFlat(g.normal([LOSS_N]))
  const pick = toFlat(g.uniform([LOSS_N]))
  const jump = toFlat(g.uniform([LOSS_N]))
  const x = u.map((v) => 2 * Math.PI * v)
  const outlier = pick.map((p) => p < input.outliers)
  const y = x.map((v, i) => lossTruth(v) + 0.3 * e[i] + (outlier[i] ? 3 + 3 * jump[i] : 0))
  const rows = x.map((v) => [v])
  const gridRows = LOSS_GRID.map((v) => [v])
  const specs: { loss: RegressionLoss; label: string; alpha?: number }[] = [
    { loss: 'squared_error', label: 'squared' },
    { loss: 'absolute_error', label: 'absolute' },
    { loss: 'huber', label: `Huber $\\alpha = ${input.huberAlpha}$`, alpha: input.huberAlpha },
    { loss: 'quantile', label: `quantile $\\tau = ${input.tau}$`, alpha: input.tau },
  ]
  const fits = specs.map((s, k) => {
    const model = gradientBoostingRegressor({
      loss: s.loss,
      nEstimators: input.rounds,
      learningRate: 0.1,
      maxDepth: 3,
      minSamplesLeaf: 10,
      ...(s.alpha === undefined ? {} : { alpha: s.alpha }),
    }).fit({ x: rows, y }, { key: keyFromPath(input.seed, 22, k) })
    const curve = toFlat(model.predict(gridRows))
    const error = Math.sqrt(curve.reduce((a, c, i) => a + (c - lossTruth(LOSS_GRID[i])) ** 2, 0) / curve.length)
    progress((k + 1) / specs.length)
    return { loss: s.loss, label: s.label, curve, error }
  })
  return { x, y, outlier, fits }
}
