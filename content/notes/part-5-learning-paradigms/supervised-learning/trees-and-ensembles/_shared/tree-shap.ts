/**
 * SHAP values of a random forest on correlated features, for the shapley-additive-explanations-for-trees note. The
 * forest is omai's `randomForestRegressor`; path-dependent values come from omai's tree SHAP (`ensembleTreeShap` on
 * each tree's `treeModel` view) and interventional values from exact Shapley values (`shapleyValues`) of the
 * interventional game (`interventionalValue`) against background rows.
 */
import { ensembleTreeShap, interventionalValue, shapleyValues } from 'omai-engine/explain'
import { randomForestRegressor } from 'omai-engine/ensembles'
import { keyFromPath, normal } from 'omai-engine/random'
import { type Tensor, tensor, toFlat } from 'omai-engine/tensor'
import { treeModel } from 'omai-engine/trees'

export const SHAP_FEATURES = ['$x_1$ (cause)', '$x_2$ (proxy of $x_1$)', '$x_3$ (cause)']

/** The regression function: x₂ never enters it. */
export const shapTruth = (x: readonly number[]) => 2 * Math.max(0, x[0]) + x[2]

export type ShapInput = {
  /** Correlation of x₂ with x₁. */
  rho: number
  /** Features tried at each split (3 = bagged trees). */
  maxFeatures: number
  n: number
  trees: number
  explained: number
  background: number
  seed: number
}

export type ShapResult = {
  /** Explained rows and their SHAP values, phi[method][row][feature]; method 0 path-dependent, 1 interventional. */
  x: number[][]
  phi: number[][][]
  /** Mean |phi| per method and feature. */
  meanAbs: number[][]
  /** Base values v(∅) of the two methods. */
  base: number[]
  /** Largest |Σ_j phi_j − (f(x) − v(∅))| over the explained rows, per method. */
  efficiencyGap: number[]
  /** Share of the forest's splits on each feature. */
  splitShare: number[]
}

/** n rows with x₁, x₃ standard normal, x₂ = ρ x₁ + √(1 − ρ²) z, and y = 2 max(0, x₁) + x₃ + 0.3 ε. */
export function shapRows(rho: number, n: number, seed: number, part: number) {
  const e = toFlat(normal(keyFromPath(seed, part), [n, 4]))
  const x = Array.from({ length: n }, (_, i) => {
    const x1 = e[4 * i]
    return [x1, rho * x1 + Math.sqrt(1 - rho * rho) * e[4 * i + 1], e[4 * i + 2]]
  })
  return { x, y: x.map((r, i) => shapTruth(r) + 0.3 * e[4 * i + 3]) }
}

export function shapStudy(input: ShapInput, progress: (f: number) => void = () => {}): ShapResult {
  const { rho, maxFeatures, n, trees, explained, background, seed } = input
  const train = shapRows(rho, n, seed, 1)
  const forest = randomForestRegressor({ nEstimators: trees, maxFeatures, minSamplesLeaf: 5 }).fit(train, {
    key: keyFromPath(seed, 2),
  })
  progress(0.3)
  const models = forest.params.trees.map((t) => treeModel(t))
  const rows = train.x.slice(0, explained)
  const path = ensembleTreeShap(models, rows)
  const predict = (q: Tensor) => tensor(Array.from(toFlat(forest.predict(q))))
  const back = train.x.slice(explained, explained + background)
  const interventional = rows.map((r, i) => {
    if (i % 20 === 0) progress(0.3 + (0.65 * i) / rows.length)
    return shapleyValues(interventionalValue(predict, r, back), 3)
  })
  const f = Array.from(toFlat(forest.predict(rows)))
  const backMean = toFlat(forest.predict(back)).reduce((a, v) => a + v, 0) / back.length
  const phi = [path.values.map((r) => [...r]), interventional]
  const base = [path.baseValue, backMean]
  const counts = [0, 0, 0]
  for (const t of forest.params.trees)
    for (let k = 0; k < t.feature.length; k++) if (t.left[k] >= 0) counts[t.feature[k]] += 1
  const totalSplits = counts.reduce((a, v) => a + v, 0)
  return {
    x: rows,
    phi,
    meanAbs: phi.map((p) => [0, 1, 2].map((j) => p.reduce((a, r) => a + Math.abs(r[j]), 0) / p.length)),
    base,
    efficiencyGap: phi.map((p, m) => Math.max(...p.map((r, i) => Math.abs(r[0] + r[1] + r[2] - (f[i] - base[m]))))),
    splitShare: counts.map((c) => c / totalSplits),
  }
}
