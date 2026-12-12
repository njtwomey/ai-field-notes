/**
 * Random-forest studies for the figures of this category, all on omai's forests: a classification forest on two moons
 * with every tree's class-1 probability on a grid (to average the first B), and the forest read as an adaptive
 * nearest-neighbour rule, the weight each training row carries in the prediction at a query point.
 */
import { generate } from 'omai-engine/data'
import { moons } from 'omai-engine/datasets'
import { randomForestClassifier } from 'omai-engine/ensembles'
import { keyFromPath } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'
import { applyTree, type FittedTree } from 'omai-engine/trees'

export const SURFACE_GRID = Array.from({ length: 61 }, (_, i) => -1.6 + (4.2 * i) / 60)
export const SURFACE_GRID_Y = Array.from({ length: 61 }, (_, i) => -1.2 + (3 * i) / 60)

export type SurfaceInput = { trees: number; minLeaf: number; seed: number }

export type SurfaceResult = {
  x: number[][]
  y: number[]
  trees: FittedTree[]
  /** bags[t][i]: how many times training row i is in tree t's bootstrap sample. */
  bags: number[][]
  /** leaves[t][i]: the leaf training row i reaches in tree t. */
  leaves: number[][]
  /** grid[t][r * 61 + c]: tree t's probability of class 1 at (SURFACE_GRID[c], SURFACE_GRID_Y[r]). */
  grid: number[][]
  oobAccuracy: number
}

/** Class-1 probability of each leaf of a classification tree (its bootstrap class counts, normalised). */
function leafProbability(tree: FittedTree): number[] {
  const k = tree.classes.indexOf(1)
  return tree.value.map((v) => {
    const total = v.reduce((a, c) => a + c, 0)
    return k < 0 || total === 0 ? 0 : v[k] / total
  })
}

/**
 * A random forest (omai's `randomForestClassifier`, run as a session so each tree's bootstrap counts can be read) on
 * 200 two-moons points with noise 0.3.
 */
export function forestSurface(input: SurfaceInput, progress: (f: number) => void = () => {}): SurfaceResult {
  const data = generate(moons, { knobs: { n: 200, noise: 0.3 }, key: keyFromPath(input.seed, 31) }).data
  const flat = toFlat(data.x)
  const x = Array.from({ length: flat.length / 2 }, (_, i) => [flat[2 * i], flat[2 * i + 1]])
  const y = toFlat(data.y)
  const session = randomForestClassifier({ nEstimators: input.trees, minSamplesLeaf: input.minLeaf }).session(
    { x, y },
    { key: keyFromPath(input.seed, 32), past: false },
  )
  session.advance({ steps: input.trees })
  progress(0.5)
  const fitted = session.fittedAt(session.t)
  const trees = fitted.params.trees
  const cells = SURFACE_GRID_Y.flatMap((b) => SURFACE_GRID.map((a) => [a, b]))
  const grid = trees.map((tree) => {
    const p = leafProbability(tree)
    return Array.from(applyTree(tree, cells), (leaf) => p[leaf])
  })
  progress(0.9)
  return {
    x,
    y,
    trees,
    bags: session.state.bags.map((b) => Array.from(b)),
    leaves: trees.map((tree) => Array.from(applyTree(tree, x))),
    grid,
    oobAccuracy: fitted.params.oobScore ?? Number.NaN,
  }
}

/**
 * The weight of each training row in the first B trees' prediction at a query point: in each tree, the query's leaf
 * shares its value equally among the bootstrap copies of the rows in it, so w_i = (1/B) Σ_t c_ti 1[leaf_t(x_i) =
 * leaf_t(q)] / Σ_j c_tj 1[leaf_t(x_j) = leaf_t(q)]. The weights sum to one and the forest's probability of class 1 is
 * Σ_i w_i y_i.
 */
export function forestWeights(run: SurfaceResult, query: readonly number[], B: number): number[] {
  const w = new Array<number>(run.x.length).fill(0)
  const used = Math.min(B, run.trees.length)
  for (let t = 0; t < used; t++) {
    const leaf = applyTree(run.trees[t], [[...query]])[0]
    let total = 0
    run.leaves[t].forEach((l, i) => {
      if (l === leaf) total += run.bags[t][i]
    })
    if (total === 0) continue
    run.leaves[t].forEach((l, i) => {
      if (l === leaf) w[i] += run.bags[t][i] / total / used
    })
  }
  return w
}
