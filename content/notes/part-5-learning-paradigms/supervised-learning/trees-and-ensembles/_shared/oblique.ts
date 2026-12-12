/**
 * Oblique and soft decision trees for the oblique-and-soft-decision-trees note, composed on omai. The data are two
 * Gaussian classes (omai's `gaussianClasses`) whose boundary is a line at a chosen angle. Three depth-2 trees are fitted:
 * an axis-aligned CART tree (`decisionTreeClassifier`); an oblique tree grown greedily by fitting a logistic regression
 * (`linearModel`, binomial) at each node and splitting on its boundary; and a soft tree started from the oblique tree
 * and refined jointly by L-BFGS (`lbfgs`, gradients by autodiff) on the log loss at a fixed temperature. The soft tree
 * stands in for a missing engine estimator (see OMAI_ENGINE_GAPS.md, trees-and-ensembles-3).
 */
import { gaussianClasses } from 'omai-engine/datasets'
import { linearModel } from 'omai-engine/linear'
import { binaryCrossEntropy } from 'omai-engine/losses'
import { lbfgs } from 'omai-engine/optim'
import { keyFromPath } from 'omai-engine/random'
import {
  add,
  div,
  matmul,
  mul,
  sigmoid,
  sqrt,
  square,
  sub,
  sum,
  take,
  tensor,
  toFlat,
  type Value,
} from 'omai-engine/tensor'
import { decisionTreeClassifier, leafCount } from 'omai-engine/trees'

/** Half-width of the square the figure shows. */
export const OBLIQUE_BOX = 3
/** Grid on which the class-1 probability of each tree is evaluated, rows bottom-up. */
export const OBLIQUE_GRID = Array.from({ length: 61 }, (_, i) => -OBLIQUE_BOX + (2 * OBLIQUE_BOX * i) / 60)
/** Distance of each class mean from the origin. */
export const MEAN_RADIUS = 0.9

/** A depth-2 oblique tree: three linear splits (unit normal w, offset t; left when w·x ≤ t) and four leaf logits. */
export type ObliqueTree = {
  /** w[k] = [w1, w2] with |w| = 1, for nodes 0 (root), 1 (left child), 2 (right child). */
  w: number[][]
  t: number[]
  /** Leaf logits in the order left-left, left-right, right-left, right-right. */
  phi: number[]
}

export type ObliqueInput = { angle: number; n: number; temperature: number; seed: number }

export type ObliqueResult = {
  x: number[][]
  y: number[]
  /** Class-1 probability on the grid, row-major with row 0 at the bottom: axis-aligned, oblique, soft. */
  axisGrid: number[]
  obliqueGrid: number[]
  softGrid: number[]
  /** Test accuracy of the axis-aligned depth-2 tree, a depth-6 axis-aligned tree, the oblique and the soft tree. */
  accuracy: { axis2: number; axis6: number; oblique: number; soft: number; bayes: number }
  /** Leaves of the depth-6 axis-aligned tree. */
  axis6Leaves: number
  oblique: ObliqueTree
  soft: ObliqueTree
}

/** Two Gaussian classes with means ±0.9 n, n = (cos θ, sin θ), shared covariance 1.2² along the boundary and 0.5² across. */
export function obliqueRows(angle: number, n: number, seed: number, part: number) {
  const c = Math.cos(angle)
  const s = Math.sin(angle)
  // Σ = R diag(0.5², 1.2²) Rᵀ with R's first column the normal n.
  const a = 0.25
  const b = 1.44
  const cov = [
    [a * c * c + b * s * s, (a - b) * c * s],
    [(a - b) * c * s, a * s * s + b * c * c],
  ]
  const g = gaussianClasses(keyFromPath(seed, part), {
    means: [
      [-MEAN_RADIUS * c, -MEAN_RADIUS * s],
      [MEAN_RADIUS * c, MEAN_RADIUS * s],
    ],
    covariances: cov,
    n,
  })
  const flat = toFlat(g.data.x)
  const x = Array.from({ length: flat.length / 2 }, (_, i) => [flat[2 * i], flat[2 * i + 1]])
  return { x, y: Array.from(toFlat(g.data.y)), bayesError: g.truth.bayesError ?? Number.NaN }
}

const logit = (p: number) => Math.log(p / (1 - p))

/** A logistic regression fitted to some rows, as a unit normal and an offset (left when w·x ≤ t). */
function linearSplit(x: number[][], y: number[], rows: number[]): { w: number[]; t: number } | undefined {
  const ys = rows.map((i) => y[i])
  if (rows.length < 6 || ys.every((v) => v === ys[0])) return undefined
  const fit = linearModel({ family: 'binomial', alpha: 1e-3 }).fit({ x: rows.map((i) => x[i]), y: ys })
  const [w1 = 0, w2 = 0] = fit.params.coef
  const norm = Math.hypot(w1, w2)
  if (norm === 0) return undefined
  // Class 1 where w·x + b > 0, so class 1 goes right of the split w·x ≤ −b.
  return { w: [w1 / norm, w2 / norm], t: -fit.params.intercept / norm }
}

/** Greedy oblique tree of depth 2: a logistic regression at each node, leaves at the smoothed class-1 share. */
export function obliqueTree(x: number[][], y: number[]): ObliqueTree {
  const all = x.map((_, i) => i)
  const root = linearSplit(x, y, all) ?? { w: [1, 0], t: 0 }
  const side = (rows: number[], s: { w: number[]; t: number }) => {
    const left = rows.filter((i) => s.w[0] * x[i][0] + s.w[1] * x[i][1] <= s.t)
    return [left, rows.filter((i) => !left.includes(i))]
  }
  const [L, Rr] = side(all, root)
  const kids = [L, Rr].map((rows) => linearSplit(x, y, rows) ?? { w: root.w, t: 1e9 })
  const leaves = [L, Rr].flatMap((rows, k) => side(rows, kids[k]))
  const phi = leaves.map((rows) => logit((rows.reduce((a, i) => a + y[i], 0) + 1) / (rows.length + 2)))
  return { w: [root.w, kids[0].w, kids[1].w], t: [root.t, kids[0].t, kids[1].t], phi }
}

/** Class-1 probability of a soft tree at temperature T (T = 0: the hard oblique tree). */
export function treeProbability(tree: ObliqueTree, p: readonly number[], temperature: number): number {
  const right = tree.w.map((w, k) => {
    const z = w[0] * p[0] + w[1] * p[1] - tree.t[k]
    return temperature > 0 ? 1 / (1 + Math.exp(-z / temperature)) : z > 0 ? 1 : 0
  })
  const reach = [
    (1 - right[0]) * (1 - right[1]),
    (1 - right[0]) * right[1],
    right[0] * (1 - right[2]),
    right[0] * right[2],
  ]
  return reach.reduce((a, r, l) => a + r / (1 + Math.exp(-tree.phi[l])), 0)
}

/**
 * Refine a depth-2 tree as a soft tree at temperature T: every split sends a point right with probability
 * σ((w·x − t)/T) with w kept at unit length, the prediction is the reach-weighted mean of the leaves' σ(φ), and all
 * splits and leaves are fitted together by L-BFGS on the mean log loss plus 10⁻³ Σ φ².
 */
export function softTree(x: number[][], y: number[], start: ObliqueTree, temperature: number): ObliqueTree {
  const X = tensor(x)
  const Y = tensor(y)
  const x0 = [...start.w.flat(), ...start.t, ...start.phi]
  const objective = (params: unknown): Value => {
    const v = params as Value
    const right = [0, 1, 2].map((k) => {
      const w = take(v, [2 * k, 2 * k + 1])
      const unit = div(w, sqrt(sum(square(w))))
      return sigmoid(div(sub(matmul(X, unit), take(v, [6 + k])), temperature))
    })
    const leaf = (l: number) => sigmoid(take(v, [9 + l]))
    const one = (r: Value) => sub(1, r)
    const p = add(
      add(mul(mul(one(right[0]), one(right[1])), leaf(0)), mul(mul(one(right[0]), right[1]), leaf(1))),
      add(mul(mul(right[0], one(right[2])), leaf(2)), mul(mul(right[0], right[2]), leaf(3))),
    )
    return add(binaryCrossEntropy(p, Y), mul(1e-3, sum(square(take(v, [9, 10, 11, 12])))))
  }
  const fit = lbfgs(objective, x0, { maxIterations: 200 })
  const v = Array.from(toFlat(fit.x as Value))
  const w = [0, 1, 2].map((k) => {
    const norm = Math.hypot(v[2 * k], v[2 * k + 1])
    return [v[2 * k] / norm, v[2 * k + 1] / norm]
  })
  return { w, t: v.slice(6, 9), phi: v.slice(9, 13) }
}

const accuracyOf = (p: readonly number[], y: readonly number[]) =>
  p.reduce((a, v, i) => a + ((v > 0.5 ? 1 : 0) === y[i] ? 1 : 0), 0) / y.length

/** The three trees on one draw of the data, scored on 2000 test points. */
export function obliqueStudy(input: ObliqueInput, progress: (f: number) => void = () => {}): ObliqueResult {
  const { angle, n, temperature, seed } = input
  const train = obliqueRows(angle, n, seed, 1)
  const test = obliqueRows(angle, 2000, seed, 2)
  const cells = OBLIQUE_GRID.flatMap((b) => OBLIQUE_GRID.map((a) => [a, b]))
  const axisProbability = (depth: number) => {
    const f = decisionTreeClassifier({ maxDepth: depth }).fit({ x: train.x, y: train.y })
    const col = (q: number[][]) => {
      if (f.predictProba === undefined) throw new Error('a tree classifier gives probabilities')
      const pr = toFlat(f.predictProba(q))
      return Array.from({ length: q.length }, (_, i) => pr[2 * i + 1])
    }
    return { grid: col(cells), test: col(test.x), leaves: leafCount(f.params) }
  }
  const axis2 = axisProbability(2)
  const axis6 = axisProbability(6)
  progress(0.3)
  const oblique = obliqueTree(train.x, train.y)
  const soft = softTree(train.x, train.y, oblique, Math.max(temperature, 0.02))
  progress(0.9)
  const on = (tree: ObliqueTree, T: number, q: number[][]) => q.map((p) => treeProbability(tree, p, T))
  return {
    x: train.x,
    y: train.y,
    axisGrid: axis2.grid,
    obliqueGrid: on(oblique, 0, cells),
    softGrid: on(soft, temperature, cells),
    accuracy: {
      axis2: accuracyOf(axis2.test, test.y),
      axis6: accuracyOf(axis6.test, test.y),
      oblique: accuracyOf(on(oblique, 0, test.x), test.y),
      soft: accuracyOf(on(soft, temperature, test.x), test.y),
      bayes: 1 - train.bayesError,
    },
    axis6Leaves: axis6.leaves,
    oblique,
    soft,
  }
}
