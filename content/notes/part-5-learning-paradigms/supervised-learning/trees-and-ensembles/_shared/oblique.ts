/**
 * Oblique and soft decision trees for the oblique-and-soft-decision-trees note, all omai trees. The data are two Gaussian
 * classes (omai's `gaussianClasses`) whose boundary is a line at a chosen angle. Three depth-2 trees are fitted: an
 * axis-aligned CART tree (`decisionTreeClassifier`); an oblique tree (`obliqueTreeClassifier` with the logistic splitter:
 * a logistic regression at each node gives the direction, the cut along it is the one of least Gini impurity); and a
 * soft tree (`softTreeClassifier`) started from the oblique tree and refined jointly by L-BFGS on the log loss at a
 * fixed temperature.
 */
import { gaussianClasses } from 'omai-engine/datasets'
import { keyFromPath } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'
import { decisionTreeClassifier, leafCount, obliqueTreeClassifier, softTreeClassifier } from 'omai-engine/trees'

/** Half-width of the square the figure shows. */
export const OBLIQUE_BOX = 3
/** Grid on which the class-1 probability of each tree is evaluated, rows bottom-up. */
export const OBLIQUE_GRID = Array.from({ length: 61 }, (_, i) => -OBLIQUE_BOX + (2 * OBLIQUE_BOX * i) / 60)
/** Distance of each class mean from the origin. */
export const MEAN_RADIUS = 0.9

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

/** The mean standard deviation of the features: the unit omai's soft tree measures its temperature in. */
function featureScale(x: readonly (readonly number[])[]): number {
  const d = x[0]?.length ?? 0
  let total = 0
  for (let j = 0; j < d; j++) {
    const mean = x.reduce((a, r) => a + r[j], 0) / x.length
    total += Math.sqrt(x.reduce((a, r) => a + (r[j] - mean) ** 2, 0) / x.length)
  }
  return d > 0 && total > 0 ? total / d : 1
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
  // The soft tree's temperature is in units of the features' mean standard deviation; the figure's T is a distance.
  const scale = featureScale(train.x)
  const classOne = (proba: Parameters<typeof toFlat>[0] | undefined) =>
    proba === undefined ? [] : toFlat(proba).filter((_, i) => i % 2 === 1)
  const oblique = obliqueTreeClassifier({ maxDepth: 2, splitter: 'logistic' }).fit({ x: train.x, y: train.y })
  const soft = softTreeClassifier({ depth: 2, temperature: Math.max(temperature, 0.02) / scale }).fit({
    x: train.x,
    y: train.y,
  })
  progress(0.9)
  const obliqueAt = (q: number[][]) => classOne(oblique.predictProba?.(q))
  const softAt = (q: number[][]) => classOne(soft.predictProba?.(q, temperature / scale))
  return {
    x: train.x,
    y: train.y,
    axisGrid: axis2.grid,
    obliqueGrid: obliqueAt(cells),
    softGrid: softAt(cells),
    accuracy: {
      axis2: accuracyOf(axis2.test, test.y),
      axis6: accuracyOf(axis6.test, test.y),
      oblique: accuracyOf(obliqueAt(test.x), test.y),
      soft: accuracyOf(softAt(test.x), test.y),
      bayes: 1 - train.bayesError,
    },
    axis6Leaves: axis6.leaves,
  }
}
