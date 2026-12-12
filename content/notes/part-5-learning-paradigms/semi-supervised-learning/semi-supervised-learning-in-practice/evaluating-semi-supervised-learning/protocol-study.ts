/**
 * The study behind the EvaluationProtocol figure: Laplacian regularised least squares (a semi-supervised method)
 * against kernel ridge regression on the labelled points alone (its supervised baseline) on two moons, for several
 * label counts and repeats, scored on a test set and on two validation sets, for every hyperparameter setting. The
 * figure then selects settings by validation accuracy, for the semi-supervised method over the whole grid and for the
 * baseline over a random subset of the grid of a given size.
 */
import { generate, semiSupervisedSplit, xyClasses } from 'omai-engine/data'
import { moons } from 'omai-engine/datasets'
import { crossGram, rbfKernel } from 'omai-engine/kernels'
import { laplacianRlsAlgorithm } from 'omai-engine/learn'
import { keyFromPath } from 'omai-engine/random'
import { asTensor, matmul, tensor, toFlat, type Tensor, type TensorLike, type Value } from 'omai-engine/tensor'
import { runAlgorithm } from 'omai-engine/trace'

export const POINTS = 100
export const NOISE = 0.1
export const TEST_POINTS = 1000
export const LARGE_VALIDATION = 500
export const GAMMA_I = 1e4
const GRAPH_SIGMA = 0.2
const GRAPH_NEIGHBOURS = 8
export const REPEATS = 5
export const LABEL_COUNTS = [1, 2, 4, 8, 16]
/** The hyperparameter grid: kernel lengthscale ℓ and ambient weight γ_A. */
export const CONFIGS: readonly (readonly [lengthscale: number, gammaA: number])[] = [
  [1.5, 0.1],
  [0.5, 0.1],
  [0.2, 0.1],
  [1.5, 1e-3],
  [0.5, 1e-3],
  [0.2, 1e-3],
]

/** Accuracies of one fit: on the test set, the large validation set and the small one. */
export interface Scores {
  test: number
  large: number
  small: number
}

/** scores[method][label count][repeat][config]. */
export type Study = Record<'supervised' | 'semiSupervised', Scores[][][]>

/** n points of two moons from the key at `path` below seed 0. */
const twoMoons = (n: number, ...path: (string | number)[]) =>
  generate(moons, { knobs: { n, noise: NOISE }, key: keyFromPath(0, ...path) }).data

/**
 * The LapRLS coefficients α (one per point) for targets with -1 on the unlabelled rows: classes 0 and 1 become
 * targets −1 and +1, and γ_I = 0 gives kernel ridge regression on the labelled rows (α = 0 elsewhere).
 */
function lapRlsAlpha(x: TensorLike, labels: number[], lengthscale: number, gammaA: number, gammaI: number): Tensor {
  const algorithm = laplacianRlsAlgorithm(
    { x, y: labels },
    {
      kernel: 'rbf',
      gamma: 1 / (2 * lengthscale ** 2),
      degree: 3,
      coef0: 1,
      gammaA,
      gammaI,
      nNeighbors: GRAPH_NEIGHBOURS,
      graphGamma: 1 / (2 * GRAPH_SIGMA ** 2),
      normalised: false,
    },
  )
  return tensor(runAlgorithm(algorithm, { maxSteps: 1 }).state.alpha)
}

const signAccuracy = (f: ArrayLike<number>, y: ArrayLike<number>) => {
  let right = 0
  for (let i = 0; i < y.length; i++) if ((f[i] > 0 ? 1 : 0) === y[i]) right++
  return right / y.length
}

/** Run the whole study (about half a second). */
export function runStudy(seed: number): Study {
  const test = twoMoons(TEST_POINTS, seed, 'test')
  const large = twoMoons(LARGE_VALIDATION, seed, 'validation')
  const yTest = toFlat(test.y)
  const yLarge = toFlat(large.y)
  const study: Study = { supervised: LABEL_COUNTS.map(() => []), semiSupervised: LABEL_COUNTS.map(() => []) }
  for (let r = 0; r < REPEATS; r++) {
    const d = twoMoons(POINTS, seed, 'repeat', r, 'data')
    const y = toFlat(d.y)
    const kernels = new Map<number, { Kt: Value; Kv: Value }>()
    for (const [ls] of CONFIGS)
      if (!kernels.has(ls)) {
        const k = rbfKernel({ lengthScale: ls })
        kernels.set(ls, { Kt: asTensor(crossGram(k, test.x, d.x)), Kv: asTensor(crossGram(k, large.x, d.x)) })
      }
    LABEL_COUNTS.forEach((m, mi) => {
      const split = semiSupervisedSplit(xyClasses(d.x, y), {
        labelled: 2 * m,
        stratify: true,
        key: keyFromPath(0, seed, 'repeat', r, 'split', m),
      })
      const labels = y.map(() => -1)
      for (const i of split.labelledIndices) labels[i] = y[i]
      const small = twoMoons(2 * m, seed, 'repeat', r, 'small-validation', m)
      const ySmall = toFlat(small.y)
      const sup: Scores[] = []
      const ssl: Scores[] = []
      for (const [ls, gammaA] of CONFIGS) {
        const g = kernels.get(ls)!
        const Ks = crossGram(rbfKernel({ lengthScale: ls }), small.x, d.x)
        const score = (alpha: Tensor): Scores => ({
          test: signAccuracy(toFlat(matmul(g.Kt, alpha)), yTest),
          large: signAccuracy(toFlat(matmul(g.Kv, alpha)), yLarge),
          small: signAccuracy(toFlat(matmul(Ks, alpha)), ySmall),
        })
        // Kernel ridge regression on the labelled points: LapRLS with no graph term.
        sup.push(score(lapRlsAlpha(d.x, labels, ls, gammaA, 0)))
        ssl.push(score(lapRlsAlpha(d.x, labels, ls, gammaA, GAMMA_I)))
      }
      study.supervised[mi].push(sup)
      study.semiSupervised[mi].push(ssl)
    })
  }
  return study
}

/** All subsets of {0, …, n − 1} of size b. */
function subsets(n: number, b: number): number[][] {
  const out: number[][] = []
  const pick = (from: number, cur: number[]) => {
    if (cur.length === b) {
      out.push(cur.slice())
      return
    }
    for (let i = from; i < n; i++) {
      cur.push(i)
      pick(i + 1, cur)
      cur.pop()
    }
  }
  pick(0, [])
  return out
}

/** The test accuracy of the setting a validation set picks among `allowed` (ties to the first). */
function selected(rows: Scores[], allowed: readonly number[], by: 'large' | 'small'): number {
  let best = allowed[0]
  for (const c of allowed) if (rows[c][by] > rows[best][by]) best = c
  return rows[best].test
}

/**
 * Mean test accuracy per label count after selection: the semi-supervised method over the whole grid, and the
 * baseline over a random subset of `budget` settings (averaged over every subset of that size), each picked by the
 * chosen validation set.
 */
export function summarise(study: Study, budget: number, by: 'large' | 'small') {
  const all = CONFIGS.map((_, c) => c)
  const tries = subsets(CONFIGS.length, budget)
  const mean = (xs: number[]) => xs.reduce((a, v) => a + v, 0) / xs.length
  return LABEL_COUNTS.map((_, mi) => ({
    semiSupervised: mean(study.semiSupervised[mi].map((rows) => selected(rows, all, by))),
    baseline: mean(study.supervised[mi].map((rows) => mean(tries.map((t) => selected(rows, t, by))))),
    tunedBaseline: mean(study.supervised[mi].map((rows) => selected(rows, all, by))),
  }))
}
