import { rbfKernel } from 'omai-engine/kernels'
import { kNeighboursClassifier, type Estimator, type Fitted, type Hyper } from 'omai-engine/learn'
import { crossValidate, kFold } from 'omai-engine/learn/model-selection'
import { zeroOneLoss } from 'omai-engine/metrics'
import { keyFromPath, normal, randint, split, uniform, type Key } from 'omai-engine/random'
import { quantile } from 'omai-engine/stats'
import { svc } from 'omai-engine/svm'
import {
  arange,
  div,
  item,
  mean,
  mul,
  pow,
  sort,
  sub,
  sum,
  toFlat,
  type Tensor,
  type TensorLike,
} from 'omai-engine/tensor'

/**
 * The random-search study of the tuning-budgets figure: a pool of random configurations of k-NN and of an RBF SVM,
 * each scored once by 5-fold cross-validation and once on fresh rows, and the test error a search of b trials selects.
 * Run in the stage worker.
 */

const P = 5

const ROOT = 'comparing/tuning-budgets'

/** n rows: five standard-normal inputs, class 1 when the radius in the first two plus noise exceeds its median. */
function draw(k: Key, n: number) {
  const [kx, ke] = split(k, 2)
  const x = toFlat(normal(kx, [n, P]))
  const e = toFlat(normal(ke, [n]))
  const y = Array.from({ length: n }, (_, i) => (Math.hypot(x[P * i], x[P * i + 1]) + 0.3 * e[i] > 1.1774 ? 1 : 0))
  return { x: Array.from({ length: n }, (_, i) => x.slice(P * i, P * i + P)), y }
}

/** A log-uniform draw on [10^lo, 10^hi]. */
const logUniform = (k: Key, lo: number, hi: number) => 10 ** item(uniform(k, [], { low: lo, high: hi }))

type Trial = { cv: number; test: number }

/**
 * The expected best of b draws with replacement from N observed scores (Dodge et al., 2019, Eq. 8): with the scores
 * sorted, v₍₁₎ ≤ … ≤ v₍N₎, E[max] = Σᵢ v₍ᵢ₎ [(i/N)^b − ((i − 1)/N)^b].
 */
function expectedMaxOfDraws(scores: readonly number[], budgets: readonly number[]): number[] {
  const N = scores.length
  const sorted = sort([...scores])
  const i = arange(1, N + 1)
  return budgets.map((b) => item(sum(mul(sorted, sub(pow(div(i, N), b), pow(div(sub(i, 1), N), b))))))
}

/** The study's design: training rows, the pool size, the fresh rows and the searches per budget. */
export interface BudgetsInput {
  n: number
  pool: number
  fresh: number
  searches: number
}

/** A curve over the budgets: the mean test error of the selected configuration and its 10th and 90th percentiles. */
export interface BudgetCurve {
  mean: number[]
  lo: number[]
  hi: number[]
}

export interface Budgets {
  budgets: number[]
  knn: BudgetCurve
  svm: BudgetCurve
  /** Dodge et al.'s expected best cross-validation error of b trials, per learner. */
  dodge: { knn: number[]; svm: number[] }
}

/** Score both pools and summarise the searches: about 3 s at n = 150. */
export function tuningBudgets({ n, pool: POOL, fresh: FRESH, searches: SEARCHES }: BudgetsInput): Budgets {
  const data = draw(keyFromPath(0, ROOT, 'data'), n)
  const fresh = draw(keyFromPath(0, ROOT, 'fresh'), FRESH)
  // The error rate: one minus the accuracy over the five folds, and the zero-one loss on the fresh rows.
  const score = (est: Estimator<Hyper, Fitted & { predict: (x: TensorLike) => Tensor }>): Trial => ({
    cv:
      1 -
      crossValidate(est, data, {
        cv: kFold(5, { shuffle: true }),
        scoring: 'accuracy',
        key: keyFromPath(0, ROOT, 'cv'),
      }).mean['accuracy'],
    test: zeroOneLoss(fresh.y, est.fit(data).predict(fresh.x)).estimate.value,
  })
  // k-NN: one hyperparameter, k, log-uniform on [1, 100]; equal values of k are scored once.
  const byK = new Map<number, Trial>()
  const knn = Array.from({ length: POOL }, (_, i) => {
    const k = Math.max(1, Math.round(logUniform(keyFromPath(0, ROOT, 'knn', i), 0, 2)))
    if (!byK.has(k)) byK.set(k, score(kNeighboursClassifier({ nNeighbors: k })))
    return byK.get(k)!
  })
  // RBF SVM: C log-uniform on [0.01, 1000], kernel lengthscale log-uniform on [0.03, 30].
  const svm = Array.from({ length: POOL }, (_, i) =>
    score(
      svc.with({
        C: logUniform(keyFromPath(0, ROOT, 'svm', i, 'C'), -2, 3),
        kernel: rbfKernel({ lengthScale: logUniform(keyFromPath(0, ROOT, 'svm', i, 'l'), -1.5, 1.5) }),
      }),
    ),
  )
  const budgets = Array.from({ length: POOL }, (_, i) => i + 1)
  // A search of b trials draws b configurations from the pool and keeps the one with the lowest CV error.
  const curve = (pool: Trial[], key: string) => {
    const path = `comparing/tuning-budgets/searches/${key}`
    const rows = budgets.map((b) => {
      const picked = Array.from({ length: SEARCHES }, (_, m) => {
        const idx = toFlat(randint(keyFromPath(0, path, b, m), [b], 0, POOL))
        let best = pool[idx[0]]
        for (const i of idx) if (pool[i].cv < best.cv) best = pool[i]
        return best.test
      })
      return {
        mean: item(mean(picked)),
        lo: quantile(picked, 0.1),
        hi: quantile(picked, 0.9),
      }
    })
    return {
      mean: rows.map((r) => r.mean),
      lo: rows.map((r) => r.lo),
      hi: rows.map((r) => r.hi),
    }
  }
  // Dodge et al.'s expected best validation score of b random trials, for a loss: the expected maximum of the
  // negated cross-validation errors, negated back.
  const expectedBest = (pool: Trial[]) =>
    expectedMaxOfDraws(
      pool.map((t) => -t.cv),
      budgets,
    ).map((v) => -v)
  return {
    budgets,
    knn: curve(knn, 'knn'),
    svm: curve(svm, 'svm'),
    dodge: { knn: expectedBest(knn), svm: expectedBest(svm) },
  }
}
