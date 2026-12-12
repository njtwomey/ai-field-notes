/**
 * TrAdaBoost (Dai, Yang, Xue and Yu, 2007) composed from engine decision trees, with the two-moons data of the
 * `instance-transfer-and-tradaboost` figure. Stands in for a missing engine `trAdaBoost` (OMAI_ENGINE_GAPS.md).
 *
 * The training set joins n source rows and m labelled target rows. Each round fits a weighted engine
 * `decisionTreeClassifier` to all n + m rows, measures its weighted error eps_t on the target rows only, and sets
 * beta_t = eps_t / (1 - eps_t) (eps_t clamped to [0.001, 0.499]). Misclassified target rows are multiplied by
 * 1 / beta_t, as in AdaBoost; misclassified source rows are multiplied by the fixed beta = 1 / (1 + sqrt(2 ln n / N)),
 * so a source row that keeps disagreeing with the target fades. The final classifier is the weighted vote of the trees
 * of the second half of the rounds, h(x) = 1 when sum_t ln(1 / beta_t) h_t(x) >= (1/2) sum_t ln(1 / beta_t).
 */
import { adaBoostClassifier } from 'omai-engine/ensembles'
import { generate } from 'omai-engine/data'
import { moons } from 'omai-engine/datasets'
import { permutation, keyFromPath } from 'omai-engine/random'
import { toArray, toFlat } from 'omai-engine/tensor'
import { decisionTreeClassifier } from 'omai-engine/trees'

/** Source rows, a few labelled target rows and a large labelled target test set. */
export interface TransferData {
  readonly xs: number[][]
  readonly ys: number[]
  readonly xl: number[][]
  readonly yl: number[]
  readonly xtest: number[][]
  readonly ytest: number[]
}

/**
 * Two moons (engine `moons`, noise 0.15) whose source labels follow an old rule: every source row with x1 above
 * `cut` has its label flipped, so part of the source agrees with the target and part contradicts it. The target keeps
 * the true labels: `labelled` rows, half of each class, and 400 test rows.
 */
export function conflictingMoons(o: { cut: number; n: number; labelled: number; seed: number }): TransferData {
  const draw = (part: number, n: number) => {
    const d = generate(moons, {
      knobs: { n, noise: 0.15, spacing: 'random' },
      key: keyFromPath(o.seed, 30 + part),
    }).data
    return { x: toArray(d.x) as number[][], y: Array.from(toFlat(d.y)) }
  }
  const s = draw(0, o.n)
  const t = draw(1, 400 + 4 * o.labelled)
  const order = Array.from(toFlat(permutation(keyFromPath(o.seed, 33), t.y.length)))
  const ones = Math.ceil(o.labelled / 2)
  const pick = (c: number, k: number) => order.filter((i) => t.y[i] === c).slice(0, k)
  const chosen = [...pick(0, o.labelled - ones), ...pick(1, ones)]
  const taken = new Set(chosen)
  const rest = order.filter((i) => !taken.has(i)).slice(0, 400)
  const row = (i: number) => t.x[i] ?? [0, 0]
  return {
    xs: s.x,
    ys: s.y.map((c, i) => ((s.x[i]?.[0] ?? 0) > o.cut ? 1 - c : c)),
    xl: chosen.map(row),
    yl: chosen.map((i) => t.y[i] ?? 0),
    xtest: rest.map(row),
    ytest: rest.map((i) => t.y[i] ?? 0),
  }
}

/** One boosting round: the row weights the tree was fitted to (summing to one), its target error and beta_t. */
export interface TrAdaRound {
  readonly weights: number[]
  readonly targetError: number
  readonly beta: number
  /** Share of the total weight on the source rows. */
  readonly sourceShare: number
}

/** Each round's weights, and each tree's predictions on the rows asked for. */
export interface TrAdaBoostResult {
  readonly rounds: TrAdaRound[]
  /** predictions[t][r]: tree t's class (0 or 1) for row r of `at`. */
  readonly predictions: number[][]
}

/** Fit a weighted tree of the given depth to rows and labels. */
function tree(x: number[][], y: number[], w: number[], depth: number) {
  return decisionTreeClassifier({ maxDepth: depth, record: 0 }).fit({ x, y, weights: w }, { explain: false })
}

/** Run TrAdaBoost for `rounds` rounds and return the trace with every tree's predictions on `at`. */
export function trAdaBoost(
  data: Pick<TransferData, 'xs' | 'ys' | 'xl' | 'yl'>,
  o: { rounds: number; depth: number; at: number[][]; targetShare?: number; dynamic?: boolean },
): TrAdaBoostResult {
  const n = data.xs.length
  const x = [...data.xs, ...data.xl]
  const y = [...data.ys, ...data.yl]
  const betaSource = 1 / (1 + Math.sqrt((2 * Math.log(n)) / o.rounds))
  // Initial weights: the target rows carry a share targetShare of the total (default their share of the rows).
  const m = data.xl.length
  const share = o.targetShare ?? m / (n + m)
  let w = x.map((_, i) => (i < n ? (1 - share) / n : share / m))
  const rounds: TrAdaRound[] = []
  const predictions: number[][] = []
  for (let t = 0; t < o.rounds; t++) {
    const total = w.reduce((s, v) => s + v, 0)
    const p = w.map((v) => v / total)
    const h = tree(x, y, p, o.depth)
    const own = Array.from(toFlat(h.predict(x)))
    const miss = own.map((c, i) => (c === y[i] ? 0 : 1))
    const targetWeight = p.slice(n).reduce((s, v) => s + v, 0)
    const raw = p.slice(n).reduce((s, v, j) => s + v * (miss[n + j] ?? 0), 0) / Math.max(1e-12, targetWeight)
    const eps = Math.min(0.499, Math.max(0.001, raw))
    const beta = eps / (1 - eps)
    rounds.push({ weights: p, targetError: raw, beta, sourceShare: 1 - targetWeight })
    predictions.push(o.at.length ? Array.from(toFlat(h.predict(o.at))) : [])
    // Dynamic TrAdaBoost multiplies every source weight by C_t = 2 (1 - eps_t), which stops the source share from
    // draining when the target error is small.
    const c = o.dynamic ? 2 * (1 - eps) : 1
    w = p.map((v, i) => (i < n ? c * v * betaSource ** (miss[i] ?? 0) : v * beta ** -(miss[i] ?? 0)))
  }
  return { rounds, predictions }
}

/**
 * The TrAdaBoost vote after `upTo` rounds over the trees of rounds ceil(upTo / 2) to upTo (1-based), for every row of
 * the predictions.
 */
export function trAdaVote(result: TrAdaBoostResult, upTo: number): number[] {
  const first = Math.ceil(upTo / 2) - 1
  const members = result.predictions.slice(first, upTo)
  const alphas = result.rounds.slice(first, upTo).map((r) => Math.log(1 / r.beta))
  const half = alphas.reduce((s, a) => s + a, 0) / 2
  const rows = members[0]?.length ?? 0
  return Array.from({ length: rows }, (_, r) =>
    members.reduce((s, pred, k) => s + (alphas[k] ?? 0) * (pred[r] ?? 0), 0) >= half ? 1 : 0,
  )
}

/** Engine AdaBoost (SAMME) over trees of the given depth, fitted to the rows; returns its predictions on `at`. */
export function adaBoostPredictions(x: number[][], y: number[], o: { rounds: number; depth: number; at: number[][] }) {
  const fitted = adaBoostClassifier({
    estimator: decisionTreeClassifier({ maxDepth: o.depth, record: 0 }),
    nEstimators: o.rounds,
  }).fit({ x, y }, { explain: false })
  return Array.from(toFlat(fitted.predict(o.at)))
}
