/**
 * TrAdaBoost (Dai, Yang, Xue and Yu, 2007) on the two-moons data of the `instance-transfer-and-tradaboost` figure, run
 * by the engine `trAdaBoostClassifier` over depth-limited engine decision trees.
 *
 * The training set joins n source rows and m labelled target rows. Each round fits a weighted engine
 * `decisionTreeClassifier` to all n + m rows, measures its weighted error eps_t on the target rows only, and sets
 * beta_t = eps_t / (1 - eps_t) (eps_t clamped to [0.001, 0.499]). Misclassified target rows are multiplied by
 * 1 / beta_t, as in AdaBoost; misclassified source rows are multiplied by the fixed beta = 1 / (1 + sqrt(2 ln n / N)),
 * so a source row that keeps disagreeing with the target fades. The final classifier is the weighted vote of the trees
 * of the second half of the rounds, h(x) = 1 when sum_t ln(1 / beta_t) h_t(x) >= (1/2) sum_t ln(1 / beta_t).
 */
import { adaBoostClassifier, trAdaBoostClassifier, transferData } from 'omai-engine/ensembles'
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

/** Each round's weights, and the vote after each round on the rows asked for. */
export interface TrAdaBoostResult {
  readonly rounds: TrAdaRound[]
  /** votes[t][r]: the class (0 or 1) of row r of `at` by the vote of rounds ceil((t + 1) / 2) to t + 1 (1-based). */
  readonly votes: number[][]
}

/** Run TrAdaBoost for `rounds` rounds (engine `trAdaBoostClassifier`) and return its trace and staged votes on `at`. */
export function trAdaBoost(
  data: Pick<TransferData, 'xs' | 'ys' | 'xl' | 'yl'>,
  o: { rounds: number; depth: number; at: number[][]; targetShare?: number; dynamic?: boolean },
): TrAdaBoostResult {
  const fitted = trAdaBoostClassifier({
    estimator: decisionTreeClassifier({ maxDepth: o.depth, record: 0 }),
    rounds: o.rounds,
    dynamic: o.dynamic ?? false,
    ...(o.targetShare === undefined ? {} : { targetShare: o.targetShare }),
  }).fit(
    transferData(
      [...data.xs, ...data.xl],
      [...data.ys, ...data.yl],
      [...data.xs.map(() => 0), ...data.xl.map(() => 1)],
    ),
    { explain: false },
  )
  const p = fitted.params
  const rounds = p.betas.map((beta, t) => ({
    weights: p.weights[t] ?? [],
    targetError: p.targetErrors[t] ?? 0,
    beta,
    sourceShare: p.sourceShares[t] ?? 0,
  }))
  const votes = o.at.length ? fitted.stagedPredict(o.at).map((v) => Array.from(toFlat(v))) : rounds.map(() => [])
  return { rounds, votes }
}

/** Engine AdaBoost (SAMME) over trees of the given depth, fitted to the rows; returns its predictions on `at`. */
export function adaBoostPredictions(x: number[][], y: number[], o: { rounds: number; depth: number; at: number[][] }) {
  const fitted = adaBoostClassifier({
    estimator: decisionTreeClassifier({ maxDepth: o.depth, record: 0 }),
    nEstimators: o.rounds,
  }).fit({ x, y }, { explain: false })
  return Array.from(toFlat(fitted.predict(o.at)))
}
