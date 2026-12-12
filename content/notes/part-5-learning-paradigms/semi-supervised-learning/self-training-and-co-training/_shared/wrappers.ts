/**
 * The self-training, co-training and tri-training loops of the chapter's figures, composed in the site over the
 * learners of `models.ts`, with states of plain arrays a player can scrub: self-training (Yarowsky 1995; Lee 2013;
 * Xie et al. 2020 for the noisy student) with pseudo-labels proposed afresh each round or kept once given, co-training
 * (Blum and Mitchell 1998, Table 1) and tri-training (Zhou and Li 2005, Table 1), plus the student noise maps and the
 * two-view data set.
 */
import { foldIn, type Key, normal, permutation, randint, uniform } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'
import type { ClassModel, Learner, TrainingSet } from './models'

/** The key folded with each part of a path in turn. */
const sub = (k: Key, ...path: number[]): Key => path.reduce((acc, p) => foldIn(acc, p), k)

/** The arg max class and its probability for each row of row-major n × K probabilities (ties to the lower class). */
export function rowArgmax(p: ArrayLike<number>, K: number) {
  const n = p.length / K
  const cls = new Int32Array(n)
  const conf = new Float64Array(n)
  for (let i = 0; i < n; i++) {
    let best = 0
    for (let k = 1; k < K; k++) if (p[i * K + k] > p[i * K + best]) best = k
    cls[i] = best
    conf[i] = p[i * K + best]
  }
  return { cls, conf }
}

/** The accuracy of the arg max of row-major probabilities over the listed rows (all rows by default). */
export function accuracyOf(
  p: ArrayLike<number>,
  K: number,
  truth: ArrayLike<number>,
  rows?: ArrayLike<number>,
): number {
  const { cls } = rowArgmax(p, K)
  const list = rows ?? Array.from({ length: cls.length }, (_, i) => i)
  if (list.length === 0) return NaN
  let right = 0
  for (let r = 0; r < list.length; r++) if (cls[list[r]] === truth[list[r]]) right++
  return right / list.length
}

/** The rows that hold a class in `label` (not −1), with those classes. */
function labelledSet(x: number[][], label: ArrayLike<number>): TrainingSet {
  const rows: number[][] = []
  const y: number[] = []
  for (let i = 0; i < label.length; i++)
    if (label[i] >= 0) {
      rows.push(x[i])
      y.push(label[i])
    }
  return { x: rows, y }
}

// ---------------------------------------------------------------------------------------------------------------------
// Self-training

/** The data of a self-training run. */
export interface SelfTrainingProblem {
  readonly x: number[][]
  /** A class per labelled point, −1 per unlabelled point. */
  readonly labels: ArrayLike<number>
  readonly classes: number
  /** The true classes, for diagnostics only. */
  readonly truth?: ArrayLike<number>
  /** Further inputs whose probabilities are kept every round. */
  readonly evaluate?: number[][]
  readonly evaluateTruth?: ArrayLike<number>
}

/** Controls of a self-training run. */
export interface SelfTrainingOptions {
  readonly base: Learner
  /** The learner of rounds 1 and later (the noisy student); default `base`. */
  readonly student?: Learner
  /** Confidence threshold τ on the largest class probability (default 0.9). */
  readonly threshold?: number
  /** At most this many pseudo-labels per class per round, the most confident first. */
  readonly perClass?: number
  /** `recompute` (default): proposed afresh every round; `accumulate`: once given, kept. */
  readonly keep?: 'recompute' | 'accumulate'
  /** Noise for the student's training set in rounds 1 and later. */
  readonly augment?: (data: TrainingSet, key: Key) => TrainingSet
}

/** One round of self-training. */
export interface SelfTrainingState {
  /** The round: 0 is the fit on the labelled points alone. */
  readonly t: number
  /** The round's class probabilities on all points, row-major n × K. */
  readonly probs: Float64Array
  /** The label each point was fitted with this round (−1 when left out). */
  readonly fitted: Int32Array
  /** The pseudo-label proposed for the next fit (−1: none, always for labelled points). */
  readonly proposed: Int32Array
  readonly proposedCount: number
  readonly proposedPerClass: number[]
  /** The share of the proposed pseudo-labels that are wrong (NaN without truth or proposals). */
  readonly pseudoLabelError: number
  /** The accuracy of the round's decisions on the unlabelled points (NaN without truth). */
  readonly unlabelledAccuracy: number
  readonly evaluateProbs: Float64Array
  readonly evaluateAccuracy: number
  /** The proposed pseudo-labels equal those fitted this round. */
  readonly converged: boolean
}

/**
 * Self-training, round by round: round 0 fits the labelled points; every round proposes the arg max class of each
 * unlabelled point whose largest probability reaches τ (the `perClass` most confident of each class at most), and the
 * next round refits on the labels plus the proposals. Runs until the proposals equal the labels just fitted, or
 * `rounds` rounds; returns every state from round 0.
 */
export function selfTraining(
  problem: SelfTrainingProblem,
  options: SelfTrainingOptions,
  rounds: number,
  key: Key,
): SelfTrainingState[] {
  const { x, labels, classes: K, truth, evaluate, evaluateTruth } = problem
  const tau = options.threshold ?? 0.9
  const cap = options.perClass ?? Infinity
  const keep = options.keep ?? 'recompute'
  const n = labels.length
  const unlabelled: number[] = []
  for (let i = 0; i < n; i++) if (labels[i] < 0) unlabelled.push(i)
  const fitRound = (fitted: Int32Array, round: number): ClassModel => {
    const k = foldIn(key, round)
    let data = labelledSet(x, fitted)
    const learner = round > 0 && options.student ? options.student : options.base
    if (round > 0 && options.augment) data = options.augment(data, foldIn(k, 1))
    return learner.fit(data, foldIn(k, 2))
  }
  const describe = (
    t: number,
    fitted: Int32Array,
    model: ClassModel,
    previous: Int32Array | null,
  ): SelfTrainingState => {
    const probs = model.proba(x)
    const { cls, conf } = rowArgmax(probs, K)
    const proposed = new Int32Array(n).fill(-1)
    const byClass: number[][] = Array.from({ length: K }, () => [])
    for (const i of unlabelled)
      if (keep === 'accumulate' && previous && previous[i] >= 0) proposed[i] = previous[i]
      else if (conf[i] >= tau) byClass[cls[i]].push(i)
    for (let k = 0; k < K; k++) {
      byClass[k].sort((a, b) => conf[b] - conf[a] || a - b)
      for (const i of byClass[k].slice(0, cap)) proposed[i] = k
    }
    const proposedPerClass = new Array<number>(K).fill(0)
    let proposedCount = 0
    let wrong = 0
    let same = true
    for (const i of unlabelled) {
      if (proposed[i] >= 0) {
        proposedCount++
        proposedPerClass[proposed[i]]++
        if (truth && proposed[i] !== truth[i]) wrong++
      }
      if (proposed[i] !== fitted[i]) same = false
    }
    const evaluateProbs = evaluate ? model.proba(evaluate) : new Float64Array(0)
    return {
      t,
      probs,
      fitted,
      proposed,
      proposedCount,
      proposedPerClass,
      pseudoLabelError: truth && proposedCount > 0 ? wrong / proposedCount : NaN,
      unlabelledAccuracy: truth ? accuracyOf(probs, K, truth, unlabelled) : NaN,
      evaluateProbs,
      evaluateAccuracy: evaluate && evaluateTruth ? accuracyOf(evaluateProbs, K, evaluateTruth) : NaN,
      converged: t > 0 && same,
    }
  }
  const first = Int32Array.from(labels, (v) => (v >= 0 ? v : -1))
  const states = [describe(0, first, fitRound(first, 0), null)]
  for (let t = 1; t <= rounds && !states[t - 1].converged; t++) {
    const prev = states[t - 1]
    const fitted = Int32Array.from(labels, (v) => (v >= 0 ? v : -1))
    for (const i of unlabelled) fitted[i] = prev.proposed[i]
    states.push(describe(t, fitted, fitRound(fitted, t), prev.proposed))
  }
  return states
}

/** Gaussian input jitter: `copies` copies of every row with independent noise of sd `sd` on every coordinate. */
export function inputJitter(sd: number, copies: number) {
  return (data: TrainingSet, key: Key): TrainingSet => {
    const d = data.x[0]?.length ?? 0
    const x: number[][] = []
    const y: number[] = []
    for (let c = 0; c < copies; c++) {
      const e = sd > 0 ? toFlat(normal(foldIn(key, c), [data.x.length, d])) : []
      data.x.forEach((row, i) => x.push(row.map((v, j) => v + (sd > 0 ? sd * e[i * d + j] : 0))))
      y.push(...data.y)
    }
    return { x, y }
  }
}

/**
 * Inverted dropout on the columns of the inputs, as data: `copies` copies of every row in which each feature is
 * zeroed with probability `rate` and the rest scaled by 1/(1 − rate) (uniform draws against the rate).
 */
export function featureDropout(rate: number, copies: number) {
  return (data: TrainingSet, key: Key): TrainingSet => {
    if (rate === 0) return data
    const d = data.x[0]?.length ?? 0
    const keep = 1 / (1 - rate)
    const x: number[][] = []
    const y: number[] = []
    for (let c = 0; c < copies; c++) {
      const u = toFlat(uniform(foldIn(key, c), [data.x.length, d]))
      data.x.forEach((row, i) => x.push(row.map((v, j) => (u[i * d + j] < rate ? 0 : v * keep))))
      y.push(...data.y)
    }
    return { x, y }
  }
}

// ---------------------------------------------------------------------------------------------------------------------
// Co-training

/** The elementwise product of two row-major probability matrices, each row renormalised (an all-zero row uniform). */
export function productOfExperts(p: Float64Array, q: Float64Array, K: number): Float64Array {
  const out = new Float64Array(p.length)
  for (let i = 0; i < p.length; i += K) {
    let z = 0
    for (let k = 0; k < K; k++) z += out[i + k] = p[i + k] * q[i + k]
    for (let k = 0; k < K; k++) out[i + k] = z > 0 ? out[i + k] / z : 1 / K
  }
  return out
}

/** The data of a co-training run: two views of the same points. */
export interface CoTrainingProblem {
  readonly views: readonly [number[][], number[][]]
  readonly labels: ArrayLike<number>
  readonly classes: number
  readonly truth?: ArrayLike<number>
  readonly test?: { readonly views: readonly [number[][], number[][]]; readonly truth: ArrayLike<number> }
  readonly evaluate?: readonly [number[][], number[][]]
}

/** One round of co-training. */
export interface CoTrainingState {
  readonly t: number
  /** The label each point holds in the shared labelled set (−1: unlabelled). */
  readonly assigned: Int32Array
  /** Who labelled each point: 0 nobody, 1 the original labels, 2 the view-a classifier, 3 the view-b classifier. */
  readonly source: Int8Array
  readonly labelledAt: Int32Array
  readonly inPool: Uint8Array
  readonly probs: readonly [Float64Array, Float64Array]
  readonly added: number
  readonly addedWrong: number
  /** Test accuracy of view a, view b and their product. */
  readonly testAccuracy: readonly [number, number, number]
  readonly evaluateProbs: readonly [Float64Array, Float64Array]
  /** The pool is empty. */
  readonly terminated: boolean
}

/**
 * Co-training (Blum and Mitchell 1998): one classifier per view on the shared labelled set; each round each labels the
 * `perRound[k]` pool points it is most sure are of class k (view a first, so a point both pick keeps view a's label),
 * and the pool is refilled from the remaining unlabelled points. Runs `rounds` rounds or until the pool is empty.
 */
export function coTraining(
  problem: CoTrainingProblem,
  options: { base: Learner; perRound?: readonly number[]; pool?: number },
  rounds: number,
  key: Key,
): CoTrainingState[] {
  const { views, labels, classes: K, truth, test, evaluate } = problem
  const n = labels.length
  const perRound = options.perRound ?? new Array<number>(K).fill(1)
  const poolSize = options.pool ?? Infinity
  const describe = (
    t: number,
    assigned: Int32Array,
    source: Int8Array,
    labelledAt: Int32Array,
    inPool: Uint8Array,
    k: Key,
  ): CoTrainingState => {
    const models = [0, 1].map((v) => options.base.fit(labelledSet(views[v], assigned), foldIn(k, 10 + v)))
    const probs: [Float64Array, Float64Array] = [models[0].proba(views[0]), models[1].proba(views[1])]
    let added = 0
    let addedWrong = 0
    for (let i = 0; i < n; i++)
      if (source[i] >= 2) {
        added++
        if (truth && assigned[i] !== truth[i]) addedWrong++
      }
    let testAccuracy: [number, number, number] = [NaN, NaN, NaN]
    if (test) {
      const pa = models[0].proba(test.views[0])
      const pb = models[1].proba(test.views[1])
      testAccuracy = [
        accuracyOf(pa, K, test.truth),
        accuracyOf(pb, K, test.truth),
        accuracyOf(productOfExperts(pa, pb, K), K, test.truth),
      ]
    }
    const evaluateProbs: [Float64Array, Float64Array] = evaluate
      ? [models[0].proba(evaluate[0]), models[1].proba(evaluate[1])]
      : [new Float64Array(0), new Float64Array(0)]
    let poolLeft = 0
    for (let i = 0; i < n; i++) poolLeft += inPool[i]
    return {
      t,
      assigned,
      source,
      labelledAt,
      inPool,
      probs,
      added,
      addedWrong,
      testAccuracy,
      evaluateProbs,
      terminated: poolLeft === 0,
    }
  }
  const refill = (assigned: Int32Array, inPool: Uint8Array, k: Key) => {
    let count = 0
    for (let i = 0; i < n; i++) count += inPool[i]
    for (const i of toFlat(permutation(k, n))) {
      if (count >= poolSize) break
      if (assigned[i] < 0 && !inPool[i]) {
        inPool[i] = 1
        count++
      }
    }
  }
  const assigned0 = Int32Array.from(labels, (v) => (v >= 0 ? v : -1))
  const inPool0 = new Uint8Array(n)
  refill(assigned0, inPool0, sub(key, 0, 1))
  const states = [
    describe(
      0,
      assigned0,
      Int8Array.from(labels, (v) => (v >= 0 ? 1 : 0)),
      Int32Array.from(labels, (v) => (v >= 0 ? 0 : -1)),
      inPool0,
      foldIn(key, 0),
    ),
  ]
  for (let t = 1; t <= rounds && !states[t - 1].terminated; t++) {
    const prev = states[t - 1]
    const assigned = Int32Array.from(prev.assigned)
    const source = Int8Array.from(prev.source)
    const labelledAt = Int32Array.from(prev.labelledAt)
    const inPool = Uint8Array.from(prev.inPool)
    for (let v = 0; v < 2; v++) {
      const p = prev.probs[v]
      for (let k = 0; k < K; k++) {
        const candidates: number[] = []
        for (let i = 0; i < n; i++) if (inPool[i] && assigned[i] < 0) candidates.push(i)
        candidates.sort((i, j) => p[j * K + k] - p[i * K + k] || i - j)
        for (const i of candidates.slice(0, perRound[k] ?? 0)) {
          assigned[i] = k
          source[i] = v === 0 ? 2 : 3
          labelledAt[i] = t
          inPool[i] = 0
        }
      }
    }
    refill(assigned, inPool, sub(key, t, 1))
    states.push(describe(t, assigned, source, labelledAt, inPool, foldIn(key, t)))
  }
  return states
}

// ---------------------------------------------------------------------------------------------------------------------
// Tri-training

/**
 * Whether learner i takes the points the other two agree on (Zhou and Li 2005, eqs. 9 to 11): the other two's joint
 * error e now, their error `bound` when i was last refitted, the size `last` it was refitted with (0 before its
 * first update) and the size `available` of the agreed set; with the paper's subsample when only the size test fails.
 */
export function triTrainingRule(e: number, bound: number, last: number, available: number) {
  if (!(e < bound)) return { update: false, keep: 0, last }
  const l = last === 0 ? Math.floor(e / (bound - e) + 1) : last
  if (!(l < available)) return { update: false, keep: 0, last: l }
  if (e * available < bound * l) return { update: true, keep: available, last: l }
  if (l > e / (bound - e)) return { update: true, keep: Math.ceil((bound * l) / e - 1), last: l }
  return { update: false, keep: 0, last: l }
}

/** The majority vote of three decision arrays. */
export function majority(d: readonly Int32Array[]): Int32Array {
  return Int32Array.from(d[0], (a, i) => (d[1][i] === d[2][i] ? d[1][i] : a))
}

/** One round of tri-training. */
export interface TriTrainingState {
  readonly t: number
  /** Each learner's decisions on all points. */
  readonly decisions: Int32Array[]
  /** Each learner's decisions on the `evaluate` inputs. */
  readonly evaluateDecisions: Int32Array[]
  /** The pseudo-labels each learner was last refitted with (−1: none). */
  readonly pseudo: Int32Array[]
  readonly updated: boolean[]
  /** e′ of each learner. */
  readonly errorBound: number[]
  /** l′ of each learner. */
  readonly lastSize: number[]
  readonly unlabelledAccuracy: number
  readonly pseudoLabelError: number
  readonly converged: boolean
}

/**
 * Tri-training (Zhou and Li 2005): three learners fitted on bootstrap samples of the labels (a sample that misses a
 * class is redrawn, at most 20 times); each round learner i is refitted on the labels plus the unlabelled points the
 * other two agree on, when `triTrainingRule` allows. Runs `rounds` rounds or until no learner is refitted.
 */
export function triTraining(
  problem: {
    x: number[][]
    labels: ArrayLike<number>
    classes: number
    truth?: ArrayLike<number>
    evaluate?: number[][]
  },
  options: { base: Learner },
  rounds: number,
  key: Key,
): TriTrainingState[] {
  const { x, labels, classes: K, truth, evaluate } = problem
  const n = labels.length
  const L: number[] = []
  const U: number[] = []
  for (let i = 0; i < n; i++) (labels[i] >= 0 ? L : U).push(i)
  const fitDecide = (rows: number[], ys: number[], k: Key) => {
    const model = options.base.fit({ x: rows.map((i) => x[i]), y: ys }, k)
    return {
      on: rowArgmax(model.proba(x), K).cls,
      grid: evaluate ? rowArgmax(model.proba(evaluate), K).cls : new Int32Array(0),
    }
  }
  const describe = (
    t: number,
    decisions: Int32Array[],
    evaluateDecisions: Int32Array[],
    pseudo: Int32Array[],
    updated: boolean[],
    errorBound: number[],
    lastSize: number[],
  ): TriTrainingState => {
    const vote = majority(decisions)
    let right = 0
    let wrong = 0
    let given = 0
    if (truth) {
      for (const i of U) if (vote[i] === truth[i]) right++
      for (let j = 0; j < 3; j++)
        for (const i of U)
          if (pseudo[j][i] >= 0) {
            given++
            if (pseudo[j][i] !== truth[i]) wrong++
          }
    }
    return {
      t,
      decisions,
      evaluateDecisions,
      pseudo,
      updated,
      errorBound,
      lastSize,
      unlabelledAccuracy: truth && U.length ? right / U.length : NaN,
      pseudoLabelError: truth && given ? wrong / given : NaN,
      converged: t > 0 && !updated.some(Boolean),
    }
  }
  const present = new Set(L.map((i) => labels[i])).size
  const fits = [0, 1, 2].map((j) => {
    let rows: number[] = []
    for (let attempt = 0; attempt < 20; attempt++) {
      rows = toFlat(randint(sub(key, 0, j, attempt), [L.length], 0, L.length)).map((a) => L[a])
      if (new Set(rows.map((i) => labels[i])).size === present) break
    }
    return fitDecide(
      rows,
      rows.map((i) => labels[i]),
      sub(key, 0, 10 + j),
    )
  })
  const none = () => new Int32Array(n).fill(-1)
  const states = [
    describe(
      0,
      fits.map((f) => f.on),
      fits.map((f) => f.grid),
      [none(), none(), none()],
      [false, false, false],
      [0.5, 0.5, 0.5],
      [0, 0, 0],
    ),
  ]
  for (let t = 1; t <= rounds && !states[t - 1].converged; t++) {
    const state = states[t - 1]
    const d = state.decisions
    const decisions = [...d]
    const evaluateDecisions = [...state.evaluateDecisions]
    const pseudo = state.pseudo.map((p) => Int32Array.from(p))
    const updated = [false, false, false]
    const bound = [...state.errorBound]
    const size = [...state.lastSize]
    const proposals: { j: number; set: number[]; e: number }[] = []
    for (let j = 0; j < 3; j++) {
      const [a, b] = [0, 1, 2].filter((v) => v !== j)
      let agree = 0
      let bothWrong = 0
      for (const i of L)
        if (d[a][i] === d[b][i]) {
          agree++
          if (d[a][i] !== labels[i]) bothWrong++
        }
      const e = agree ? bothWrong / agree : 0.5
      const all = U.filter((i) => d[a][i] === d[b][i])
      const rule = triTrainingRule(e, bound[j], size[j], all.length)
      size[j] = rule.last
      if (!rule.update) continue
      let set = all
      if (rule.keep < all.length)
        set = toFlat(permutation(sub(key, t, 20 + j), all.length))
          .slice(0, rule.keep)
          .map((r) => all[r])
      proposals.push({ j, set, e })
    }
    for (const { j, set, e } of proposals) {
      const [a] = [0, 1, 2].filter((v) => v !== j)
      pseudo[j].fill(-1)
      for (const i of set) pseudo[j][i] = d[a][i]
      const rows = [...L, ...set]
      const fit = fitDecide(
        rows,
        rows.map((i) => (labels[i] >= 0 ? labels[i] : pseudo[j][i])),
        sub(key, t, 10 + j),
      )
      decisions[j] = fit.on
      evaluateDecisions[j] = fit.grid
      updated[j] = true
      bound[j] = e
      size[j] = set.length
    }
    states.push(describe(t, decisions, evaluateDecisions, pseudo, updated, bound, size))
  }
  return states
}

// ---------------------------------------------------------------------------------------------------------------------
// Data

/**
 * Two views of a binary class with uniform marginals (the co-training figure's simulator): view a's class coordinate
 * a₁ has density σ(±s u) on [−1, 1] given the class and a₂ is uniform; view b is drawn the same way with the class on
 * b₂, or, with probability `dependence`, is view a rotated, (−a₂, a₁). Half the points are of each class. The Bayes
 * error of one view is (ln 2 − ln(1 + e^(−s)))/s.
 */
export function twoViewData(key: Key, options: { n: number; dependence: number; sharpness?: number }) {
  const { n, dependence } = options
  const s = options.sharpness ?? 8
  const classCoordinate = (w: number, cls: number) => {
    const u = Math.log(Math.expm1(s * w) + Math.exp(s * (w - 1))) / s
    return cls === 1 ? u : -u
  }
  const ua = toFlat(uniform(foldIn(key, 0), [n, 2]))
  const ub = toFlat(uniform(foldIn(key, 1), [n, 2]))
  const uc = toFlat(uniform(foldIn(key, 2), [n]))
  const n0 = Math.floor(n / 2)
  const a: number[][] = []
  const b: number[][] = []
  const y: number[] = []
  for (let i = 0; i < n; i++) {
    const cls = i < n0 ? 0 : 1
    const a1 = classCoordinate(ua[2 * i], cls)
    const a2 = 2 * ua[2 * i + 1] - 1
    a.push([a1, a2])
    b.push(uc[i] < dependence ? [-a2, a1] : [2 * ub[2 * i] - 1, classCoordinate(ub[2 * i + 1], cls)])
    y.push(cls)
  }
  return { a, b, y, viewBayesError: (Math.LN2 - Math.log1p(Math.exp(-s))) / s }
}

/**
 * A labelled set of `perClass` points of each class chosen at random: the label of every point (−1 unlabelled), the
 * labelled and the unlabelled points in increasing order.
 */
export function labelPerClass(y: readonly number[], perClass: number, key: Key) {
  const classes = [...new Set(y)].sort((p, q) => p - q)
  const labelled = classes
    .flatMap((c, k) => {
      const members = y.flatMap((v, i) => (v === c ? [i] : []))
      return toFlat(permutation(foldIn(key, k), members.length))
        .slice(0, perClass)
        .map((j) => members[j])
    })
    .sort((p, q) => p - q)
  const chosen = new Set(labelled)
  return {
    labels: y.map((v, i) => (chosen.has(i) ? v : -1)),
    labelled,
    unlabelled: y.map((_, i) => i).filter((i) => !chosen.has(i)),
  }
}
