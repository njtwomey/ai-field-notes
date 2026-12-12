import { oneVsOne, oneVsRest, outputCode } from 'omai-engine/learn'
import { linearModel, multinomial } from 'omai-engine/linear'
import { makeBlobs } from 'omai-engine/datasets'
import { keyFromPath } from 'omai-engine/random'
import { pairwiseCoupling } from 'omai-engine/svm'
import { toFlat } from 'omai-engine/tensor'
/**
 * Multiclass classification on 2-D Gaussian blobs from linear logistic classifiers. The reductions are the engine's
 * `oneVsRest`, `oneVsOne` and `outputCode` around a ridge-penalised binomial `linearModel`, and the direct model is
 * the engine's `multinomial`; one-versus-rest argmax and the multinomial model predict with the engine's own
 * `predict`. The other rules the notes compare are not engine predictions, so they read the scores and probabilities of
 * the engine's fitted bases: one-versus-rest claims, plain votes with their ties, votes with ties broken by summed
 * pairwise probability, the decision DAG, the argmax of coupled pairwise probabilities (the engine's
 * `pairwiseCoupling`), and Hamming and loss-based decoding of the output code. (The engine's `oneVsOne` predict counts
 * votes from the base's `predict`, which for a binomial `linearModel` is a probability, so it is not used here.) Everything is small enough to refit on every drag: a few hundred points and at most seven 3-parameter fits.
 */

export type Vec2 = [number, number]

/** Linear weights [bias, w1, w2]; the score at x is bias + w1 x1 + w2 x2. */
export type Weights = [number, number, number]

export type Dataset = { x: Vec2[]; y: number[]; k: number }

export type Method =
  | 'ovr-argmax'
  | 'ovr-claimed'
  | 'ovo'
  | 'ovo-confidence'
  | 'ovo-dag'
  | 'ovo-coupled'
  | 'ecoc'
  | 'ecoc-loss'
  | 'multinomial'

/** Class −1: no single class (a tie, or claimed by none); −2: claimed by several (one-versus-rest only). */
export const UNASSIGNED = -1
export const CONTESTED = -2

/** Ridge penalty on every weight, so separable problems still have a finite fit. */
const LAMBDA = 0.5

/**
 * K Gaussian blobs with standard deviation `spread` around `centres`, by the engine's `makeBlobs` (unshuffled, so
 * class k holds rows k·perClass to (k + 1)·perClass − 1). The standard normal draws depend only on the seed and the
 * sizes, so moving a centre translates its cluster without redrawing it.
 */
export function makeData(seed: number, centres: Vec2[], perClass: number, spread: number): Dataset {
  const { data } = makeBlobs(keyFromPath(0, seed), {
    centers: centres,
    counts: centres.map(() => perClass),
    sd: spread,
    shuffle: false,
  })
  const flat = toFlat(data.x)
  const x = Array.from({ length: flat.length / 2 }, (_, i): Vec2 => [flat[2 * i], flat[2 * i + 1]])
  return { x, y: Array.from(toFlat(data.y), (v) => Number(v)), k: centres.length }
}

/** Rows with a leading 1, so the first weight is a bias that the ridge penalty covers like the others. */
const withOne = (x: Vec2[]) => x.map(([a, b]) => [1, a, b])

/**
 * The binary base: ridge-penalised logistic regression, the engine's binomial GLM. Its penalty is (alpha/2)|w|² on the
 * mean log loss, so alpha = λ/n gives (λ/2)|w|² on the summed loss.
 */
const binaryBase = (n: number) => linearModel({ family: 'binomial', alpha: LAMBDA / n, fitIntercept: false })

/**
 * The exhaustive code for K classes: every split of the classes into two non-empty groups, once each, with class 0
 * always coded 1. It has 2^(K−1) − 1 columns, and any two rows differ in 2^(K−2) of them.
 */
export function exhaustiveCode(K: number): number[][] {
  const cols = 2 ** (K - 1) - 1
  return Array.from({ length: K }, (_, k) =>
    Array.from({ length: cols }, (_, c) => (k === 0 ? 1 : ((c + 1) >> (K - 1 - k)) & 1 ? 0 : 1)),
  )
}

/** A fitted binary base: its score (log-odds) and its probability of the positive label at each row. */
type Base = { scores: (rows: number[][]) => number[]; positive: (rows: number[][]) => number[] }

export type Fitted = {
  method: Method
  /** The engine's own prediction (labels 0 … K − 1) for rows with a leading 1. */
  predict: (rows: number[][]) => number[]
  /** The fitted binary bases (one per problem), or for multinomial none. */
  bases: Base[]
  /** The linear weights of each binary problem (for multinomial, of each class), for drawing boundaries. */
  weights: Weights[]
  /** For one-versus-one: the class pair [a, b] of each problem; a positive score means b, as in the engine. */
  pairs: [number, number][]
  /** For the output code: the K × L code matrix of 0/1 bits. */
  code: number[][]
  /** Number of binary problems and the number of training examples in each. */
  problems: number
  problemSize: number
}

const isOvo = (m: Method) => m === 'ovo' || m === 'ovo-confidence' || m === 'ovo-dag' || m === 'ovo-coupled'

/** Fit every binary problem (or the joint model) a method needs, with the engine's reduction. */
export function fit(d: Dataset, method: Method): Fitted {
  const rows = withOne(d.x)
  const base = binaryBase(d.x.length)
  const empty = { method, bases: [] as Base[], pairs: [] as [number, number][], code: [] as number[][] }
  if (method === 'multinomial') {
    const model = multinomial({ alpha: LAMBDA / d.x.length, fitIntercept: false }).fit({ x: rows, y: d.y })
    return {
      ...empty,
      predict: (r) => Array.from(toFlat(model.predict(r)), Number),
      weights: model.params.coef.map(([b, w1, w2]): Weights => [b, w1, w2]),
      problems: 0,
      problemSize: d.x.length,
    }
  }
  const model = isOvo(method)
    ? oneVsOne(base).fit({ x: rows, y: d.y })
    : method === 'ecoc' || method === 'ecoc-loss'
      ? outputCode(base, { codeBook: exhaustiveCode(d.k) }).fit({ x: rows, y: d.y })
      : oneVsRest(base).fit({ x: rows, y: d.y })
  const fits = model.params.models.map((m) => base.revive(m))
  const bases = fits.map((f): Base => ({
    scores: (r) => Array.from(toFlat(f.decisionFunction(r))),
    positive: (r) => {
      if (f.predictProba === undefined) throw new Error('reductions: the binary base gives no probabilities')
      const p = toFlat(f.predictProba(r))
      return Array.from({ length: p.length / 2 }, (_, i) => p[2 * i + 1])
    },
  }))
  const weights = fits.map(({ params: { coef } }): Weights => [coef[0], coef[1], coef[2]])
  const plan = model.params.plan
  const pairs = 'pairs' in plan ? plan.pairs.map(([a, b]): [number, number] => [a, b]) : []
  const code = 'codeBook' in plan ? plan.codeBook.map((row) => [...row]) : []
  const problemSize = isOvo(method) ? d.y.filter((c) => c === pairs[0][0] || c === pairs[0][1]).length : d.x.length
  return {
    ...empty,
    predict: (r) => Array.from(toFlat(model.predict(r)), Number),
    bases,
    weights,
    pairs,
    code,
    problems: fits.length,
    problemSize,
  }
}

/** The classes a rule cannot choose between (one class when it decides), and the cell value to draw. */
export type Decision = { classes: number[]; value: number }

const single = (classes: number[]): Decision => ({
  classes,
  value: classes.length === 1 ? classes[0] : UNASSIGNED,
})

/** The indices of the best entries of v (several when they tie). */
function winners(v: number[], better: (a: number, b: number) => boolean): number[] {
  let top = v[0]
  for (const s of v) if (better(s, top)) top = s
  return v.flatMap((s, k) => (s === top ? [k] : []))
}

/**
 * The K × K matrix of pairwise probabilities at one point: r[i][j] = P(class i | class i or j), from the one-versus-one
 * bases' probabilities (the diagonal is 0).
 */
export function pairwiseMatrix(pairs: [number, number][], positive: number[], K: number): number[][] {
  const r = Array.from({ length: K }, () => new Array<number>(K).fill(0))
  pairs.forEach(([a, b], m) => {
    r[b][a] = positive[m]
    r[a][b] = 1 - positive[m]
  })
  return r
}

/** Max-wins votes: class i gets one vote for every j with r[i][j] > 1/2. */
export const votesOf = (r: number[][]) => r.map((row, i) => row.filter((v, j) => j !== i && v > 0.5).length)

/**
 * The decision DAG of Platt, Cristianini and Shawe-Taylor: test the first and last classes of the list, drop the loser,
 * repeat until one class remains. Returns the winner and the pairs tested.
 */
export function dagWinner(r: number[][], order: number[]): { winner: number; tests: [number, number][] } {
  const list = [...order]
  const tests: [number, number][] = []
  while (list.length > 1) {
    const i = list[0]
    const j = list[list.length - 1]
    tests.push([i, j])
    if (r[i][j] > 0.5) list.pop()
    else list.shift()
  }
  return { winner: list[0], tests }
}

/** The class probabilities coupled from the pairwise ones (Wu, Lin and Weng's second method, by the engine). */
export const coupled = (r: number[][]) => pairwiseCoupling(r)

export type OvoRule = 'ovo' | 'ovo-confidence' | 'ovo-dag' | 'ovo-coupled'
export const OVO_RULES: OvoRule[] = ['ovo', 'ovo-confidence', 'ovo-dag', 'ovo-coupled']

/** A one-versus-one rule's decision from the pairwise probability matrix at one point. */
function ovoDecision(rule: OvoRule, r: number[][]): Decision {
  switch (rule) {
    case 'ovo':
      return single(winners(votesOf(r), (a, b) => a > b))
    case 'ovo-confidence': {
      // Votes first; among the classes tied on votes, the largest summed pairwise probability.
      const tied = winners(votesOf(r), (a, b) => a > b)
      const sums = r.map((row, k) => (tied.includes(k) ? row.reduce((a, b) => a + b, 0) : Number.NEGATIVE_INFINITY))
      return single(winners(sums, (a, b) => a > b))
    }
    case 'ovo-dag':
      return single([
        dagWinner(
          r,
          r.map((_, k) => k),
        ).winner,
      ])
    case 'ovo-coupled':
      return single(winners(coupled(r), (a, b) => a > b))
  }
}

/** Every one-versus-one rule's decision at each point, from one evaluation of the pairwise classifiers. */
export function classifyOvo(f: Fitted, pts: Vec2[], K: number): Record<OvoRule, Decision[]> {
  const rs = pairwiseAt(f, pts, K)
  return {
    ovo: rs.map((r) => ovoDecision('ovo', r)),
    'ovo-confidence': rs.map((r) => ovoDecision('ovo-confidence', r)),
    'ovo-dag': rs.map((r) => ovoDecision('ovo-dag', r)),
    'ovo-coupled': rs.map((r) => ovoDecision('ovo-coupled', r)),
  }
}

/** What every one-versus-one rule sees at the given points: the pairwise probability matrix of each point. */
export function pairwiseAt(f: Fitted, pts: Vec2[], K: number): number[][][] {
  const rows = withOne(pts)
  const pos = f.bases.map((b) => b.positive(rows))
  return pts.map((_, i) =>
    pairwiseMatrix(
      f.pairs,
      pos.map((col) => col[i]),
      K,
    ),
  )
}

/** The decision of the fitted method at each point. */
export function classify(f: Fitted, pts: Vec2[], K: number): Decision[] {
  const rows = withOne(pts)
  const all = Array.from({ length: K }, (_, k) => k)
  switch (f.method) {
    case 'multinomial':
    case 'ovr-argmax':
      return f.predict(rows).map((c) => single([c]))
    case 'ovr-claimed': {
      const s = f.bases.map((b) => b.scores(rows))
      return pts.map((_, i) => {
        const claim = all.filter((k) => s[k][i] > 0)
        if (claim.length === 1) return { classes: claim, value: claim[0] }
        if (claim.length === 0) return { classes: all, value: UNASSIGNED }
        return { classes: claim, value: CONTESTED }
      })
    }
    case 'ovo':
    case 'ovo-confidence':
    case 'ovo-dag':
    case 'ovo-coupled': {
      const rule = f.method
      return pairwiseAt(f, pts, K).map((r) => ovoDecision(rule, r))
    }
    case 'ecoc':
    case 'ecoc-loss': {
      const s = f.bases.map((b) => b.scores(rows))
      return pts.map((_, i) => {
        const cost = f.code.map((row) =>
          row.reduce((a, bit, c) => {
            const m = (2 * bit - 1) * s[c][i]
            // Hamming decoding counts sign disagreements; loss-based decoding sums the logistic loss of each margin.
            return a + (f.method === 'ecoc' ? (m > 0 ? 0 : 1) : Math.log1p(Math.exp(-m)))
          }, 0),
        )
        return single(winners(cost, (a, b) => a < b))
      })
    }
  }
}

/** Expected training accuracy when every tie is broken uniformly at random among the classes left in it. */
export function expectedAccuracy(f: Fitted, d: Dataset): number {
  const total = classify(f, d.x, d.k).reduce(
    (a, { classes }, i) => a + (classes.includes(d.y[i]) ? 1 / classes.length : 0),
    0,
  )
  return total / d.x.length
}
