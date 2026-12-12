/**
 * Lab copy of the site's skill-rating/_shared/learnerModels.ts (the lab may not import the site), composed on
 * omai-engine's L-BFGS, autodiff and seeded draws.
 *
 * Zero-inflated learner models for the skill-rating notes: the simulated responses of students with and without
 * neurodivergent conditions to items whose delivery and response type may not suit them, and three learner models fitted
 * to them by penalised joint maximum likelihood (IRT, a linear knowledge-tracing model and IRT-ZILM), after Twomey,
 * McMullan, Elhalal, Poyiadzi and Vaquero (2022). A learner model explains every zero by low ability; IRT-ZILM also
 * lets a zero come from the context, with probability π logistic in the student's conditions times the item's
 * features. The fits run on omai-engine's autodiff and L-BFGS; the metrics are omai-engine's.
 */
import { rocAucScore } from 'omai-engine/metrics'
import { lbfgs } from 'omai-engine/optim'
import { Generator, keyFromPath } from 'omai-engine/random'
import {
  add,
  exp,
  item as scalarOf,
  log,
  matmul,
  mul,
  neg,
  softplus,
  square,
  sub,
  sum,
  take,
  tensor,
  toFlat,
  type Value,
} from 'omai-engine/tensor'

export const LEARNER_CONDITIONS = ['dyslexia', 'dyscalculia', 'spd'] as const
/** The item features, in column order: one-hot delivery, response and content type, then density and maths. */
export const LEARNER_ITEM_FEATURES = [
  'read',
  'listen',
  'read-and-listen',
  'written',
  'speak',
  'click-picture',
  'click-read',
  'letters',
  'digits',
  'letters-and-digits',
  'density',
  'maths',
] as const
const F = LEARNER_ITEM_FEATURES.length
const K = LEARNER_CONDITIONS.length
/**
 * Unsuitability weights (one row per condition, one column per item feature): u_k = w_kᵀ x for an item with features x.
 * Each row's largest attainable sum is 1.
 */
const UNSUITABILITY = [
  [0.5, 0, 0.25, 0.25, 0, 0, 0.25, 0.15, 0, 0.1, 0.1, 0],
  [0.15, 0, 0.1, 0.15, 0, 0, 0.1, 0, 0.7, 0.4, 0, 0],
  [0, 0, 0.5, 0, 0, 0, 0, 0, 0, 0.25, 0.25, 0],
]

const logit = (p: number) => Math.log(p / (1 - p))
const sigmoid = (v: number) => 1 / (1 + Math.exp(-v))
const clampRate = (p: number) => Math.min(1 - 1e-6, Math.max(1e-6, p))
/** An index drawn from unnormalised weights by one uniform. */
const pick = (u: number, weights: readonly number[]) => {
  let v = u * weights.reduce((a, b) => a + b, 0)
  for (let j = 0; j < weights.length; j++) {
    v -= weights[j]
    if (v < 0) return j
  }
  return weights.length - 1
}

export type Condition = (typeof LEARNER_CONDITIONS)[number]

export interface LearnerOptions {
  readonly students?: number
  readonly items?: number
  readonly attempts?: number
  readonly difficultySpread?: number
  /** The zero rate of an item that is wholly unsuitable for a condition. */
  readonly inflation?: Partial<Record<Condition, number>>
  /** The zero rate of a student with no condition. */
  readonly baseRate?: number
  readonly guessing?: number
  readonly discrimination?: readonly [number, number]
  readonly prevalence?: Partial<Record<Condition, number>>
}

/** Simulated responses: NaN where a student did not attempt an item. */
export interface LearnerData {
  readonly students: number
  readonly items: number
  /** Responses, row-major [students, items]: 1, 0 or NaN. */
  readonly responses: Float64Array
  /** Conditions, row-major [students, K]: 0 or 1. */
  readonly conditions: number[][]
  /** Item features, [items, F]. */
  readonly itemFeatures: number[][]
  readonly ability: Float64Array
  readonly difficulty: Float64Array
  readonly discrimination: Float64Array
  /** Whether each response's zero came from the context, row-major [students, items]. */
  readonly structural: Uint8Array
  readonly conditionCount: Int32Array
  /** 0 no condition, 1 + k one condition k, 4 two or more. */
  readonly group: Int32Array
}

/**
 * Students answering items under the paper's simulation, with zero inflation driven by the fit between each student's
 * conditions and each item's delivery and response type. Half the items are maths; delivery is read, listen or both
 * with weights 0.3, 0.3, 0.4; response is written, spoken, click-picture or click-read with weights 0.4, 0.2, 0.2, 0.2;
 * English items are letters and maths items letters, digits or both with weights 0.1, 0.5, 0.6; density is
 * 0.35 + 0.15 z, z ~ N(0, 1), clamped to [0.1, 1]. Each student attempts `attempts` items chosen uniformly without
 * replacement. A response is a structural zero with probability π (logistic in the conditions times the unsuitability),
 * else a 3PL draw.
 */
export function learnerResponses(seed: number, options: LearnerOptions = {}): LearnerData {
  const { students = 300, items = 60, baseRate = 0.02, difficultySpread = 2, guessing = 0.15 } = options
  const attempts = Math.min(options.attempts ?? 20, items)
  const [aLow, aHigh] = options.discrimination ?? [0.5, 4]
  const prevalence = { dyslexia: 0.1, dyscalculia: 0.06, spd: 0.11, ...options.prevalence }
  const inflation = { dyslexia: 0.6, dyscalculia: 0.6, spd: 0.6, ...options.inflation }
  const draw = (name: string) => new Generator(keyFromPath(0, 'learner-responses', seed, name))
  const ability = Float64Array.from(toFlat(draw('ability').normal([students])))
  const uc = toFlat(draw('conditions').uniform([students * K]))
  const conditions = Array.from({ length: students }, () => new Array<number>(K).fill(0))
  const conditionCount = new Int32Array(students)
  const group = new Int32Array(students)
  for (let p = 0; p < students; p++) {
    let last = -1
    LEARNER_CONDITIONS.forEach((name, k) => {
      if (uc[p * K + k] < prevalence[name]) {
        conditions[p][k] = 1
        conditionCount[p]++
        last = k
      }
    })
    group[p] = conditionCount[p] === 0 ? 0 : conditionCount[p] === 1 ? 1 + last : 4
  }
  const ui = toFlat(draw('items').uniform([items * 9]))
  const density = toFlat(draw('density').normal([items]))
  const difficulty = new Float64Array(items)
  const discrimination = new Float64Array(items)
  const guess = new Float64Array(items)
  const itemFeatures = Array.from({ length: items }, () => new Array<number>(F).fill(0))
  for (let i = 0; i < items; i++) {
    const u = ui.slice(i * 9, i * 9 + 9)
    difficulty[i] = difficultySpread * (2 * u[0] - 1)
    discrimination[i] = aLow + (aHigh - aLow) * u[1]
    guess[i] = guessing * u[2]
    const maths = u[3] < 0.5
    const content = maths ? pick(u[4], [0.1, 0.5, 0.6]) : 0
    const delivery = pick(u[5], [0.3, 0.3, 0.4])
    const response = pick(u[6], [0.4, 0.2, 0.2, 0.2])
    const row = itemFeatures[i]
    row[delivery] = 1
    row[3 + response] = 1
    row[7 + content] = 1
    row[10] = Math.min(1, Math.max(0.1, 0.35 + 0.15 * density[i]))
    row[11] = maths ? 1 : 0
  }
  const unsuitability = itemFeatures.map((x) => UNSUITABILITY.map((w) => w.reduce((a, wf, f) => a + wf * x[f], 0)))
  const l0 = logit(clampRate(baseRate))
  const lift = LEARNER_CONDITIONS.map((name) => logit(clampRate(inflation[name])) - l0)
  const ua = toFlat(draw('attempts').uniform([students * attempts]))
  const ur = toFlat(draw('responses').uniform([students * items * 2]))
  const responses = new Float64Array(students * items).fill(NaN)
  const structural = new Uint8Array(students * items)
  const pool = Array.from({ length: items }, (_, i) => i)
  for (let p = 0; p < students; p++) {
    for (let m = 0; m < items; m++) pool[m] = m
    for (let m = 0; m < attempts; m++) {
      const j = m + Math.floor(ua[p * attempts + m] * (items - m))
      ;[pool[m], pool[j]] = [pool[j], pool[m]]
      const i = pool[m]
      const at = p * items + i
      let eta = l0
      for (let k = 0; k < K; k++) eta += conditions[p][k] * unsuitability[i][k] * lift[k]
      if (ur[2 * at] < sigmoid(eta)) {
        structural[at] = 1
        responses[at] = 0
      } else {
        const q = guess[i] + (1 - guess[i]) * sigmoid(discrimination[i] * (ability[p] - difficulty[i]))
        responses[at] = ur[2 * at + 1] < q ? 1 : 0
      }
    }
  }
  return {
    students,
    items,
    responses,
    conditions,
    itemFeatures,
    ability,
    difficulty,
    discrimination,
    structural,
    conditionCount,
    group,
  }
}

export type LearnerModelKind = 'irt' | 'ktm' | 'zilm'

/** A fitted learner model. */
export interface LearnerFit {
  readonly model: LearnerModelKind
  readonly ability: Float64Array
  readonly difficulty: Float64Array
  readonly discrimination: Float64Array
  /** The zero-inflation intercept (IRT-ZILM), else −∞. */
  readonly intercept: number
  /** Context weights [F, K], row-major; empty for IRT. */
  readonly weights: Float64Array
  readonly converged: boolean
  readonly steps: number
}

type Params = { theta: Value; b: Value; logA: Value; intercept: Value; W: Value }

/**
 * Fit one learner model by penalised joint maximum likelihood with L-BFGS: Gaussian priors on the abilities (sd 1), the
 * difficulties (sd 2), the log discriminations (sd 1) and the context weights (sd 2). IRT: logit P(correct) = a(θ − b);
 * the linear KTM adds the context Σ_k z_k (X W)_ik to the logit; IRT-ZILM makes a zero structural with probability
 * σ(c + context) and otherwise uses the IRT probability.
 */
export function fitLearnerModel(
  data: LearnerData,
  model: LearnerModelKind,
  train: Uint8Array,
  options: { readonly maxSteps?: number; readonly init?: LearnerFit } = {},
): LearnerFit {
  const { students: P, items: I } = data
  const student: number[] = []
  const itemOf: number[] = []
  const ys: number[] = []
  data.responses.forEach((v, k) => {
    if (Number.isFinite(v) && train[k]) {
      student.push(Math.floor(k / I))
      itemOf.push(k % I)
      ys.push(v)
    }
  })
  const N = ys.length
  const y = tensor(ys)
  const sIdx = tensor(student, { dtype: 'int32' })
  const iIdx = tensor(itemOf, { dtype: 'int32' })
  const zObs = tensor(student.map((p) => data.conditions[p]))
  const X = tensor(data.itemFeatures)
  const contextual = model !== 'irt'

  const logLikelihood = (q: Params): Value => {
    const z = mul(exp(take(q.logA, iIdx)), sub(take(q.theta, sIdx), take(q.b, iIdx)))
    if (model === 'irt') return sum(sub(mul(y, z), softplus(z)))
    const context = sum(mul(zObs, take(matmul(X, q.W), iIdx, 0)), 1)
    if (model === 'ktm') {
      const zc = add(z, context)
      return sum(sub(mul(y, zc), softplus(zc)))
    }
    // Zero-inflated Bernoulli: log P(1) = log(1 − π) + log p, log P(0) = log(π + (1 − π)(1 − p)), π = σ(l).
    const l = add(q.intercept, context)
    const spl = softplus(l)
    const one = sub(sub(z, softplus(z)), spl)
    const zero = sub(log(add(exp(l), exp(neg(softplus(z))))), spl)
    return sum(add(mul(y, one), mul(sub(1, y), zero)))
  }
  const objective = (q: Params): Value => {
    let penalty = add(mul(0.5, sum(square(q.theta))), mul(0.5 / 4, sum(square(q.b))))
    penalty = add(penalty, mul(0.5, sum(square(q.logA))))
    if (contextual) penalty = add(penalty, mul(0.5 / 4, sum(square(q.W))))
    return sub(penalty, logLikelihood(q))
  }

  const base = options.init
  const x0 = {
    theta: base ? Array.from(base.ability) : new Array<number>(P).fill(0),
    b: base ? Array.from(base.difficulty) : new Array<number>(I).fill(0),
    logA: base ? Array.from(base.discrimination, Math.log) : new Array<number>(I).fill(0),
    intercept: [model === 'zilm' ? logit(0.05) : 0],
    W: Array.from({ length: F }, () => new Array<number>(K).fill(0)),
  }
  const result = lbfgs((q) => objective(q as Params), x0, {
    maxIterations: options.maxSteps ?? 1000,
    gradTol: 1e-4 * N,
  })
  const x = result.x as Params
  return {
    model,
    ability: Float64Array.from(toFlat(x.theta)),
    difficulty: Float64Array.from(toFlat(x.b)),
    discrimination: Float64Array.from(toFlat(x.logA), Math.exp),
    intercept: model === 'zilm' ? scalarOf(take(x.intercept, [0])) : -Infinity,
    weights: contextual ? Float64Array.from(toFlat(x.W)) : new Float64Array(0),
    converged: result.converged,
    steps: result.steps,
  }
}

/** P(correct), the base probability p and the zero-inflation probability π for every student and item (row-major). */
export function predictLearner(fit: LearnerFit, data: LearnerData) {
  const { students: P, items: I } = data
  const u = data.itemFeatures.map((x) =>
    Array.from({ length: K }, (_, k) =>
      fit.model === 'irt' ? 0 : x.reduce((a, v, f) => a + v * fit.weights[f * K + k], 0),
    ),
  )
  const correct = new Float64Array(P * I)
  const baseP = new Float64Array(P * I)
  const pi = new Float64Array(P * I)
  for (let p = 0; p < P; p++)
    for (let i = 0; i < I; i++) {
      let c = 0
      for (let k = 0; k < K; k++) c += data.conditions[p][k] * u[i][k]
      const z = fit.discrimination[i] * (fit.ability[p] - fit.difficulty[i])
      const at = p * I + i
      baseP[at] = sigmoid(z)
      if (fit.model === 'zilm') {
        pi[at] = sigmoid(fit.intercept + c)
        correct[at] = (1 - pi[at]) * baseP[at]
      } else correct[at] = fit.model === 'ktm' ? sigmoid(z + c) : baseP[at]
    }
  return { correct, base: baseP, pi }
}

/** Ability bias and RMSE per group, and the gap between the other groups and group 0. */
export function abilityEquity(estimate: ArrayLike<number>, truth: ArrayLike<number>, group: ArrayLike<number>) {
  const n = estimate.length
  let G = 0
  for (let p = 0; p < n; p++) G = Math.max(G, group[p] + 1)
  const s = new Float64Array(G)
  const sq = new Float64Array(G)
  const count = new Float64Array(G)
  let ref = 0
  let refN = 0
  let other = 0
  let otherN = 0
  let total = 0
  for (let p = 0; p < n; p++) {
    const e = estimate[p] - truth[p]
    s[group[p]] += e
    sq[group[p]] += e * e
    count[group[p]]++
    total += e * e
    if (group[p] === 0) {
      ref += e
      refN++
    } else {
      other += e
      otherN++
    }
  }
  return {
    groups: Array.from({ length: G }, (_, g) => ({
      group: g,
      size: count[g],
      bias: count[g] ? s[g] / count[g] : NaN,
      rmse: count[g] ? Math.sqrt(sq[g] / count[g]) : NaN,
    })),
    gap: refN && otherN ? other / otherN - ref / refN : NaN,
    rmse: Math.sqrt(total / Math.max(1, n)),
  }
}

export interface LearnerModelResult {
  readonly model: LearnerModelKind
  readonly fit: LearnerFit
  readonly equity: ReturnType<typeof abilityEquity>
  /** Mean negative log-likelihood of the held-out responses. */
  readonly test: { readonly nll: number }
  /** IRT-ZILM only: every observed zero, its posterior of being structural and the truth. */
  readonly zeros?: {
    readonly student: Int32Array
    readonly item: Int32Array
    readonly posterior: Float64Array
    readonly structural: Uint8Array
    readonly auroc: number
  }
}

/**
 * IRT, the linear KTM and IRT-ZILM fitted to the same training responses (a random 80 %), the KTM and ZILM started from
 * the IRT fit: ability bias by group, held-out negative log-likelihood and, for ZILM, the structural-zero posteriors.
 */
export function learnerModelRun(
  data: LearnerData,
  options: { readonly seed?: number; readonly maxSteps?: number; readonly testShare?: number } = {},
): { readonly results: LearnerModelResult[] } {
  const { seed = 0, maxSteps = 1000, testShare = 0.2 } = options
  const y = data.responses
  const u = toFlat(new Generator(keyFromPath(0, 'learner-split', seed)).uniform([y.length]))
  const train = new Uint8Array(y.length)
  const test = new Uint8Array(y.length)
  y.forEach((v, k) => {
    if (Number.isFinite(v)) (u[k] < testShare ? test : train)[k] = 1
  })
  const results: LearnerModelResult[] = []
  let init: LearnerFit | undefined
  for (const model of ['irt', 'ktm', 'zilm'] as const) {
    const fit = fitLearnerModel(data, model, train, { maxSteps, init })
    if (model === 'irt') init = fit
    const pred = predictLearner(fit, data)
    let nll = 0
    let n = 0
    y.forEach((v, k) => {
      if (!test[k] || !Number.isFinite(v)) return
      const q = Math.min(1 - 1e-12, Math.max(1e-12, pred.correct[k]))
      nll -= v === 1 ? Math.log(q) : Math.log(1 - q)
      n++
    })
    const result: LearnerModelResult = {
      model,
      fit,
      equity: abilityEquity(fit.ability, data.ability, data.group),
      test: { nll: n ? nll / n : NaN },
      ...(model === 'zilm' ? { zeros: structuralZeros(data, pred) } : {}),
    }
    results.push(result)
  }
  return { results }
}

/** The posterior that each observed zero is structural, π / (π + (1 − π)(1 − p)), and its AUROC against the truth. */
function structuralZeros(data: LearnerData, pred: ReturnType<typeof predictLearner>) {
  const I = data.items
  const student: number[] = []
  const item: number[] = []
  const posterior: number[] = []
  const truth: number[] = []
  data.responses.forEach((v, k) => {
    if (v !== 0) return
    student.push(Math.floor(k / I))
    item.push(k % I)
    const driven = (1 - pred.pi[k]) * (1 - pred.base[k])
    posterior.push(pred.pi[k] + driven === 0 ? 0 : pred.pi[k] / (pred.pi[k] + driven))
    truth.push(data.structural[k])
  })
  const both = truth.includes(1) && truth.includes(0)
  return {
    student: Int32Array.from(student),
    item: Int32Array.from(item),
    posterior: Float64Array.from(posterior),
    structural: Uint8Array.from(truth),
    auroc: both ? rocAucScore(truth, posterior).estimate.value : NaN,
  }
}
