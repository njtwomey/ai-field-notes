/**
 * A structural SVM small enough to draw: two labels, a short sequence and a joint feature map with two weights, an
 * emission weight and a transition weight. The model is a `StructuredOracle` of omai-engine, so the engine's
 * structured-SVM solvers (`structuredSvmAlgorithm`: cutting planes, subgradient, block-coordinate Frank-Wolfe) train it,
 * and its decoders are the engine's `viterbi` and `forwardBackward`. Labels are 0 and 1 in code, 1 and 2 in the note.
 *
 * Joint feature map, for observations x_n and labels y_n with sign s(0) = -1, s(1) = +1:
 *   Phi_1(x, y) = sum_n x_n s(y_n)              (labels that agree with the sign of their observation)
 *   Phi_2(x, y) = sum_n [y_n = y_{n+1}]         (neighbours that share a label)
 */
import {
  forwardBackward,
  structuredSvmAlgorithm,
  structuredSvmPenalty,
  viterbi,
  type ChainModel,
  type StructuredOracle,
} from 'omai-engine/pgm'
import { iterate } from 'omai-engine/trace'

export type Weights = [number, number]
export type Labels = number[]
export type SvmSolver = 'n-slack' | 'one-slack' | 'subgradient' | 'bcfw'

const sign = (y: number) => (y === 1 ? 1 : -1)

/** The joint feature map Phi(x, y) = (sum_n x_n s(y_n), number of equal neighbours). */
export function jointFeatures(x: readonly number[], y: readonly number[]): Weights {
  let emit = 0
  let same = 0
  for (let n = 0; n < x.length; n++) {
    emit += x[n] * sign(y[n])
    if (n > 0 && y[n] === y[n - 1]) same += 1
  }
  return [emit, same]
}

/** Hamming loss: the number of positions where two labellings differ. */
export const hamming = (a: readonly number[], b: readonly number[]) =>
  a.reduce((s, v, n) => s + (v === b[n] ? 0 : 1), 0)

/** The chain of log potentials for weights w, with the Hamming loss against `gold` added to the node terms when given. */
function chainOf(w: ArrayLike<number>, x: readonly number[], gold?: readonly number[]): ChainModel {
  return {
    logInitial: [0, 0],
    logTransition: [
      [w[1], 0],
      [0, w[1]],
    ],
    logEmission: x.map((xn, n) => [0, 1].map((y) => w[0] * xn * sign(y) + (gold && gold[n] !== y ? 1 : 0))),
  }
}

/** The two-weight chain model as an engine oracle: features, expectations, (loss-augmented) Viterbi and Hamming loss. */
export const tinyChainOracle: StructuredOracle<readonly number[], readonly number[]> = {
  size: 2,
  features: (x, y) => Float64Array.from(jointFeatures(x, y)),
  expectations(w, x) {
    const fb = forwardBackward(chainOf(w, x))
    let emit = 0
    let same = 0
    fb.posteriors.forEach((p, n) => (emit += x[n] * (p[1] - p[0])))
    for (const pair of fb.pairwise) same += pair[0][0] + pair[1][1]
    return { counts: Float64Array.from([emit, same]), logPartition: fb.logLikelihood }
  },
  decode(w, x, options) {
    const best = viterbi(chainOf(w, x, options?.against))
    return { y: best.path, score: best.logProbability }
  },
  loss: (gold, predicted) => hamming(gold, predicted),
}

/** Every labelling of length n, as 0/1 arrays in binary order. */
export const allLabellings = (n: number): Labels[] =>
  Array.from({ length: 2 ** n }, (_, k) => Array.from({ length: n }, (_, i) => (k >> (n - 1 - i)) & 1))

/** One margin constraint: lambda . d >= loss - xi, with d = Phi(x, y_true) - Phi(x, y). */
export type Constraint = { d: Weights; loss: number; labellings: Labels[] }

/** The margin constraints of every wrong labelling, with labellings that give the same (d, loss) merged. */
export function marginConstraints(x: readonly number[], truth: readonly number[]): Constraint[] {
  const [t0, t1] = jointFeatures(x, truth)
  const byKey = new Map<string, Constraint>()
  for (const y of allLabellings(x.length)) {
    const loss = hamming(truth, y)
    if (loss === 0) continue
    const [f0, f1] = jointFeatures(x, y)
    const d: Weights = [t0 - f0, t1 - f1]
    const key = `${d[0].toFixed(9)},${d[1].toFixed(9)},${loss}`
    const seen = byKey.get(key)
    if (seen) seen.labellings.push(y)
    else byKey.set(key, { d, loss, labellings: [y] })
  }
  return [...byKey.values()]
}

/**
 * The part of the line w . d = loss inside the box [lo, hi]², as two end points, or undefined when it misses the box:
 * the boundary of one margin constraint in the weight plane.
 */
export function boundarySegment(c: Constraint, lo: number, hi: number): [Weights, Weights] | undefined {
  const [a, b] = c.d
  const ends: Weights[] = []
  const inside = (v: number) => v >= lo - 1e-9 && v <= hi + 1e-9
  if (b !== 0) for (const w0 of [lo, hi]) if (inside((c.loss - a * w0) / b)) ends.push([w0, (c.loss - a * w0) / b])
  if (a !== 0) for (const w1 of [lo, hi]) if (inside((c.loss - b * w1) / a)) ends.push([(c.loss - b * w1) / a, w1])
  if (ends.length < 2) return undefined
  ends.sort((p, q) => p[0] - q[0] || p[1] - q[1])
  return [ends[0], ends[ends.length - 1]]
}

/** The structured hinge at w: max(0, max over constraints of loss - w . d). */
export const hingeAt = (cons: readonly Constraint[], w: ArrayLike<number>) =>
  cons.reduce((m, c) => Math.max(m, c.loss - w[0] * c.d[0] - w[1] * c.d[1]), 0)

/** The note's objective (1/2)||w||^2 + C * hinge for one training sequence. */
export const objectiveAt = (cons: readonly Constraint[], C: number, w: ArrayLike<number>) =>
  0.5 * (w[0] * w[0] + w[1] * w[1]) + C * hingeAt(cons, w)

/** The most violated labelling at w: loss-augmented Viterbi, and its violation loss + w.Phi(y) - w.Phi(y_true). */
export function mostViolated(x: readonly number[], truth: readonly number[], w: ArrayLike<number>) {
  const { y, score } = tinyChainOracle.decode(w, x, { against: truth })
  const t = jointFeatures(x, truth)
  return { y: [...y], violation: score - (w[0] * t[0] + w[1] * t[1]) }
}

/** Plain Viterbi prediction at w. */
export const predict = (x: readonly number[], w: ArrayLike<number>): Labels => [...tinyChainOracle.decode(w, x).y]

/** One step of a training run: the weights, the objective in the note's units and what the solver reports. */
export type TraceStep = {
  w: Weights
  objective: number
  hinge: number
  constraints: number
  /** The loss-augmented argmax at w: the constraint a cutting-plane round would add next. */
  violator: Labels
  violation: number
}

/**
 * Train the structural SVM on one sequence with an engine solver and keep every iterate. The engine minimises
 * c2 ||w||^2 + hinge with c2 = 1 / (2C) (`structuredSvmPenalty`), which is the note's objective divided by C.
 */
export function trainTrace(
  x: readonly number[],
  truth: readonly number[],
  C: number,
  solver: SvmSolver,
  maxSteps: number,
): TraceStep[] {
  const cons = marginConstraints(x, truth)
  const algorithm = structuredSvmAlgorithm(
    { oracle: tinyChainOracle, data: [{ x, y: truth }], penalty: structuredSvmPenalty(C) },
    { solver: { kind: solver }, tol: 1e-6 },
  )
  const steps: TraceStep[] = []
  for (const { state } of iterate(algorithm, { maxSteps, seed: 0 })) {
    const w: Weights = [state.weights[0] ?? 0, state.weights[1] ?? 0]
    const v = mostViolated(x, truth, w)
    steps.push({
      w,
      objective: objectiveAt(cons, C, w),
      hinge: hingeAt(cons, w),
      constraints: state.constraints ?? 0,
      violator: v.y,
      violation: v.violation,
    })
  }
  return steps
}
