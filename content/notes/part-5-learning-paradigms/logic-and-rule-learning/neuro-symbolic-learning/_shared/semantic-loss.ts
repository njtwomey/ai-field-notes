/**
 * Figure-specific helpers for the semantic-loss note, composed from omai-engine calls. The semantic loss of the
 * exactly-one constraint is minus the log of its weighted model count, evaluated on the engine's compiled circuit
 * (`compileDdnnf`, `negLogEvaluate` in log space) so that it is differentiable in the output probabilities. The fuzzy
 * losses evaluate the same constraint with the engine's product t-norm in two equivalent encodings, and entropy
 * minimisation uses the engine's binary entropy.
 */
import { grad } from 'omai-engine/autodiff'
import { binaryEntropy } from 'omai-engine/information'
import { compileDdnnf, formulaSatisfaction } from 'omai-engine/logic'
import { minimizer, sgd } from 'omai-engine/optim'
import { key } from 'omai-engine/random'
import {
  add,
  clip,
  log,
  neg,
  sigmoid,
  sliceAxis,
  squeeze,
  sum,
  tensor,
  toArray,
  toFlat,
  type Value,
} from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'

/** The exactly-one constraint over three outputs, in conjunctive and disjunctive normal form. */
export const VARIABLES = ['x1', 'x2', 'x3'] as const
export const EXACTLY_ONE_CNF = '(x1 | x2 | x3) & (~x1 | ~x2) & (~x1 | ~x3) & (~x2 | ~x3)'
export const EXACTLY_ONE_DNF = '(x1 & ~x2 & ~x3) | (~x1 & x2 & ~x3) | (~x1 & ~x2 & x3)'

/** The losses the figure compares. */
export type ConstraintLoss = 'semantic' | 'cnf' | 'dnf' | 'entropy'

const EPS = 1e-9
/** The exactly-one constraint compiled once to a decision-DNNF circuit. */
const CIRCUIT = compileDdnnf(EXACTLY_ONE_CNF, { order: [...VARIABLES] })

const named = (p: readonly Value[]) => ({ x1: p[0] as Value, x2: p[1] as Value, x3: p[2] as Value })

/**
 * The probability that independent Bernoulli outputs satisfy the constraint, the weighted model count. Elementwise
 * over tensors of any one shape.
 */
export function modelCount(p: readonly Value[]): Value {
  return CIRCUIT.evaluate(named(p))
}

/** One loss of the three outputs, elementwise. */
export function constraintLoss(kind: ConstraintLoss, p: readonly Value[]): Value {
  const values = named(p)
  switch (kind) {
    case 'semantic':
      return CIRCUIT.negLogEvaluate(values)
    case 'cnf':
      return neg(log(clip(formulaSatisfaction(EXACTLY_ONE_CNF, values), EPS, 1)))
    case 'dnf':
      return neg(log(clip(formulaSatisfaction(EXACTLY_ONE_DNF, values), EPS, 1)))
    case 'entropy':
      return p.map((v) => binaryEntropy(v)).reduce((a, b) => add(a, b))
  }
}

/** A loss over the (p1, p2) grid with p3 fixed, and its two partial derivatives; rows index p2. */
export function lossGrid(kind: ConstraintLoss, p3: number, axis: readonly number[]) {
  const p1 = tensor(axis.map(() => [...axis]))
  const p2 = tensor(axis.map((v) => axis.map(() => v)))
  const third = tensor(axis.map(() => axis.map(() => p3)))
  const f = (q: { p1: Value; p2: Value }) => sum(constraintLoss(kind, [q.p1, q.p2, third]))
  const g = grad(f)({ p1, p2 })
  return {
    value: toArray(constraintLoss(kind, [p1, p2, third])) as number[][],
    d1: toArray(g.p1) as number[][],
    d2: toArray(g.p2) as number[][],
  }
}

/** The loss, the model count and the gradient with respect to the three probabilities at one point. */
export function lossAt(kind: ConstraintLoss, p: readonly [number, number, number]) {
  const f = (q: Value) =>
    sum(
      constraintLoss(
        kind,
        [0, 1, 2].map((i) => squeeze(sliceAxis(q, 0, i, i + 1), 0)),
      ),
    )
  const q = tensor([...p])
  return {
    loss: toFlat(f(q))[0] ?? Number.NaN,
    count: toFlat(modelCount(p.map((v) => tensor(v))))[0] ?? Number.NaN,
    gradient: Array.from(toFlat(grad(f)(q))),
  }
}

/** A run of gradient descent on the logits of the three outputs. */
export interface DescentPath {
  /** `[step][3]` probabilities. */
  readonly p: number[][]
  /** The probability of satisfying the constraint at each step. */
  readonly count: number[]
}

/** Gradient descent on a loss with respect to the outputs' logits, from probabilities strictly inside (0, 1). */
export function descentPath(
  kind: ConstraintLoss,
  start: readonly [number, number, number],
  rate: number,
  steps: number,
): DescentPath {
  const logit = (v: number) => {
    const c = Math.min(1 - 1e-6, Math.max(1e-6, v))
    return Math.log(c / (1 - c))
  }
  // The minimizer passes its parameter tree untyped; here it is the logit vector.
  const objective = (params: unknown) => {
    const q = sigmoid(params as Value)
    return sum(
      constraintLoss(
        kind,
        [0, 1, 2].map((i) => squeeze(sliceAxis(q, 0, i, i + 1), 0)),
      ),
    )
  }
  const algorithm = minimizer(objective, tensor(start.map(logit)), sgd({ learningRate: rate }))
  const out: DescentPath = { p: [], count: [] }
  for (const step of iterate(algorithm, { key: key(0), maxSteps: steps })) {
    const u = Array.from(toFlat(step.state.params as Value))
    const q = u.map((v) => 1 / (1 + Math.exp(-v)))
    out.p.push(q)
    out.count.push(toFlat(modelCount(q.map((v) => tensor(v))))[0] ?? Number.NaN)
  }
  return out
}
