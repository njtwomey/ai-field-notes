/**
 * Figure-specific helpers for the fuzzy-logic notes of the neuro-symbolic chapter, composed from omai-engine calls: a
 * binary connective of a t-norm family evaluated with its two partial derivatives on a grid of truth values, and
 * gradient ascent of one connective on the logits of its two inputs (each truth value a sigmoid of a logit, as for a
 * network's output).
 */
import { grad } from 'omai-engine/autodiff'
import { type NormName, normFamily } from 'omai-engine/logic'
import { minimizer, sgd } from 'omai-engine/optim'
import { key } from 'omai-engine/random'
import { neg, sigmoid, sliceAxis, sum, tensor, toArray, toFlat, type Value } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'

/** The binary connectives a figure can show. */
export type Connective = 'and' | 'or' | 'residuum' | 'implies'

/** A connective of a family as a function of two tensors of truth values. */
export function connective(family: NormName, which: Connective): (a: Value, b: Value) => Value {
  const f = normFamily(family)
  switch (which) {
    case 'and':
      return (a, b) => f.and(a, b)
    case 'or':
      return (a, b) => f.or(a, b)
    case 'residuum':
      return (a, b) => f.residuum(a, b)
    case 'implies':
      return (a, b) => f.implies(a, b)
  }
}

/** The connective's truth values and partial derivatives on a square grid of [0, 1]², rows indexed by b. */
export interface ConnectiveGrid {
  /** The grid coordinates, shared by a and b. */
  readonly axis: number[]
  /** `[row b][column a]` truth values. */
  readonly value: number[][]
  readonly da: number[][]
  readonly db: number[][]
}

/**
 * Evaluate a connective and its two partial derivatives on a grid. Each cell is independent, so the gradient of the sum
 * of the cells with respect to the two input grids holds every cell's partial derivatives.
 */
export function connectiveGrid(family: NormName, which: Connective, axis: readonly number[]): ConnectiveGrid {
  const op = connective(family, which)
  const a = tensor(axis.map(() => axis))
  const b = tensor(axis.map((v) => axis.map(() => v)))
  const g = grad((p: { a: Value; b: Value }) => sum(op(p.a, p.b)))({ a, b })
  return {
    axis: [...axis],
    value: toArray(op(a, b)) as number[][],
    da: toArray(g.a) as number[][],
    db: toArray(g.b) as number[][],
  }
}

/** The connective's value and its two partial derivatives at one point. */
export function connectiveAt(family: NormName, which: Connective, a: number, b: number) {
  const op = connective(family, which)
  const g = grad((p: { a: Value; b: Value }) => sum(op(p.a, p.b)))({ a: tensor([a]), b: tensor([b]) })
  return { value: toFlat(op(tensor([a]), tensor([b])))[0], da: toFlat(g.a)[0], db: toFlat(g.b)[0] }
}

const logit = (p: number) => Math.log(p / (1 - p))

/** A path of gradient ascent on a connective, in truth values. */
export interface AscentPath {
  readonly a: number[]
  readonly b: number[]
  readonly truth: number[]
}

/**
 * Gradient ascent of a connective's truth value on the logits of its two inputs, from truth values (a, b) in (0, 1):
 * plain gradient steps of the given rate on `-op(σ(u), σ(v))`. Returns the truth values at the start and after every step.
 */
export function ascentPath(
  family: NormName,
  which: Connective,
  start: readonly [number, number],
  rate: number,
  steps: number,
): AscentPath {
  const op = connective(family, which)
  const clamp = (p: number) => Math.min(1 - 1e-6, Math.max(1e-6, p))
  // The minimizer passes its parameter tree untyped; here it is the logit vector.
  const objective = (params: unknown) => {
    const u = params as Value
    return neg(sum(op(sigmoid(sliceAxis(u, 0, 0, 1)), sigmoid(sliceAxis(u, 0, 1, 2)))))
  }
  const algorithm = minimizer(
    objective,
    tensor([logit(clamp(start[0])), logit(clamp(start[1]))]),
    sgd({ learningRate: rate }),
  )
  const path: AscentPath = { a: [], b: [], truth: [] }
  for (const step of iterate(algorithm, { key: key(0), maxSteps: steps })) {
    const [u = 0, v = 0] = toFlat(step.state.params as Value)
    const a = 1 / (1 + Math.exp(-u))
    const b = 1 / (1 + Math.exp(-v))
    path.a.push(a)
    path.b.push(b)
    path.truth.push(-Number(step.state.value))
  }
  return path
}
