/**
 * The symbolic regression figure's search, in the site's stage worker: the engine's genetic programming
 * (`geneticProgrammingAlgorithm` with `regressionFitness`, Koza's arithmetic primitives and optionally a protected
 * square root) on the semi-major axes and orbital periods of the eight planets, recording each generation's
 * population as (size, error) and the Pareto front of the smallest error at each size seen so far.
 */
import {
  arithmeticPrimitives,
  evaluateTree,
  formatTree,
  geneticProgrammingAlgorithm,
  regressionFitness,
  treeSize,
  type ExprTree,
} from 'omai-engine/search'
import { iterate } from 'omai-engine/trace'

/** Semi-major axis a (astronomical units) and orbital period T (years) of the planets. */
export const PLANETS: readonly { readonly name: string; readonly a: number; readonly period: number }[] = [
  { name: 'Mercury', a: 0.387, period: 0.241 },
  { name: 'Venus', a: 0.723, period: 0.615 },
  { name: 'Earth', a: 1, period: 1 },
  { name: 'Mars', a: 1.524, period: 1.881 },
  { name: 'Jupiter', a: 5.203, period: 11.862 },
  { name: 'Saturn', a: 9.537, period: 29.457 },
  { name: 'Uranus', a: 19.19, period: 84.01 },
  { name: 'Neptune', a: 30.07, period: 164.8 },
]
/** The grid of semi-major axes on which a model's curve is drawn (log-spaced from 0.3 to 40). */
export const A_GRID = Array.from({ length: 49 }, (_, i) => 0.3 * (40 / 0.3) ** (i / 48))
/** The largest tree kept on the front. */
const MAX_FRONT_SIZE = 15

export interface SymbolicInput {
  readonly generations: number
  readonly population: number
  readonly parsimony: number
  readonly withSqrt: boolean
  readonly seed: number
}

export interface FrontMember {
  readonly size: number
  readonly mse: number
  /** The formula in infix notation. */
  readonly formula: string
  /** The model's period on {@link A_GRID}, for drawing. */
  readonly curve: number[]
}

export interface Generation {
  /** Size and mean squared error of every finite tree in the population. */
  readonly sizes: number[]
  readonly errors: number[]
  /** The Pareto front so far: smallest error at each size, keeping only sizes that improve on every smaller one. */
  readonly front: FrontMember[]
  /** The tree with the best parsimony-penalised fitness in this generation. */
  readonly best: FrontMember
}

export interface SymbolicRun {
  readonly input: SymbolicInput
  readonly generations: Generation[]
}

const PRECEDENCE: Record<string, number> = { add: 1, sub: 1, mul: 2, div: 2 }
const SYMBOL: Record<string, string> = { add: ' + ', sub: ' − ', mul: '·', div: '/' }

/** A tree in infix notation with the fewest brackets that keep its meaning, e.g. `a·√a`. */
export function infix(tree: ExprTree): string {
  if ('variable' in tree) return tree.variable
  if ('constant' in tree) return String(tree.constant)
  const [first, second] = tree.children
  if (tree.op === 'sqrt' && first) {
    const inner = infix(first)
    return 'op' in first ? `√(${inner})` : `√${inner}`
  }
  const own = PRECEDENCE[tree.op] ?? 3
  const wrap = (child: ExprTree | undefined, right: boolean) => {
    if (!child) return '?'
    const text = infix(child)
    if (!('op' in child) || child.op === 'sqrt') return text
    const inner = PRECEDENCE[child.op] ?? 3
    const needs = inner < own || (right && inner === own && (tree.op === 'sub' || tree.op === 'div'))
    return needs ? `(${text})` : text
  }
  return `${wrap(first, false)}${SYMBOL[tree.op] ?? ` ${tree.op} `}${wrap(second, true)}`
}

export function searchFormulas(input: SymbolicInput, progress: (fraction: number) => void): SymbolicRun {
  const { generations, population, parsimony, withSqrt, seed } = input
  const functions = [
    ...arithmeticPrimitives(),
    ...(withSqrt ? [{ name: 'sqrt', arity: 1, apply: ([v = 0]: readonly number[]) => Math.sqrt(Math.abs(v)) }] : []),
  ]
  const inputs = PLANETS.map((p) => ({ a: p.a }))
  const targets = PLANETS.map((p) => p.period)
  const describe = (tree: ExprTree): FrontMember => {
    const fitted = inputs.map((env) => evaluateTree(tree, functions, env))
    const mse = fitted.reduce((s, v, i) => s + (v - (targets[i] ?? 0)) ** 2, 0) / fitted.length
    const curve = A_GRID.map((a) => evaluateTree(tree, functions, { a }))
    return { size: treeSize(tree), mse, formula: infix(tree), curve }
  }
  const algorithm = geneticProgrammingAlgorithm(
    { functions, variables: ['a'], constants: [1, 2] },
    regressionFitness(functions, inputs, targets, parsimony),
    { populationSize: population, maxDepth: 6, initialDepth: 4 },
  )
  const hall = new Map<number, FrontMember>()
  const out: Generation[] = []
  for (const { t, state } of iterate(algorithm, { maxSteps: generations, seed })) {
    const sizes: number[] = []
    const errors: number[] = []
    const cache = new Map<string, FrontMember>()
    for (const tree of state.population) {
      const key = formatTree(tree)
      const member = cache.get(key) ?? describe(tree)
      cache.set(key, member)
      if (!Number.isFinite(member.mse)) continue
      sizes.push(member.size)
      errors.push(member.mse)
      const current = hall.get(member.size)
      if (member.size <= MAX_FRONT_SIZE && (!current || member.mse < current.mse)) hall.set(member.size, member)
    }
    const front: FrontMember[] = []
    for (const member of [...hall.values()].sort((x, y) => x.size - y.size)) {
      const last = front[front.length - 1]
      if (!last || member.mse < last.mse * (1 - 1e-9)) front.push(member)
    }
    out.push({ sizes, errors, front, best: describe(state.best) })
    progress(Math.min(0.99, (t + 1) / Math.max(1, generations)))
  }
  progress(1)
  return { input, generations: out }
}
