/**
 * The soft-unification example of the neural theorem prover note, on omai-engine's `neuralTheoremProver`. A knowledge
 * base of three facts, fatherOf(abe,homer), parentOf(homer,bart) and grandpaOf(clancy,lisa), and one rule template
 * #1(X,Y) :- #2(X,Z), #3(Z,Y) whose three predicate vectors live in a 2-d embedding plane beside the fixed predicates.
 * The query is grandpaOf(abe,bart). Constants sit far apart outside the plane shown, so each unifies only with itself.
 */
import { grad } from 'omai-engine/autodiff'
import { rbfKernel } from 'omai-engine/kernels'
import { type NeuralTheoremProver, neuralTheoremProver } from 'omai-engine/logic'
import { minimizer, sgd } from 'omai-engine/optim'
import { keyFromPath } from 'omai-engine/random'
import { concat, item, log, neg, tensor, toFlat, type Value } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'

export type Template = '#1' | '#2' | '#3'
export type Point = readonly [number, number]
export type Templates = Readonly<Record<Template, Point>>

export const TEMPLATES: readonly Template[] = ['#1', '#2', '#3']
export const FACTS = ['fatherOf(abe,homer)', 'parentOf(homer,bart)', 'grandpaOf(clancy,lisa)'] as const
export const RULE = '#1(X,Y) :- #2(X,Z), #3(Z,Y)'
export const QUERY = { predicate: 'grandpaOf', args: ['abe', 'bart'] } as const

/** The fixed predicate embeddings, and the predicate each template must reach for the query's proof. */
export const PREDICATES: Readonly<Record<string, Point>> = {
  grandpaOf: [-1.5, 0],
  fatherOf: [1.5, 0],
  parentOf: [0, 1.5],
}
export const TARGET: Readonly<Record<Template, string>> = { '#1': 'grandpaOf', '#2': 'fatherOf', '#3': 'parentOf' }
export const START: Templates = { '#1': [-1, 0.5], '#2': [1.5, -1], '#3': [0.3, 1.4] }

const CONSTANTS = ['abe', 'homer', 'bart', 'clancy', 'lisa']
const provers = new Map<number, NeuralTheoremProver>()

/** The prover for a kernel width (cached). */
export function prover(mu: number): NeuralTheoremProver {
  let p = provers.get(mu)
  if (p === undefined) {
    p = neuralTheoremProver(
      { facts: [...FACTS], rules: [RULE], dimension: 2, depth: 1, kernelWidth: mu },
      keyFromPath(0, 1),
    )
    provers.set(mu, p)
  }
  return p
}

/** The embedding vector of every symbol, in the prover's order, for given template positions. */
export function thetaOf(p: NeuralTheoremProver, templates: Templates): number[] {
  return p.symbols.flatMap((s) => {
    const fixed = PREDICATES[s]
    if (fixed) return [...fixed]
    if (s === '#1' || s === '#2' || s === '#3') return [...templates[s]]
    const c = CONSTANTS.indexOf(s)
    return [20 + 10 * c, 20]
  })
}

const offsets = (p: NeuralTheoremProver) => TEMPLATES.map((t) => 2 * p.symbols.indexOf(t))

export interface Proof {
  /** The query's proof score. */
  readonly score: number
  /** The unification score of each template with its target predicate. */
  readonly unify: Readonly<Record<Template, number>>
  /** The gradient of the proof score with respect to each template vector. */
  readonly gradient: Readonly<Record<Template, Point>>
  /** The nearest fixed predicate to each template. */
  readonly decoded: Readonly<Record<Template, string>>
}

/** The proof score, the unification scores, the gradient and the decoded rule at given template positions. */
export function proofAt(mu: number, templates: Templates): Proof {
  const p = prover(mu)
  const theta = thetaOf(p, templates)
  const goal = { predicate: QUERY.predicate, args: [...QUERY.args] }
  const score = item(p.score(theta, goal))
  const g = Array.from(toFlat(grad((t: Value) => p.score(t, goal))(tensor(theta))))
  const kernel = rbfKernel({ lengthScale: mu })
  const at = offsets(p)
  const decodedRaw = p.decode(theta)
  const record = <V>(f: (t: Template, i: number) => V) =>
    Object.fromEntries(TEMPLATES.map((t, i) => [t, f(t, i)])) as Record<Template, V>
  return {
    score,
    unify: record((t) => item(kernel.k([...templates[t]], [...(PREDICATES[TARGET[t]] ?? [0, 0])]))),
    gradient: record((_, i) => [g[at[i] ?? 0] ?? 0, g[(at[i] ?? 0) + 1] ?? 0] as const),
    decoded: record((t) => decodedRaw[t]?.symbol ?? '?'),
  }
}

/** The query's proof score over a grid of positions of one template, the others held: `[row y][column x]`. */
export function scoreGrid(mu: number, templates: Templates, moving: Template, axis: readonly number[]): number[][] {
  const p = prover(mu)
  const goal = { predicate: QUERY.predicate, args: [...QUERY.args] }
  return axis.map((y) => axis.map((x) => item(p.score(thetaOf(p, { ...templates, [moving]: [x, y] }), goal))))
}

export interface Ascent {
  /** `[template][step]` positions, the start first. */
  readonly x: Readonly<Record<Template, number[]>>
  readonly y: Readonly<Record<Template, number[]>>
  /** The proof score and each template's unification score with its target, per step. */
  readonly score: number[]
  readonly unify: Readonly<Record<Template, number[]>>
}

/**
 * Plain gradient ascent on the log proof score of the query over the three template vectors, the other embeddings held.
 * The templates are the last symbols the prover registers, so their coordinates are the tail of the parameter vector.
 */
export function ascent(mu: number, templates: Templates, rate: number, steps: number): Ascent {
  const p = prover(mu)
  const goal = { predicate: QUERY.predicate, args: [...QUERY.args] }
  const theta = thetaOf(p, templates)
  const head = theta.length - 2 * TEMPLATES.length
  if (offsets(p).some((o, i) => o !== head + 2 * i)) throw new Error('soft unification: templates are not last')
  const fixed = tensor(theta.slice(0, head))
  // The minimizer passes its parameter tree untyped; here it is the templates' coordinates.
  const objective = (params: unknown) => neg(log(p.score(concat([fixed, params as Value], 0), goal)))
  const algorithm = minimizer(objective, tensor(theta.slice(head)), sgd({ learningRate: rate }))
  const kernel = rbfKernel({ lengthScale: mu })
  const out: Ascent = {
    x: { '#1': [], '#2': [], '#3': [] },
    y: { '#1': [], '#2': [], '#3': [] },
    score: [],
    unify: { '#1': [], '#2': [], '#3': [] },
  }
  for (const step of iterate(algorithm, { key: keyFromPath(0, 2), maxSteps: steps })) {
    const z = Array.from(toFlat(step.state.params as Value))
    TEMPLATES.forEach((t, i) => {
      const at: [number, number] = [z[2 * i] ?? 0, z[2 * i + 1] ?? 0]
      out.x[t].push(at[0])
      out.y[t].push(at[1])
      out.unify[t].push(item(kernel.k(at, [...(PREDICATES[TARGET[t]] ?? [0, 0])])))
    })
    out.score.push(Math.exp(-Number(step.state.value)))
  }
  return out
}
