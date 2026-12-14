/**
 * The alarm network with two callers (B, E → A → J, M) and the two exact computations the walkthrough figure steps
 * through: belief propagation by single messages (omai's tree schedule) and variable elimination one variable at a
 * time. Every factor operation and every inference result comes from omai-engine; this module only names the factors
 * and maps the factor-graph messages onto the edges of the network.
 */
import {
  allAssignments,
  bayesFactors,
  bayesNet,
  beliefPropagationAlgorithm,
  enumerate,
  factorMarginal,
  factorProductAll,
  factorValues,
  logTotal,
  normaliseFactor,
  reduceFactor,
  variableEliminationAlgorithm,
  type BayesNet,
  type Factor,
} from 'omai-engine/pgm'
import { iterate } from 'omai-engine/trace'

export const NODES = ['B', 'E', 'A', 'J', 'M'] as const
export type NodeName = (typeof NODES)[number]
export const PARENTS: Record<NodeName, readonly NodeName[]> = { B: [], E: [], A: ['B', 'E'], J: ['A'], M: ['A'] }

/** Observed states (0 or 1) of the observed nodes. */
export type Evidence = Partial<Record<NodeName, 0 | 1>>

/** The conditional probabilities of state 1: p(B = 1), p(E = 1), p(A = 1 | B, E), p(J = 1 | A), p(M = 1 | A). */
export interface AlarmCpts {
  readonly pB: number
  readonly pE: number
  /** p(A = 1 | B = b, E = e) at index 2b + e. */
  readonly pA: readonly [number, number, number, number]
  /** p(J = 1 | A = a) at index a. */
  readonly pJ: readonly [number, number]
  readonly pM: readonly [number, number]
}

const row = (p: number) => [1 - p, p]

/** The network as an omai Bayes network over binary nodes with states 0 and 1. */
export function alarmNetwork(c: AlarmCpts): BayesNet {
  const states = ['0', '1']
  return bayesNet([
    { name: 'B', states, parents: [], cpt: row(c.pB) },
    { name: 'E', states, parents: [], cpt: row(c.pE) },
    { name: 'A', states, parents: ['B', 'E'], cpt: c.pA.flatMap(row) },
    { name: 'J', states, parents: ['A'], cpt: c.pJ.flatMap(row) },
    { name: 'M', states, parents: ['A'], cpt: c.pM.flatMap(row) },
  ])
}

/** A factor as the page draws it: a TeX name, its variables and one row per joint assignment. */
export interface FactorTable {
  readonly name: string
  readonly variables: readonly string[]
  readonly rows: readonly { readonly states: readonly number[]; readonly value: number }[]
}

function table(name: string, f: Factor): FactorTable {
  const values = factorValues(f)
  const rows = allAssignments(f.variables, f.cardinality).map((a, i) => ({
    states: f.variables.map((v) => a[v] ?? 0),
    value: values[i] ?? 0,
  }))
  return { name, variables: f.variables, rows }
}

/** A variable as it appears in a factor's name: fixed by the evidence (`J=1`) or free. */
const term = (v: NodeName, ev: Evidence) => (ev[v] === undefined ? v : `${v}{=}${ev[v]}`)

/** The TeX name of a node's CPT after the evidence is fixed in it, e.g. p(J=1 | A). */
function cptName(v: NodeName, ev: Evidence): string {
  const pa = PARENTS[v]
  return pa.length ? `p(${term(v, ev)} \\mid ${pa.map((u) => term(u, ev)).join(', ')})` : `p(${term(v, ev)})`
}

/** The conditioning bar of a query given the evidence, e.g. `\mid J=1, M=1`, or nothing. */
export function evidenceTex(ev: Evidence): string {
  const obs = NODES.filter((v) => ev[v] !== undefined)
  return obs.length ? ` \\mid ${obs.map((v) => term(v, ev)).join(', ')}` : ''
}

/** Each node's CPT as a factor reduced by the evidence, with its name, in network order. */
function reducedCpts(bn: BayesNet, ev: Evidence): { child: NodeName; factor: Factor; name: string }[] {
  return bayesFactors(bn).map((f, i) => {
    const child = bn.nodes[i]?.name as NodeName
    return { child, factor: reduceFactor(f, ev), name: cptName(child, ev) }
  })
}

const sameFactor = (a: Factor, b: Factor) =>
  a.variables.length === b.variables.length &&
  a.variables.every((v, i) => v === b.variables[i]) &&
  a.logValues.every((x, i) => x === b.logValues[i])

// ---------------------------------------------------------------------------------------------------------------------
// Belief propagation

/**
 * One message of the tree schedule, in the language of Pearl's polytree algorithm. A message on a factor-graph edge
 * between a node's CPT factor and one of its parents is a message along the network edge parent → child: upwards the
 * evidence message lambda, downwards the prediction message pi. A message between a node's CPT factor and the node
 * itself stays at the node: pi(X), the prediction from X's parents (its prior when it has none), or lambda(X), the
 * evidence from X's children.
 */
export interface BpMessage {
  readonly kind: 'lambda' | 'pi'
  /** The network edge [parent, child] the message travels along, or null for a message at one node. */
  readonly edge: readonly [NodeName, NodeName] | null
  readonly from: NodeName
  readonly to: NodeName
  /** The node the message is about (its variable). */
  readonly variable: NodeName
  /** The message over the variable's states 0 and 1, normalised to sum to 1. */
  readonly values: readonly [number, number]
  readonly tex: string
}

export interface BpStep {
  /** The message sent at this step (null at step 0, when every message is uniform). */
  readonly message: BpMessage | null
  /** The current belief p(node = 1) of every node: the normalised product of its incoming messages. */
  readonly beliefs: Readonly<Record<NodeName, number>>
}

interface BpFrame {
  readonly beliefs: Readonly<Record<string, readonly number[]>>
}

/** Every message of one leaves-to-root-to-leaves pass of omai's belief propagation, with the beliefs after each. */
export function beliefPropagationTrace(bn: BayesNet, ev: Evidence): BpStep[] {
  // omai compiles the factor graph from the reduced CPTs, dropping those the evidence turns into constants; factor
  // index a is the a-th CPT left, so its child names the family.
  const families = reducedCpts(bn, ev).filter((f) => f.factor.variables.length > 0)
  const algorithm = beliefPropagationAlgorithm(bn, { evidence: ev, schedule: 'tree', granularity: 'message' })
  const steps: BpStep[] = []
  let edges: { factor: number; variable: NodeName }[] = []
  for (const { state, t } of iterate(algorithm, { maxSteps: 200 })) {
    const seen = algorithm.observe?.(state, t)
    if (seen === undefined) break
    if (t === 0)
      edges = (seen.messages ?? []).map((m) => {
        const p = m.payload as { factor: number; variable: string }
        return { factor: p.factor, variable: p.variable as NodeName }
      })
    const frame = seen.frame as unknown as BpFrame
    const beliefs = Object.fromEntries(
      NODES.map((v) => {
        const b = frame.beliefs[v]
        return [v, ev[v] !== undefined ? ev[v] : b ? (b[1] ?? 0) / ((b[0] ?? 0) + (b[1] ?? 0)) : 0.5]
      }),
    ) as Record<NodeName, number>
    const unit = state.sent[0]
    let message: BpMessage | null = null
    if (unit !== undefined) {
      const e = edges[unit.edge]
      const child = families[e?.factor ?? 0]?.child
      if (e !== undefined && child !== undefined) {
        const raw = (unit.kind === 'f2v' ? state.f2v : state.v2f)[unit.edge] ?? new Float64Array(2)
        const values = [Math.exp(raw[0] ?? 0), Math.exp(raw[1] ?? 0)] as [number, number]
        const v = e.variable
        if (v !== child) {
          // A factor-to-parent message is the child's evidence for the parent; a parent-to-factor one its prediction.
          message =
            unit.kind === 'f2v'
              ? {
                  kind: 'lambda',
                  edge: [v, child],
                  from: child,
                  to: v,
                  variable: v,
                  values,
                  tex: `\\lambda_{${child} \\to ${v}}`,
                }
              : {
                  kind: 'pi',
                  edge: [v, child],
                  from: v,
                  to: child,
                  variable: v,
                  values,
                  tex: `\\pi_{${v} \\to ${child}}`,
                }
        } else {
          message =
            unit.kind === 'f2v'
              ? { kind: 'pi', edge: null, from: v, to: v, variable: v, values, tex: `\\pi(${v})` }
              : { kind: 'lambda', edge: null, from: v, to: v, variable: v, values, tex: `\\lambda(${v})` }
        }
      }
    }
    steps.push({ message, beliefs })
  }
  return steps
}

// ---------------------------------------------------------------------------------------------------------------------
// Variable elimination

export type OrderRule = 'minFill' | 'parentsFirst' | 'childrenFirst'

/** One step of the walkthrough: the evidence fixed, one variable eliminated, or the final normalisation. */
export type VeStep =
  | { readonly kind: 'reduce'; readonly factors: readonly FactorTable[] }
  | {
      readonly kind: 'eliminate'
      readonly variable: string
      /** The factors that mention the variable, multiplied together. */
      readonly multiplied: readonly FactorTable[]
      /** Their product phi (null when no factor mentions the variable). */
      readonly product: FactorTable | null
      /** The new factor tau: the product with the variable summed out. */
      readonly result: FactorTable | null
      /** The factor set after the step. */
      readonly factors: readonly FactorTable[]
    }
  | {
      readonly kind: 'normalise'
      readonly multiplied: readonly FactorTable[]
      readonly product: FactorTable
      readonly answer: FactorTable
      readonly factors: readonly FactorTable[]
    }

export interface VeTrace {
  readonly query: NodeName
  readonly order: readonly string[]
  readonly steps: readonly VeStep[]
  /** p(query = 1 | evidence) from the elimination. */
  readonly answer: number
  /** p(query = 1 | evidence) by summing the full joint (omai's `enumerate`). */
  readonly enumeration: number
  /** p(evidence): the total of the final product. */
  readonly evidence: number
  /** The most entries in any product formed. */
  readonly largest: number
}

/** The elimination order of the hidden variables under a rule (min-fill is omai's default greedy order). */
function orderFor(rule: OrderRule, hidden: readonly NodeName[]): NodeName[] | undefined {
  if (rule === 'minFill') return undefined
  const topological = NODES.filter((v) => hidden.includes(v))
  return rule === 'parentsFirst' ? topological : [...topological].reverse()
}

/** Variable elimination of everything but the query, one variable per step, with the tables of each step. */
export function eliminationTrace(bn: BayesNet, query: NodeName, ev: Evidence, rule: OrderRule): VeTrace {
  const hidden = NODES.filter((v) => v !== query && ev[v] === undefined)
  const order = orderFor(rule, hidden)
  const algorithm = variableEliminationAlgorithm(bn, [query], { evidence: ev, ...(order && { order }) })
  const cpts = reducedCpts(bn, ev)
  const names = new Map<Factor, string>()
  const named = (fs: readonly Factor[]) => fs.map((f) => table(names.get(f) ?? '?', f))
  const steps: VeStep[] = []
  let previous: readonly Factor[] = []
  let finalOrder: readonly string[] = []
  let largest = 0
  for (const { state, t } of iterate(algorithm, { maxSteps: NODES.length + 1 })) {
    finalOrder = state.order
    largest = state.largest
    if (t === 0) {
      // The reduced CPTs, matched to their names (omai keeps them in network order).
      const unused = [...cpts]
      for (const f of state.factors) {
        const k = unused.findIndex((c) => sameFactor(c.factor, f))
        names.set(f, k >= 0 ? (unused.splice(k, 1)[0]?.name ?? '?') : '?')
      }
      steps.push({ kind: 'reduce', factors: named(state.factors) })
    } else {
      const variable = state.eliminated[state.eliminated.length - 1] ?? ''
      const removed = previous.filter((f) => !state.factors.includes(f))
      const added = state.factors.filter((f) => !previous.includes(f))
      const scope = (f: Factor) => f.variables.join(', ')
      for (const f of added) names.set(f, `\\tau_{${variable}}(${scope(f)})`)
      const product = removed.length ? factorProductAll(removed) : null
      steps.push({
        kind: 'eliminate',
        variable,
        multiplied: named(removed),
        product: product && table(`\\phi_{${variable}}(${scope(product)})`, product),
        result: added[0] ? table(names.get(added[0]) ?? '?', added[0]) : null,
        factors: named(state.factors),
      })
    }
    previous = state.factors
  }
  // Multiply what is left (factors over the query, and constants from the evidence), then normalise.
  const product = factorProductAll(previous)
  const answer = normaliseFactor(factorMarginal(product, [query]))
  steps.push({
    kind: 'normalise',
    multiplied: named(previous),
    product: table(`\\phi(${query})`, factorMarginal(product, [query])),
    answer: table(`p(${query}${evidenceTex(ev)})`, answer),
    factors: [],
  })
  return {
    query,
    order: finalOrder,
    steps,
    answer: factorValues(answer)[1] ?? 0,
    enumeration: factorValues(enumerate(bn, [query], ev))[1] ?? 0,
    evidence: Math.exp(logTotal(product)),
    largest,
  }
}

/** The exact posterior p(node = 1 | evidence) of every node, by enumeration (observed nodes at their states). */
export function exactMarginals(bn: BayesNet, ev: Evidence): Record<NodeName, number> {
  return Object.fromEntries(
    NODES.map((v) => [v, ev[v] !== undefined ? ev[v] : (factorValues(enumerate(bn, [v], ev))[1] ?? 0)]),
  ) as Record<NodeName, number>
}
