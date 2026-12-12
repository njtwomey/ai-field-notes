/**
 * CORELS, certifiably optimal rule lists (Angelino et al. 2018, Algorithm 1), with every generated prefix recorded for
 * a figure to replay. Over lists of distinct pre-mined antecedents (each rule predicting the majority class of the rows
 * it captures, the default rule the majority of the rest) it minimises `R = misclassified share + λ K` by branch and
 * bound over the prefix tree, breadth first or best first by lower bound (omai `heap`). Bounds: the hierarchical bound
 * `b = prefix errors / n + λ K` (Theorem 1), the one-step lookahead (Lemma 2), the support and accurate-support bounds
 * (Theorems 10 and 11), the permutation bound (Corollary 16) and the equivalent-points bound (Theorem 20). An empty
 * queue certifies the best list; `maxNodes` evaluated prefixes stop the search without a certificate.
 *
 * Stands in for a missing engine function (OMAI_ENGINE_GAPS.md ST-2): omai `corelsAlgorithm` is best first only,
 * mines its own antecedents and keeps no node records (wanted: `corelsAlgorithm(data, { order: 'breadth' | 'best',
 * record: 'nodes' })` with each node's parent, prefix, bound, objective, generated / decided steps and status).
 */
import { heap } from 'omai-engine/base'
import type { Antecedent } from './rule-conditions'

/** Options of `corels`. */
export type CorelsOptions = {
  /** The price λ ≥ 0 of one rule in training error (default 0.01). */
  lambda?: number
  /** `breadth` (default) or `best` (smallest lower bound first). */
  order?: 'breadth' | 'best'
  /** Stop after evaluating this many prefixes (default 200000), without a certificate. */
  maxNodes?: number
}

/** What became of a generated prefix: still queued, expanded, a leaf, or the bound that discarded it. */
export type NodeStatus =
  | 'queued'
  | 'expanded'
  | 'leaf'
  | 'bound'
  | 'lookahead'
  | 'support'
  | 'accurate-support'
  | 'permutation'
  | 'equivalent-points'

/** A generated prefix: its parent (−1 for the root), antecedents, bound, risk once evaluated (NaN before), status. */
export type CorelsNode = {
  id: number
  parent: number
  prefix: number[]
  bound: number
  objective: number
  status: NodeStatus
  /** The search steps at which it was generated and got its status. */
  generated: number
  decided: number
}

/** One search step: the node popped, the best list after it, its risk and the queue's length. */
export type CorelsStep = { node: number; best: number[]; bestObjective: number; queue: number }

/** The best list, its labels, default and risk, the certificate, every prefix and every step. */
export type CorelsResult = {
  best: number[]
  labels: number[]
  defaultLabel: number
  bestObjective: number
  certified: boolean
  nodes: CorelsNode[]
  steps: CorelsStep[]
}

/** Branch-and-bound search for the rule list of least regularised risk (see the module comment). */
export function corels(
  antecedents: readonly Antecedent[],
  y: ArrayLike<number>,
  options: CorelsOptions = {},
): CorelsResult {
  const lambda = options.lambda ?? 0.01
  const order = options.order ?? 'breadth'
  const maxNodes = options.maxNodes ?? 200000
  const n = y.length
  let K = 2
  for (let i = 0; i < n; i++) K = Math.max(K, y[i] + 1)

  // Rows every antecedent treats alike: any list misclassifies the minority labels of each such group (Theorem 20).
  const classOf = new Int32Array(n)
  {
    const ids = new Map<string, number>()
    for (let i = 0; i < n; i++) {
      let k = ''
      for (const a of antecedents) k += a.mask[i] ? '1' : '0'
      if (!ids.has(k)) ids.set(k, ids.size)
      classOf[i] = ids.get(k) as number
    }
  }
  const nClasses = classOf.reduce((a, b) => Math.max(a, b + 1), 0)
  const minorityErrors = (uncaptured: Uint8Array) => {
    const c = new Int32Array(nClasses * K)
    for (let i = 0; i < n; i++) if (uncaptured[i]) c[classOf[i] * K + y[i]]++
    let e = 0
    for (let g = 0; g < nClasses; g++) {
      let total = 0
      let most = 0
      for (let k = 0; k < K; k++) {
        total += c[g * K + k]
        most = Math.max(most, c[g * K + k])
      }
      e += total - most
    }
    return e / n
  }

  type Work = { uncaptured: Uint8Array; prefixErrors: number; labels: number[]; floor: number }
  const nodes: CorelsNode[] = []
  const steps: CorelsStep[] = []
  const work = new Map<number, Work>()
  const permutation = new Map<string, { bound: number; id: number }>()

  const majority = (mask: Uint8Array) => {
    const c = new Array<number>(K).fill(0)
    for (let i = 0; i < n; i++) if (mask[i]) c[y[i]]++
    let best = 0
    for (let k = 1; k < K; k++) if (c[k] > c[best]) best = k
    return { label: best, correct: c[best], total: c.reduce((a, b) => a + b, 0) }
  }

  const all = new Uint8Array(n).fill(1)
  nodes.push({ id: 0, parent: -1, prefix: [], bound: 0, objective: NaN, status: 'queued', generated: 0, decided: 0 })
  work.set(0, { uncaptured: all, prefixErrors: 0, labels: [], floor: minorityErrors(all) })
  // First in, first out, or a min-heap on the bound.
  const fifo: number[] = []
  let head = 0
  const byBound = heap<number>((a, b) => nodes[a].bound - nodes[b].bound)
  const queue = {
    get size() {
      return order === 'best' ? byBound.size : fifo.length - head
    },
    push: (id: number) => (order === 'best' ? byBound.push(id) : fifo.push(id)),
    pop: (): number => (order === 'best' ? (byBound.pop() as number) : fifo[head++]),
  }
  queue.push(0)
  let best: number[] = []
  let bestLabels: number[] = []
  let bestDefault = 0
  let bestObjective = Infinity
  let step = 0
  let evaluated = 0
  const record = (id: number) => steps.push({ node: id, best: best.slice(), bestObjective, queue: queue.size })

  while (queue.size > 0 && evaluated < maxNodes) {
    const id = queue.pop()
    const node = nodes[id]
    const w = work.get(id)
    if (!w) continue
    step++
    if (node.bound >= bestObjective) {
      node.status = 'bound'
      node.decided = step
      work.delete(id)
      record(id)
      continue
    }
    // Its own risk is b plus the default rule's errors, at least the unavoidable ones: no need to evaluate it.
    if (node.bound + w.floor >= bestObjective) {
      node.status = 'equivalent-points'
      node.decided = step
      work.delete(id)
      record(id)
      continue
    }
    evaluated++
    const d0 = majority(w.uncaptured)
    const R = (w.prefixErrors + d0.total - d0.correct) / n + lambda * node.prefix.length
    node.objective = R
    if (R < bestObjective) {
      bestObjective = R
      best = node.prefix.slice()
      bestLabels = w.labels.slice()
      bestDefault = d0.label
    }
    if (node.bound + w.floor + lambda >= bestObjective) {
      node.status = 'lookahead'
      node.decided = step
      work.delete(id)
      record(id)
      continue
    }
    node.status = 'expanded'
    node.decided = step
    let children = 0
    antecedents.forEach((a, j) => {
      if (node.prefix.includes(j)) return
      const captured = new Uint8Array(n)
      let cap = 0
      for (let i = 0; i < n; i++)
        if (w.uncaptured[i] && a.mask[i]) {
          captured[i] = 1
          cap++
        }
      const d = majority(captured)
      const prefix = [...node.prefix, j]
      const bound = (w.prefixErrors + (d.total - d.correct)) / n + lambda * prefix.length
      const childId = nodes.length
      const child: CorelsNode = {
        id: childId,
        parent: id,
        prefix,
        bound,
        objective: NaN,
        status: 'queued',
        generated: step,
        decided: step,
      }
      nodes.push(child)
      if (cap / n < lambda) {
        child.status = 'support'
        return
      }
      if (d.correct / n < lambda) {
        child.status = 'accurate-support'
        return
      }
      if (bound >= bestObjective) {
        child.status = 'bound'
        return
      }
      const key = prefix
        .slice()
        .sort((p, q) => p - q)
        .join(',')
      const seen = permutation.get(key)
      if (seen && seen.bound <= bound) {
        child.status = 'permutation'
        return
      }
      if (seen) {
        const other = nodes[seen.id]
        if (other.status === 'queued') {
          // The queued permutation is dominated: dropping its work makes the queue skip it when popped.
          other.status = 'permutation'
          other.decided = step
          work.delete(seen.id)
        }
      }
      permutation.set(key, { bound, id: childId })
      const uncaptured = w.uncaptured.slice()
      for (let i = 0; i < n; i++) if (captured[i]) uncaptured[i] = 0
      const floor = minorityErrors(uncaptured)
      if (bound + floor >= bestObjective) {
        child.status = 'equivalent-points'
        return
      }
      work.set(childId, {
        uncaptured,
        prefixErrors: w.prefixErrors + (d.total - d.correct),
        labels: [...w.labels, d.label],
        floor,
      })
      queue.push(childId)
      children++
    })
    if (children === 0) node.status = 'leaf'
    work.delete(id)
    record(id)
  }
  return {
    best,
    labels: bestLabels,
    defaultLabel: bestDefault,
    bestObjective,
    certified: queue.size === 0,
    nodes,
    steps,
  }
}
