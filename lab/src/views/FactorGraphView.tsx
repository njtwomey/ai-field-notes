import { useMemo } from 'react'
import { toFactorGraph, toStructure, type BeliefPropagationState, type DiscreteModel } from 'omai-engine/pgm'
import type { Structure, StructureOverlay } from 'omai-engine/scene'
import { StructureView } from 'omai-render/react'

export type FactorGraphViewProps = {
  /** A discrete model of `omai-engine/pgm` (a factor graph, Bayes network or Markov network), drawn as its factor graph. */
  model: DiscreteModel
  /** Observed states by variable name (drawn shaded; the same evidence the belief-propagation run was given). */
  evidence?: Readonly<Record<string, string | number>>
  /** Fixed centres (grid units, y down) by node id: variables by name, factors `f0`, `f1`, …; all or none. */
  positions?: Readonly<Record<string, readonly [number, number]>>
  /** Pixels per grid unit of `positions` (default 72). */
  scale?: number
  /** Variable labels by name (overriding the names). */
  labels?: Readonly<Record<string, string>>
  /** Highlight a variable (by name) and its Markov blanket. */
  highlight?: string
  /**
   * A belief-propagation state (`beliefPropagationAlgorithm(model, { evidence })`, a step of its run): the messages
   * sent by its last step are lit on their edges (labelled with the message and the way it travels), and each
   * variable shows its belief.
   */
  state?: BeliefPropagationState
  /** Which messages to label: those sent by the last step (default), all factor-to-variable ones, or none. */
  messages?: 'updated' | 'all' | 'none'
  /** Called with a variable's name when it is clicked. */
  onVariableClick?: (variable: string) => void
  ariaLabel?: string
}

const fmt = (x: number) => (Math.abs(x) >= 0.995 || x === 0 ? x.toFixed(1) : x.toFixed(2))
/** A distribution as text: p(x = 1) when binary, else the whole vector. */
const vec = (v: ArrayLike<number>) => (v.length === 2 ? fmt(v[1] ?? 0) : `(${Array.from(v, fmt).join(', ')})`)
/** Log values as a normalised distribution. */
function probs(log: ArrayLike<number>): number[] {
  let max = Number.NEGATIVE_INFINITY
  for (let i = 0; i < log.length; i++) max = Math.max(max, log[i] ?? Number.NEGATIVE_INFINITY)
  const p = Array.from(log, (l) => Math.exp(l - max))
  const z = p.reduce((a, b) => a + b, 0) || 1
  return p.map((x) => x / z)
}

/**
 * A discrete model's factor graph (omai-engine `toFactorGraph` and `toStructure`), drawn by omai-render's
 * `StructureView`: variables as circles (observed ones shaded), factors as squares. With a belief-propagation state,
 * the messages of its last step light their edges, labelled with the message (μ(x = 1) when binary, else the vector)
 * and an arrow to the node it goes to, and each variable carries its belief as a badge. Click a variable to choose it
 * (e.g. for a Markov blanket).
 */
export function FactorGraphView({
  model,
  evidence,
  positions,
  scale = 72,
  labels,
  highlight,
  state,
  messages = 'updated',
  onVariableClick,
  ariaLabel = 'A factor graph',
}: FactorGraphViewProps) {
  const fg = useMemo(() => toFactorGraph(model), [model])
  const observed = useMemo(() => Object.keys(evidence ?? {}), [evidence])

  // The compiled edges of belief propagation: factors in order, those left with no free variable dropped, each
  // factor's free variables in scope order (the order `state.f2v` and `state.v2f` are indexed by).
  const compiled = useMemo(() => {
    const seen = new Set(observed)
    const edges: { factor: string; variable: string }[] = []
    fg.factors.forEach((f, i) => {
      for (const v of f.variables) if (!seen.has(v)) edges.push({ factor: `f${i}`, variable: v })
    })
    return edges
  }, [fg, observed])

  const blanket = useMemo(() => {
    if (highlight === undefined) return new Set<string>()
    const out = new Set<string>()
    for (const f of fg.factors) if (f.variables.includes(highlight)) for (const v of f.variables) out.add(v)
    out.delete(highlight)
    return out
  }, [fg, highlight])

  const s = useMemo((): Structure => {
    const base = toStructure(fg, observed)
    const manual = positions !== undefined && base.nodes.every((n) => positions[n.id] !== undefined)
    return {
      ...base,
      nodes: base.nodes.map((n) => {
        const p = manual ? positions?.[n.id] : undefined
        const label = labels?.[n.id]
        const lit = n.id === highlight ? 3 : blanket.has(n.id) ? 1.8 : 0
        return {
          ...n,
          ...(label === undefined ? {} : { label }),
          ...(p ? { position: [p[0] * scale, p[1] * scale] as const } : {}),
          ...(lit ? { look: { ...n.look, stroke: 'accent' as const, strokeWidth: lit } } : {}),
        }
      }),
    }
  }, [fg, observed, positions, scale, labels, highlight, blanket])

  const overlay = useMemo((): StructureOverlay | undefined => {
    if (!state) return undefined
    // Beliefs: the product of a variable's incoming factor messages.
    const belief = new Map<string, number[]>()
    compiled.forEach((e, k) => {
      const m = state.f2v[k]
      if (!m) return
      const acc = belief.get(e.variable) ?? new Array<number>(m.length).fill(0)
      for (let x = 0; x < m.length; x++) acc[x] = (acc[x] ?? 0) + (m[x] ?? 0)
      belief.set(e.variable, acc)
    })
    const badges: Record<string, Record<string, string>> = {}
    for (const [v, log] of belief) badges[v] = { [log.length === 2 ? 'p(1)' : 'belief']: vec(probs(log)) }
    const sent = state.sent
    const shown =
      messages === 'none' ? [] : messages === 'all' ? compiled.map((_, edge) => ({ kind: 'f2v' as const, edge })) : sent
    const edges = shown.flatMap((u) => {
      const e = compiled[u.edge]
      const m = (u.kind === 'f2v' ? state.f2v : state.v2f)[u.edge]
      if (!e || !m) return []
      const to = u.kind === 'f2v' ? e.variable : e.factor
      return [{ from: e.factor, to: e.variable, label: `→${to} ${vec(probs(m))}` }]
    })
    const active = [
      ...new Set(
        sent.flatMap((u) => {
          const e = compiled[u.edge]
          return e ? [u.kind === 'f2v' ? e.variable : e.factor] : []
        }),
      ),
    ]
    return { active, edges, badges }
  }, [state, compiled, messages])

  const manual = positions !== undefined && s.nodes.every((n) => positions[n.id] !== undefined)
  const variables = useMemo(() => new Set(fg.variables.map((v) => v.name)), [fg])
  return (
    <div role="img" aria-label={ariaLabel} className="w-full">
      <StructureView
        structure={s}
        overlay={overlay}
        {...(manual ? { layout: 'manual' as const } : {})}
        frame={false}
        zoomControls={false}
        {...(onVariableClick
          ? { onNodeClick: (n: { id: string }) => variables.has(n.id) && onVariableClick(n.id) }
          : {})}
      />
    </div>
  )
}
