import { useEffect, useMemo, type ReactNode } from 'react'
import { computationGraph, grad } from 'omai-engine/autodiff'
import { structure, type Paint, type Structure, type StructureEdge, type StructureNode } from 'omai-engine/scene'
import {
  abs,
  add,
  cos,
  div,
  exp,
  expm1,
  isTensor,
  log,
  log1p,
  mul,
  neg,
  relu,
  sigmoid,
  sin,
  softplus,
  sqrt,
  square,
  sub,
  tanh,
  tensor,
  toFlat,
  treePaths,
  type Value,
} from 'omai-engine/tensor'
import { layered } from 'omai-render/layout'
import { Player, Readouts, StructureView, Tex, usePlayback } from 'omai-render/react'
import { formatValue } from './format'
import { registerKind, registerView } from './registry'

export type ComputationGraphPanelProps = {
  /**
   * A computation graph: omai-engine `computationGraph(f, input)` (`omai-engine/autodiff`) of a function with a scalar
   * output, with its values and gradients (the default), or `traceComputation` below, which names inputs by path.
   */
  graph: Structure
  /** The function being differentiated, as TeX, set large above the diagram, e.g. `L = \log(1 + e^{wx + b})`. */
  expression?: string
  /** TeX symbol of the output node (default `f`). */
  outputSymbol?: string
  /**
   * TeX symbols by node id, overriding the defaults: inputs are named from their label (`w` → `w`, `x0` → `x_{0}`,
   * `x[1]` → `x_{1}`), intermediates v₁, v₂, … in evaluation order, the output `outputSymbol`.
   */
  symbols?: Readonly<Record<string, string>>
  /** Controlled step (0 … count − 1); the player follows it, and reports its own steps through `onStep`. */
  step?: number
  onStep?: (step: number) => void
  /** Open at the last step (everything propagated) instead of the first. */
  startAtEnd?: boolean
}

/**
 * The computation graph of `f` at `input` (omai-engine `computationGraph`), with the inputs named by their pytree
 * paths (`{ w, x, b }` gives `w`, `x`, `b`; a bare value gives `x`), for {@link ComputationGraphPanel}.
 */
export function traceComputation<P>(f: (input: P) => unknown, input: P): Structure {
  return computationGraph(f, input, { inputNames: Object.keys(treePaths(input)) })
}

// ── Symbols and local rules ──────────────────────────────────────────────────────────────────────────────────────────

/** Significant figures of the numbers set in the diagram and the equations. */
const DIGITS = 4

function num(v: number): string {
  if (!Number.isFinite(v)) return String(v)
  const s = String(Number(v.toPrecision(DIGITS)))
  return s.includes('e') ? formatValue(v) : s
}

/** A value set inside an expression: negatives in parentheses. */
const arg = (t: string) => (t.startsWith('-') ? `(${t})` : t)

/** An argument without its parentheses, e.g. in an exponent. */
const bare = (t: string) => t.replace(/^\(([^()]*)\)$/, '$1')

const mathName = (s: string) => (s.length === 1 ? s : `\\mathrm{${s}}`)

/** A readable TeX symbol for an input's name (a pytree path or `x0`, `x1`, …). */
function inputSymbol(label: string): string {
  const parts = label.split(/[.[\]]+/).filter(Boolean)
  const last = parts.at(-1) ?? 'x'
  if (/^\d+$/.test(last)) return `${mathName(parts.at(-2) ?? 'x')}_{${last}}`
  const digits = /^([a-zA-Z])(\d+)$/.exec(last)
  if (digits) return `${digits[1]}_{${digits[2]}}`
  return mathName(last)
}

/** The adjoint symbol v̄ of a symbol: `v_{3}` → `\bar{v}_{3}`. */
function bar(symbol: string): string {
  const m = /^(\\[a-zA-Z]+|[a-zA-Z])(_.*)?$/.exec(symbol)
  return m ? `\\bar{${m[1]}}${m[2] ?? ''}` : `\\overline{${symbol}}`
}

/**
 * How each primitive is written: its factor label, its expression in its arguments, and its local partial with
 * respect to argument i (in the arguments and the output). Arguments are TeX (a symbol or a parenthesised number).
 */
type Rule = { label: string; expr: (a: string[]) => string; partial?: (i: number, a: string[], out: string) => string }
const RULES: Record<string, Rule> = {
  add: { label: '+', expr: (a) => `${a[0]} + ${a[1]}`, partial: () => '1' },
  sub: { label: '-', expr: (a) => `${a[0]} - ${a[1]}`, partial: (i) => (i === 0 ? '1' : '-1') },
  mul: { label: '\\times', expr: (a) => `${a[0]} \\cdot ${a[1]}`, partial: (i, a) => a[1 - i] ?? '' },
  div: {
    label: '\\div',
    expr: (a) => `\\frac{${a[0]}}{${a[1]}}`,
    partial: (i, a) => (i === 0 ? `\\frac{1}{${a[1]}}` : `-\\frac{${a[0]}}{${a[1]}^2}`),
  },
  neg: { label: '-', expr: (a) => `-${a[0]}`, partial: () => '-1' },
  exp: { label: '\\exp', expr: (a) => `e^{${bare(a[0] ?? '')}}`, partial: (_i, a) => `e^{${bare(a[0] ?? '')}}` },
  expm1: {
    label: '\\exp - 1',
    expr: (a) => `e^{${bare(a[0] ?? '')}} - 1`,
    partial: (_i, a) => `e^{${bare(a[0] ?? '')}}`,
  },
  log: { label: '\\log', expr: (a) => `\\log ${a[0]}`, partial: (_i, a) => `\\frac{1}{${a[0]}}` },
  log1p: { label: '\\log(1+\\cdot)', expr: (a) => `\\log(1 + ${a[0]})`, partial: (_i, a) => `\\frac{1}{1 + ${a[0]}}` },
  square: { label: '(\\cdot)^2', expr: (a) => `${a[0]}^2`, partial: (_i, a) => `2 \\cdot ${a[0]}` },
  sqrt: { label: '\\sqrt{\\cdot}', expr: (a) => `\\sqrt{${a[0]}}`, partial: (_i, a) => `\\frac{1}{2\\sqrt{${a[0]}}}` },
  sin: { label: '\\sin', expr: (a) => `\\sin ${a[0]}`, partial: (_i, a) => `\\cos ${a[0]}` },
  cos: { label: '\\cos', expr: (a) => `\\cos ${a[0]}`, partial: (_i, a) => `-\\sin ${a[0]}` },
  tanh: { label: '\\tanh', expr: (a) => `\\tanh ${a[0]}`, partial: (_i, _a, out) => `1 - ${out}^2` },
  abs: { label: '|\\cdot|', expr: (a) => `|${a[0]}|`, partial: (_i, a) => `\\operatorname{sign} ${a[0]}` },
  relu: {
    label: '\\operatorname{relu}',
    expr: (a) => `\\operatorname{relu}(${a[0]})`,
    partial: (_i, a) => `[${a[0]} > 0]`,
  },
  softplus: {
    label: '\\operatorname{softplus}',
    expr: (a) => `\\operatorname{softplus}(${a[0]})`,
    partial: (_i, a) => `\\sigma(${a[0]})`,
  },
  sigmoid: { label: '\\sigma', expr: (a) => `\\sigma(${a[0]})`, partial: (_i, _a, out) => `${out}(1 - ${out})` },
}

function ruleOf(op: string): Rule {
  return RULES[op] ?? { label: `\\operatorname{${op}}`, expr: (a) => `\\operatorname{${op}}(${a.join(', ')})` }
}

/** The primitives whose local partials are taken numerically, by omai-engine `grad` of the primitive alone. */
const x0 = (a: readonly Value[]): Value => a[0] ?? tensor(0)
const x1 = (a: readonly Value[]): Value => a[1] ?? tensor(0)
const PRIMITIVES: Record<string, (a: readonly Value[]) => Value> = {
  add: (a) => add(x0(a), x1(a)),
  sub: (a) => sub(x0(a), x1(a)),
  mul: (a) => mul(x0(a), x1(a)),
  div: (a) => div(x0(a), x1(a)),
  neg: (a) => neg(x0(a)),
  exp: (a) => exp(x0(a)),
  expm1: (a) => expm1(x0(a)),
  log: (a) => log(x0(a)),
  log1p: (a) => log1p(x0(a)),
  square: (a) => square(x0(a)),
  sqrt: (a) => sqrt(x0(a)),
  sin: (a) => sin(x0(a)),
  cos: (a) => cos(x0(a)),
  tanh: (a) => tanh(x0(a)),
  abs: (a) => abs(x0(a)),
  relu: (a) => relu(x0(a)),
  softplus: (a) => softplus(x0(a)),
  sigmoid: (a) => sigmoid(x0(a)),
}

/** ∂op/∂(argument i) at scalar arguments, from omai-engine `grad`; null where an argument is not a scalar. */
function localPartials(op: string, values: readonly (number | null)[]): (number | null)[] {
  const f = PRIMITIVES[op]
  if (!f || values.some((v) => v === null)) return values.map(() => null)
  try {
    const g = grad((xs: Value[]) => f(xs))(values.map((v) => tensor(v ?? 0)))
    return g.map((v) => (isTensor(v) ? (toFlat(v)[0] ?? null) : null))
  } catch {
    return values.map(() => null)
  }
}

// ── The trace read from the graph ────────────────────────────────────────────────────────────────────────────────────

type Arg = { id: string; constant: boolean; value: number | null; text: string }
type Op = {
  id: string
  name: string
  args: Arg[]
  /** The output's value as TeX. */
  text: string
  /** ∂output/∂(this op's value), from the graph's gradient badge. */
  adjoint: number | null
  /** ∂(this op)/∂(argument i). */
  partials: (number | null)[]
  /** The adjoint each argument receives from this op: adjoint × partial. */
  messages: (number | null)[]
}
type Trace = {
  /** Inputs and operations (constants are written into their factor's label). */
  variables: StructureNode[]
  ops: Op[]
  output: string
  text: ReadonlyMap<string, string>
  grads: ReadonlyMap<string, number | null>
}

const scalarOf = (n: StructureNode | undefined): number | null => {
  const v = n?.badges?.value
  return typeof v === 'number' ? v : null
}
const textOf = (n: StructureNode | undefined): string => {
  const v = scalarOf(n)
  if (v !== null) return num(v)
  const s = n?.badges?.shape
  return s === undefined ? '\\cdot' : `\\text{[${String(s)}]}`
}

function traceOf(g: Structure): Trace {
  const byId = new Map(g.nodes.map((n) => [n.id, n]))
  const ops = g.nodes
    .filter((n) => n.role === 'operation')
    .map((n): Op => {
      const args = g.edges
        .filter((e) => e.to === n.id)
        .map((e): Arg => {
          const a = byId.get(e.from)
          return { id: e.from, constant: a?.role === 'constant', value: scalarOf(a), text: textOf(a) }
        })
      const g0 = n.badges?.grad
      const adjoint = typeof g0 === 'number' ? g0 : null
      const partials = localPartials(
        n.label,
        args.map((a) => a.value),
      )
      return {
        id: n.id,
        name: n.label,
        args,
        text: textOf(n),
        adjoint,
        partials,
        messages: partials.map((p) => (p === null || adjoint === null ? null : adjoint * p)),
      }
    })
  const grads = new Map(
    g.nodes.map((n) => {
      const v = n.badges?.grad
      return [n.id, typeof v === 'number' ? v : null] as const
    }),
  )
  return {
    variables: g.nodes.filter((n) => n.role !== 'constant'),
    ops,
    output: g.nodes.at(-1)?.id ?? '',
    text: new Map(g.nodes.map((n) => [n.id, textOf(n)])),
    grads,
  }
}

/** The factor's label: the primitive, with any constant argument written in (`+\,1`, `\times(-1)`). */
function factorLabel(op: Op): string {
  const rule = ruleOf(op.name)
  const constants = op.args.map((a) => (a.constant ? arg(a.text) : null))
  if (!constants.some((c) => c !== null) || op.args.length !== 2) return rule.label
  return constants[0] !== null && constants[0] !== undefined
    ? `${constants[0]}\\,${rule.label}`
    : `${rule.label}\\,${constants[1] ?? ''}`
}

// ── Steps ────────────────────────────────────────────────────────────────────────────────────────────────────────────

/**
 * The step sequence: 0 sets the inputs; 1 … F compute the F operations forward; F + 1 seeds the output's adjoint with
 * 1; F + 2 … 2F + 1 pull the adjoint back through the operations in reverse order.
 */
type Phase =
  | { kind: 'inputs' }
  | { kind: 'forward'; op: Op; index: number }
  | { kind: 'seed' }
  | { kind: 'backward'; op: Op; index: number }

function phaseOf(step: number, ops: readonly Op[]): Phase {
  const F = ops.length
  const op = (i: number) => ops[i]
  if (step <= 0) return { kind: 'inputs' }
  const forward = op(step - 1)
  if (step <= F && forward) return { kind: 'forward', op: forward, index: step - 1 }
  if (step === F + 1) return { kind: 'seed' }
  const index = step - F - 2
  const back = op(F - 1 - index)
  return back ? { kind: 'backward', op: back, index } : { kind: 'seed' }
}

/**
 * Backpropagation drawn as a factor graph and stepped node by node. Variables (circles) are the inputs, the
 * intermediate values and the output; factors (small squares) are the primitive operations between them. The forward
 * band, on top, computes values left to right; the backward band below mirrors it column by column and pulls the
 * adjoints v̄ = ∂output/∂v back right to left, each edge carrying its local partial (omai-engine `grad` of the
 * primitive at its arguments). The function is set large above the diagram and the current step's equation, with
 * numbers substituted, below it.
 */
export function ComputationGraphPanel({
  graph,
  expression,
  outputSymbol = 'f',
  symbols: given,
  step,
  onStep,
  startAtEnd,
}: ComputationGraphPanelProps) {
  const trace = useMemo(() => traceOf(graph), [graph])
  const count = 2 * trace.ops.length + 2
  const playback = usePlayback(count, { fps: 60 })
  const { seek, frame } = playback
  useEffect(() => {
    if (startAtEnd) seek(count - 1)
  }, [startAtEnd, count, seek])
  useEffect(() => {
    if (step !== undefined) seek(step)
  }, [step, seek])
  useEffect(() => {
    onStep?.(frame)
  }, [frame, onStep])
  const current = Math.min(Math.max(frame, 0), count - 1)

  const symbols = useMemo(() => {
    const out: Record<string, string> = {}
    let k = 0
    for (const node of trace.variables) {
      if (node.role === 'input') out[node.id] = inputSymbol(node.label)
      else out[node.id] = node.id === trace.output ? outputSymbol : `v_{${++k}}`
    }
    return { ...out, ...given }
  }, [trace, outputSymbol, given])

  const layout = useMemo(() => forwardLayout(trace), [trace])
  const phase = phaseOf(current, trace.ops)
  const s = useMemo(() => bands(trace, layout, symbols, current), [trace, layout, symbols, current])
  const equation = stepEquation(trace, symbols, phase, outputSymbol)
  const lines = Math.max(1, ...trace.ops.map((op) => op.args.filter((a) => !a.constant).length))
  const describe = (p: Phase) =>
    p.kind === 'inputs'
      ? 'inputs set'
      : p.kind === 'forward'
        ? `forward ${p.index + 1} of ${trace.ops.length}: ${p.op.name}`
        : p.kind === 'seed'
          ? 'backward: seed the output adjoint'
          : `backward ${p.index + 1} of ${trace.ops.length}: through ${p.op.name}`

  return (
    <div className="flex min-w-0 flex-col gap-3">
      <Player controller={playback} stamp={(f) => `step ${f} of ${count - 1}`} />
      <Body
        top={expression && <Tex display>{expression}</Tex>}
        bottom={equation ? <Tex display>{equation}</Tex> : null}
        lines={lines}
      >
        <div role="img" aria-label="Factor graph of the computation: the forward pass above, the backward pass below">
          <StructureView structure={s} layout="manual" frame={false} details={false} zoomControls={false} />
        </div>
      </Body>
      <Readouts items={[{ label: 'step', value: describe(phase) }]} />
    </div>
  )
}

registerKind(
  'computation-graph',
  (o) =>
    typeof o === 'object' &&
    o !== null &&
    'type' in o &&
    o.type === 'computation-graph' &&
    'nodes' in o &&
    Array.isArray(o.nodes) &&
    'edges' in o &&
    Array.isArray(o.edges),
)
registerView<Structure>({
  key: 'computation-graph/backprop',
  kind: 'computation-graph',
  description:
    'A traced computation as a factor graph: the forward pass assigns values left to right, the backward pass carries adjoints back, step by step.',
  title: () => 'Computation graph',
  render: (g) => <ComputationGraphPanel graph={g} />,
})

/** The function on top, the diagram in the middle, the step's equation below (with room for the longest step). */
function Body({
  top,
  bottom,
  lines,
  children,
}: {
  top: ReactNode
  bottom: ReactNode
  lines: number
  children: ReactNode
}) {
  return (
    <div className="flex flex-col gap-2">
      {top && <div className="shrink-0 overflow-x-auto text-2xl">{top}</div>}
      <div className="min-h-0">{children}</div>
      {/* Room for the longest step, so the diagram does not jump as the reader steps. */}
      <div
        className="flex shrink-0 items-center justify-center overflow-x-auto text-xl"
        style={{ minHeight: `${lines * 2.4 + 0.6}em` }}
      >
        {bottom}
      </div>
    </div>
  )
}

/** The current step as TeX, with numbers substituted. */
function stepEquation(
  trace: Trace,
  symbols: Readonly<Record<string, string>>,
  phase: Phase,
  outputSymbol: string,
): string {
  const sym = (id: string) => symbols[id] ?? id
  const argsOf = (op: Op, numeric: boolean) => op.args.map((a) => (a.constant || numeric ? arg(a.text) : sym(a.id)))
  if (phase.kind === 'inputs')
    return trace.variables
      .filter((n) => n.role === 'input')
      .map((n) => `${sym(n.id)} = ${trace.text.get(n.id) ?? '\\cdot'}`)
      .join(',\\quad ')
  if (phase.kind === 'seed')
    return `${bar(outputSymbol)} = \\frac{\\partial ${outputSymbol}}{\\partial ${outputSymbol}} = 1`
  const op = phase.op
  const rule = ruleOf(op.name)
  const out = sym(op.id)
  if (phase.kind === 'forward')
    return `${out} = ${rule.expr(argsOf(op, false))} = ${rule.expr(argsOf(op, true))} = ${op.text}`
  // Backward: one chain-rule update per input edge.
  const adjoint = op.adjoint === null ? bar(out) : arg(num(op.adjoint))
  const rows = op.args.flatMap((a, i) => {
    if (a.constant) return []
    const v = sym(a.id)
    const local = `\\frac{\\partial ${out}}{\\partial ${v}}`
    const symbolic = rule.partial ? rule.partial(i, argsOf(op, false), out) : null
    const numeric = rule.partial ? rule.partial(i, argsOf(op, true), arg(op.text)) : null
    const partial = op.partials[i]
    const message = op.messages[i]
    const chain: string[] = []
    if (symbolic !== null) chain.push(`${bar(out)} \\cdot ${wrap(symbolic)}`)
    if (numeric !== null) chain.push(`${adjoint} \\cdot ${wrap(numeric)}`)
    if (partial !== null && partial !== undefined) chain.push(`${adjoint} \\cdot ${arg(num(partial))}`)
    if (message !== null && message !== undefined) chain.push(num(message))
    // Drop steps that repeat the one before (e.g. when the partial is a constant).
    const steps = chain.filter((p, k) => k === 0 || p !== chain[k - 1])
    return steps.length ? [`${bar(v)} \\mathrel{+}= ${bar(out)} \\cdot ${local} &= ${steps.join(' = ')}`] : []
  })
  return rows.length ? `\\begin{aligned}${rows.join(' \\\\ ')}\\end{aligned}` : ''
}

/** Parenthesises a compound partial so it reads as one factor. */
function wrap(t: string): string {
  const atomic = [/^[\w{}\\^.]+$/, /^\\frac/, /^\\?[a-zA-Z]+\(.*\)$/, /^\([^()]*\)$/, /^e\^\{[^}]*\}$/]
  return atomic.some((r) => r.test(t)) ? t : `(${t})`
}

// ── The two bands ────────────────────────────────────────────────────────────────────────────────────────────────────

const VAR = (id: string) => `v:${id}`
const FAC = (id: string) => `f:${id}`
const BACK = (id: string) => `b:${id}`

/** The forward graph laid out in ranks, left to right (omai-render `layered`): variables and factors alternate. */
function forwardLayout(trace: Trace) {
  const edges = trace.ops.flatMap((op) => [
    ...op.args.filter((a) => !a.constant).map((a) => ({ from: VAR(a.id), to: FAC(op.id) })),
    { from: FAC(op.id), to: VAR(op.id) },
  ])
  return layered(
    {
      nodes: [
        ...trace.variables.map((n) => ({ id: VAR(n.id), width: 44, height: 44 })),
        ...trace.ops.map((op) => ({ id: FAC(op.id), width: 16, height: 16 })),
      ],
      edges,
    },
    { direction: 'right', rankSep: 48, nodeSep: 64 },
  )
}

type State = 'idle' | 'active' | 'done'
const nodeLook = (state: State, stroke: Paint, extra: Partial<NonNullable<StructureNode['look']>> = {}) => ({
  ...extra,
  stroke: state === 'active' ? ('accent' as const) : stroke,
  strokeWidth: state === 'active' ? 2.5 : 1.4,
  ...(state === 'idle' ? { opacity: 0.35 } : {}),
})
const edgeLook = (state: State, stroke: Paint) => ({
  stroke: state === 'active' ? ('accent' as const) : stroke,
  strokeWidth: state === 'active' ? 2.5 : 1.4,
  ...(state === 'idle' ? { opacity: 0.3 } : {}),
})

/**
 * The structure for one step: the forward graph in its layered positions, and the same graph again below it for the
 * backward pass, aligned column by column, arrows reversed.
 */
function bands(
  trace: Trace,
  layout: ReturnType<typeof forwardLayout>,
  symbols: Readonly<Record<string, string>>,
  step: number,
): Structure {
  const { ops, output } = trace
  const phase = phaseOf(step, ops)
  const opIndex = new Map(ops.map((op, i) => [op.id, i]))
  const F = ops.length
  const sym = (id: string) => symbols[id] ?? id

  // Forward states: an operation is done once computed, active while being computed.
  const forwardState = (id: string): State => {
    const i = opIndex.get(id)
    if (i === undefined) return phase.kind === 'inputs' ? 'active' : 'done'
    const reached = phase.kind === 'inputs' ? -1 : phase.kind === 'forward' ? phase.index : F
    return i < reached ? 'done' : i === reached ? 'active' : 'idle'
  }
  // Backward: operations are processed from the last; `pulled` counts those finished, including the current one.
  const pulled = phase.kind === 'backward' ? phase.index + 1 : 0
  const processed = (id: string) => {
    const i = opIndex.get(id)
    return i !== undefined && F - 1 - i < pulled
  }
  const backwardFactorState = (id: string): State =>
    phase.kind === 'backward' && phase.op.id === id ? 'active' : processed(id) ? 'done' : 'idle'
  // The adjoint so far: the seed at the output, plus every message from the operations already processed.
  const adjointSoFar = new Map<string, number | null>()
  if (phase.kind === 'seed' || phase.kind === 'backward') adjointSoFar.set(output, trace.grads.get(output) ?? 1)
  const receiving = new Set<string>()
  for (const op of ops) {
    if (!processed(op.id)) continue
    op.args.forEach((a, i) => {
      if (a.constant) return
      const prev = adjointSoFar.get(a.id)
      const m = op.messages[i] ?? null
      adjointSoFar.set(a.id, m === null || prev === null ? null : (prev ?? 0) + m)
      if (phase.kind === 'backward' && phase.op.id === op.id) receiving.add(a.id)
    })
  }
  const backwardVarState = (id: string): State =>
    receiving.has(id) || (phase.kind === 'seed' && id === output) ? 'active' : adjointSoFar.has(id) ? 'done' : 'idle'

  const box = (id: string) => layout.nodes[id] ?? { x: 0, y: 0, width: 0, height: 0 }
  const ys = Object.values(layout.nodes).map((b) => b.y)
  const span = ys.length ? Math.max(...ys) - Math.min(...ys) : 0
  // Room between the bands for both groups' frames and labels and the notes.
  const offset = span + 150
  const via = new Map(layout.edges.map((e) => [`${e.from}>${e.to}`, e.points.slice(1, -1)]))
  const shifted = (key: string) => (via.get(key) ?? []).map(([x, y]): [number, number] => [x, y + offset]).reverse()

  const nodes: StructureNode[] = []
  const edges: StructureEdge[] = []
  for (const node of trace.variables) {
    const p = box(VAR(node.id))
    const isInput = node.role === 'input'
    const stroke: Paint = isInput ? 'tab1' : 'tab0'
    const filled = node.id === output
    const fState = forwardState(node.id)
    nodes.push({
      id: VAR(node.id),
      label: `$${sym(node.id)}$`,
      role: isInput ? 'input' : 'operation',
      group: 'forward',
      position: [p.x, p.y],
      note: { text: fState === 'idle' ? '$\\cdot$' : `$${trace.text.get(node.id) ?? '\\cdot'}$`, position: 'above' },
      look: nodeLook(fState, stroke, {
        shape: 'circle',
        fill: filled ? 'tab0' : 'bg',
        fillOpacity: filled ? 0.3 : 1,
      }),
    })
    const a = adjointSoFar.get(node.id)
    const adjointText = a === undefined ? '\\cdot' : a === null ? `${trace.grads.get(node.id) ?? '\\cdot'}` : num(a)
    nodes.push({
      id: BACK(VAR(node.id)),
      label: `$${bar(sym(node.id))}$`,
      role: isInput ? 'input' : 'operation',
      group: 'backward',
      position: [p.x, p.y + offset],
      note: { text: `$${adjointText}$`, position: 'below' },
      look: nodeLook(backwardVarState(node.id), 'tab2', {
        shape: 'circle',
        fill: filled ? 'tab2' : 'bg',
        fillOpacity: filled ? 0.3 : 1,
      }),
    })
  }
  for (const op of ops) {
    const p = box(FAC(op.id))
    const label = `$${factorLabel(op)}$`
    const fState = forwardState(op.id)
    const bState = backwardFactorState(op.id)
    const factor = { shape: 'square' as const, fillOpacity: 1 }
    nodes.push({
      id: FAC(op.id),
      label: '',
      role: 'factor',
      group: 'forward',
      position: [p.x, p.y],
      note: { text: label, position: 'above' },
      look: nodeLook(fState, 'fg', { ...factor, fill: 'fg' }),
    })
    nodes.push({
      id: BACK(FAC(op.id)),
      label: '',
      role: 'factor',
      group: 'backward',
      position: [p.x, p.y + offset],
      note: { text: label, position: 'below' },
      look: nodeLook(bState, 'tab2', { ...factor, fill: 'tab2' }),
    })
    op.args.forEach((a, i) => {
      if (a.constant) return
      const key = `${VAR(a.id)}>${FAC(op.id)}`
      const forwardVia = via.get(key) ?? []
      edges.push({
        from: VAR(a.id),
        to: FAC(op.id),
        directed: true,
        kind: 'data',
        ...(forwardVia.length ? { via: forwardVia } : {}),
        look: edgeLook(fState, 'fg'),
      })
      const back = shifted(key)
      const partial = op.partials[i]
      edges.push({
        from: BACK(FAC(op.id)),
        to: BACK(VAR(a.id)),
        directed: true,
        kind: 'data',
        ...(back.length ? { via: back } : {}),
        // The local partial the adjoint is multiplied by on its way to this input.
        ...(partial === null || partial === undefined || bState === 'idle'
          ? {}
          : { label: `$\\times\\,${arg(num(partial))}$`, labelAt: 0.45 }),
        look: edgeLook(bState, 'tab2'),
      })
    })
    edges.push({ from: FAC(op.id), to: VAR(op.id), directed: true, kind: 'data', look: edgeLook(fState, 'fg') })
    edges.push({
      from: BACK(VAR(op.id)),
      to: BACK(FAC(op.id)),
      directed: true,
      kind: 'data',
      look: edgeLook(bState, 'tab2'),
    })
  }
  return structure('computation-graph', nodes, edges, {
    groups: [
      { id: 'forward', label: 'forward: values', kind: 'block', look: { stroke: 'tab0', dash: [6, 4] } },
      { id: 'backward', label: 'backward: adjoints ∂output/∂v', kind: 'block', look: { stroke: 'tab2', dash: [6, 4] } },
    ],
  })
}
