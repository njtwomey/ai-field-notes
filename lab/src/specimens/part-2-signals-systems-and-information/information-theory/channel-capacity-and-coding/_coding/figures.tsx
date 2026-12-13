/**
 * Showcase: Huffman coding. Every merge is omai-engine's: the forest at each step comes from the states of
 * `huffmanAlgorithm` (read into steps by `huffman-steps.ts`: what each step popped and created, where the new node
 * went, the ties, the symbols under each popped node and the partial codewords), the code from `huffman`,
 * `canonicalCode`, `kraftSum`, `expectedLength` and `entropy`, and the message from `memorylessSource`,
 * `prefixEncode` and `prefixDecode`. The lab only places the forest (`forest.ts`) and colours it: symbol k keeps
 * palette slot k on the tree, the table, the bars and the digit string.
 */
import {
  canonicalCode,
  entropy,
  expectedLength,
  huffman,
  type HuffmanCode,
  kraftSum,
  memorylessSource,
  prefixDecode,
  prefixEncode,
} from 'omai-engine/information'
import { keyFromPath } from 'omai-engine/random'
import { structure, type StructureEdge, type StructureNode } from 'omai-engine/scene'
import { item } from 'omai-engine/tensor'
import { cartesian, lines, points, polygons, referenceLines } from 'omai-render/charts'
import { type Figure } from 'omai-render/figure'
import {
  ControlPanel,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  StructureView,
  usePlayback,
  useParams,
  useTokens,
  Choice,
  Select,
} from 'omai-render/react'
import type { Tokens } from 'omai-render/theme'
import { Pin, PinOff, Shuffle } from 'lucide-react'
import { type ReactNode, useCallback, useEffect, useMemo, useState } from 'react'
import { forestLayout, type Point, useTweened } from './forest'
import { type HuffmanStep, huffmanSteps } from './huffman-steps'
import { fmtP, makeSource, type Source, SOURCE_OPTIONS, type SourceName, symbolColor } from './sources'

const ARITY_OPTIONS = [
  { value: 2, label: '2 (bits)' },
  { value: 3, label: '3' },
  { value: 4, label: '4' },
]
/** Sources whose number of symbols is a parameter. */
const SIZED = new Set<SourceName>(['zipf', 'uniform', 'dyadic', 'skewed', 'english'])
const f3 = (v: number) => (Number.isFinite(v) ? String(Number(v.toPrecision(3))) : '—')
const unit = (arity: number) => (arity === 2 ? 'bits' : `${arity}-ary digits`)
const logName = (arity: number) => `−log${arity === 2 ? '₂' : arity === 3 ? '₃' : '₄'} p`
const TABS = ['tab0', 'tab1', 'tab2', 'tab3', 'tab4', 'tab5', 'tab6', 'tab7'] as const
/** Symbol k's colour as a scene paint (its palette slot, or muted past the eighth), matching `symbolColor`. */
const symbolPaint = (k: number) => TABS[k] ?? 'muted'
/** Pixels per grid unit of the forest layout. */
const UNIT = 46

/** A code's codewords as digit strings. */
const wordsOf = (code: { readonly codewords: readonly (readonly number[])[] }) =>
  code.codewords.map((c) => c.map((d) => d.toString(36)).join(''))

/** The source controls: the distribution, and K, s and q where the distribution takes them. */
function SourcePanel({
  name,
  k,
  s,
  q,
  maxK,
  set,
}: {
  name: SourceName
  k: number
  s: number
  q: number
  maxK: number
  set: (v: Partial<{ name: SourceName; k: number; s: number; q: number }>) => void
}) {
  return (
    <ControlPanel title="1 · source" columns={3}>
      <Select label="distribution" value={name} options={SOURCE_OPTIONS} onChange={(v) => set({ name: v })} />
      {SIZED.has(name) && (
        <NumberField label="symbols K" value={k} onChange={(v) => set({ k: v })} min={2} max={maxK} step={1} integer />
      )}
      {name === 'zipf' && (
        <NumberField label="Zipf exponent s" value={s} onChange={(v) => set({ s: v })} min={0} max={3} step={0.05} />
      )}
      {name === 'skewed' && (
        <NumberField label="P(a)" value={q} onChange={(v) => set({ q: v })} min={0.5} max={0.98} step={0.01} />
      )}
    </ControlPanel>
  )
}

/** A line of status text; `attention` and `error` tones for notes that matter. */
function Status({ tone, children }: { tone?: 'attention' | 'error'; children: ReactNode }) {
  const colour =
    tone === 'error' ? 'text-destructive' : tone === 'attention' ? 'text-foreground' : 'text-muted-foreground'
  return <p className={`text-xs ${colour}`}>{children}</p>
}

// ── Naming nodes in explanations ─────────────────────────────────────────────────────────────────────────────────

/** A node as text: a leaf by its symbol and probability, a dummy as ∅, a merged node by its symbols and weight. */
function nodeName(step: HuffmanStep, names: readonly string[], v: number): string {
  const n = step.nodes[v]
  if (!n) return ''
  if (n.dummy) return '∅ (0)'
  if (n.children.length === 0) return `${names[n.symbol ?? 0] ?? ''} (${fmtP(n.weight)})`
  const symbols: string[] = []
  const stack = [v]
  while (stack.length) {
    const w = step.nodes[stack.pop() ?? -1]
    if (!w) continue
    if (w.children.length) stack.push(...w.children)
    else if (!w.dummy) symbols.push(names[w.symbol ?? 0] ?? '')
  }
  symbols.sort()
  return symbols.length <= 3
    ? `{${symbols.join(' ')}} (${fmtP(n.weight)})`
    : `the ${symbols.length}-symbol node (${fmtP(n.weight)})`
}

const list = (items: string[]) =>
  items.length <= 1 ? items.join('') : `${items.slice(0, -1).join(', ')} and ${items[items.length - 1]}`

/** One step in words: what was popped, what each popped subtree's symbols gained, where the new node went. */
function explainStep(step: HuffmanStep, names: readonly string[]): string {
  if (step.t === 0) {
    const dummies = step.nodes.filter((n) => n.dummy).length
    return (
      `Step 0: the queue holds the ${step.symbols} symbols, least probable first: ${step.queue
        .map((v) => nodeName(step, names, v))
        .join(', ')}.` +
      (dummies
        ? ` ${dummies} zero-weight dumm${dummies > 1 ? 'ies (∅) pad' : 'y (∅) pads'} the queue so that every merge takes ${step.arity} nodes.`
        : '') +
      ` Each step merges the ${step.arity} least probable.`
    )
  }
  const popped = step.popped.map((v) => nodeName(step, names, v))
  const gains = step.popped
    .map((_, i) => {
      const syms = (step.under[i] ?? []).map((k) => names[k] ?? '')
      return syms.length ? `${syms.join(' ')} ${syms.length > 1 ? 'gain' : 'gains'} ${i.toString(36)}` : null
    })
    .filter((x): x is string => x !== null)
  const created = step.nodes[step.created]
  const lastPopped = step.nodes[step.popped[step.popped.length - 1] ?? -1]
  const tie =
    step.tied.length > 0 && lastPopped
      ? ` Tie at ${fmtP(lastPopped.weight)}: originals before merged nodes (creation order) popped these before ${list(step.tied.map((v) => nodeName(step, names, v)))}.`
      : ''
  const where = step.done
    ? ' One node is left: the tree is complete.'
    : ` The new node goes back into the queue at place ${step.inserted + 1} of ${step.queue.length}.`
  return `Step ${step.t}: merge ${list(popped)} → ${fmtP(created?.weight ?? 0)}; every symbol under them gains a leading digit (${gains.join('; ')}).${tie}${where}`
}

/** The nodes from a symbol's leaf up to its current root. */
function pathUp(step: HuffmanStep, leaf: number): number[] {
  const out: number[] = []
  for (let v: number | null = leaf; v !== null; v = step.nodes[v]?.parent ?? null) out.push(v)
  return out
}

/** The leaf of symbol k. */
const leafOf = (step: HuffmanStep, k: number) => step.nodes.find((n) => n.symbol === k)?.id ?? -1

// ── The forest as a structure ────────────────────────────────────────────────────────────────────────────────────

function forestStructure(
  step: HuffmanStep,
  shown: Map<number, Point>,
  target: Map<number, Point>,
  names: readonly string[],
  focus: number | null,
) {
  const at = (v: number) => shown.get(v) ?? target.get(v) ?? { x: 0, y: 0 }
  const path = new Set(focus === null ? [] : pathUp(step, leafOf(step, focus)))
  const active = new Set(step.t > 0 ? [...step.popped, step.created] : [])
  const nodes: StructureNode[] = step.nodes.map((n) => {
    const p = at(n.id)
    const position = [p.x * UNIT, p.y * UNIT] as const
    const ring = active.has(n.id) ? { stroke: 'accent' as const, strokeWidth: 2.5 } : {}
    if (n.dummy)
      return {
        id: `n${n.id}`,
        label: '∅',
        role: 'leaf',
        position,
        note: '0',
        look: { shape: 'circle', fill: 'bg', stroke: 'muted', dash: [4, 3], ...ring },
      }
    if (n.children.length === 0) {
      const k = n.symbol ?? 0
      const focused = k === focus
      return {
        id: `n${n.id}`,
        label: names[k] ?? '',
        role: 'leaf',
        position,
        note: fmtP(n.weight),
        data: { symbol: k },
        detail: `symbol ${names[k] ?? ''}: click to pin its codeword`,
        look: {
          shape: 'circle',
          fill: symbolPaint(k),
          fillOpacity: 0.85,
          stroke: focused ? 'fg' : symbolPaint(k),
          strokeWidth: focused ? 3 : 1,
          text: 'bg',
          ...ring,
        },
      }
    }
    const onPath = path.has(n.id)
    return {
      id: `n${n.id}`,
      label: fmtP(n.weight),
      role: 'internal',
      position,
      look: {
        shape: 'pill',
        fill: 'bg',
        stroke: onPath ? 'accent' : 'fg',
        strokeWidth: onPath ? 2.5 : 1.2,
        ...ring,
      },
    }
  })
  const edges: StructureEdge[] = step.nodes
    .filter((n) => n.parent !== null)
    .map((n) => {
      const parent = n.parent ?? 0
      const hot = parent === step.created || (path.has(n.id) && path.has(parent))
      return {
        from: `n${parent}`,
        to: `n${n.id}`,
        directed: false,
        label: (n.digit ?? 0).toString(36),
        look: hot ? { stroke: 'accent', strokeWidth: 2.2 } : { stroke: 'muted' },
      }
    })
  const roots = step.queue.map(at)
  const x0 = Math.min(...roots.map((p) => p.x))
  nodes.push({
    id: 'queue',
    label: step.done ? 'the finished tree' : 'queue (pops from the left) →',
    role: 'other',
    position: [(x0 - 2.6) * UNIT, 0],
    obstacle: false,
    look: { shape: 'none', text: 'muted', fontSize: 11 },
  })
  return structure('tree', nodes, edges, { direction: 'down' })
}

// ── The codeword table ───────────────────────────────────────────────────────────────────────────────────────────

function CodewordTable({
  source,
  step,
  final,
  canonical,
  arity,
  focus,
  pinned,
  tk,
  onHover,
  onPin,
}: {
  source: Source
  step: HuffmanStep
  final: readonly string[]
  canonical: readonly string[]
  arity: number
  focus: number | null
  pinned: number | null
  tk: Tokens
  onHover: (k: number | null) => void
  onPin: (k: number) => void
}) {
  const th = 'px-2 py-1 text-left font-normal text-muted-foreground'
  return (
    <div className="h-full overflow-auto">
      <table className="w-full border-collapse text-xs tabular-nums" onMouseLeave={() => onHover(null)}>
        <thead>
          <tr className="border-b">
            <th className={th}>pin</th>
            <th className={th}>symbol</th>
            <th className={th}>p</th>
            <th className={th}>{logName(arity)}</th>
            <th className={th}>codeword at step {step.t}</th>
            <th className={th}>final ℓ</th>
            <th className={th}>Huffman</th>
            <th className={th}>canonical</th>
          </tr>
        </thead>
        <tbody>
          {source.names.map((name, k) => {
            const now = step.codewords[k] ?? ''
            const word = final[k] ?? ''
            const p = source.p[k] ?? 0
            return (
              <tr
                key={k}
                className={`border-b border-border/50 ${k === focus ? 'bg-muted' : ''}`}
                onMouseEnter={() => onHover(k)}
              >
                <td className="px-2 py-0.5">
                  <button
                    type="button"
                    aria-label={`pin ${name}`}
                    aria-pressed={pinned === k}
                    className="rounded p-0.5 text-muted-foreground hover:text-foreground"
                    onClick={() => onPin(k)}
                  >
                    {pinned === k ? <PinOff className="size-3.5" /> : <Pin className="size-3.5" />}
                  </button>
                </td>
                <td className="px-2 py-0.5">
                  <span className="inline-flex items-center gap-1.5 font-mono">
                    <span className="size-2.5 rounded-full" style={{ background: symbolColor(tk, k) }} />
                    {name}
                  </span>
                </td>
                <td className="px-2 py-0.5 font-mono">{fmtP(p)}</td>
                <td className="px-2 py-0.5 font-mono">{p > 0 ? f3(-Math.log(p) / Math.log(arity)) : '∞'}</td>
                <td className="px-2 py-0.5 font-mono">
                  {now ? (
                    <span style={{ color: symbolColor(tk, k) }}>
                      <span className="text-muted-foreground">{'·'.repeat(Math.max(0, word.length - now.length))}</span>
                      {now}
                    </span>
                  ) : (
                    <span className="text-muted-foreground">in the queue</span>
                  )}
                </td>
                <td className="px-2 py-0.5 font-mono">{word.length}</td>
                <td className="px-2 py-0.5 font-mono">{word}</td>
                <td className="px-2 py-0.5 font-mono">{canonical[k] ?? ''}</td>
              </tr>
            )
          })}
        </tbody>
      </table>
    </div>
  )
}

/** The pinned (or hovered) symbol's codeword spelled out digit by digit, or why it has none yet. */
function Spelled({
  step,
  names,
  focus,
  finalLength,
}: {
  step: HuffmanStep
  names: readonly string[]
  focus: number | null
  finalLength: number
}) {
  if (focus === null) return <Status>Click a leaf, or a pin in the table, to follow a symbol&apos;s codeword.</Status>
  const name = names[focus] ?? ''
  const word = step.codewords[focus] ?? ''
  if (word === '')
    return (
      <Status tone="attention">
        Not yet assigned: {name} is still in the queue as a leaf. Its first digit comes when it is merged.
      </Status>
    )
  const leaf = leafOf(step, focus)
  const path = pathUp(step, leaf).reverse()
  const hops = path
    .slice(1)
    .map((v) => `—${(step.nodes[v]?.digit ?? 0).toString(36)}→ ${v === leaf ? name : fmtP(step.nodes[v]?.weight ?? 0)}`)
    .join(' ')
  if (!step.done)
    return (
      <Status>
        {name} so far: {word} ({word.length} of {finalLength} digits), read from its subtree&apos;s root{' '}
        {fmtP(step.nodes[path[0] ?? 0]?.weight ?? 0)} {hops}. That root is still in the queue; each later merge of it
        puts one more digit in front.
      </Status>
    )
  return (
    <Status tone="attention">
      {name} = {word.split('').join(' ')}: root {hops}. Each edge on the path is one digit, read from the root down.
    </Status>
  )
}

// ── Encoding and decoding a message ──────────────────────────────────────────────────────────────────────────────

function Encoder({
  source,
  code,
  tk,
  focus,
  onHover,
}: {
  source: Source
  code: HuffmanCode
  tk: Tokens
  focus: number | null
  onHover: (k: number | null) => void
}) {
  const [draws, setDraws] = useState(0)
  const [text, setText] = useState<string | null>(null)
  const sampled = useMemo(
    () =>
      memorylessSource(keyFromPath(0, 'showcase-huffman', 'message', draws), source.p, 24)
        .symbols.map((k) => source.names[k] ?? '')
        .join(''),
    [source, draws],
  )
  const message = text ?? sampled
  const parsed = useMemo(() => {
    const symbols: number[] = []
    let skipped = 0
    for (const ch of message.toLowerCase()) {
      const k = source.names.indexOf(ch)
      if (k < 0) skipped++
      else symbols.push(k)
    }
    return { symbols, skipped }
  }, [message, source])
  const words = useMemo(() => wordsOf(code), [code])
  const result = useMemo(() => {
    try {
      const digits = prefixEncode(code, parsed.symbols)
      const decoded = prefixDecode(code, digits)
      return { digits, decoded, error: null }
    } catch (e) {
      return { digits: null, decoded: null, error: e instanceof Error ? e.message : String(e) }
    }
  }, [code, parsed])
  const fixed = Math.ceil(Math.log(source.names.length) / Math.log(code.arity) - 1e-12)
  const n = parsed.symbols.length
  const El = expectedLength(code, source.p)
  return (
    <div className="flex h-full flex-col gap-2 text-xs">
      <div className="flex flex-wrap items-center gap-2">
        <span className="text-muted-foreground">message</span>
        <input
          aria-label="message to encode"
          className="h-7 w-72 rounded-md border border-border bg-background px-2 font-mono text-xs"
          value={message}
          onChange={(e) => setText(e.target.value)}
        />
        <button
          type="button"
          aria-label="Sample a message"
          className="inline-flex h-7 items-center gap-1 rounded-md border border-border px-2 hover:bg-muted"
          onClick={() => {
            setDraws(draws + 1)
            setText(null)
          }}
        >
          <Shuffle className="size-3.5" /> sample 24 symbols from p
        </button>
        {parsed.skipped > 0 && (
          <Status tone="attention">
            skipped {parsed.skipped} character{parsed.skipped > 1 ? 's' : ''} not in the alphabet{' '}
            {source.names.join('')}
          </Status>
        )}
      </div>
      {result.error !== null || result.digits === null || result.decoded === null ? (
        <Status tone="error">{result.error}</Status>
      ) : (
        <>
          <div className="flex flex-wrap gap-y-1 font-mono" onMouseLeave={() => onHover(null)}>
            {parsed.symbols.map((k, i) => (
              <span
                key={i}
                className={`inline-flex flex-col items-center rounded px-0.5 ${k === focus ? 'bg-muted' : ''}`}
                onMouseEnter={() => onHover(k)}
              >
                <span style={{ color: symbolColor(tk, k) }} className="text-sm font-medium">
                  {words[k]}
                </span>
                <span className="text-muted-foreground">{source.names[k]}</span>
              </span>
            ))}
          </div>
          <div className="flex flex-wrap gap-x-5 gap-y-1">
            <Status>
              decoded by walking the tree from the root, back to the root at each leaf:{' '}
              <span className="font-mono text-foreground">{result.decoded.map((k) => source.names[k]).join('')}</span>{' '}
              {result.decoded.join() === parsed.symbols.join() ? '(matches)' : '(differs)'}
            </Status>
            <Status>
              {result.digits.length} {unit(code.arity)} for {n} symbols
              {n > 0 ? ` = ${f3(result.digits.length / n)} per symbol` : ''}; E[ℓ] = {f3(El)}; a fixed-length code needs{' '}
              {fixed}
            </Status>
          </div>
        </>
      )}
    </div>
  )
}

// ── Figure 1: the algorithm, step by step ────────────────────────────────────────────────────────────────────────

/** Σ p (ℓ − E[ℓ])², the variance of the codeword length. */
function lengthVariance(lengths: readonly number[], p: readonly number[]) {
  const El = lengths.reduce((a, l, k) => a + l * (p[k] ?? 0), 0)
  return lengths.reduce((a, l, k) => a + (p[k] ?? 0) * (l - El) ** 2, 0)
}

function HuffmanBuildFigure() {
  const tk = useTokens()
  const { values, set } = useParams({ name: 'zipf' as SourceName, k: 6, s: 1, q: 0.85, arity: 2 })
  const { name, k, s, q, arity } = values
  const source = useMemo(() => makeSource(name, k, s, q), [name, k, s, q])
  const K = source.names.length
  const runKey = `${name}/${K}/${s}/${q}/${arity}`
  const steps = useMemo(() => huffmanSteps(source.p, arity), [source, arity])
  const code = useMemo(() => huffman(source.p, { arity }), [source, arity])
  const final = useMemo(() => wordsOf(code), [code])
  const canonical = useMemo(() => wordsOf(canonicalCode(code.lengths, { arity })), [code, arity])
  const pb = usePlayback(steps.length, { fps: 60 })
  const { pause, seek } = pb
  useEffect(() => {
    pause()
    seek(0)
  }, [runKey, pause, seek])
  const last = steps.length - 1
  const t = Math.min(pb.frame, last)
  const step = steps[t] ?? steps[0]
  // Hover a symbol to preview its codeword, click to pin it (click again or Escape: unpin).
  const [pinned, setPinned] = useState<number | null>(null)
  const [hover, setHover] = useState<number | null>(null)
  const pin = pinned !== null && pinned < K ? pinned : null
  const focus = hover !== null && hover < K ? hover : pin
  const togglePin = useCallback((v: number) => setPinned((p) => (p === v ? null : v)), [])
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setPinned(null)
    }
    globalThis.addEventListener('keydown', onKey)
    return () => globalThis.removeEventListener('keydown', onKey)
  }, [])
  const layouts = useMemo(() => steps.map((st) => forestLayout(st)), [steps])
  const target = layouts[t] ?? new Map<number, Point>()
  const shown = useTweened(target, runKey)
  const diagram = useMemo(
    () => (step ? forestStructure(step, shown, target, source.names, focus) : null),
    [step, shown, target, source.names, focus],
  )
  // One origin for the whole run, so the drawing keeps its place from the first step to the last.
  const origin = useMemo(() => {
    const all = layouts.flatMap((m) => [...m.values()])
    const x0 = Math.min(...all.map((p) => p.x), 0)
    return [(x0 - 4.4) * UNIT, -1.2 * UNIT] as const
  }, [layouts])
  const El = expectedLength(code, source.p)
  const H = item(entropy(source.p, { base: arity }))
  const kraft = kraftSum(code.lengths, arity)
  if (!step || !diagram) return null
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Huffman's algorithm, merge by merge"
      purpose="A priority queue of subtrees: each step pops the D least probable, joins them under a new node whose weight is their sum, and pushes it back; every symbol under a popped node gains that node's digit in front of its codeword."
      playback={pb}
      controls={
        <div className="flex w-full flex-col gap-3">
          <SourcePanel name={name} k={k} s={s} q={q} maxK={8} set={set} />
          <ControlPanel title="2 · code" columns={1}>
            <Choice label="code alphabet D" value={arity} options={ARITY_OPTIONS} onChange={(v) => set({ arity: v })} />
          </ControlPanel>
          <Player controller={pb} stamp={(f) => `merge ${Math.min(f, last)} of ${last}`} />
        </div>
      }
      readouts={[
        { label: `step ${t}: queue weights`, value: step.queue.map((v) => fmtP(step.nodes[v]?.weight ?? 0)).join(' ') },
        { label: 'roots left', value: step.queue.length },
        { label: `E[ℓ] (${unit(arity)})`, value: f3(El) },
        { label: 'entropy H', value: f3(H) },
        { label: 'E[ℓ] − H', value: f3(El - H) },
        { label: 'length variance', value: f3(lengthVariance(code.lengths, source.p)) },
        { label: 'longest codeword', value: Math.max(...code.lengths) },
        { label: `Kraft sum Σ ${arity}^−ℓ`, value: f3(kraft) + (kraft < 1 - 1e-9 ? ' (dummies take the rest)' : '') },
      ]}
      caption={`${source.note}. Step 0 is the queue: one leaf per symbol, least probable on the left. Play or step through the merges: the popped subtrees drop under their new parent (ringed), edges carry the digits, and the parent takes its sorted place in the queue row. Leaves keep their symbol's colour in the tree, the table, the digit string and the next figure. Click a leaf (or a pin in the table) to pin its codeword path (click again or press Escape to unpin); hover a table row or a codeword in the message to highlight its leaf. Equal weights pop in creation order (original leaves before merged nodes), the rule that gives the code of least length variance: with .4 .2 .2 .1 .1 it gives lengths 2 2 2 3 3 (variance .16), where merging merged nodes first would give 1 2 3 4 4 (variance 1.36) at the same E[ℓ] = 2.2. Canonical codewords keep each length and number the codewords in order of (length, symbol), so a decoder needs only the lengths.`}
    >
      <div className="flex flex-col gap-2">
        <p className="font-prose text-[15px] leading-snug">{explainStep(step, source.names)}</p>
        <StructureView
          structure={diagram}
          layout="manual"
          origin={origin}
          frame={false}
          chrome={false}
          details={false}
          zoomControls={false}
          onNodeClick={(node) => {
            const sym = node.data?.['symbol']
            if (typeof sym === 'number') togglePin(sym)
          }}
        />
        <div className="grid gap-3 md:grid-cols-2">
          <div className="flex flex-col gap-2">
            <Spelled
              step={step}
              names={source.names}
              focus={focus}
              finalLength={focus === null ? 0 : (code.lengths[focus] ?? 0)}
            />
            <CodewordTable
              source={source}
              step={step}
              final={final}
              canonical={canonical}
              arity={arity}
              focus={focus}
              pinned={pin}
              tk={tk}
              onHover={setHover}
              onPin={togglePin}
            />
          </div>
          <Encoder source={source} code={code} tk={tk} focus={focus} onHover={setHover} />
        </div>
      </div>
    </FigureFrame>
  )
}

// ── Figure 2: lengths against the ideal, and block coding ───────────────────────────────────────────────────────

/** Most outcomes a block code is built over (K^n). */
const MAX_OUTCOMES = 1024

/** The n-th extension of a memoryless source: the probabilities of all K^n blocks of n symbols. */
function extension(p: readonly number[], n: number): number[] {
  let out = [1]
  for (let b = 0; b < n; b++) out = out.flatMap((u) => p.map((v) => u * v))
  return out
}

function HuffmanLengthsFigure() {
  const tk = useTokens()
  const { values, set } = useParams({ name: 'english' as SourceName, k: 26, s: 1, q: 0.85, arity: 2 })
  const { name, k, s, q, arity } = values
  const source = useMemo(() => makeSource(name, k, s, q), [name, k, s, q])
  const K = source.names.length
  const code = useMemo(() => huffman(source.p, { arity }), [source, arity])
  const El = expectedLength(code, source.p)
  const H = item(entropy(source.p, { base: arity }))
  const blocks = useMemo(() => {
    const n: number[] = []
    const perSymbol: number[] = []
    const bound: number[] = []
    for (let b = 1; K ** b <= MAX_OUTCOMES && b <= 10; b++) {
      const ext = extension(source.p, b)
      n.push(b)
      perSymbol.push(expectedLength(huffman(ext, { arity }), ext) / b)
      bound.push(H + 1 / b)
    }
    return { n, perSymbol, bound }
  }, [source, arity, K, H])
  const ideal = source.p.map((p) => (p > 0 ? -Math.log(p) / Math.log(arity) : Number.NaN))
  const top = Math.max(...code.lengths, ...ideal.filter(Number.isFinite), H + 1) * 1.08
  const buildLengths = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          polygons(
            code.lengths.map((l, i) => ({
              ...(i === 0 ? { name: 'Huffman length ℓ' } : {}),
              points: [
                [i - 0.35, 0],
                [i + 0.35, 0],
                [i + 0.35, l],
                [i - 0.35, l],
              ] as [number, number][],
              colour: symbolColor(tk, i),
              opacity: 0.85,
              edges: false,
            })),
          ),
          referenceLines({ y: [{ value: H, label: `H = ${f3(H)}` }] }, { colour: tk.fg, dash: 'dashed' }),
          referenceLines({ y: [{ value: H + 1, label: 'H + 1' }] }, { colour: tk.muted, dash: 'dashed' }),
          referenceLines({ y: [{ value: El, label: `E[ℓ] = ${f3(El)}` }] }, { colour: tk.muted }),
          points([
            { name: logName(arity), x: source.p.map((_, i) => i), y: ideal, colour: tk.fg, size: 8, symbol: 'diamond' },
          ]),
        ],
        {
          figure: fig,
          x: {
            label: 'symbol',
            limits: [-0.5, K - 0.5],
            ticks: { interval: 1 },
            format: (v: number) => source.names[Math.round(v)] ?? '',
          },
          y: { label: unit(arity), limits: [0, top] },
        },
      ),
    [code, source, ideal, H, El, arity, K, top, tk],
  )
  const buildBlocks = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          referenceLines({ y: [{ value: H, label: `H = ${f3(H)}` }] }, { colour: tk.fg, dash: 'dashed' }),
          lines([
            { name: 'E[ℓₙ]/n', x: blocks.n, y: blocks.perSymbol, colour: tk.fg, markers: true },
            { name: 'H + 1/n', x: blocks.n, y: blocks.bound, colour: tk.muted, width: 1, dash: 'dashed' },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'block length n', ticks: { interval: 1 } },
          y: { label: `E[ℓₙ]/n (${unit(arity)} per symbol)` },
        },
      ),
    [blocks, H, arity, tk],
  )
  const lastN = blocks.n[blocks.n.length - 1] ?? 1
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Codeword lengths against −log p, and block coding"
      purpose="Symbol k ideally takes −log_D pₖ digits; Huffman lengths are whole numbers near it, so H ≤ E[ℓ] < H + 1, and coding blocks of n symbols spreads that last digit over n."
      controls={
        <div className="flex w-full flex-col gap-3">
          <SourcePanel name={name} k={k} s={s} q={q} maxK={26} set={set} />
          <ControlPanel title="2 · code" columns={1}>
            <Choice label="code alphabet D" value={arity} options={ARITY_OPTIONS} onChange={(v) => set({ arity: v })} />
          </ControlPanel>
        </div>
      }
      readouts={[
        { label: 'entropy H', value: f3(H) },
        { label: 'Huffman E[ℓ]', value: f3(El) },
        { label: 'redundancy E[ℓ] − H', value: f3(El - H) },
        {
          label: `blocks of ${lastN}`,
          value: `${f3(blocks.perSymbol[blocks.perSymbol.length - 1] ?? Number.NaN)} per symbol`,
        },
      ]}
      caption={`${source.note}. Bars are Huffman codeword lengths in each symbol's colour (symbols past the eighth in grey: the palette has eight colours); diamonds are the ideal ${logName(arity)}. With dyadic probabilities every ideal length is a whole number and Huffman meets it: E[ℓ] = H. With one likely symbol (skewed, P(a) near 1) that symbol still needs a whole digit, so E[ℓ] − H approaches 1. Right: coding the n-th extension (blocks of n symbols, K^n outcomes, up to ${MAX_OUTCOMES}) brings E[ℓₙ]/n under H + 1/n and towards H.`}
    >
      <div className="grid gap-2 md:grid-cols-5">
        <ResponsiveChart className="min-w-0 md:col-span-3" aspect={620 / 300} narrowAspect={1.3} build={buildLengths} />
        <ResponsiveChart className="min-w-0 md:col-span-2" aspect={400 / 300} narrowAspect={1.3} build={buildBlocks} />
      </div>
    </FigureFrame>
  )
}

export function HuffmanShowcase() {
  return (
    <>
      <HuffmanBuildFigure />
      <HuffmanLengthsFigure />
    </>
  )
}
