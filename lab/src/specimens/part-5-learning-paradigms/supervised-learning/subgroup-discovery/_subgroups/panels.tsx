/**
 * Panels shared by the subgroup-discovery and exceptional-model pages: the search tree by depth and quality, quality
 * against optimistic estimate, the progress curves, the ranked results, the refine-by-hand panel, the shared language
 * and search controls, and pinning. Every number is read from the search run (./run: omai-engine's refinement searches
 * with a composed visit history) and the measures (./measures); the panels draw with omai-render.
 */
import { Pin, PinOff, Plus, RotateCcw, X } from 'lucide-react'
import { cartesian, lines, points, polygons, referenceLines, type AxisSpec, type Layer } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  Backdrop,
  ControlPanel,
  NumberField,
  Readouts,
  ResponsiveChart,
  Select,
  Toggle,
  useOverlay,
  useTokens,
  type ReadoutItem,
} from 'omai-render/react'
import type { Tokens } from 'omai-render/theme'
import { useCallback, useEffect, useMemo, useState, type ReactNode } from 'react'
import type { PlantedPattern } from './data'
import {
  compatibleSelector,
  coverCount,
  coverJaccard,
  cutPoints,
  descriptionKey,
  formatDescription,
  selectorKey,
  type Description,
  type Selector,
  type SelectorLanguage,
  type SelectorOp,
  type Table,
} from './language'
import type { QualityMeasure } from './measures'
import { DISCRETISATIONS, REDUNDANCIES, STRATEGIES, type LanguageParams, type SearchParams } from './problems'
import { f3, plantedMatch, visibleAt, type Run, type Visit } from './run'

// ── Pinning ─────────────────────────────────────────────────────────────────────────────────────────────────────

/** A pinned visit (click to pin, again or Escape to unpin) and a hovered one; `focus` is the hovered, else the pinned. */
export function usePins(valid: (id: number) => boolean) {
  const [pinned, setPinned] = useState<number | null>(null)
  const [hover, setHover] = useState<number | null>(null)
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setPinned(null)
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [])
  const p = pinned !== null && valid(pinned) ? pinned : null
  const h = hover !== null && valid(hover) ? hover : null
  return {
    pinned: p,
    focus: h ?? p,
    hover: setHover,
    toggle: (id: number) => setPinned((c) => (c === id ? null : id)),
    clear: () => setPinned(null),
  }
}

/** A click on the plot, in data coordinates (an overlay tool). */
function PlotClick({ onPoint }: { onPoint: (p: readonly [number, number]) => void }) {
  const { dataOf } = useOverlay()
  return (
    <Backdrop
      cursor="pointer"
      onPointerDown={(e) => {
        const [x, y] = dataOf(e)
        onPoint([x, y])
      }}
    />
  )
}

// ── The search tree: depth × quality ────────────────────────────────────────────────────────────────────────────

/** The node fates' marks: not refined (faint), open, expanded and pruned (triangles), in palette slots 0, 1, 2. */
function fateLayers(t: Tokens, xs: (id: number) => number, ys: (id: number) => number, ids: number[], fate: number[]) {
  const marks = [
    { f: 3, name: 'not refined', colour: t.muted, size: 5, symbol: 'circle' },
    { f: 0, name: 'open', colour: t.tab0, size: 7, symbol: 'circle' },
    { f: 1, name: 'expanded', colour: t.tab1, size: 7, symbol: 'circle' },
    { f: 2, name: 'pruned', colour: t.tab2, size: 7, symbol: 'triangle' },
  ]
  return marks.flatMap((m): Layer[] => {
    const sel = ids.filter((_, i) => fate[i] === m.f)
    return sel.length
      ? [points([{ x: sel.map(xs), y: sel.map(ys), name: m.name, colour: m.colour, size: m.size, symbol: m.symbol }])]
      : []
  })
}

const threshold = (t: Tokens, value: number, label: string): Layer[] =>
  Number.isFinite(value) ? [referenceLines({ y: [{ value, label }] }, { colour: t.muted, dash: 'dashed' })] : []

export function SearchTreePlot({
  run,
  k,
  pinned,
  onPin,
  aspect,
}: {
  run: Run
  k: number
  pinned: number | null
  onPin: (id: number | null) => void
  aspect: number
}) {
  const t = useTokens()
  const vis = useMemo(() => visibleAt(run, k), [run, k])
  const step = run.steps[k]
  const build = useCallback(
    (fig: Figure) => {
      const v = run.visits
      const slot = (id: number) => run.slot[id] ?? 0
      const quality = (id: number) => v[id]?.quality ?? Number.NaN
      // The edges from each visible node to its parent, as one NaN-broken curve.
      const ex: number[] = []
      const ey: number[] = []
      for (const id of vis.ids) {
        const p = v[id]?.parent ?? -1
        if (p >= 0 && Number.isFinite(quality(p)))
          (ex.push(slot(p), slot(id), Number.NaN), ey.push(quality(p), quality(id), Number.NaN))
      }
      const results = step?.results ?? []
      const now = [...(step?.expanded ?? []), ...(step?.discarded ?? [])].filter((n) => Number.isFinite(n.quality))
      const pin = pinned !== null ? v[pinned] : undefined
      const layers: Layer[] = [
        ...(ex.length ? [lines([{ x: ex, y: ey, colour: t.muted, width: 0.6, opacity: 0.7 }])] : []),
        ...fateLayers(t, slot, quality, vis.ids, vis.fate),
        ...(results.length
          ? [
              points([
                {
                  x: results.map((r) => slot(r.id)),
                  y: results.map((r) => r.quality),
                  name: 'in the top k',
                  colour: t.fg,
                  symbol: 'diamond',
                  size: 11,
                },
              ]),
            ]
          : []),
        ...(now.length
          ? [
              points([
                {
                  x: now.map((n) => slot(n.id)),
                  y: now.map((n) => n.quality),
                  name: 'this step',
                  colour: t.fg,
                  symbol: 'emptyCircle',
                  size: 14,
                },
              ]),
            ]
          : []),
        ...(pin && Number.isFinite(pin.quality)
          ? [
              points([
                {
                  x: [slot(pin.id)],
                  y: [pin.quality],
                  labels: [formatDescription(pin.node)],
                  labelColour: t.fg,
                  labelOffset: [6, -10],
                  symbol: 'none',
                },
              ]),
            ]
          : []),
        ...threshold(t, step?.threshold ?? Number.NaN, 'k-th best'),
      ]
      return cartesian(layers, {
        figure: fig,
        x: { label: 'selectors (depth)', limits: [-0.5, run.maxDepth + 0.5], ticks: { interval: 1 } },
        y: { label: 'quality', limits: run.qualityRange },
      })
    },
    [run, vis, step, pinned, t],
  )
  /** The visible node nearest a click, or null when none is close. */
  const nearest = (p: readonly [number, number]) => {
    const qs = vis.ids.map((id) => run.visits[id]?.quality ?? 0)
    const sy = Math.max(1e-12, Math.max(...qs) - Math.min(...qs))
    let best: number | null = null
    let d = Infinity
    for (const id of vis.ids) {
      const dd = (((run.slot[id] ?? 0) - p[0]) / 0.6) ** 2 + (((run.visits[id]?.quality ?? 0) - p[1]) / sy) ** 2 * 25
      if (dd < d) [best, d] = [id, dd]
    }
    return d < 0.05 ? best : null
  }
  return (
    <ResponsiveChart
      className="min-w-0"
      aspect={aspect}
      build={build}
      label="The search tree by depth and quality"
      overlay={<PlotClick onPoint={(p) => onPin(nearest(p))} />}
    />
  )
}

// ── Quality against optimistic estimate ─────────────────────────────────────────────────────────────────────────

export function BoundPlot({ run, k, aspect }: { run: Run; k: number; aspect: number }) {
  const t = useTokens()
  const vis = useMemo(() => visibleAt(run, k), [run, k])
  const finite = useMemo(() => {
    const ids: number[] = []
    const fate: number[] = []
    vis.ids.forEach((id, i) => {
      if (Number.isFinite(run.visits[id]?.bound)) (ids.push(id), fate.push(vis.fate[i] ?? 0))
    })
    return { ids, fate }
  }, [run, vis])
  const th = run.steps[k]?.threshold ?? Number.NaN
  const build = useCallback(
    (fig: Figure) => {
      const v = run.visits
      const q = (id: number) => v[id]?.quality ?? Number.NaN
      const b = (id: number) => v[id]?.bound ?? Number.NaN
      const lo = Math.min(...finite.ids.map(q))
      const hi = Math.max(...finite.ids.map(b))
      return cartesian(
        [
          lines([{ x: [lo, hi], y: [lo, hi], colour: t.muted, dash: 'dashed', width: 1 }]),
          ...fateLayers(t, q, b, finite.ids, finite.fate),
          ...threshold(t, th, 'prune below: k-th best'),
        ],
        {
          figure: fig,
          x: { label: 'quality', limits: run.qualityRange },
          y: { label: 'optimistic estimate', limits: run.boundRange },
        },
      )
    },
    [run, finite, th, t],
  )
  if (!finite.ids.length)
    return (
      <Empty>
        This measure has no optimistic estimate (or branch and bound is off), so every node is refined until the depth
        limit or the beam drops it.
      </Empty>
    )
  return (
    <ResponsiveChart className="min-w-0" aspect={aspect} build={build} label="Quality against optimistic estimate" />
  )
}

// ── Progress over steps ─────────────────────────────────────────────────────────────────────────────────────────

export function ProgressPlot({ run, k, aspect }: { run: Run; k: number; aspect: number }) {
  const t = useTokens()
  const build = useCallback(
    (fig: Figure) => {
      const x = run.steps.map((s) => s.t)
      const finite = (v: number) => (Number.isFinite(v) ? v : Number.NaN)
      return cartesian(
        [
          lines([
            { x, y: run.steps.map((s) => finite(s.best)), name: 'best', colour: t.fg, width: 2 },
            {
              x,
              y: run.steps.map((s) => finite(s.threshold)),
              name: 'k-th best (threshold)',
              colour: t.tab2,
              dash: 'dashed',
            },
          ]),
          referenceLines({ x: [{ value: k, label: `step ${k}` }] }, { colour: t.muted, dash: 'dashed' }),
        ],
        { figure: fig, x: { label: 'step', limits: [0, Math.max(1, run.steps.length - 1)] }, y: { label: 'quality' } },
      )
    },
    [run, k, t],
  )
  return (
    <ResponsiveChart className="min-w-0" aspect={aspect} build={build} label="Best and k-th best quality by step" />
  )
}

/** The category bars inside, rest and all: one rectangle each on a numeric axis, so each keeps its own colour. */
export function categoryBars(bars: readonly { name: string; value: number; colour: string }[]): Layer {
  return polygons(
    bars.map((b, i) => ({
      name: b.name,
      colour: b.colour,
      opacity: 1,
      edges: false,
      points: [
        [i - 0.3, 0],
        [i + 0.3, 0],
        [i + 0.3, b.value],
        [i - 0.3, b.value],
      ] as const,
    })),
  )
}

export const CATEGORY_AXIS: AxisSpec = {
  label: '',
  limits: [-0.5, 2.5],
  ticks: { interval: 1 },
  format: (v) => (Number.isInteger(v) ? (['inside', 'rest', 'all'][v] ?? '') : ''),
}

// ── Ranked results ──────────────────────────────────────────────────────────────────────────────────────────────

export function ResultsTable({
  lang,
  results,
  planted,
  focus,
  pinned,
  onHover,
  onPin,
  quality = 'quality',
}: {
  lang: SelectorLanguage
  results: readonly Visit[]
  planted: readonly PlantedPattern[]
  focus: number | null
  pinned: number | null
  onHover: (id: number | null) => void
  onPin: (id: number) => void
  quality?: string
}) {
  const th = 'px-2 py-1 text-left font-normal text-muted-foreground'
  if (!results.length) return <Empty>No results yet: play the search forward.</Empty>
  return (
    <div className="h-[230px] overflow-auto">
      <table className="w-full border-collapse text-xs tabular-nums" onMouseLeave={() => onHover(null)}>
        <thead>
          <tr className="border-b">
            <th className={th}>pin</th>
            <th className={th}>#</th>
            <th className={th}>description</th>
            <th className={th}>n</th>
            <th className={th}>{quality}</th>
            {planted.length > 0 && <th className={th}>planted (Jaccard)</th>}
          </tr>
        </thead>
        <tbody>
          {results.map((r, i) => {
            const m = planted.length ? plantedMatch(lang, planted, r.node) : null
            return (
              <tr
                key={r.id}
                className={`cursor-pointer border-b border-border/50${r.id === focus ? 'bg-muted' : ''}`}
                onMouseEnter={() => onHover(r.id)}
                onClick={() => onPin(r.id)}
              >
                <td className="px-2 py-0.5">
                  <button
                    type="button"
                    aria-label={`pin ${formatDescription(r.node)}`}
                    aria-pressed={pinned === r.id}
                    className="rounded p-0.5 text-muted-foreground hover:text-foreground"
                    onClick={(e) => {
                      e.stopPropagation()
                      onPin(r.id)
                    }}
                  >
                    {pinned === r.id ? <PinOff className="size-3.5" /> : <Pin className="size-3.5" />}
                  </button>
                </td>
                <td className="px-2 py-0.5 font-mono">{i + 1}</td>
                <td className="px-2 py-0.5 font-mono">{formatDescription(r.node)}</td>
                <td className="px-2 py-0.5 font-mono">{coverCount(lang.cover(r.node))}</td>
                <td className="px-2 py-0.5 font-mono">{f3(r.quality)}</td>
                {m && (
                  <td className="px-2 py-0.5 font-mono">
                    {m.jaccard >= 0.5 ? `${m.index === 0 ? 'main' : `#${m.index + 1}`} (${f3(m.jaccard)})` : '—'}
                  </td>
                )}
              </tr>
            )
          })}
        </tbody>
      </table>
    </div>
  )
}

/** Each planted pattern's own quality, and the rank of the result that matches it best (Jaccard ≥ 0.5). */
export function plantedItems(
  lang: SelectorLanguage,
  measure: QualityMeasure,
  planted: readonly PlantedPattern[],
  results: readonly Visit[],
): ReadoutItem[] {
  return planted.map((p) => {
    const cover = lang.cover(p.description)
    let rank = -1
    let jaccard = 0
    results.forEach((r, j) => {
      const s = coverJaccard(cover, lang.cover(r.node))
      if (s >= 0.5 && s > jaccard) [rank, jaccard] = [j + 1, s]
    })
    return {
      label: formatDescription(p.description),
      value: `q ${f3(measure.quality(cover))} · ${rank > 0 ? `rank ${rank} (J ${f3(jaccard)})` : 'not in the top k'}`,
    }
  })
}

/** Readouts in titled groups (a muted heading over each group's pairs), under the panels. */
export function ReadoutGroups({ groups }: { groups: readonly { title: string; items: readonly ReadoutItem[] }[] }) {
  return (
    <div className="flex flex-wrap gap-x-10 gap-y-3">
      {groups
        .filter((g) => g.items.length)
        .map((g) => (
          <div key={g.title} className="flex flex-col gap-1">
            <div className="text-xs text-muted-foreground">{g.title}</div>
            <Readouts items={g.items} />
          </div>
        ))}
    </div>
  )
}

// ── Refining a description by hand ──────────────────────────────────────────────────────────────────────────────

const NUMERIC_OPS: { value: SelectorOp; label: string }[] = [
  { value: '≥', label: '≥' },
  { value: '≤', label: '≤' },
]
const NOMINAL_OPS: { value: SelectorOp; label: string }[] = [
  { value: '=', label: '=' },
  { value: '≠', label: '≠' },
]

/** Cut points offered for a numeric attribute: the language's, or equal-frequency cuts of the whole column. */
function offeredCuts(lang: SelectorLanguage, column: readonly number[], attribute: string): number[] {
  const a = lang.attributes.find((x) => x.name === attribute)
  return a?.cuts.length ? [...a.cuts] : cutPoints(column, Math.max(lang.bins, 4), 'equal-frequency')
}

const BUTTON =
  'inline-flex h-7 items-center gap-1 rounded-md px-2 text-xs disabled:pointer-events-none disabled:opacity-50 [&_svg]:size-3.5'

/**
 * The pinned description, editable: remove any selector, or add one (attribute, operator, value), and read the
 * quality, size and would-be rank of the result live. `onChange` reports the edited description.
 */
export function RefinePanel({
  lang,
  measure,
  base,
  table,
  results,
  edited,
  onChange,
}: {
  lang: SelectorLanguage
  measure: QualityMeasure
  base: Description
  table: Table
  results: readonly Visit[]
  edited: Description
  onChange: (d: Description) => void
}) {
  const names = lang.attributes.map((a) => a.name)
  const [attribute, setAttribute] = useState(names[0] ?? '')
  const attr = lang.attributes.find((a) => a.name === attribute) ?? lang.attributes[0]
  const ops = attr?.kind === 'numeric' ? NUMERIC_OPS : NOMINAL_OPS
  const [op, setOp] = useState<SelectorOp>('≥')
  const opNow = ops.some((o) => o.value === op) ? op : (ops[0]?.value ?? '=')
  const values = useMemo(
    () =>
      attr?.kind === 'numeric'
        ? offeredCuts(lang, (table[attr.name] ?? []) as number[], attr.name).map((c) => String(c))
        : (attr?.levels ?? []).map((l) => String(l)),
    [attr, lang, table],
  )
  const [value, setValue] = useState(values[0] ?? '')
  const valueNow = values.includes(value) ? value : (values[0] ?? '')
  const candidate: Selector = {
    attribute: attr?.name ?? attribute,
    op: opNow,
    value: attr?.kind === 'numeric' ? Number(valueNow) : (attr?.levels.find((l) => String(l) === valueNow) ?? valueNow),
  }
  const can = valueNow !== '' && compatibleSelector(edited, candidate)
  const cover = lang.cover(edited)
  const q = measure.quality(cover)
  const q0 = measure.quality(lang.cover(base))
  const rank = results.filter((r) => r.quality > q).length + 1
  const fmt = (s: Selector) =>
    `${s.attribute} ${s.op} ${typeof s.value === 'number' ? Number(s.value.toPrecision(3)) : s.value}`
  return (
    <div className="flex flex-col gap-2 text-xs">
      <div className="flex flex-wrap items-center gap-1.5">
        {edited.length === 0 && <span className="text-muted-foreground">everything (no selectors)</span>}
        {edited.map((s) => (
          <span
            key={selectorKey(s)}
            className="inline-flex items-center gap-1 rounded-md border bg-muted/40 py-0.5 pr-0.5 pl-2 font-mono"
          >
            {fmt(s)}
            <button
              type="button"
              aria-label={`remove ${fmt(s)}`}
              className="rounded p-0.5 text-muted-foreground hover:text-foreground"
              onClick={() => onChange(edited.filter((x) => selectorKey(x) !== selectorKey(s)))}
            >
              <X className="size-3" />
            </button>
          </span>
        ))}
        <button
          type="button"
          className={`${BUTTON} hover:bg-muted`}
          disabled={descriptionKey(edited) === descriptionKey(base)}
          onClick={() => onChange(base)}
        >
          <RotateCcw /> reset to pinned
        </button>
      </div>
      <div className="flex flex-wrap items-end gap-2">
        <Select label="attribute" value={attribute} onChange={setAttribute} options={names} />
        <Select label="test" value={opNow} onChange={setOp} options={ops} />
        <Select label="value" value={valueNow} onChange={setValue} options={values} />
        <button
          type="button"
          className={`${BUTTON} border bg-background hover:bg-muted`}
          disabled={!can}
          onClick={() => onChange(lang.canonical([...edited, candidate]))}
          title={can ? undefined : 'the description already tests this attribute this way'}
        >
          <Plus /> add
        </button>
      </div>
      <Readouts
        items={[
          { label: 'quality', value: f3(q) },
          { label: 'vs pinned', value: `${q - q0 >= 0 ? '+' : ''}${f3(q - q0)}` },
          { label: 'rows', value: coverCount(cover) },
          { label: 'would rank', value: rank <= results.length ? `#${rank}` : `below the top ${results.length}` },
        ]}
      />
    </div>
  )
}

export function Empty({ children }: { children: ReactNode }) {
  return (
    <div className="flex h-full min-h-[200px] items-center justify-center p-4 text-center text-sm text-muted-foreground">
      {children}
    </div>
  )
}

// ── The controls both pages share ───────────────────────────────────────────────────────────────────────────────

export function LanguageControls({
  value,
  onChange,
}: {
  value: LanguageParams
  onChange: (patch: Partial<LanguageParams>) => void
}) {
  return (
    <ControlPanel title="2 · description language" columns={4}>
      <Select
        label="numeric cuts"
        value={value.discretisation}
        options={DISCRETISATIONS}
        onChange={(v) => onChange({ discretisation: v })}
      />
      <NumberField
        label="intervals"
        value={value.bins}
        min={2}
        max={12}
        step={1}
        integer
        onChange={(v) => onChange({ bins: v })}
      />
      <Toggle label="≠ selectors" value={value.negations} onChange={(v) => onChange({ negations: v })} />
      <NumberField
        label="min support"
        value={value.minSupport}
        min={1}
        max={2000}
        step={1}
        integer
        onChange={(v) => onChange({ minSupport: v })}
      />
    </ControlPanel>
  )
}

export function SearchControls({
  value,
  onChange,
}: {
  value: SearchParams
  onChange: (patch: Partial<SearchParams>) => void
}) {
  return (
    <ControlPanel title="3 · search" columns={3}>
      <Select
        label="strategy"
        value={value.strategy}
        options={STRATEGIES}
        onChange={(v) => onChange({ strategy: v })}
      />
      {value.strategy === 'beam' && (
        <NumberField
          label="beam width"
          value={value.beamWidth}
          min={1}
          max={200}
          step={1}
          integer
          onChange={(v) => onChange({ beamWidth: v })}
        />
      )}
      <NumberField
        label="max selectors"
        value={value.depth}
        min={1}
        max={4}
        step={1}
        integer
        onChange={(v) => onChange({ depth: v })}
      />
      <NumberField
        label="top k"
        value={value.k}
        min={1}
        max={40}
        step={1}
        integer
        onChange={(v) => onChange({ k: v })}
      />
      <Toggle label="branch and bound" value={value.prune} onChange={(v) => onChange({ prune: v })} />
      <Select
        label="redundancy filter"
        value={value.redundancy}
        options={REDUNDANCIES}
        onChange={(v) => onChange({ redundancy: v })}
      />
    </ControlPanel>
  )
}
