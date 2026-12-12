import { type ReactNode, useCallback, useEffect, useMemo, useState } from 'react'
import { cartesian, lines, type PointSet, points } from 'omai-render/charts'
import { extentOf, type Figure, niceRange, padRange, type Range, unionRange } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  Player,
  Readouts,
  type ReadoutItem,
  ResponsiveChart,
  Select,
  useParams,
  usePlayback,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { corels, type CorelsNode, type NodeStatus } from '../_shared/corels-trace'
import { mineAntecedents, nominalConditions, ruleText } from '../_shared/rule-conditions'
import { titanicRows, TITANIC_LEVELS, TITANIC_NAMES } from '../_shared/rule-figures'

const LENGTHS = [
  { value: 1, label: 'one condition (8 antecedents)' },
  { value: 2, label: 'up to two conditions (26 antecedents)' },
] as const
const ORDERS = [
  { value: 'breadth', label: 'breadth first' },
  { value: 'best', label: 'best first (smallest bound)' },
] as const

const PRUNED: NodeStatus[] = ['bound', 'lookahead', 'support', 'accurate-support', 'permutation', 'equivalent-points']
const REASON: Record<NodeStatus, string> = {
  queued: 'queued',
  expanded: 'evaluated and expanded',
  leaf: 'evaluated, no children survive',
  bound: 'pruned: lower bound ≥ best risk',
  lookahead: 'evaluated, not expanded: bound + λ ≥ best risk',
  support: 'pruned: captures < λ of the rows',
  'accurate-support': 'pruned: classifies < λ correctly',
  permutation: 'pruned: a permutation has a smaller bound',
  'equivalent-points': 'pruned: bound plus unavoidable errors ≥ best risk',
}

/** Leaf-order x positions of a tree given by parent links: leaves left to right, parents centred over children. */
function layout(nodes: readonly CorelsNode[]): number[] {
  const children: number[][] = nodes.map(() => [])
  for (const n of nodes) if (n.parent >= 0) children[n.parent].push(n.id)
  const x = new Array<number>(nodes.length).fill(0)
  let next = 0
  const visit = (id: number) => {
    const c = children[id]
    if (c.length === 0) {
      x[id] = next++
      return
    }
    for (const k of c) visit(k)
    x[id] = (x[c[0]] + x[c[c.length - 1]]) / 2
  }
  if (nodes.length > 0) visit(0)
  return x
}

/** Readouts in titled groups, drawn under the charts. */
function ReadoutGroups({ groups }: { groups: readonly { title: ReactNode; items: readonly ReadoutItem[] }[] }) {
  return (
    <div className="flex w-full flex-col gap-3">
      {groups.map((g, k) => (
        <div key={k} className="flex flex-col gap-1">
          <div className="text-xs text-muted-foreground">{g.title}</div>
          <Readouts items={g.items} />
        </div>
      ))}
    </div>
  )
}

/** A y range that only grows (aifn's `hold: 'union'`). */
function useHeldRange(fit: Range): Range {
  const [held, setHeld] = useState<Range>(fit)
  const next = unionRange([held, fit]) ?? fit
  if (next[0] !== held[0] || next[1] !== held[1]) setHeld(next)
  return next
}

type Order = 'breadth' | 'best'

/** CORELS's branch and bound on the Titanic data: the prefix tree as it is generated, pruned and evaluated. */
export function CorelsSearch() {
  const tokens = useTokens()
  const { values, set } = useParams({ lambda: 0.005, maxLength: 1 as 1 | 2, order: 'breadth' as Order })
  const { lambda, maxLength, order } = values

  const data = useMemo(() => titanicRows(), [])
  const ants = useMemo(
    () => mineAntecedents(data.rows, nominalConditions([4, 2, 2]), { minSupport: 0.01, maxLength }),
    [data, maxLength],
  )
  const result = useMemo(() => corels(ants, data.y, { lambda, order, maxNodes: 20000 }), [ants, data, lambda, order])
  const xs = useMemo(() => layout(result.nodes), [result])
  const text = (prefix: readonly number[]) =>
    prefix.length === 0
      ? '(empty list)'
      : prefix.map((j) => ruleText(ants[j].conditions, { names: TITANIC_NAMES, levels: TITANIC_LEVELS })).join(' → ')

  const settings = `${lambda}/${maxLength}/${order}`
  const steps = result.steps
  const playback = usePlayback(Math.max(1, steps.length), { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [settings, pause, seek])
  const at = Math.min(playback.frame, steps.length - 1)
  const s = steps[at]
  const t = at + 1 // search steps are numbered from 1

  const view = useMemo(() => {
    const statusAt = (n: CorelsNode): NodeStatus | null =>
      n.generated > t ? null : n.decided <= t ? n.status : 'queued'
    const groups: Record<'queued' | 'evaluated' | 'pruned', number[]> = { queued: [], evaluated: [], pruned: [] }
    const counts: Partial<Record<NodeStatus, number>> = {}
    const ex: number[] = []
    const ey: number[] = []
    for (const n of result.nodes) {
      const st = statusAt(n)
      if (!st) continue
      counts[st] = (counts[st] ?? 0) + 1
      if (st === 'queued') groups.queued.push(n.id)
      else if (PRUNED.includes(st) && st !== 'lookahead') groups.pruned.push(n.id)
      else groups.evaluated.push(n.id)
      if (n.parent >= 0) {
        ex.push(xs[n.parent], xs[n.id], Number.NaN)
        ey.push(n.prefix.length - 1, n.prefix.length, Number.NaN)
      }
    }
    return { groups, counts, edges: { x: ex, y: ey } }
  }, [result, xs, t])

  const bestPath = useMemo(() => {
    if (!s) return []
    const ids: number[] = []
    for (const n of result.nodes) {
      if (n.prefix.length <= s.best.length && n.prefix.every((j, k) => j === s.best[k])) ids.push(n.id)
    }
    return ids
  }, [result, s])

  const depth = Math.max(1, ...result.nodes.map((n) => n.prefix.length))
  const width = Math.max(1, ...xs)
  const upTo = useMemo(() => steps.slice(0, at + 1), [steps, at])
  const riskRange = useHeldRange(
    niceRange(
      padRange(
        extentOf(
          [...upTo.map((u) => u.bestObjective), ...upTo.map((u) => result.nodes[u.node].bound)].filter(Number.isFinite),
        ) ?? [0, 1],
        0.04,
      ),
    ),
  )
  const popped = s ? result.nodes[s.node] : undefined

  const buildTree = useCallback(
    (fig: Figure) => {
      const pts = (ids: number[]) => ({ x: ids.map((i) => xs[i]), y: ids.map((i) => result.nodes[i].prefix.length) })
      const sets: PointSet[] = [
        ...(view.groups.pruned.length > 0
          ? [{ name: 'pruned', ...pts(view.groups.pruned), colour: tokens.muted, size: 4 }]
          : []),
        ...(view.groups.evaluated.length > 0
          ? [{ name: 'evaluated', ...pts(view.groups.evaluated), colour: tokens.tab1 }]
          : []),
        ...(view.groups.queued.length > 0 ? [{ name: 'queued', ...pts(view.groups.queued), colour: tokens.tab0 }] : []),
        ...(bestPath.length > 0 ? [{ name: 'best list so far', ...pts(bestPath), colour: tokens.fg, size: 9 }] : []),
        ...(popped
          ? [
              {
                name: 'popped',
                x: [xs[popped.id]],
                y: [popped.prefix.length],
                colour: tokens.fg,
                size: 14,
                symbol: 'diamond',
              },
            ]
          : []),
      ]
      return cartesian(
        [
          ...(view.edges.x.length > 0
            ? [lines([{ name: 'tree', ...view.edges, colour: tokens.muted, width: 0.8 }])]
            : []),
          ...(sets.length > 0 ? [points(sets)] : []),
        ],
        {
          figure: fig,
          x: { label: 'prefixes, in tree order', limits: [-1, width + 1] },
          y: { label: 'rules in the prefix', limits: [-0.4, depth + 0.4], inverse: true, ticks: { interval: 1 } },
        },
      )
    },
    [view, bestPath, popped, xs, result, width, depth, tokens],
  )
  const buildRisk = useCallback(
    (fig: Figure) => {
      const ks = upTo.map((_, k) => k + 1)
      return cartesian(
        [
          lines([{ name: 'best risk so far', x: ks, y: upTo.map((u) => u.bestObjective), colour: tokens.fg }]),
          points([
            {
              name: 'bound of the popped prefix',
              x: ks,
              y: upTo.map((u) => result.nodes[u.node].bound),
              colour: tokens.tab2,
              size: 4,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'search step', limits: [1, Math.max(2, steps.length)] },
          y: { label: 'regularised risk', limits: riskRange },
        },
      )
    },
    [upTo, result, steps.length, riskRange, tokens],
  )

  if (!s || !popped) return null
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Branch and bound over rule lists"
      caption={`CORELS on the Titanic data: the root is the empty list, and each child appends one more antecedent to its parent's prefix. Each step pops one prefix from the queue (ink), computes its lower bound b (errors of the rows its rules capture, plus λ per rule) and, if b is below the best risk found so far, evaluates the list with that prefix and a default rule, then generates its children. Children that cannot belong to an optimal list are pruned at once (grey): too little support, too few correct rows, a permutation with a smaller bound, or a bound that already reaches the best risk once the unavoidable errors of identical passengers with different fates are added. Coloured points are evaluated or still queued; the ink path is the best list so far. Right: the best risk found and the bound of each popped prefix. When the queue empties the best list is certified optimal over all lists of these antecedents. Step through with the player; lower λ to see the tree grow.`}
      playback={playback}
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap gap-3">
            <NumberField
              label="penalty per rule λ"
              value={lambda}
              onChange={(v) => set({ lambda: v })}
              min={0.001}
              max={0.05}
              step={0.001}
              ladder={[0.002, 0.005, 0.01, 0.02]}
            />
            <Select label="antecedents" value={maxLength} options={LENGTHS} onChange={(v) => set({ maxLength: v })} />
            <Select label="queue order" value={order} options={ORDERS} onChange={(v) => set({ order: v })} />
          </div>
          <Player controller={playback} stamp={(k) => `step ${k + 1} of ${steps.length}`} />
        </div>
      }
    >
      <div className="flex w-full flex-col gap-3">
        <div className="grid gap-4 md:grid-cols-[64fr_36fr]">
          <ResponsiveChart className="min-w-0" aspect={460 / 280} build={buildTree} />
          <ResponsiveChart
            className="min-w-0"
            aspect={260 / 280}
            narrowAspect={1.4}
            narrowBelow={200}
            build={buildRisk}
          />
        </div>
        <ReadoutGroups
          groups={[
            {
              title: `step ${t}`,
              items: [
                { label: 'popped prefix', value: text(popped.prefix) },
                {
                  label: 'its bound b, its risk R',
                  value: `${formatNumber(popped.bound)}, ${Number.isFinite(popped.objective) && popped.decided <= t ? formatNumber(popped.objective) : '—'}`,
                },
                { label: 'outcome', value: REASON[popped.status] },
                { label: 'best list so far', value: `${text(s.best)} (risk ${formatNumber(s.bestObjective)})` },
                { label: 'queue', value: s.queue },
              ],
            },
            {
              title: 'prefixes so far',
              items: [
                ...Object.entries(view.counts).map(([k, v]) => ({ label: REASON[k as NodeStatus], value: v })),
                {
                  label: 'certified at the end',
                  value: result.certified ? `yes, after ${steps.length} steps` : 'no (node budget reached)',
                },
              ],
            },
          ]}
        />
      </div>
    </FigureFrame>
  )
}
