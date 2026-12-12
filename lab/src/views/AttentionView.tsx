import { useCallback, useMemo, useState } from 'react'
import { entropy } from 'omai-engine/information'
import { item, toFlat } from 'omai-engine/tensor'
import { bars, cartesian, heatmap, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { Readouts, ResponsiveChart, useTokens, type ReadoutItem } from 'omai-render/react'
import { slot } from '@lab/kit/plot/data'
import type { AttentionPattern } from './attention-pattern'
import { formatValue } from './format'
import { choiceOption, registerView } from './registry'

export type AttentionPanelProps = {
  pattern: AttentionPattern
  /** The head to draw, or `all` for one heatmap per head (default `all` up to four heads, else 0). */
  head?: number | 'all'
  /** The query whose row is highlighted before any hover (default the last). */
  focus?: number
}

/** Unique axis labels: a repeated token gets its position as a suffix. */
function labelsOf(tokens: readonly string[]): string[] {
  const seen = new Map<string, number>()
  tokens.forEach((t) => seen.set(t, (seen.get(t) ?? 0) + 1))
  return tokens.map((t, i) => ((seen.get(t) ?? 0) > 1 ? `${t}·${i}` : t))
}

const f3 = (v: number) => formatValue(Number(v.toPrecision(3)))

/** Token labels at integer positions of a value axis. */
const tokenAxis = (labels: readonly string[]) => ({
  format: (v: number) => (Number.isInteger(v) ? (labels[v] ?? '') : ''),
  limits: [-0.5, labels.length - 0.5] as const,
  ticks: { interval: 1 },
})

/**
 * Attention as a matrix of tokens: queries down, keys across, one heatmap per head; hidden (masked) cells are empty
 * and crossed. Hover a query token in the strip to outline its row in every head and see that row's weights as bars
 * below, with its entropy (nats, omai-engine `entropy`) and the key it weighs most. Keys held in a cache are marked in
 * the strip.
 */
export function AttentionPanel({ pattern, head, focus }: AttentionPanelProps) {
  const t = useTokens()
  const { keys, weights, mask, cached = 0 } = pattern
  const queries = pattern.queries ?? keys
  const [H, Tq, Tk] = (weights.shape.length === 3 ? weights.shape : [1, ...weights.shape]) as [number, number, number]
  const shown = head === undefined ? (H <= 4 ? 'all' : 0) : head
  const heads = useMemo(
    () => (shown === 'all' ? Array.from({ length: H }, (_, h) => h) : [Math.min(shown, H - 1)]),
    [shown, H],
  )
  const [hover, setHover] = useState<number | null>(null)
  const row = Math.min(hover ?? focus ?? Tq - 1, Tq - 1)

  const qLabels = useMemo(() => labelsOf(queries), [queries])
  const kLabels = useMemo(() => labelsOf(keys), [keys])
  const qUp = useMemo(() => [...qLabels].reverse(), [qLabels])
  const kx = useMemo(() => Array.from({ length: Tk }, (_, j) => j), [Tk])
  const qy = useMemo(() => Array.from({ length: Tq }, (_, i) => i), [Tq])

  // Per head: rows bottom-up with query 0 at the top (heatmap row 0 is the bottom), hidden cells NaN.
  const grids = useMemo(() => {
    const w = toFlat(weights)
    const m = mask ? toFlat(mask) : null
    return Array.from({ length: H }, (_, h) =>
      Array.from({ length: Tq }, (_, i) =>
        Array.from({ length: Tk }, (_, j) =>
          m && m[i * Tk + j] === 0 ? Number.NaN : (w[(h * Tq + i) * Tk + j] ?? Number.NaN),
        ),
      ).reverse(),
    )
  }, [weights, mask, H, Tq, Tk])
  // Each hidden cell crossed by its two diagonals: segments of one line, separated by gaps.
  const crosses = useMemo(() => {
    const x: number[] = []
    const y: number[] = []
    if (!mask) return { x, y }
    const m = toFlat(mask)
    const r = 0.32
    for (let i = 0; i < Tq; i++)
      for (let j = 0; j < Tk; j++)
        if (m[i * Tk + j] === 0) {
          const c = Tq - 1 - i
          x.push(j - r, j + r, Number.NaN, j - r, j + r, Number.NaN)
          y.push(c - r, c + r, Number.NaN, c + r, c - r, Number.NaN)
        }
    return { x, y }
  }, [mask, Tq, Tk])
  const outline = useMemo(() => {
    const y = Tq - 1 - row
    return { x: [-0.5, Tk - 0.5, Tk - 0.5, -0.5, -0.5], y: [y - 0.5, y - 0.5, y + 0.5, y + 0.5, y - 0.5] }
  }, [row, Tq, Tk])
  const rowWeights = useMemo(
    () => heads.map((h) => (grids[h]?.[Tq - 1 - row] ?? []).map((v) => (Number.isFinite(v) ? v : 0))),
    [heads, grids, row, Tq],
  )
  const stats = rowWeights.map((r) => {
    const top = r.indexOf(Math.max(...r))
    return { entropy: item(entropy(r)), top }
  })

  const buildHead = useCallback(
    (h: number, last: boolean) => (fig: Figure) =>
      cartesian(
        [
          heatmap(grids[h] ?? [], { x: kx, y: qy, range: [0, 1], label: 'weight', colourBar: last }),
          ...(crosses.x.length
            ? [lines([{ name: 'hidden', x: crosses.x, y: crosses.y, colour: t.muted, width: 1 }])]
            : []),
          lines([{ name: 'hovered query', x: outline.x, y: outline.y, colour: t.fg, width: 2 }]),
        ],
        {
          figure: fig,
          ...(heads.length > 1 ? { title: `head ${h + 1}` } : {}),
          x: { label: 'key', ...tokenAxis(kLabels) },
          y: { label: 'query', ...tokenAxis(qUp) },
          aspect: 'equal',
          legend: false,
        },
      ),
    [grids, kx, qy, crosses, outline, heads.length, kLabels, qUp, t],
  )
  const builds = useMemo(
    () => heads.map((h, k) => ({ h, build: buildHead(h, k === heads.length - 1) })),
    [heads, buildHead],
  )
  const buildBars = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          bars(
            kLabels,
            heads.map((h, k) => ({
              name: heads.length > 1 ? `head ${h + 1}` : 'weight',
              values: rowWeights[k] ?? [],
              colour: slot(t, k),
            })),
          ),
        ],
        { figure: fig, x: { label: 'key' }, y: { label: `weights of “${queries[row]}”`, limits: [0, 1] } },
      ),
    [kLabels, heads, rowWeights, queries, row, t],
  )
  const cols = Math.min(heads.length, 4)
  const items: ReadoutItem[] = [
    { label: 'query', value: `“${queries[row]}” (position ${row})` },
    ...heads.map((h, k) => {
      const s = stats[k] ?? { entropy: Number.NaN, top: 0 }
      return {
        label: heads.length > 1 ? `head ${h + 1}` : 'row',
        value: `entropy ${f3(s.entropy)} nats, most on “${keys[s.top]}” (${f3(rowWeights[k]?.[s.top] ?? Number.NaN)})`,
      }
    }),
  ]

  return (
    <div className="flex w-full flex-col gap-2">
      <div className="flex flex-wrap items-center gap-1 text-sm" onMouseLeave={() => setHover(null)}>
        <span className="mr-1 text-xs text-muted-foreground">queries</span>
        {queries.map((tok, i) => (
          <button
            key={i}
            type="button"
            onMouseEnter={() => setHover(i)}
            onFocus={() => setHover(i)}
            className={`rounded border px-1.5 py-0.5 font-mono text-xs ${i === row ? 'border-foreground bg-muted' : 'border-border'} ${i < cached ? 'border-dashed text-muted-foreground' : ''}`}
          >
            {tok === ' ' ? '␣' : tok}
          </button>
        ))}
        {cached > 0 && <span className="ml-2 text-xs text-muted-foreground">dashed: from the cache</span>}
      </div>
      <div className="grid gap-2" style={{ gridTemplateColumns: `repeat(${cols}, minmax(0, 1fr))` }}>
        {builds.map(({ h, build }) => (
          <ResponsiveChart key={h} square build={build} />
        ))}
      </div>
      <ResponsiveChart aspect={720 / 140} narrowAspect={2.4} build={buildBars} />
      <Readouts items={items} />
    </div>
  )
}

const HEAD_OPTIONS = choiceOption(
  [
    { value: 'all', label: 'all heads' },
    { value: '0', label: 'head 1' },
    { value: '1', label: 'head 2' },
  ],
  'all',
  'heads',
)

registerView<AttentionPattern, { head: typeof HEAD_OPTIONS }>({
  key: 'attention/matrix',
  kind: 'attention',
  description:
    'Attention weights as a token-by-token heatmap per head, masked cells crossed out; hover a query token to outline its row and see its weights as bars.',
  title: () => 'Attention weights',
  options: { head: HEAD_OPTIONS },
  render: (p, { head }) => <AttentionPanel pattern={p} head={head === 'all' ? 'all' : Number(head)} />,
})
