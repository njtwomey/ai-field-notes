/**
 * Attention weights drawn for the part-6 figures: one matrix per head (queries down, keys across, the first token at
 * the top), cells a mask hides crossed, a strip of the query tokens (hover or click one to focus it), and the focused
 * query's weights over the keys, one bar series per head. Plain arrays in, so any computation can feed it.
 */
import { useCallback } from 'react'
import { bars, cartesian, matrix } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { ResponsiveChart, useTokens, type ReadoutItem } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { slot } from '@lab/kit/plot/data'

export interface AttentionViewProps {
  /** The tokens of the sequence (queries and keys). */
  readonly tokens: readonly string[]
  /** The weights `[heads][queries][keys]`, each row summing to one over the keys it may see. */
  readonly weights: readonly (readonly (readonly number[])[])[]
  /** Where attention is allowed `[queries][keys]` (true: attend); cells where it is not are crossed. */
  readonly allowed?: readonly (readonly boolean[])[] | null
  /** The focused query. */
  readonly focus: number
  readonly onFocus: (query: number) => void
  /** Tokens from this position on are drawn muted in the strip (a generated continuation, say). */
  readonly mutedFrom?: number
}

/** Unique axis labels for tokens: the position, then the token. */
export const tokenLabels = (tokens: readonly string[]) => tokens.map((w, i) => `${i} ${w}`)

/** The entropy (nats) of a row of weights. */
const entropyOf = (row: readonly number[]) => -row.reduce((a, w) => a + (w > 0 ? w * Math.log(w) : 0), 0)

/** Readouts for the focused query: its token, and per head the entropy of its row and the key it attends to most. */
export function attentionReadouts(
  tokens: readonly string[],
  weights: readonly (readonly (readonly number[])[])[],
  focus: number,
): ReadoutItem[] {
  return [
    { label: 'query', value: `${focus} “${tokens[focus] ?? ''}”` },
    ...weights.flatMap((head, h) => {
      const row = head[focus] ?? []
      const top = row.indexOf(Math.max(...row))
      return [
        { label: `head ${h + 1} entropy`, value: formatNumber(entropyOf(row)) },
        {
          label: `head ${h + 1} top key`,
          value: top >= 0 ? `${top} “${tokens[top] ?? ''}” (${formatNumber(row[top] ?? 0)})` : '—',
        },
      ]
    }),
  ]
}

/** One head's weights as a matrix, the focused query's label coloured. */
function HeadMatrix({
  head,
  weights,
  labels,
  allowed,
  focus,
  colourBar,
}: {
  head: number
  weights: readonly (readonly number[])[]
  labels: readonly string[]
  allowed: readonly (readonly boolean[])[] | null
  focus: number
  colourBar: boolean
}) {
  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          matrix(
            weights.map((r) => [...r]),
            {
              rowLabels: labels,
              colLabels: labels,
              range: [0, 1],
              ramp: 'blues',
              annotate: labels.length <= 6,
              format: (v) => v.toFixed(2),
              ...(allowed
                ? { marks: (_v: number, r: number, c: number) => (allowed[r]?.[c] === false ? '×' : undefined) }
                : {}),
              rowColours: labels.map((_, i) => (i === focus ? slot(t, 1) : undefined)),
              colourBar,
              label: 'weight',
            },
          ),
        ],
        { figure: fig, title: `head ${head + 1}`, x: { label: 'key', ticks: { rotate: 45 } }, y: { label: 'query' } },
      ),
    [weights, labels, allowed, focus, colourBar, head, t],
  )
  return <ResponsiveChart aspect={1.05} build={build} />
}

export function AttentionView({ tokens, weights, allowed, focus, onFocus, mutedFrom }: AttentionViewProps) {
  const t = useTokens()
  const labels = tokenLabels(tokens)
  const heads = weights.length
  const buildRow = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          bars(
            labels,
            weights.map((head, h) => ({
              name: `head ${h + 1}`,
              values: [...(head[focus] ?? [])],
              colour: slot(t, h),
            })),
          ),
        ],
        {
          figure: fig,
          title: `weights of query ${labels[focus] ?? ''}`,
          x: { label: 'key', ticks: { rotate: 45 } },
          y: { label: 'weight', limits: [0, 1] },
          legend: heads > 1,
        },
      ),
    [weights, labels, focus, heads, t],
  )
  return (
    <div className="flex flex-col gap-2">
      <div className="flex flex-wrap items-center gap-1 text-xs" aria-label="query tokens">
        <span className="mr-1 text-muted-foreground">query</span>
        {tokens.map((w, i) => (
          <button
            key={i}
            type="button"
            aria-label={`query ${i} ${w}`}
            aria-pressed={i === focus}
            onMouseEnter={() => onFocus(i)}
            onFocus={() => onFocus(i)}
            onClick={() => onFocus(i)}
            className={`rounded border px-1.5 py-0.5 font-mono ${
              i === focus ? 'border-foreground bg-muted' : 'border-border'
            } ${mutedFrom !== undefined && i >= mutedFrom ? 'text-muted-foreground' : ''}`}
          >
            {w}
          </button>
        ))}
      </div>
      <div
        className={`grid grid-cols-1 gap-2 ${heads > 1 ? 'md:grid-cols-2' : ''} ${heads > 2 ? 'xl:grid-cols-4' : ''}`}
      >
        {weights.map((head, h) => (
          <HeadMatrix
            key={h}
            head={h}
            weights={head}
            labels={labels}
            allowed={allowed ?? null}
            focus={focus}
            colourBar={h === heads - 1}
          />
        ))}
      </div>
      <ResponsiveChart aspect={720 / 220} narrowAspect={1.4} build={buildRow} />
    </div>
  )
}
