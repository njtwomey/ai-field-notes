import { useCallback, useMemo, useState } from 'react'
import palette from '@design/palette.json'
import { type SparsePattern, sparseAttentionMask } from 'omai-engine/nn'
import { keyFromPath } from 'omai-engine/random'
import { toArray } from 'omai-engine/tensor'
import { cartesian, heatmap } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, Toggle, useParams, Select } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'

export type Pattern = 'full' | 'sliding' | 'dilated' | 'strided' | 'longformer' | 'bigbird'

const PATTERNS: { value: Pattern; label: string }[] = [
  { value: 'full', label: 'full' },
  { value: 'sliding', label: 'sliding' },
  { value: 'dilated', label: 'dilated' },
  { value: 'strided', label: 'strided' },
  { value: 'longformer', label: 'local + global' },
  { value: 'bigbird', label: 'BigBird' },
]

const GROWTH: Record<Pattern, string> = {
  full: 'n²',
  sliding: 'n·w',
  dilated: 'n·w',
  strided: 'n·√n',
  longformer: 'n·(w + g)',
  bigbird: 'n·(w + g + r)',
}

/** The engine's name for each pattern: the local window plus global tokens is its `global` pattern. */
const ENGINE_PATTERN: Record<Pattern, SparsePattern> = {
  full: 'full',
  sliding: 'sliding',
  dilated: 'dilated',
  strided: 'strided',
  longformer: 'global',
  bigbird: 'bigbird',
}

/** Patterns with a local window of half-width w. */
const WINDOWED: Pattern[] = ['sliding', 'dilated', 'longformer', 'bigbird']

/** The largest value seen so far (an axis that holds the union of the ranges it has shown). */
function useHeldMax(v: number): number {
  const [held, setHeld] = useState(v)
  if (v > held) setHeld(v)
  return Math.max(held, v)
}

/** Sparse attention patterns as query-by-key masks, with the fraction of the full n × n score matrix each one keeps. */
export function AttentionPatterns({ initial = 'sliding' }: { initial?: Pattern }) {
  const { values: state, set } = useParams({
    pattern: initial as Pattern,
    causal: false as boolean,
    n: 64,
    w: 4,
    dilation: 2,
    stride: 8,
    g: 2,
    r: 2,
  })
  const { pattern, n, w, dilation, stride, g, r, causal } = state

  // Binary mask: row i is query position i, column j is key position j, 1 where query i attends to key j. BigBird's
  // random keys come from a fixed key, so the pattern is stable.
  const z = useMemo(
    () =>
      (
        toArray(
          sparseAttentionMask(n, ENGINE_PATTERN[pattern], {
            window: w,
            dilation,
            stride,
            globals: g,
            random: r,
            causal,
            key: keyFromPath(11),
          }),
        ) as boolean[][]
      ).map((row) => row.map(Number)),
    [pattern, n, w, dilation, stride, g, r, causal],
  )
  const pos = useMemo(() => Array.from({ length: n }, (_, i) => i), [n])
  const pairs = z.reduce((a, row) => a + row.reduce((s, v) => s + v, 0), 0)
  const top = useHeldMax(n)

  const surface = useMemo(
    () => heatmap(z, { x: pos, y: pos, smooth: 'cells', ramp: palette.sequential, range: [0, 1], label: 'computed' }),
    [z, pos],
  )
  const build = useCallback(
    (fig: Figure) =>
      cartesian([surface], {
        figure: fig,
        x: { label: 'key position $j$', limits: [-0.5, top - 0.5] },
        y: { label: 'query position $i$', limits: [-0.5, top - 0.5] },
      }),
    [surface, top],
  )
  const windowed = WINDOWED.includes(pattern)
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Attention patterns"
      controls={
        <>
          <Select label="pattern" value={pattern} options={PATTERNS} onChange={(v) => set({ pattern: v })} />
          <Toggle label="causal" value={causal} onChange={(v) => set({ causal: v })} />
          <NumberField
            label="sequence length $n$"
            value={n}
            onChange={(v) => set({ n: v })}
            min={16}
            max={128}
            step={8}
            integer
            ladder={[16, 32, 64, 128]}
          />
          {windowed && (
            <NumberField label="half-width $w$" value={w} onChange={(v) => set({ w: v })} min={1} max={16} integer />
          )}
          {pattern === 'dilated' && (
            <NumberField
              label="dilation"
              value={dilation}
              onChange={(v) => set({ dilation: v })}
              min={2}
              max={4}
              integer
            />
          )}
          {pattern === 'strided' && (
            <NumberField label="stride" value={stride} onChange={(v) => set({ stride: v })} min={2} max={16} integer />
          )}
          {(pattern === 'longformer' || pattern === 'bigbird') && (
            <NumberField label="global tokens $g$" value={g} onChange={(v) => set({ g: v })} min={0} max={8} integer />
          )}
          {pattern === 'bigbird' && (
            <NumberField label="random keys $r$" value={r} onChange={(v) => set({ r: v })} min={0} max={6} integer />
          )}
        </>
      }
      caption="Each row is one query position and each column one key position; a filled cell is a score that is computed. The fraction of cells filled is the fraction of the $n \times n$ score matrix, and of the score and weighted-sum arithmetic, that the pattern keeps. Sliding windows keep a band of half-width $w$. Dilated windows skip keys. Strided attention (Sparse Transformer) adds every stride-th key. Global tokens fill whole rows and columns. BigBird adds $r$ random keys per query. The causal switch removes every key after its query."
      readouts={[
        { label: 'scores computed', value: `${pairs} of ${n * n}` },
        { label: 'FLOPs and memory vs full', value: `${formatNumber((100 * pairs) / (n * n))}%` },
        { label: 'keys per query', value: formatNumber(pairs / n) },
        { label: 'grows as', value: GROWTH[pattern] },
      ]}
    >
      <ResponsiveChart aspect={720 / 400} narrowAspect={1.1} build={build} />
    </FigureFrame>
  )
}
