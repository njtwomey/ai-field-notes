import { useMemo, useState } from 'react'
import { attentionReach, maskDensity, type SparsePattern, sparseAttentionMask } from 'omai-engine/nn'
import { keyFromPath } from 'omai-engine/random'
import { toArray } from 'omai-engine/tensor'
import { cartesian, heatmap } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, Toggle, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'

const PANELS: { pattern: SparsePattern; title: string }[] = [
  { pattern: 'full', title: 'full attention' },
  { pattern: 'sliding', title: 'sliding window' },
  { pattern: 'dilated', title: 'dilated window' },
  { pattern: 'strided', title: 'strided (Sparse Transformer)' },
  { pattern: 'global', title: 'window + global tokens' },
  { pattern: 'bigbird', title: 'BigBird: window + global + random' },
]

/** A boolean tensor as rows of 0 and 1. */
const rowsOf = (v: unknown) =>
  (toArray(v as Parameters<typeof toArray>[0]) as unknown as boolean[][]).map((r) => r.map(Number))

/** The largest value seen so far (an axis that holds the union of the ranges it has shown). */
function useHeldMax(v: number): number {
  const [held, setHeld] = useState(v)
  if (v > held) setHeld(v)
  return Math.max(held, v)
}

/** Six attention patterns side by side, each with the inputs that a stack of L such layers lets every output read. */
export function MaskGrid() {
  const t = useTokens()
  const { values: state, set } = useParams({
    n: 32,
    w: 2,
    dilation: 2,
    stride: 6,
    g: 1,
    r: 2,
    layers: 1,
    causal: false as boolean,
  })
  const { n, w, dilation, stride, g, r, layers, causal } = state

  const panels = useMemo(
    () =>
      PANELS.map(({ pattern, title }) => {
        const maskTensor = sparseAttentionMask(n, pattern, {
          window: w,
          dilation,
          stride,
          globals: g,
          random: r,
          causal,
          key: keyFromPath(11),
        })
        const mask = rowsOf(maskTensor)
        const reach = rowsOf(attentionReach(maskTensor, layers))
        // Category 0: scored by one layer. Category 1: reached only through the stack. Empty: out of reach.
        const z = mask.map((row, i) => row.map((v, j) => (v ? 0 : reach[i][j] ? 1 : Number.NaN)))
        const reached = reach.reduce((a, row) => a + row.reduce((s, v) => s + v, 0), 0)
        const visible = causal ? (n * (n + 1)) / 2 : n * n
        return { title, z, keys: maskDensity(maskTensor).keysPerQuery, reach: reached / visible }
      }),
    [n, w, dilation, stride, g, r, layers, causal],
  )
  const pos = useMemo(() => Array.from({ length: n }, (_, i) => i), [n])
  const top = useHeldMax(n)
  const list = (f: (p: (typeof panels)[number]) => string) => panels.map(f).join(' · ')

  // Query 0 at the top on a plain axis: chart y = top − 1 − i, rows drawn bottom to top, ticks labelled back to i.
  const ys = useMemo(() => pos.map((k) => top - n + k), [pos, top, n])
  // Two categories in the palette's first two slots (evenly spaced ramp stops hit each colour exactly).
  const layersOf = useMemo(
    () =>
      panels.map((p) =>
        heatmap([...p.z].reverse(), {
          x: pos,
          y: ys,
          smooth: 'cells',
          ramp: [t.tab0, t.tab1],
          range: [0, 1],
          colourBar: false,
        }),
      ),
    [panels, pos, ys, t],
  )
  const builders = useMemo(
    () =>
      panels.map(
        (p, k) => (fig: Figure) =>
          cartesian([layersOf[k]], {
            figure: fig,
            title: p.title,
            legend: false,
            x: { label: 'key position $j$', limits: [-0.5, top - 0.5] },
            y: { label: 'query position $i$', limits: [-0.5, top - 0.5], format: (v) => formatNumber(top - 1 - v) },
          }),
      ),
    [panels, layersOf, top],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Sparse patterns and their reach"
      controls={
        <>
          <NumberField
            label="sequence length $n$"
            value={n}
            onChange={(v) => set({ n: v })}
            min={8}
            max={64}
            step={4}
            integer
            ladder={[16, 32, 48, 64]}
          />
          <NumberField label="half-width $w$" value={w} onChange={(v) => set({ w: v })} min={1} max={8} integer />
          <NumberField
            label="dilation $\delta$"
            value={dilation}
            onChange={(v) => set({ dilation: v })}
            min={2}
            max={4}
            integer
          />
          <NumberField
            label="stride $l$"
            value={stride}
            onChange={(v) => set({ stride: v })}
            min={2}
            max={16}
            integer
          />
          <NumberField label="global tokens $g$" value={g} onChange={(v) => set({ g: v })} min={0} max={4} integer />
          <NumberField label="random keys $r$" value={r} onChange={(v) => set({ r: v })} min={0} max={4} integer />
          <NumberField
            label="layers $L$"
            value={layers}
            onChange={(v) => set({ layers: v })}
            min={1}
            max={8}
            integer
            ladder={[1, 2, 3, 4]}
          />
          <Toggle label="causal" value={causal} onChange={(v) => set({ causal: v })} />
        </>
      }
      caption="Each panel is the mask of one pattern: row $i$ is a query, column $j$ a key. Blue cells are the scores one layer computes; with $L > 1$, orange cells are inputs that output $i$ can still read through $L$ stacked layers of the same pattern (with the residual path), and empty cells are out of reach. A sliding window of half-width $w$ reaches $Lw$ positions to each side. Dilation $\delta$ spreads the same number of keys $\delta$ times as far but leaves gaps that only later layers fill. The strided pattern (the previous $l$ keys and every $l$-th key) connects every pair in two layers. One global token (the first position) gives every pair a path in two layers. BigBird's random keys add long jumps on top of the window and global tokens. Set the half-width, dilation, stride, number of global tokens and random keys, and the number of layers."
      readouts={[
        { label: 'keys per query', value: list((p) => formatNumber(p.keys)) },
        {
          label: `pairs within reach after ${layers} layer${layers > 1 ? 's' : ''}`,
          value: list((p) => `${formatNumber(100 * p.reach)}%`),
        },
        { label: 'order', value: 'full · sliding · dilated · strided · global · BigBird' },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        {builders.map((build, k) => (
          <ResponsiveChart key={PANELS[k].pattern} className="min-w-0" aspect={1.15} narrowAspect={1.3} build={build} />
        ))}
      </div>
    </FigureFrame>
  )
}
