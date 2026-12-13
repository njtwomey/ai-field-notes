import { useCallback, useMemo } from 'react'
import palette from '@design/palette.json'
import { cartesian, heatmap } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { graph, normalisedAdjacency } from 'omai-engine/graph'
import { add, eye, matmul, toFlat, type Value } from 'omai-engine/tensor'

// Two 5-cliques (nodes 0–4 and 5–9) joined by one edge between nodes 4 and 5.
const N = 10
const EDGES: [number, number][] = []
for (const base of [0, 5]) for (let i = 0; i < 5; i++) for (let j = i + 1; j < 5; j++) EDGES.push([base + i, base + j])
EDGES.push([4, 5])
const GRAPH = graph(EDGES, { nodes: N })

// A fixed, arbitrary starting signal, one scalar feature per node.
const X0 = [1, -1, 0.5, 0.2, -0.8, 0.3, -0.5, 1, -0.2, 0.6]

type Operator = 'renormalised' | 'first-order'
const OPERATOR_OPTIONS: { value: Operator; label: string }[] = [
  { value: 'renormalised', label: 'renormalised $\\hat{A}$' },
  { value: 'first-order', label: 'first-order' },
]

/**
 * Renormalised: D̃^{-1/2} (A + I) D̃^{-1/2}, eigenvalues in (−1, 1].
 * First-order: I + D^{-1/2} A D^{-1/2}, eigenvalues in [0, 2].
 */
const OPERATORS: Record<Operator, Value> = {
  renormalised: normalisedAdjacency(GRAPH),
  'first-order': add(eye(N), normalisedAdjacency(GRAPH, { selfLoops: false })),
}
const NODES = Array.from({ length: N }, (_, i) => i)

/** Repeated graph-convolution propagation of one feature, without weights or nonlinearity. */
export function Propagation() {
  const { values: state, set } = useParams({ kind: 'renormalised' as Operator, steps: 12 })
  const t = useTokens()

  const rows = useMemo(() => {
    const out = [X0]
    for (let k = 1; k <= state.steps; k++) out.push(toFlat(matmul(OPERATORS[state.kind], out[k - 1])))
    return out
  }, [state.kind, state.steps])

  const last = rows[rows.length - 1]
  const maxAbs = Math.max(...last.map(Math.abs))
  const bound = Math.max(...rows.flat().map(Math.abs))
  const mean = (xs: number[]) => xs.reduce((s, v) => s + v, 0) / xs.length
  const gap = Math.abs(mean(last.slice(0, 5)) - mean(last.slice(5)))

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          heatmap(rows, {
            x: NODES,
            y: rows.map((_, k) => k),
            smooth: 'cells',
            ramp: [...palette.diverging.negative, palette.diverging.midpoint[t.mode], ...palette.diverging.positive],
            range: [-bound, bound],
            label: 'feature',
            cellText: (v, k, i) => `node ${i}, step ${k}: ${formatNumber(v)}`,
          }),
        ],
        {
          figure: fig,
          legend: false,
          x: { label: 'node', limits: [-0.5, N - 0.5], ticks: { interval: 1 } },
          y: { label: 'step k', limits: [-0.5, rows.length - 0.5] },
        },
      ),
    [rows, bound, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Repeated propagation on a graph"
      controls={
        <>
          <Select
            label="propagation matrix"
            value={state.kind}
            options={OPERATOR_OPTIONS}
            onChange={(v) => set({ kind: v })}
          />
          <NumberField
            label="steps"
            value={state.steps}
            onChange={(v) => set({ steps: v })}
            min={1}
            max={30}
            step={1}
            integer
          />
        </>
      }
      caption="Two 5-node cliques joined by one edge (nodes 4 and 5). Each row applies the propagation matrix once more to a scalar feature, starting from an arbitrary signal at step 0. With the renormalised matrix, one step makes each clique almost uniform, and further steps slowly pull the two cliques together: this is oversmoothing. The first-order matrix $I + D^{-1/2} A D^{-1/2}$ has an eigenvalue of 2, so the feature grows by a factor approaching 2 at every step."
      readouts={[
        { label: 'max |feature| at last step', value: formatNumber(maxAbs) },
        { label: 'gap between clique means', value: formatNumber(gap) },
      ]}
    >
      <ResponsiveChart aspect={720 / 360} narrowAspect={1.2} build={build} />
    </FigureFrame>
  )
}
