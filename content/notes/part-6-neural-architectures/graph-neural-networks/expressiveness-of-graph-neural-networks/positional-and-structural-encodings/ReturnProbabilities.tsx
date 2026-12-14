import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'
import { randomWalkPositionalEncoding } from 'omai-engine/graph'
import { toArray } from 'omai-engine/tensor'
import { drawingRange, graphChart, graphLayers, slotColour } from '../_shared/graph-layers'
import { pairById, PAIRS } from '../_shared/graph-pairs'

const PAIR_OPTIONS = PAIRS.map((p) => ({ value: p.id, label: p.label }))

/** Return probabilities of a random walk as node encodings, on two graphs that 1-WL may tie. */
export function ReturnProbabilities() {
  const { values: state, set } = useParams({ pair: 'hexagon-triangles', steps: 6 })
  const t = useTokens()
  const pair = pairById(state.pair)
  const r = useMemo(() => {
    const enc = [pair.left.graph, pair.right.graph].map(
      (g) => toArray(randomWalkPositionalEncoding(g, state.steps)) as number[][],
    )
    // Nodes with equal encodings (to 1e-9) form one class, numbered over both graphs.
    const key = (row: number[]) => row.map((v) => v.toFixed(9)).join(',')
    const distinct = [...new Set(enc.flat().map(key))].sort()
    const ids = enc.map((rows) => rows.map((row) => distinct.indexOf(key(row))))
    // The first walk length at which the two graphs' multisets of encodings differ.
    let differ = -1
    for (let k = 0; k < state.steps && differ < 0; k++) {
      const sa = enc[0].map((row) => row[k].toFixed(9)).sort()
      const sb = enc[1].map((row) => row[k].toFixed(9)).sort()
      if (sa.length !== sb.length || sa.some((v, i) => v !== sb[i])) differ = k + 1
    }
    return { enc, ids, count: distinct.length, differ }
  }, [pair, state.steps])

  const range = useMemo(() => drawingRange([pair.left, pair.right]), [pair])
  const graphPanel = useCallback(
    (g: 0 | 1) => (fig: Figure) => {
      const d = g === 0 ? pair.left : pair.right
      const layers = graphLayers(d, t, {
        classes: r.ids[g],
        classNames: Array.from({ length: r.count }, (_, c) => `encoding ${c + 1}`),
        labels: r.ids[g].map((c) => String(c + 1)),
      })
      return graphChart(fig, layers, range, d.name)
    },
    [pair, r, t, range],
  )
  const curvePanel = useCallback(
    (g: 0 | 1) => (fig: Figure) => {
      const steps = Array.from({ length: state.steps }, (_, k) => k + 1)
      const curves = [...new Set(r.ids[g])]
        .sort((a, b) => a - b)
        .map((c) => {
          const v = r.ids[g].indexOf(c)
          const n = r.ids[g].filter((x) => x === c).length
          return {
            name: `encoding ${c + 1} (${n} node${n > 1 ? 's' : ''})`,
            x: steps,
            y: r.enc[g][v],
            colour: slotColour(t, c),
            markers: true,
          }
        })
      return cartesian([lines(curves)], {
        figure: fig,
        x: { label: 'walk length $k$', limits: [0.5, state.steps + 0.5], ticks: { interval: 1 } },
        y: { label: 'return probability', limits: [0, 1] },
      })
    },
    [r, state.steps, t],
  )
  const builds = useMemo(() => [graphPanel(0), graphPanel(1), curvePanel(0), curvePanel(1)], [graphPanel, curvePanel])
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Random-walk return probabilities as node encodings"
      controls={
        <>
          <Select label="pair of graphs" value={state.pair} options={PAIR_OPTIONS} onChange={(v) => set({ pair: v })} />
          <NumberField
            label="walk lengths $K$"
            value={state.steps}
            onChange={(v) => set({ steps: v })}
            min={1}
            max={16}
            step={1}
            integer
            ladder={[3, 6, 12, 16]}
          />
        </>
      }
      readouts={[
        { label: 'distinct encodings, both graphs', value: String(r.count) },
        {
          label: 'graphs first differ at walk length',
          value: r.differ > 0 ? String(r.differ) : `not within K = ${state.steps}`,
        },
      ]}
      caption={`${pair.note} Each node's encoding is the probability that a random walk started there is back after $k = 1, \\dots, K$ steps, the diagonal of $(D^{-1}A)^k$. Nodes with equal encodings share a colour and a number in both graphs, and each curve below shows one encoding. Odd walk lengths return only through odd cycles: the triangles show up at $k = 3$ and the five-membered rings of bicyclopentyl at $k = 5$. The two strongly regular graphs give every node the same curve.`}
    >
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={360 / 250} build={builds[0]} />
        <ResponsiveChart className="min-w-0" aspect={360 / 250} build={builds[1]} />
        <ResponsiveChart className="min-w-0" aspect={360 / 200} build={builds[2]} />
        <ResponsiveChart className="min-w-0" aspect={360 / 200} build={builds[3]} />
      </div>
    </FigureFrame>
  )
}
