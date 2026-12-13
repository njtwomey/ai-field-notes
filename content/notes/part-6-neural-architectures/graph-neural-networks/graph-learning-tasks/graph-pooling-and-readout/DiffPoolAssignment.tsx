import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, Player, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { bareChart, cellEdges, columnAxis, matrixAxis, matrixLayer, SEQUENTIAL } from '../../_shared/graph-drawing'
import { drawingRange, graphLayers, useRunPlayback, useSlicedRun, type Drawing } from '../_shared/figure-helpers'
import { diffPoolRun, EDGES, EVERY, N, type Checkpoint, type Setup } from './diffpool-run'

/** Panels 250 px high at a third of the page width. */
const ASPECT = 229 / 250

/** The three triangles placed around a ring, each node 3t + 2 facing the next triangle and 3t facing the previous. */
const DRAWING: Drawing = (() => {
  const centre = (t: number): [number, number] => {
    const a = Math.PI / 2 - (2 * Math.PI * t) / 3
    return [1.7 * Math.cos(a), 1.7 * Math.sin(a)]
  }
  const toward = (from: [number, number], to: [number, number], r: number): [number, number] => {
    const dx = to[0] - from[0]
    const dy = to[1] - from[1]
    const len = Math.hypot(dx, dy)
    return [from[0] + (r * dx) / len, from[1] + (r * dy) / len]
  }
  const pos: [number, number][] = []
  for (let t = 0; t < 3; t++) {
    const c = centre(t)
    pos.push(toward(c, centre((t + 2) % 3), 0.6)) // node 3t, facing the previous triangle
    pos.push(toward(c, [2 * c[0], 2 * c[1]], 0.6)) // node 3t + 1, outward
    pos.push(toward(c, centre((t + 1) % 3), 0.6)) // node 3t + 2, facing the next triangle
  }
  return { pos, edges: EDGES }
})()

const RANGE = drawingRange([DRAWING], 0.45)
const argmax = (r: readonly number[]) => r.indexOf(Math.max(...r))

/** DiffPool's soft assignment learned from its auxiliary losses alone, on a ring of three triangles. */
export function DiffPoolAssignment() {
  const { values: state, set } = useParams({ clusters: 3, steps: 300, rate: 0.05, entropyWeight: 0.1, seed: 1 })
  const { clusters, steps, rate, entropyWeight, seed } = state
  const t = useTokens()
  const setup = useMemo<Setup>(
    () => ({ clusters, steps, rate, entropyWeight, seed }),
    [clusters, steps, rate, entropyWeight, seed],
  )
  const run = useSlicedRun(setup, diffPoolRun)
  const cps: Checkpoint[] = run.checkpoints
  const pb = useRunPlayback(setup, cps.length)
  const at = Math.min(pb.frame, Math.max(0, cps.length - 1))
  const cp = cps[at]
  const ids = useMemo(() => Array.from({ length: clusters }, (_, j) => j), [clusters])

  const buildGraph = useCallback(
    (fig: Figure) =>
      bareChart(
        fig,
        graphLayers(DRAWING, t, {
          classes: cp ? cp.s.map(argmax) : undefined,
          classNames: ids.map((j) => `cluster ${j}`),
          labels: DRAWING.pos.map((_, v) => String(v)),
        }),
        RANGE,
        { title: 'most probable cluster' },
      ),
    [cp, ids, t],
  )
  const buildAssignment = useCallback(
    (fig: Figure) =>
      cartesian(
        cp
          ? [
              matrixLayer(cp.s, {
                ramp: SEQUENTIAL,
                range: [0, 1],
                label: '$S_{vj}$',
                cellText: (v, i, j) => `node ${i}, cluster ${j}: ${formatNumber(v)}`,
              }),
              lines([{ name: 'cells', ...cellEdges(N, clusters), colour: t.muted, width: 0.5 }]),
            ]
          : [],
        {
          figure: fig,
          title: 'assignment $S$',
          legend: false,
          x: columnAxis(clusters, 'cluster'),
          y: matrixAxis(N, 'node'),
        },
      ),
    [cp, clusters, t],
  )
  const buildCoarse = useCallback(
    (fig: Figure) =>
      cartesian(
        cp
          ? [
              matrixLayer(cp.coarse, {
                ramp: SEQUENTIAL,
                range: [0, 6],
                label: "$A'_{jk}$",
                cellText: (v, j, k) => `clusters ${j}, ${k}: ${formatNumber(v)}`,
              }),
              lines([{ name: 'cells', ...cellEdges(clusters, clusters), colour: t.muted, width: 0.5 }]),
            ]
          : [],
        {
          figure: fig,
          title: 'coarsened adjacency $S^\\top A S$',
          legend: false,
          x: columnAxis(clusters, 'cluster'),
          y: matrixAxis(clusters, 'cluster'),
        },
      ),
    [cp, clusters, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="DiffPool learns a soft clustering"
      playback={pb}
      controls={
        <>
          <NumberField
            label="clusters $c$"
            value={clusters}
            onChange={(v) => set({ clusters: v })}
            min={2}
            max={4}
            step={1}
            integer
          />
          <NumberField
            label="Adam steps"
            value={steps}
            onChange={(v) => set({ steps: v })}
            min={10}
            max={3000}
            step={1}
            integer
            ladder={[100, 300, 1000]}
          />
          <NumberField
            label="learning rate"
            value={rate}
            onChange={(v) => set({ rate: v })}
            min={0.0001}
            max={1}
            ladder={[0.01, 0.05, 0.2]}
          />
          <NumberField
            label="entropy weight $\lambda$"
            value={entropyWeight}
            onChange={(v) => set({ entropyWeight: v })}
            min={0}
            max={10}
            ladder={[0, 0.1, 1]}
          />
          <NumberField
            label="seed"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={999}
            step={1}
            integer
          />
          <div className="w-full">
            <Player controller={pb} stamp={(a) => `step ${cps[a]?.step ?? 0}`} />
          </div>
        </>
      }
      caption={`A ring of three triangles (nodes 0–8, bridges 2–3, 5–6 and 8–0). One graph convolution maps each node's one-hot identity to $c$ assignment logits; a row softmax gives the soft assignment $S$ (middle, one row per node). Adam minimises DiffPool's link loss $\\|A - SS^\\top\\|_F^2 / n^2$, which rewards putting linked nodes in the same cluster, plus $\\lambda$ times the mean entropy of the rows of $S$, which rewards confident assignments; there is no task loss. Left: each node coloured by its most probable cluster. Right: the coarsened adjacency $S^\\top A S$, whose diagonal holds twice the edge weight inside each cluster and whose off-diagonal entries hold the weight between clusters. With $c = 3$ each triangle becomes a cluster and the bridge nodes keep part of their weight on the neighbouring cluster. With $c = 4$ the extra cluster stays empty or splits a triangle; with $c = 2$ one triangle is shared. Step through the checkpoints, one every ${EVERY} steps, with the player.`}
      readouts={[
        { label: 'step', value: cp ? `${cp.step}${run.done ? '' : ', training…'}` : '…' },
        { label: 'link loss', value: cp ? formatNumber(cp.linkLoss) : '…' },
        { label: 'mean row entropy (nats)', value: cp ? formatNumber(cp.entropy) : '…' },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
        <ResponsiveChart className="min-w-0" aspect={ASPECT} narrowAspect={352 / 250} build={buildGraph} />
        <ResponsiveChart className="min-w-0" aspect={ASPECT} narrowAspect={352 / 250} build={buildAssignment} />
        <ResponsiveChart className="min-w-0" aspect={ASPECT} narrowAspect={352 / 250} build={buildCoarse} />
      </div>
    </FigureFrame>
  )
}
