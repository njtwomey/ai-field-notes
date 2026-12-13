import { useCallback, useMemo } from 'react'
import palette from '@design/palette.json'
import { lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, Toggle, useParams, useTokens, Select } from 'omai-render/react'
import { interpolateColours } from 'omai-render/theme'
import { normalisedLaplacian } from 'omai-engine/graph'
import { eigh } from 'omai-engine/numerics/linalg'
import { toArray, toFlat } from 'omai-engine/tensor'
import { drawingRange, graphChart } from '../_shared/graph-layers'
import { hexagon, path4, type Drawn } from '../_shared/graph-pairs'

type GraphKey = 'path' | 'hexagon'
const GRAPH_OPTIONS: { value: GraphKey; label: string }[] = [
  { value: 'path', label: 'path on 4 nodes' },
  { value: 'hexagon', label: '6-cycle' },
]
const SPACE_OPTIONS: { value: number; label: string }[] = [
  { value: 0, label: '$\\lambda = 1/2$' },
  { value: 1, label: '$\\lambda = 3/2$' },
  { value: 2, label: '$\\lambda = 2$' },
]
const GRAPHS: Record<'path' | 'hexagon', Drawn> = { path: path4, hexagon }
const fmt = (v: number) => (Math.abs(v) < 5e-4 ? '0' : v.toFixed(3))

/** Eigenspaces of the normalised Laplacian (without the zero eigenvalue): eigenvalue, basis vectors. */
function eigenspaces(d: Drawn) {
  const { eigenvalues, eigenvectors } = eigh(normalisedLaplacian(d.graph))
  // Ascending eigenvalues, eigenvectors as columns; the first (λ = 0) is skipped, as a Laplacian encoding does.
  const cols = toArray(eigenvectors) as number[][]
  const spaces: { value: number; basis: number[][] }[] = []
  toFlat(eigenvalues).forEach((value, j) => {
    if (j === 0) return
    const column = cols.map((row) => row[j])
    const last = spaces[spaces.length - 1]
    if (last && Math.abs(last.value - value) < 1e-8) last.basis.push(column)
    else spaces.push({ value, basis: [column] })
  })
  return spaces
}

/** A Laplacian eigenvector as a positional encoding: its sign, and for a repeated eigenvalue its basis, are arbitrary. */
export function EigenvectorSigns() {
  const { values: state, set } = useParams({ graph: 'path' as GraphKey, space: 0, flip: false as boolean, angle: 0 })
  const t = useTokens()
  const d = GRAPHS[state.graph]
  const spaces = useMemo(() => eigenspaces(d), [d])
  const space = spaces[Math.min(state.space, spaces.length - 1)]
  const theta = (state.angle * Math.PI) / 180
  const sign = state.flip ? -1 : 1
  const n = d.graph.n
  const vector = Array.from({ length: n }, (_, i) =>
    space.basis.length === 1
      ? sign * space.basis[0][i]
      : sign * (Math.cos(theta) * space.basis[0][i] + Math.sin(theta) * space.basis[1][i]),
  )
  const projector = Array.from({ length: n }, (_, i) => space.basis.reduce((s, u) => s + u[i] * u[i], 0))
  const key = vector.join(',')
  const build = useCallback(
    (fig: Figure) => {
      const v = key.split(',').map(Number)
      // The diverging ramp of the site palette, -0.75 at the blue end and 0.75 at the red end.
      const ramp = [...palette.diverging.negative, palette.diverging.midpoint[t.mode], ...palette.diverging.positive]
      const colourOf = (x: number) => interpolateColours(ramp, Math.max(0, Math.min(1, (x + 0.75) / 1.5)))
      const edges = lines([
        {
          name: 'edges',
          x: d.edges.flatMap(([a, b]) => [d.pos[a][0], d.pos[b][0], NaN]),
          y: d.edges.flatMap(([a, b]) => [d.pos[a][1], d.pos[b][1], NaN]),
          colour: t.fgSecondary,
          width: 1.5,
        },
      ])
      const nodes = points(
        d.pos.map((p, i) => ({
          name: 'nodes',
          x: [p[0]],
          y: [p[1]],
          colour: colourOf(v[i]),
          labels: [fmt(v[i])],
          labelColour: t.fg,
          size: 18,
        })),
      )
      return graphChart(fig, [edges, nodes], drawingRange([d], 0.6))
    },
    [d, key, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Laplacian eigenvectors are defined up to sign and basis"
      controls={
        <>
          <Select label="graph" value={state.graph} options={GRAPH_OPTIONS} onChange={(v) => set({ graph: v })} />
          <Select label="eigenvalue" value={state.space} options={SPACE_OPTIONS} onChange={(v) => set({ space: v })} />
          <Toggle label="flip the sign" value={state.flip} onChange={(v) => set({ flip: v })} />
          <NumberField
            label="rotation in a repeated eigenspace (degrees)"
            value={state.angle}
            onChange={(v) => set({ angle: v })}
            min={0}
            max={180}
            step={5}
          />
        </>
      }
      readouts={[
        { label: 'eigenvalue', value: space.value.toFixed(3) },
        { label: 'multiplicity', value: String(space.basis.length) },
        { label: 'encoding, node by node', value: vector.map(fmt).join(', ') },
        { label: '|encoding| (sign-invariant)', value: vector.map((v) => fmt(Math.abs(v))).join(', ') },
        { label: '$\\sum$ over the eigenspace of $u_i^2$ (basis-invariant)', value: projector.map(fmt).join(', ') },
      ]}
      caption="Nodes are coloured and labelled by one eigenvector of the normalised Laplacian $I - D^{-1/2} A D^{-1/2}$, the positional encoding a node would receive. Flipping the sign gives an equally valid eigenvector, so the encoding of a node is not determined by the graph. On the 6-cycle every non-zero eigenvalue except the largest is repeated: rotating within the two-dimensional eigenspace gives a different valid encoding at every angle. The absolute value is unchanged by a flip but not by a rotation; the diagonal of the projector onto the eigenspace is unchanged by both."
    >
      <ResponsiveChart aspect={720 / 280} build={build} />
    </FigureFrame>
  )
}
