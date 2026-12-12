import { FigureFrame, Toggle, useParams } from 'omai-render/react'
import { link, variable } from '@/components/diagram/components'
import { Diagram } from '@/components/diagram/Diagram'
import type { DiagramSpec } from '@/components/diagram/types'
import { POSITIONS, at, chainEnds, labelNodes, potentialChain } from '../_shared/chain-graph'

function directedChain(): DiagramSpec {
  const xs = POSITIONS.map((p, i) => variable(`x${i}`, at(i), 1.8, `$x_{${p}}$`, { w: 1.05, h: 1.05, filled: true }))
  const ends = chainEnds(0, 'y0', 'y2', true)
  return {
    nodes: [...labelNodes(0), ...xs, ...ends.nodes],
    edges: [link('y0', 'y1'), link('y1', 'y2'), ...[0, 1, 2].map((i) => link(`y${i}`, `x${i}`)), ...ends.edges],
  }
}

const DIRECTED = directedChain()
const POTENTIALS = potentialChain()

/** The HMM as a directed graph, and the same chain in potential form with the observations absorbed. */
export function HmmGraph() {
  const { values, set } = useParams({ potentials: false as boolean })
  const g = values.potentials ? POTENTIALS : DIRECTED
  return (
    <FigureFrame
      width="fill"
      height="auto"
      exportFormats={[]}
      title="The HMM as a graph"
      controls={<Toggle label="potential form" value={values.potentials} onChange={(v) => set({ potentials: v })} />}
      caption={
        values.potentials
          ? 'Potential form: each square is a factor. The node potential below each state absorbs its emission, and the edge potential between two states is the transition matrix.'
          : 'Each hidden state depends on the one before it and emits one observation. Shaded nodes are observed.'
      }
    >
      <Diagram spec={{ ...g, unit: 48 }} ariaLabel="Hidden Markov model chain" />
    </FigureFrame>
  )
}
