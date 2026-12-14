import { FigureFrame } from 'omai-render/react'
import { Diagram } from '@/components/diagram/Diagram'
import type { DiagramSpec } from '@/components/diagram/types'

const spec: DiagramSpec = {
  nodes: [
    { id: 's', x: 0.8, y: 2.2, w: 1.6, h: 0.9, label: 'state $s$', tone: 'neutral' },
    { id: 'enc', x: 4, y: 2.2, w: 2.8, h: 1.1, label: 'shared encoder\n$\\phi(s)$', tone: 2 },
    { id: 'V', x: 8.6, y: 0.8, w: 3.2, h: 0.9, label: 'value stream $V(s)$', tone: 0 },
    { id: 'A', x: 8.6, y: 3.6, w: 3.2, h: 0.9, label: 'advantage stream $A(s, a)$', tone: 1 },
    {
      id: 'Q',
      x: 14,
      y: 2.2,
      w: 4.4,
      h: 1.3,
      label: "$Q(s, a) = V(s) + A(s, a)$\n$\\quad - \\frac{1}{\\abs{\\Acal}}\\sum_{a'} A(s, a')$",
      tone: 'neutral',
    },
  ],
  edges: [
    { from: 's', to: 'enc' },
    { from: 'enc', to: 'V', label: 'one output' },
    { from: 'enc', to: 'A', label: 'one output per action', labelSide: 'right' },
    { from: 'V', to: 'Q' },
    { from: 'A', to: 'Q' },
  ],
}

/** The dueling head: a shared encoder feeds a state-value stream and an advantage stream, recombined into Q. */
export function DuelingDiagram() {
  return (
    <FigureFrame
      width="fill"
      height="auto"
      exportFormats={[]}
      title="The dueling head"
      caption="A dueling network keeps DQN's encoder and replaces its last layer by two streams. The value stream outputs one number, $V(s)$; the advantage stream outputs one number per action. The head adds them and subtracts the mean advantage, so the advantages average to zero and $V(s)$ is the mean of $Q(s, \cdot)$. The loss and targets are DQN's; only the architecture changes."
    >
      <Diagram
        spec={spec}
        ariaLabel="Dueling network: state into a shared encoder, which feeds a value stream V(s) and an advantage stream A(s, a); the two are combined into Q(s, a) = V(s) + A(s, a) minus the mean advantage"
      />
    </FigureFrame>
  )
}
