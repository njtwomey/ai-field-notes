import { FigureFrame } from 'omai-render/react'
import { Diagram } from '@/components/diagram/Diagram'
import type { DiagramSpec } from '@/components/diagram/types'

const spec: DiagramSpec = {
  unit: 40,
  nodes: [
    {
      id: 'in',
      x: 0,
      y: 0,
      w: 3.8,
      h: 1.8,
      label: 'grid states\n$X^{t-1}, X^{t}$\n0.25° latitude-longitude',
      tone: 'neutral',
    },
    { id: 'enc', x: 5, y: 0, shape: 'encoder', dir: 'right', w: 2.8, h: 2, label: 'encoder\ngrid → mesh', tone: 0 },
    {
      id: 'proc',
      x: 9.6,
      y: 0,
      shape: 'stack',
      w: 3.8,
      h: 1.8,
      label: 'processor\n16 rounds of message\npassing on the multi-mesh',
      tone: 1,
    },
    { id: 'dec', x: 14.2, y: 0, shape: 'decoder', dir: 'right', w: 2.8, h: 2, label: 'decoder\nmesh → grid', tone: 0 },
    { id: 'delta', x: 18.4, y: 0, w: 2.6, h: 1.2, label: 'change\n$\\hat\\Delta^{t}$', tone: 'neutral' },
    { id: 'add', x: 21, y: 0, shape: 'op', label: '+' },
    { id: 'out', x: 21, y: 3, w: 3.2, h: 1.2, label: 'forecast $\\hat X^{t+1}$', tone: 2 },
  ],
  edges: [
    { from: 'in', to: 'enc' },
    { from: 'enc', to: 'proc' },
    { from: 'proc', to: 'dec' },
    { from: 'dec', to: 'delta' },
    { from: 'delta', to: 'add' },
    {
      from: 'in:n',
      to: 'add:n',
      via: [
        [0, -2.8],
        [21, -2.8],
      ],
      label: '$X^{t}$',
      dashed: true,
    },
    { from: 'add', to: 'out' },
    {
      from: 'out:w',
      to: 'in:s',
      via: [[0, 3]],
      label: 'next step: the forecast becomes an input',
      labelSide: 'right',
      dashed: true,
    },
  ],
  groups: [{ id: 'net', around: ['enc', 'proc', 'dec'], pad: 0.5, label: 'one network call (6 h)', dashed: true }],
}

/** GraphCast's encode-process-decode network and its autoregressive rollout. */
export function GraphCastDiagram() {
  return (
    <FigureFrame
      width="fill"
      height="auto"
      exportFormats={[]}
      title="Encode, process, decode, repeat"
      caption="GraphCast reads the atmosphere at two consecutive times on a 0.25° grid. The encoder passes messages along edges from grid points to the nodes of an icosahedral multi-mesh. The processor runs 16 rounds of message passing on the multi-mesh, whose edges come from six successive refinements of an icosahedron, so short edges carry local detail and long edges carry information across continents in one round. The decoder passes messages back to the grid and outputs the change of every variable over 6 hours, which is added to the latest state. A 10-day forecast takes 40 such steps, each step reading the previous output as its input."
    >
      <Diagram
        spec={spec}
        ariaLabel="Grid states at two times go through an encoder to the mesh, a processor of 16 message passing rounds on the multi-mesh, and a decoder back to the grid; the predicted change is added to the latest state to give the forecast, which is fed back as the next input"
      />
    </FigureFrame>
  )
}
