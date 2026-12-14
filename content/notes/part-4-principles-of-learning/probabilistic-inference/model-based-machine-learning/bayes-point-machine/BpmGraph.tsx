import { Diagram } from '@/components/diagram/Diagram'
import { factor, link, variable } from '@/components/diagram/components'
import { FigureFrame } from 'omai-render/react'
import type { DiagramSpec } from '@/components/diagram/types'

const line = (a: string, b: string, label?: string) =>
  link(a, b, false, label ? { label, labelSide: 'left', labelRotate: false } : {})

const SPEC: DiagramSpec = {
  unit: 44,
  nodes: [
    factor('prior', 0, 0, '$\\Gauss(\\zeros, \\Imat)$', 'w'),
    variable('w', 0, 1.5, '$\\wvec$'),
    factor('ip', 2.5, 1.5, '$\\times$', 'n'),
    variable('x', 2.5, 3, '$\\xvec_n$', { filled: true }),
    variable('a', 4.2, 1.5, '$a_n$'),
    factor('lik', 6, 1.5, '$\\Phi(y_n a_n / \\beta)$', 's'),
    variable('y', 7.7, 1.5, '$y_n$', { filled: true }),
  ],
  edges: [
    line('prior', 'w'),
    line('w', 'ip', '$\\tilde t_n(\\wvec)$'),
    line('x', 'ip'),
    line('ip', 'a'),
    line('a', 'lik', 'site in $a_n$'),
    line('lik', 'y'),
  ],
  groups: [
    {
      id: 'N',
      label: 'points $n$',
      tone: 'ink',
      around: ['ip', 'x', 'a', 'lik', 'y'],
      pad: 0.5,
      labelAt: 'bottom-right',
    },
  ],
}

/** The Bayes point machine as a factor graph, with the EP site of each point on its edge into the weights. */
export function BpmGraph() {
  return (
    <FigureFrame
      width="fill"
      height="auto"
      exportFormats={[]}
      title="Factor graph of the Bayes point machine"
      caption="One weight vector $\wvec$ with a $\Gauss(0, \Imat)$ prior is shared by every point. Point $n$ forms the activation $a_n = \wvec^\top \xvec_n$ and its label $y_n$ has probability $\Phi(y_n a_n / \beta)$. Inputs and labels are observed. EP replaces each probit factor by a Gaussian site in $a_n$, which reaches $\wvec$ as the message $\tilde t_n(\wvec)$."
    >
      <Diagram
        spec={SPEC}
        ariaLabel="Factor graph: weight prior, inner product with each observed input, probit factor to each observed label"
      />
    </FigureFrame>
  )
}
