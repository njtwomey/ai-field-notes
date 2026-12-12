import { FigureFrame } from 'omai-render/react'
import { Diagram } from '@/components/diagram/Diagram'
import type { DiagramEdge, DiagramNode, DiagramSpec } from '@/components/diagram/types'

const box = (id: string, x: number, y: number, label: string, tone: DiagramNode['tone'], w = 3.4): DiagramNode => ({
  id,
  x,
  y,
  w,
  h: 1.1,
  label,
  tone,
})

const CHILD_X = 14.4
const nodes: DiagramNode[] = [
  box('lr', 0, 0, 'logistic regression', 'neutral'),
  box('hmm', 0, 3.2, 'hidden Markov model', 0),
  box('fhmm', 4.8, 4.4, 'factorial HMM', 0, 3),
  box('memm', 4.8, 1.6, 'maximum-entropy\nMarkov model', 1),
  box('crf', 9.4, 0, 'conditional\nrandom field', 2),
  box('when', CHILD_X, -2.6, 'when is structure\nneeded?', 2),
  box('variants', CHILD_X, -0.9, 'CRF variants', 2),
  box('ssvm', CHILD_X, 0.8, 'structural SVM', 2),
  box('twostage', CHILD_X, 2.5, 'two-stage\nSVM/CRF', 2),
  box('crfrnn', CHILD_X, 4.2, 'CRF as a\nrecurrent network', 2),
]

const edges: DiagramEdge[] = [
  { from: 'hmm', to: 'fhmm' },
  { from: 'lr', to: 'memm' },
  { from: 'hmm', to: 'memm' },
  { from: 'lr:e', to: 'crf:w' },
  ...['when', 'variants', 'ssvm', 'twostage', 'crfrnn'].map((to) => ({ from: 'crf:e', to: `${to}:w` })),
]

const spec: DiagramSpec = {
  unit: 34,
  nodes,
  edges,
  groups: [
    { id: 'gen', label: 'generative', tone: 0, dashed: true, around: ['hmm', 'fhmm'], labelAt: 'bottom-left' },
    { id: 'local', label: 'locally normalised', tone: 1, dashed: true, around: ['memm'], labelAt: 'top-right' },
    {
      id: 'global',
      label: 'whole-sequence loss',
      tone: 2,
      dashed: true,
      around: ['crf', 'when', 'variants', 'ssvm', 'twostage', 'crfrnn'],
      labelAt: 'top-left',
    },
  ],
}

/** The structured prediction chapter as a map: each arrow runs from a note to a note that builds on it. */
export function StructuredPredictionMap() {
  return (
    <FigureFrame
      width="fill"
      height="auto"
      exportFormats={[]}
      title="Map of the structured prediction notes"
      caption="Each arrow runs from a note to a note that requires it. The hidden Markov model is the generative starting point and the factorial HMM extends it to several chains. The maximum-entropy Markov model and the conditional random field are discriminative; the first normalises at each position, the second over whole sequences. The HMM and the CRF form a generative–discriminative pair with the same graph. The five notes on the right build on the CRF: when its edges pay off, its variants, max-margin training, a two-stage SVM and CRF pipeline, and mean-field CRF inference as a recurrent network."
    >
      <Diagram
        spec={spec}
        ariaLabel="Map of the structured prediction notes: logistic regression and the hidden Markov model lead to the maximum-entropy Markov model; the hidden Markov model leads to the factorial HMM; logistic regression leads to the conditional random field, which leads to when is structure needed, CRF variants, the structural SVM, the two-stage SVM/CRF and CRFs as recurrent networks"
      />
    </FigureFrame>
  )
}
