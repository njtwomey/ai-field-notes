import { FigureFrame } from 'omai-render/react'
import { Diagram } from '@/components/diagram/Diagram'
import type { DiagramSpec } from '@/components/diagram/types'

const overview: DiagramSpec = {
  unit: 40,
  nodes: [
    { id: 'seq', x: 0, y: 1.6, w: 3, h: 1.2, label: 'sequence\n$N_{\\mathrm{res}}$ residues', tone: 'neutral' },
    {
      id: 'msa',
      x: 4.6,
      y: 0,
      w: 3.8,
      h: 1.4,
      label: 'MSA representation\n$N_{\\mathrm{seq}} \\times N_{\\mathrm{res}} \\times 256$',
      tone: 0,
    },
    {
      id: 'pair',
      x: 4.6,
      y: 3.2,
      w: 3.8,
      h: 1.4,
      label: 'pair representation\n$N_{\\mathrm{res}} \\times N_{\\mathrm{res}} \\times 128$',
      tone: 1,
    },
    { id: 'evo', x: 10, y: 1.6, shape: 'stack', w: 3, h: 2.2, label: 'Evoformer\n48 blocks', tone: 'ink' },
    {
      id: 'sm',
      x: 14.8,
      y: 1.6,
      shape: 'stack',
      w: 3.4,
      h: 2.2,
      label: 'structure module\n8 blocks of invariant\npoint attention',
      tone: 2,
    },
    {
      id: 'xyz',
      x: 19.6,
      y: 1.6,
      w: 3.2,
      h: 1.6,
      label: 'atom coordinates\nand confidence\n(pLDDT)',
      tone: 'neutral',
    },
  ],
  edges: [
    { from: 'seq', to: 'msa', label: 'homologue search', labelSide: 'left' },
    { from: 'seq', to: 'pair' },
    { from: 'msa', to: 'evo' },
    { from: 'pair', to: 'evo' },
    { from: 'evo', to: 'sm', label: 'single + pair' },
    { from: 'sm', to: 'xyz' },
    {
      from: 'xyz:s',
      to: 'pair:s',
      via: [
        [19.6, 5.4],
        [4.6, 5.4],
      ],
      label: 'recycle 3 times',
      dashed: true,
    },
  ],
}

const evoformer: DiagramSpec = {
  unit: 40,
  nodes: [
    { id: 'mIn', x: 0, y: 0, w: 2.2, h: 1, label: 'MSA', tone: 0 },
    { id: 'row', x: 3.6, y: 0, w: 3, h: 1.4, label: 'row attention\nwith pair bias', tone: 0 },
    { id: 'col', x: 7.4, y: 0, w: 2.6, h: 1.4, label: 'column\nattention', tone: 0 },
    { id: 'mT', x: 10.8, y: 0, w: 2.4, h: 1.4, label: 'transition', tone: 0 },
    { id: 'mOut', x: 21.6, y: 0, w: 2.2, h: 1, label: 'MSA', tone: 0 },
    { id: 'opm', x: 14.2, y: 1.8, w: 2.6, h: 1.4, label: 'outer product\nmean', tone: 'neutral' },
    { id: 'pIn', x: 0, y: 3.8, w: 2.2, h: 1, label: 'pair', tone: 1 },
    { id: 'tmo', x: 4.4, y: 3.8, w: 2.8, h: 1.4, label: 'triangle update\noutgoing', tone: 1 },
    { id: 'tmi', x: 7.6, y: 3.8, w: 2.8, h: 1.4, label: 'triangle update\nincoming', tone: 1 },
    { id: 'tas', x: 10.8, y: 3.8, w: 2.8, h: 1.4, label: 'triangle attention\nstarting node', tone: 1 },
    { id: 'tae', x: 14.2, y: 3.8, w: 2.8, h: 1.4, label: 'triangle attention\nending node', tone: 1 },
    { id: 'pT', x: 17.6, y: 3.8, w: 2.4, h: 1.4, label: 'transition', tone: 1 },
    { id: 'pOut', x: 21.6, y: 3.8, w: 2.2, h: 1, label: 'pair', tone: 1 },
  ],
  edges: [
    { from: 'mIn', to: 'row' },
    { from: 'row', to: 'col' },
    { from: 'col', to: 'mT' },
    { from: 'mT', to: 'mOut' },
    { from: 'mT:e', to: 'opm:n', via: [[14.2, 0]] },
    {
      from: 'opm:s',
      to: 'tmo:n',
      via: [
        [14.2, 2.8],
        [4.4, 2.8],
      ],
      label: 'add to pair',
      labelSide: 'right',
    },
    { from: 'pIn', to: 'tmo' },
    { from: 'tmo', to: 'tmi' },
    { from: 'tmi', to: 'tas' },
    { from: 'tas', to: 'tae' },
    { from: 'tae', to: 'pT' },
    { from: 'pT', to: 'pOut' },
    {
      from: 'pIn:n',
      to: 'row:s',
      via: [
        [1.6, 2.2],
        [3.6, 2.2],
      ],
      label: 'bias',
      dashed: true,
    },
  ],
}

/** AlphaFold 2 from sequence to structure. */
export function AlphaFoldOverview() {
  return (
    <FigureFrame
      width="fill"
      height="auto"
      exportFormats={[]}
      title="AlphaFold 2 from sequence to structure"
      caption="A database search turns the sequence into a multiple sequence alignment of related proteins. The network keeps two arrays: an MSA representation, one vector per aligned sequence and residue, and a pair representation, one vector per pair of residues. 48 Evoformer blocks exchange information between them. The structure module reads the first row of the MSA representation (the single representation) and the pair representation and places a rigid frame for every residue with invariant point attention. The whole network runs three more times, each run starting from the previous run's outputs."
    >
      <Diagram
        spec={overview}
        ariaLabel="The sequence gives an MSA representation and a pair representation; 48 Evoformer blocks update both; the structure module turns them into coordinates and a confidence; the outputs are recycled three times"
      />
    </FigureFrame>
  )
}

/** One Evoformer block: an MSA track and a pair track that inform each other. */
export function EvoformerBlock() {
  return (
    <FigureFrame
      width="fill"
      height="auto"
      exportFormats={[]}
      title="One Evoformer block"
      caption="The MSA track (top) attends along each aligned sequence, with attention logits biased by the pair representation, then along each column of the alignment, then applies a per-position network. The outer product mean turns pairs of MSA columns into an update of the pair representation, the route by which co-varying columns signal residues in contact. The pair track (bottom) updates the edge between residues $i$ and $j$ from the edges $i$–$k$ and $j$–$k$ of every third residue $k$, twice by multiplication and twice by attention, so that the pair features can become consistent with distances in three dimensions. Every operation adds its output to its input."
    >
      <Diagram
        spec={evoformer}
        ariaLabel="The MSA representation passes through row attention with pair bias, column attention and a transition; an outer product mean adds to the pair representation, which passes through two triangle multiplicative updates, two triangle attentions and a transition"
      />
    </FigureFrame>
  )
}
