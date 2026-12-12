import { FigureFrame } from 'omai-render/react'
import { Diagram } from '@/components/diagram/Diagram'
import type { DiagramEdge, DiagramNode, DiagramSpec } from '@/components/diagram/types'

type Extra = Partial<DiagramNode>

/** A pretrained part, frozen while the connector is aligned. */
const frozen = (id: string, x: number, y: number, label: string, extra: Extra = {}): DiagramNode => ({
  id,
  x,
  y,
  label,
  tone: 'neutral',
  w: 1.9,
  h: 0.8,
  ...extra,
})

/** A part trained from scratch: the connector. */
const trainable = (id: string, x: number, y: number, label: string, extra: Extra = {}): DiagramNode => ({
  id,
  x,
  y,
  label,
  highlight: true,
  w: 1.9,
  h: 0.8,
  ...extra,
})

const text = (id: string, x: number, y: number, label: string, extra: Extra = {}): DiagramNode => ({
  id,
  x,
  y,
  shape: 'text',
  label,
  ...extra,
})

/** The left half of every row: an image, the vision encoder and its N patch vectors. */
function encoderRow(p: string, y: number): { nodes: DiagramNode[]; edges: DiagramEdge[] } {
  return {
    nodes: [
      text(`${p}img`, 0, y, 'image', { w: 1 }),
      frozen(`${p}vit`, 1.9, y, 'vision encoder'),
      text(`${p}z`, 4.0, y, '$N$ patch vectors\n$\\Zmat \\in \\reals^{N \\times d_v}$', { w: 2, small: true }),
    ],
    edges: [
      { from: `${p}img`, to: `${p}vit` },
      { from: `${p}vit`, to: `${p}z` },
    ],
  }
}

const A = encoderRow('a', 0)
const B = encoderRow('b', 3.6)
const C = encoderRow('c', 7.0)

const spec: DiagramSpec = {
  unit: 40,
  nodes: [
    ...A.nodes,
    trainable('aproj', 6.4, 0, 'MLP projector'),
    text('atok', 8.6, 0, '$N$ visual tokens', { w: 1.8, small: true }),
    frozen('allm', 11.4, 0, 'language model', { w: 2.4 }),
    text('atxt', 11.4, 1.1, 'text tokens', { w: 1.8, small: true }),
    ...B.nodes,
    trainable('brs', 6.4, 3.6, 'resampler or\nQ-Former', { h: 1.0 }),
    trainable('bq', 6.4, 2.5, '$M$ learned queries', { w: 1.9, h: 0.5, small: true }),
    text('btok', 8.6, 3.6, '$M$ visual tokens', { w: 1.8, small: true }),
    frozen('bllm', 11.4, 3.6, 'language model', { w: 2.4 }),
    text('btxt', 11.4, 4.7, 'text tokens', { w: 1.8, small: true }),
    ...C.nodes,
    trainable('crs', 6.4, 7.0, 'resampler', { h: 0.8 }),
    text('ctxt', 7.4, 8.4, 'text tokens', { w: 1.4, small: true }),
    trainable('cx1', 9.3, 8.4, 'gated\ncross-attention', { w: 1.6, h: 0.9, small: true }),
    frozen('cb1', 11.1, 8.4, 'LM block', { w: 1.3, h: 0.9 }),
    trainable('cx2', 12.9, 8.4, 'gated\ncross-attention', { w: 1.6, h: 0.9, small: true }),
    frozen('cb2', 14.7, 8.4, 'LM block', { w: 1.3, h: 0.9 }),
    text('cout', 16.0, 8.4, '$\\cdots$', { w: 0.6 }),
    frozen('keyF', 15.2, -0.6, 'frozen', { small: true, w: 1.4, h: 0.5 }),
    trainable('keyT', 15.2, 0.05, 'trained', { small: true, w: 1.4, h: 0.5 }),
  ],
  edges: [
    ...A.edges,
    { from: 'az', to: 'aproj' },
    { from: 'aproj', to: 'atok' },
    { from: 'atok', to: 'allm' },
    { from: 'atxt', to: 'allm' },
    ...B.edges,
    { from: 'bz', to: 'brs' },
    { from: 'bq', to: 'brs' },
    { from: 'brs', to: 'btok' },
    { from: 'btok', to: 'bllm' },
    { from: 'btxt', to: 'bllm' },
    ...C.edges,
    { from: 'cz', to: 'crs' },
    { from: 'crs:e', to: 'cx1:n', via: [[9.3, 7.0]] },
    { from: 'crs:e', to: 'cx2:n', via: [[12.9, 7.0]] },
    { from: 'ctxt', to: 'cx1' },
    { from: 'cx1', to: 'cb1' },
    { from: 'cb1', to: 'cx2' },
    { from: 'cx2', to: 'cb2' },
    { from: 'cb2', to: 'cout' },
  ],
  groups: [
    { id: 'ga', label: 'projection into the sequence (LLaVA)', around: ['aimg', 'allm', 'atxt'], pad: 0.35 },
    { id: 'gb', label: 'compression by learned queries (BLIP-2)', around: ['bimg', 'bq', 'bllm', 'btxt'], pad: 0.35 },
    {
      id: 'gc',
      label: 'cross-attention inside the model (Flamingo)',
      around: ['cimg', 'crs', 'cx1', 'cb2', 'cout'],
      pad: 0.35,
    },
  ],
}

/** The three ways a connector hands an image to a language model, with the trained parts marked. */
export function ConnectorDiagram() {
  return (
    <FigureFrame
      width="fill"
      height="auto"
      exportFormats={[]}
      title="Three kinds of connector"
      caption="Each row starts from the same frozen vision encoder and its N patch vectors. Top: an MLP projector maps every patch vector to the language model's width, and the N visual tokens sit in the input sequence beside the text tokens. Middle: M learned queries cross-attend to the patch vectors and come out as M visual tokens, with M fixed (32 in BLIP-2). Bottom: the visual tokens never enter the sequence; new gated cross-attention layers between the frozen blocks let every text position read them. Trained parts are in the accent colour; the language model is frozen here, as in the first stage of training."
    >
      <Diagram
        spec={spec}
        ariaLabel="Three rows. Row one: image, frozen vision encoder, N patch vectors, trained MLP projector, N visual tokens into a frozen language model alongside text tokens. Row two: the same encoder and patch vectors into a trained resampler or Q-Former that also takes M learned queries, giving M visual tokens into the language model. Row three: a trained resampler whose output feeds trained gated cross-attention layers placed between frozen language-model blocks, through which the text tokens flow."
      />
    </FigureFrame>
  )
}
