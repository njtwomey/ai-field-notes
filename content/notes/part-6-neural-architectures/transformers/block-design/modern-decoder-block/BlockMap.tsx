import { useMemo } from 'react'
import { FigureFrame, useParams, Choice } from 'omai-render/react'
import { Diagram } from '@/components/diagram/Diagram'
import type { DiagramEdge, DiagramNode, DiagramSpec } from '@/components/diagram/types'

type Ffn = 'dense' | 'moe'
const FFNS: { value: Ffn; label: string }[] = [
  { value: 'dense', label: 'dense SwiGLU' },
  { value: 'moe', label: 'mixture of experts' },
]

/** What each clickable part of the block is, and the note of this chapter (or a neighbour) that covers it. */
const PARTS: Record<string, { what: string; note: string }> = {
  emb: { what: 'token embedding, one row of E per token id', note: 'Embeddings and output heads' },
  norm1: { what: 'RMSNorm on the attention input', note: 'RMSNorm in transformers' },
  norm2: { what: 'RMSNorm on the feed-forward input', note: 'RMSNorm in transformers' },
  normf: { what: 'final RMSNorm before the head', note: 'RMSNorm in transformers' },
  attn: {
    what: 'causal grouped-query attention with rotary positions',
    note: 'Multi-query and grouped-query attention',
  },
  p1: { what: 'residual addition after attention (pre-norm)', note: 'Pre-norm and post-norm' },
  p2: { what: 'residual addition after the feed-forward layer', note: 'Pre-norm and post-norm' },
  ffn: { what: 'gated feed-forward layer, width about 8d/3', note: 'Gated feed-forward layers' },
  router: { what: 'router: scores every expert, keeps the top k', note: 'Mixture of experts' },
  e1: { what: 'one routed expert, a small gated feed-forward layer', note: 'Mixture of experts' },
  e2: { what: 'one routed expert, a small gated feed-forward layer', note: 'Mixture of experts' },
  eN: { what: 'one routed expert, a small gated feed-forward layer', note: 'Mixture of experts' },
  shared: { what: 'shared expert, run for every token', note: 'Routing variants for mixture of experts' },
  head: { what: 'output head: logits over the vocabulary', note: 'Embeddings and output heads' },
}

const box = (
  id: string,
  x: number,
  y: number,
  label: string,
  tone: DiagramNode['tone'],
  w = 3.4,
  h = 0.6,
): DiagramNode => ({
  id,
  x,
  y,
  label,
  tone,
  w,
  h,
})

function spec(ffn: Ffn, selected: string): DiagramSpec {
  const nodes: DiagramNode[] = [
    { id: 'in', x: 3, y: -0.2, shape: 'text', label: 'token ids' },
    box('emb', 3, 0.7, 'embedding $\\Emat$', 'neutral', 2.6),
    { id: 'd1', x: 3, y: 1.5, shape: 'dot' },
    box('norm1', 3, 2.2, 'RMSNorm', 'neutral', 2),
    box('attn', 3, 3.2, 'causal GQA with RoPE', 0, 3.4, 0.7),
    { id: 'p1', x: 3, y: 4.2, shape: 'op', label: '$\\oplus$' },
    { id: 'd2', x: 3, y: 4.8, shape: 'dot' },
    box('norm2', 3, 5.5, 'RMSNorm', 'neutral', 2),
  ]
  const edges: DiagramEdge[] = [
    { from: 'in', to: 'emb' },
    { from: 'emb', to: 'd1', arrow: 'none' },
    { from: 'd1', to: 'norm1' },
    { from: 'norm1', to: 'attn' },
    { from: 'attn', to: 'p1' },
    {
      from: 'd1:w',
      to: 'p1:w',
      via: [
        [0.4, 1.5],
        [0.4, 4.2],
      ],
    },
    { from: 'p1', to: 'd2', arrow: 'none' },
    { from: 'd2', to: 'norm2' },
  ]
  let around = ['norm1', 'attn', 'p1', 'norm2', 'p2']
  if (ffn === 'dense') {
    nodes.push(box('ffn', 3, 6.9, 'SwiGLU feed-forward', 1, 3.4, 0.8))
    edges.push({ from: 'norm2', to: 'ffn' }, { from: 'ffn', to: 'p2' })
    around = [...around, 'ffn']
  } else {
    nodes.push(
      box('router', 3, 6.4, 'router: top-$k$ of $N$', 3, 2.6),
      box('e1', 1.7, 7.5, 'expert 1', 1, 1.1),
      box('e2', 3, 7.5, 'expert 2', 1, 1.1),
      { id: 'dots', x: 3.95, y: 7.5, shape: 'text', label: '…' },
      box('eN', 4.9, 7.5, 'expert $N$', 1, 1.1),
      box('shared', 6.9, 7.5, 'shared expert', 2, 1.6),
    )
    edges.push(
      { from: 'norm2', to: 'router' },
      { from: 'router:s', to: 'e1:n', tone: 3 },
      { from: 'router:s', to: 'e2:n', tone: 3 },
      { from: 'router:s', to: 'eN:n', tone: 3, dashed: true },
      {
        from: 'e1:s',
        to: 'p2:n',
        via: [
          [1.7, 8.1],
          [3, 8.1],
        ],
      },
      { from: 'e2:s', to: 'p2:n' },
      {
        from: 'eN:s',
        to: 'p2:n',
        via: [
          [4.9, 8.1],
          [3, 8.1],
        ],
      },
      { from: 'norm2:e', to: 'shared:n', via: [[6.9, 5.5]], dashed: true, tone: 2 },
      {
        from: 'shared:s',
        to: 'p2:n',
        via: [
          [6.9, 8.1],
          [3, 8.1],
        ],
        tone: 2,
      },
    )
    around = [...around, 'router', 'e1', 'e2', 'eN', 'shared']
  }
  nodes.push(
    { id: 'p2', x: 3, y: 8.6, shape: 'op', label: '$\\oplus$' },
    box('normf', 3, 10, 'final RMSNorm', 'neutral', 2.4),
    box('head', 3, 11, 'output head $\\Umat$', 'neutral', 2.6),
    { id: 'out', x: 3, y: 11.8, shape: 'text', label: 'logits over $V$ tokens' },
  )
  edges.push(
    {
      from: 'd2:w',
      to: 'p2:w',
      via: [
        [0.4, 4.8],
        [0.4, 8.6],
      ],
    },
    { from: 'p2', to: 'normf' },
    { from: 'normf', to: 'head' },
    { from: 'head', to: 'out' },
  )
  return {
    unit: 34,
    nodes: nodes.map((n) => (n.id === selected ? { ...n, selected: true } : n)),
    edges,
    // A short group label: it starts at the group's left edge and must end before the centre line at x = 3.
    groups: [{ id: 'block', label: 'block $\\times L$', tone: 0, around, pad: 0.4 }],
  }
}

/** The modern decoder block as a map of this chapter: click a part to see what it is and which note covers it. */
export function BlockMap() {
  const { values, set } = useParams({ ffn: 'dense' as Ffn, part: 'attn' as string })
  const part = PARTS[values.part] ?? PARTS.attn
  const diagram = useMemo(() => spec(values.ffn, values.part), [values.ffn, values.part])
  return (
    <FigureFrame
      width="fill"
      height="auto"
      exportFormats={[]}
      title="The decoder block as a map of the chapter"
      purpose="Click a part of the block to see what it computes and which note covers it; switch the feed-forward layer between a dense layer and a mixture of experts."
      caption="One pre-norm decoder block between the embedding and the output head. The residual stream runs down the left; each sublayer reads an RMSNorm copy of it and adds its output back. With a mixture of experts the dense feed-forward layer becomes a router, $N$ routed experts of which each token uses $k$, and optionally a shared expert that every token uses. Attention, normalisation and the residual additions do not change. Click any box to select it."
      controls={
        <Choice label="feed-forward layer" value={values.ffn} options={FFNS} onChange={(v) => set({ ffn: v })} />
      }
      readouts={[
        { label: 'selected part', value: part?.what ?? '' },
        { label: 'covered in', value: part?.note ?? '' },
      ]}
    >
      <div className="mx-auto w-full max-w-md">
        <Diagram
          spec={diagram}
          ariaLabel="A pre-norm decoder block: embedding, RMSNorm, grouped-query attention, residual addition, RMSNorm, a feed-forward layer or a router with experts and a shared expert, residual addition, final RMSNorm and output head"
          onNodeClick={(id) => {
            if (id in PARTS) set({ part: id })
          }}
        />
      </div>
    </FigureFrame>
  )
}
