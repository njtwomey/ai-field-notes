import { FigureFrame } from 'omai-render/react'
import { Diagram } from '@/components/diagram/Diagram'
import type { DiagramSpec } from '@/components/diagram/types'

const box = (id: string, x: number, y: number, label: string, tone: number | 'neutral', w = 2.8, h = 0.6) => ({
  id,
  x,
  y,
  label,
  tone,
  w,
  h,
})

/** One DiT block with adaLN-Zero conditioning, after Peebles and Xie (2023), figure 3. */
const spec: DiagramSpec = {
  unit: 36,
  nodes: [
    { id: 'in', x: 3, y: 9.6, shape: 'text', label: 'tokens $\\Hmat \\in \\reals^{N \\times d}$' },
    { id: 'd1', x: 3, y: 8.9, shape: 'dot' },
    box('ln1', 3, 8.2, 'layer norm (no affine)', 'neutral'),
    box('mod1', 3, 7.3, 'scale $1 + \\gammavec_1$, shift $\\betavec_1$', 3),
    box('attn', 3, 6.3, 'multi-head self-attention', 0, 2.8, 0.8),
    box('g1', 3, 5.35, 'scale $\\alphavec_1$', 3, 1.8),
    { id: 'p1', x: 3, y: 4.6, shape: 'op', label: '$\\oplus$' },
    box('ln2', 3, 3.8, 'layer norm (no affine)', 'neutral'),
    box('mod2', 3, 2.9, 'scale $1 + \\gammavec_2$, shift $\\betavec_2$', 3),
    box('mlp', 3, 1.9, 'pointwise feed-forward', 1, 2.8, 0.8),
    box('g2', 3, 0.95, 'scale $\\alphavec_2$', 3, 1.8),
    { id: 'p2', x: 3, y: 0.2, shape: 'op', label: '$\\oplus$' },
    { id: 'out', x: 3, y: -1.6, shape: 'text', label: 'tokens to the next block' },
    { id: 'd2', x: 3, y: 4.25, shape: 'dot' },
    { id: 'cond', x: 8.6, y: 9.6, shape: 'text', label: 'timestep $t$, class $y$' },
    box('emb', 8.6, 8.6, 'embed and add: $\\cvec$', 'neutral', 2.4),
    box('reg', 8.6, 7.3, 'MLP $\\cvec \\mapsto 6d$ numbers\n(last layer starts at zero)', 3, 3.2, 1),
    {
      id: 'split',
      x: 8.6,
      y: 4.6,
      shape: 'text',
      small: true,
      label: '$\\gammavec_1, \\betavec_1, \\alphavec_1,$\n$\\gammavec_2, \\betavec_2, \\alphavec_2$',
    },
  ],
  edges: [
    { from: 'in', to: 'd1', arrow: 'none' },
    { from: 'd1', to: 'ln1' },
    { from: 'ln1', to: 'mod1' },
    { from: 'mod1', to: 'attn' },
    { from: 'attn', to: 'g1' },
    { from: 'g1', to: 'p1' },
    {
      from: 'd1:w',
      to: 'p1:w',
      via: [
        [0.9, 8.9],
        [0.9, 4.6],
      ],
    },
    { from: 'p1', to: 'd2', arrow: 'none' },
    { from: 'd2', to: 'ln2' },
    { from: 'ln2', to: 'mod2' },
    { from: 'mod2', to: 'mlp' },
    { from: 'mlp', to: 'g2' },
    { from: 'g2', to: 'p2' },
    {
      from: 'd2:w',
      to: 'p2:w',
      via: [
        [0.9, 4.25],
        [0.9, 0.2],
      ],
    },
    { from: 'p2', to: 'out' },
    { from: 'cond', to: 'emb' },
    { from: 'emb', to: 'reg' },
    { from: 'reg', to: 'split', arrow: 'none' },
    {
      from: 'split:w',
      to: 'mod1:e',
      via: [
        [6.2, 4.6],
        [6.2, 7.3],
      ],
      dashed: true,
      tone: 3,
    },
    {
      from: 'split:w',
      to: 'g1:e',
      via: [
        [6.2, 4.6],
        [6.2, 5.35],
      ],
      dashed: true,
      tone: 3,
    },
    {
      from: 'split:w',
      to: 'mod2:e',
      via: [
        [6.2, 4.6],
        [6.2, 2.9],
      ],
      dashed: true,
      tone: 3,
    },
    {
      from: 'split:w',
      to: 'g2:e',
      via: [
        [6.2, 4.6],
        [6.2, 0.95],
      ],
      dashed: true,
      tone: 3,
    },
  ],
  groups: [
    {
      id: 'block',
      label: 'DiT block × depth',
      tone: 0,
      // An explicit rectangle, wide enough on the left for the label to end before the centre line, with the output
      // text above it (inside the label band, the output text printed over the label).
      rect: { x: -0.9, y: -0.92, w: 6.6, h: 10.02 },
    },
  ],
}

export function DitBlockDiagram() {
  return (
    <FigureFrame
      width="fill"
      height="auto"
      exportFormats={[]}
      title="A diffusion transformer block with adaLN-Zero"
      caption="The block is a standard pre-norm transformer block over the $N$ patch tokens. The condition, the sum of the timestep and class embeddings, never enters as a token: a small MLP regresses six $d$-dimensional vectors from it, which set the scale and shift after each layer normalisation and a scale on each residual branch. The last layer of that MLP starts at zero, so every $\alpha$ starts at zero and every block starts as the identity map."
    >
      <Diagram
        spec={spec}
        ariaLabel="A DiT block: layer norm, modulation, self-attention, gated residual, layer norm, modulation, feed-forward, gated residual; a conditioning MLP produces the modulation vectors"
      />
    </FigureFrame>
  )
}
