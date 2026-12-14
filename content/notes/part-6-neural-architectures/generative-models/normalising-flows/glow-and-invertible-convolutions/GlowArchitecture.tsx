import { FigureFrame } from 'omai-render/react'
import { Diagram } from '@/components/diagram/Diagram'
import type { DiagramSpec } from '@/components/diagram/types'

/** The multi-scale architecture: three levels of squeeze, K steps of flow and split, for a 32 × 32 × 3 image. */
const overview: DiagramSpec = {
  unit: 40,
  nodes: [
    { id: 'x', x: 0, y: 0, shape: 'text', w: 1.8, label: '$\\xvec$\n32×32×3' },
    { id: 'sq1', x: 2.4, y: 0, w: 1.8, h: 0.9, label: 'squeeze', tone: 'neutral' },
    { id: 'f1', x: 5.4, y: 0, shape: 'stack', w: 2.6, h: 1.1, label: '$K$ steps of flow', tone: 0 },
    { id: 'sp1', x: 8.4, y: 0, w: 1.4, h: 0.9, label: 'split', tone: 'neutral' },
    { id: 'z1', x: 8.4, y: 2.2, shape: 'pill', w: 2.4, h: 1, label: '$\\zvec_1$: 16×16×6', tone: 2 },
    { id: 'sq2', x: 10.8, y: 0, w: 1.8, h: 0.9, label: 'squeeze', tone: 'neutral' },
    { id: 'f2', x: 13.8, y: 0, shape: 'stack', w: 2.6, h: 1.1, label: '$K$ steps of flow', tone: 0 },
    { id: 'sp2', x: 16.8, y: 0, w: 1.4, h: 0.9, label: 'split', tone: 'neutral' },
    { id: 'z2', x: 16.8, y: 2.2, shape: 'pill', w: 2.4, h: 1, label: '$\\zvec_2$: 8×8×12', tone: 2 },
    { id: 'sq3', x: 19.2, y: 0, w: 1.8, h: 0.9, label: 'squeeze', tone: 'neutral' },
    { id: 'f3', x: 22.2, y: 0, shape: 'stack', w: 2.6, h: 1.1, label: '$K$ steps of flow', tone: 0 },
    { id: 'z3', x: 22.2, y: 2.2, shape: 'pill', w: 2.4, h: 1, label: '$\\zvec_3$: 4×4×48', tone: 2 },
  ],
  edges: [
    { from: 'x', to: 'sq1' },
    { from: 'sq1', to: 'f1', label: '16×16×12' },
    { from: 'f1', to: 'sp1' },
    { from: 'sp1', to: 'z1', label: 'half the channels', labelSide: 'right' },
    { from: 'sp1', to: 'sq2', label: '16×16×6' },
    { from: 'sq2', to: 'f2', label: '8×8×24' },
    { from: 'f2', to: 'sp2' },
    { from: 'sp2', to: 'z2', label: 'half the channels', labelSide: 'right' },
    { from: 'sp2', to: 'sq3', label: '8×8×12' },
    { from: 'sq3', to: 'f3', label: '4×4×48' },
    { from: 'f3', to: 'z3' },
  ],
}

/** One step of flow: ActNorm, an invertible 1 × 1 convolution and an affine coupling layer, with their log-determinants. */
const step: DiagramSpec = {
  unit: 40,
  nodes: [
    { id: 'in', x: 0, y: 0, shape: 'text', w: 1.8, label: '$\\hvec$\n$h \\times w \\times c$' },
    { id: 'an', x: 3, y: 0, w: 3.2, h: 1.2, label: 'ActNorm\n$\\svec \\odot \\hvec_{ij} + \\bvec$', tone: 1 },
    { id: 'conv', x: 7.2, y: 0, w: 3.4, h: 1.2, label: 'invertible 1×1 conv\n$\\Wmat \\hvec_{ij}$', tone: 3 },
    { id: 'split', x: 9.9, y: 0, shape: 'dot' },
    { id: 'ha', x: 10.9, y: -2.6, shape: 'dot' },
    { id: 'nn', x: 13, y: -1.3, w: 3.4, h: 1.1, label: 'NN$(\\hvec_a)$: three convolutions', tone: 0 },
    { id: 'aff', x: 13, y: 1.3, w: 3.4, h: 1.1, label: '$\\svec \\odot \\hvec_b + \\tvec$', tone: 2 },
    { id: 'cat', x: 16.2, y: 0, shape: 'dot' },
    { id: 'out', x: 17.6, y: 0, shape: 'text', w: 1.2, label: "$\\hvec'$" },
    { id: 'ld1', x: 3, y: 3, shape: 'text', w: 3.6, small: true, label: '$hw \\sum_c \\log\\abs{s_c}$' },
    { id: 'ld2', x: 7.2, y: 3, shape: 'text', w: 3.6, small: true, label: '$hw \\log\\abs{\\det \\Wmat}$' },
    { id: 'ld3', x: 13, y: 3, shape: 'text', w: 3.6, small: true, label: '$\\sum \\log\\abs{\\svec}$ over pixels' },
  ],
  edges: [
    { from: 'in', to: 'an' },
    { from: 'an', to: 'conv' },
    { from: 'conv', to: 'split', arrow: 'none' },
    { from: 'split', to: 'ha', via: [[9.9, -2.6]], arrow: 'none', label: '$\\hvec_a$', labelSide: 'left' },
    { from: 'ha', to: 'cat', via: [[16.2, -2.6]], label: 'unchanged' },
    { from: 'ha', to: 'nn', via: [[10.9, -1.3]] },
    { from: 'split', to: 'aff', via: [[9.9, 1.3]], label: '$\\hvec_b$', labelSide: 'right' },
    { from: 'nn', to: 'aff', label: '$\\log \\svec, \\tvec$', labelSide: 'right' },
    { from: 'aff', to: 'cat', via: [[16.2, 1.3]] },
    { from: 'cat', to: 'out' },
  ],
  groups: [
    {
      id: 'coupling',
      label: 'affine coupling',
      around: ['split', 'ha', 'nn', 'aff', 'cat'],
      pad: 0.5,
      tone: 0,
      dashed: true,
    },
  ],
}

/** Glow's multi-scale architecture and, zoomed in, one step of flow. */
export function GlowArchitecture() {
  return (
    <FigureFrame
      width="fill"
      height="auto"
      exportFormats={[]}
      title="Glow: the multi-scale architecture and one step of flow"
      caption="Top: Glow for a $32 \times 32 \times 3$ image with $L = 3$ levels. Each level squeezes every $2 \times 2 \times c$ patch into a $1 \times 1 \times 4c$ pixel, applies $K$ steps of flow, and splits off half of the channels as part of the latent code $z$; the last level keeps everything. The three latent blocks hold 1536 + 768 + 768 = 3072 numbers, as many as the image. Bottom: one step of flow. ActNorm shifts and scales each channel, the invertible $1 \times 1$ convolution mixes the channels at every pixel with one $c \times c$ matrix $W$, and the affine coupling layer transforms half of the channels with a scale and shift computed from the other half. Below each part is its log-determinant for an $h \times w$ feature map."
    >
      <div className="flex flex-col gap-6">
        <Diagram
          spec={overview}
          ariaLabel="An image passes through three levels; each level squeezes, applies K steps of flow and splits off half its channels as a latent block, z1, z2 and z3"
        />
        <Diagram
          spec={step}
          ariaLabel="One step of flow: ActNorm, then an invertible one-by-one convolution, then an affine coupling layer whose network reads one half of the channels and scales and shifts the other half"
        />
      </div>
    </FigureFrame>
  )
}
