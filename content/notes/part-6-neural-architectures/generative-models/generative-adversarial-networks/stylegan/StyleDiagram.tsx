import { FigureFrame } from 'omai-render/react'
import { Diagram } from '@/components/diagram/Diagram'
import type { DiagramSpec } from '@/components/diagram/types'

const spec: DiagramSpec = {
  nodes: [
    { id: 'z', x: 0, y: 1, shape: 'noise', label: '$\\zvec$', tone: 'neutral' },
    { id: 'map', x: 2.6, y: 1, shape: 'stack', w: 2.6, h: 1, label: 'mapping network\n8 fully connected', tone: 1 },
    { id: 'w', x: 5.4, y: 1, shape: 'latent', label: '$\\wvec$', tone: 1 },
    { id: 'c', x: 8, y: -1.2, w: 2.2, h: 0.8, label: 'constant $4 \\times 4$', tone: 'neutral' },
    { id: 'b1', x: 8, y: 1, w: 2.6, h: 1, label: 'coarse\n$4^2$ to $8^2$', tone: 0 },
    { id: 'b2', x: 8, y: 3, w: 2.6, h: 1, label: 'middle\n$16^2$ to $32^2$', tone: 0 },
    { id: 'b3', x: 8, y: 5, w: 2.6, h: 1, label: 'fine\n$64^2$ to $1024^2$', tone: 0 },
    { id: 'img', x: 8, y: 7, w: 2.2, h: 0.8, label: 'image', tone: 'neutral' },
    { id: 'n1', x: 11, y: 1, shape: 'noise', label: 'noise', tone: 'neutral', small: true },
    { id: 'n2', x: 11, y: 3, shape: 'noise', label: 'noise', tone: 'neutral', small: true },
    { id: 'n3', x: 11, y: 5, shape: 'noise', label: 'noise', tone: 'neutral', small: true },
  ],
  edges: [
    { from: 'z', to: 'map' },
    { from: 'map', to: 'w' },
    { from: 'c', to: 'b1' },
    { from: 'b1', to: 'b2' },
    { from: 'b2', to: 'b3' },
    { from: 'b3', to: 'img' },
    { from: 'w:e', to: 'b1:w', label: '$A_1$' },
    { from: 'w:s', to: 'b2:w', via: [[5.4, 3]], label: '$A_2$' },
    { from: 'w:s', to: 'b3:w', via: [[5.4, 5]], label: '$A_3$' },
    { from: 'n1', to: 'b1', dashed: true },
    { from: 'n2', to: 'b2', dashed: true },
    { from: 'n3', to: 'b3', dashed: true },
  ],
}

/** The style-based generator: mapping network, per-layer styles from learned affine maps, and per-layer noise. */
export function StyleDiagram() {
  return (
    <FigureFrame
      width="fill"
      height="auto"
      exportFormats={[]}
      title="The style-based generator"
      caption="The noise $z$ passes through the mapping network to the intermediate latent $w$. A learned affine map $A$ per layer turns $w$ into that layer's style, which scales the input channels of its convolutions. The synthesis network starts from a learned constant and doubles the resolution from block to block; per-pixel noise is added at every layer. Blocks at $4^2$ and $8^2$ set coarse attributes, $16^2$ and $32^2$ middle ones, and $64^2$ to $1024^2$ fine detail."
    >
      <Diagram
        spec={spec}
        ariaLabel="StyleGAN: z into the mapping network, giving w; w through affine maps A1, A2, A3 into the coarse, middle and fine blocks of the synthesis network, which starts from a constant and ends in the image; noise enters each block"
      />
    </FigureFrame>
  )
}
