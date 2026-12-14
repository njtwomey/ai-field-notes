import { FigureFrame } from 'omai-render/react'
import { Diagram } from '@/components/diagram/Diagram'
import type { DiagramSpec } from '@/components/diagram/types'

const box = (id: string, x: number, y: number, label: string, tone: number | 'neutral', w = 2.6, h = 0.8) => ({
  id,
  x,
  y,
  label,
  tone,
  w,
  h,
})

/**
 * ControlNet beside a frozen latent-diffusion denoiser, and the two other ways a condition enters: a text encoder read
 * by cross-attention, and the timestep embedding added to every block.
 */
const spec: DiagramSpec = {
  unit: 36,
  nodes: [
    { id: 'zt', x: 0, y: 1, shape: 'latent', label: '$\\zvec_t$', tone: 0 },
    box('enc', 3.4, 1, 'frozen encoder blocks', 'neutral'),
    box('mid', 6.8, 1, 'frozen middle block', 'neutral', 2.2),
    box('dec', 10.4, 1, 'frozen decoder blocks', 'neutral'),
    { id: 'eps', x: 13.2, y: 1, shape: 'text', label: '$\\hat{\\epsilonvec}$' },
    box('text', 10.4, -0.9, 'text encoder', 1, 2.2, 0.6),
    { id: 'prompt', x: 13.2, y: -0.9, shape: 'text', label: 'prompt $\\yvec$' },
    { id: 'time', x: 3.4, y: -0.9, shape: 'text', small: true, label: 'timestep embedding of $t$\nenters every block' },
    { id: 'add', x: 0, y: 3.6, shape: 'op', label: '$\\oplus$' },
    box('z1', 0, 4.9, 'zero conv', 3, 1.6, 0.6),
    box('ctrl', 0, 6.2, 'condition $\\cvec_{\\mathrm{f}}$\n(edge map)', 2, 2, 0.9),
    box('cenc', 3.4, 3.6, 'trainable copy:\nencoder blocks', 2, 2.6, 1),
    box('cmid', 6.8, 3.6, 'trainable copy:\nmiddle block', 2, 2.2, 1),
    box('zc', 10.4, 3.6, 'zero convolutions', 3, 2.6, 0.8),
  ],
  edges: [
    { from: 'zt', to: 'enc' },
    { from: 'enc', to: 'mid' },
    { from: 'mid', to: 'dec' },
    { from: 'dec', to: 'eps' },
    { from: 'prompt', to: 'text' },
    { from: 'text', to: 'dec', label: 'cross-attention', labelSide: 'right' },
    { from: 'text:w', to: 'mid:n', via: [[6.8, -0.9]], label: 'cross-attention' },
    { from: 'zt', to: 'add' },
    { from: 'ctrl', to: 'z1' },
    { from: 'z1', to: 'add' },
    { from: 'add', to: 'cenc' },
    { from: 'cenc', to: 'cmid' },
    { from: 'cmid', to: 'zc' },
    {
      from: 'cenc:s',
      to: 'zc:s',
      via: [
        [3.4, 4.75],
        [10.4, 4.75],
      ],
      label: 'one output per resolution',
      labelSide: 'right',
    },
    { from: 'zc', to: 'dec', label: 'added to skip connections', labelSide: 'right' },
  ],
  groups: [
    { id: 'frozen', label: 'frozen denoiser (U-Net)', tone: 'neutral', around: ['enc', 'mid', 'dec'], pad: 0.35 },
    {
      id: 'cn',
      label: 'ControlNet (trainable)',
      tone: 2,
      around: ['z1', 'cenc', 'cmid', 'zc'],
      pad: 0.35,
      labelAt: 'bottom-right',
    },
  ],
}

export function ControlNetDiagram() {
  return (
    <FigureFrame
      width="fill"
      height="auto"
      exportFormats={[]}
      title="Three ways a condition reaches a diffusion denoiser"
      caption="Grey: a pretrained latent-diffusion U-Net, frozen. Text enters through cross-attention: queries from the U-Net's features, keys and values from the text encoder's token vectors. The timestep enters every block as an added embedding. ControlNet adds a spatial condition, here an edge map: a trainable copy of the encoder and middle blocks reads the noisy latent plus the condition, and its outputs are added to the frozen network's skip connections through $1 \times 1$ convolutions whose weights and biases start at zero, so training starts from the unchanged pretrained model."
    >
      <Diagram
        spec={spec}
        ariaLabel="A frozen U-Net with a trainable ControlNet copy joined by zero convolutions, and a text encoder feeding cross-attention"
      />
    </FigureFrame>
  )
}
