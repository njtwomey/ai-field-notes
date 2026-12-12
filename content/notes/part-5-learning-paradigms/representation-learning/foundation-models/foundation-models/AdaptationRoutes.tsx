import { FigureFrame } from 'omai-render/react'
import { MathText } from '@/components/content/MathText'
import { Diagram } from '@/components/diagram/Diagram'
import type { DiagramEdge, DiagramNode, DiagramSpec } from '@/components/diagram/types'

type Extra = Partial<DiagramNode>

/** A frozen pretrained component (neutral). */
const frozen = (id: string, x: number, y: number, label: string, extra: Extra = {}): DiagramNode => ({
  id,
  x,
  y,
  label,
  tone: 'neutral',
  w: 1.2,
  h: 0.6,
  ...extra,
})

/** A trained component (accent colour, heavier outline). */
const trained = (id: string, x: number, y: number, label: string, extra: Extra = {}): DiagramNode => ({
  id,
  x,
  y,
  label,
  highlight: true,
  w: 1.2,
  h: 0.6,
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

/** Rows of the four routes, top to bottom. */
const ROW = [0, 1.25, 2.5, 3.75] as const
const LABEL_X = 0.5
const INPUT_X = 2.3
const ENCODER_X = 4.6
const HEAD_X = 7.7
const OUTPUT_X = 9.2

const chain = (ids: string[]): DiagramEdge[] => ids.slice(1).map((to, i) => ({ from: ids[i] ?? to, to }))

const spec: DiagramSpec = {
  unit: 40,
  nodes: [
    text('l0', LABEL_X, ROW[0], 'linear probe', { w: 2 }),
    text('x0', INPUT_X, ROW[0], '$\\xvec$', { w: 0.6 }),
    frozen('e0', ENCODER_X, ROW[0], 'pretrained encoder', { w: 3.4 }),
    trained('h0', HEAD_X, ROW[0], 'new linear head', { w: 1.8 }),
    text('y0', OUTPUT_X, ROW[0], '$\\hat y$', { w: 0.6 }),

    text('l1', LABEL_X, ROW[1], 'fine-tuning', { w: 2 }),
    text('x1', INPUT_X, ROW[1], '$\\xvec$', { w: 0.6 }),
    trained('e1', ENCODER_X, ROW[1], 'pretrained encoder, updated', { w: 3.4 }),
    trained('h1', HEAD_X, ROW[1], 'new head', { w: 1.8 }),
    text('y1', OUTPUT_X, ROW[1], '$\\hat y$', { w: 0.6 }),

    text('l2', LABEL_X, ROW[2], 'adapters, LoRA', { w: 2 }),
    text('x2', INPUT_X, ROW[2], '$\\xvec$', { w: 0.6 }),
    frozen('b2', 3.45, ROW[2], 'blocks', { w: 1.1 }),
    trained('a2', ENCODER_X, ROW[2], 'added', { w: 0.9, small: true }),
    frozen('c2', 5.75, ROW[2], 'blocks', { w: 1.1 }),
    trained('h2', HEAD_X, ROW[2], 'new head', { w: 1.8 }),
    text('y2', OUTPUT_X, ROW[2], '$\\hat y$', { w: 0.6 }),

    text('l3', LABEL_X, ROW[3], 'prompting', { w: 2 }),
    text('x3', INPUT_X, ROW[3], 'prompt, $\\xvec$', { w: 1.1 }),
    frozen('m3', 6.15, ROW[3], 'pretrained encoder and its own output head', { w: 4.9 }),
    text('y3', OUTPUT_X, ROW[3], '$\\hat y$', { w: 0.6 }),

    frozen('kF', 6.9, 5.0, 'frozen', { small: true, w: 1.3, h: 0.5 }),
    trained('kT', 8.4, 5.0, 'trained', { small: true, w: 1.3, h: 0.5 }),
  ],
  edges: [
    ...chain(['x0', 'e0', 'h0', 'y0']),
    ...chain(['x1', 'e1', 'h1', 'y1']),
    ...chain(['x2', 'b2', 'a2', 'c2', 'h2', 'y2']),
    ...chain(['x3', 'm3', 'y3']),
  ],
}

/** The routes from one pretrained model to a task, with the parameters each route trains. */
export function AdaptationRoutes() {
  return (
    <FigureFrame
      width="fill"
      height="auto"
      exportFormats={[]}
      title="What each adaptation route trains"
      caption={
        <MathText text="Four ways to adapt one pretrained model to a task with input $\xvec$ and output $\hat y$. Frozen parts are neutral and trained parts are in the accent colour. A linear probe trains only a new head on the frozen encoder's features. Fine-tuning also updates the encoder; probing then fine-tuning (LP-FT) is fine-tuning started from a trained probe's head. Adapters and LoRA keep the pretrained weights frozen and train small added modules inside the encoder, with a head. Prompting trains nothing: the task is stated in the input, as instructions or worked examples, and the model's own output head produces the answer." />
      }
    >
      <Diagram
        spec={spec}
        ariaLabel="Four rows, one per adaptation route. Linear probe: input, frozen pretrained encoder, trained new linear head, output. Fine-tuning: input, trained pretrained encoder, trained new head, output. Adapters or LoRA: input, frozen blocks, a small trained added module, frozen blocks, trained new head, output. Prompting: prompt and input, frozen pretrained model with its own output head, output. A key marks frozen and trained parts."
      />
    </FigureFrame>
  )
}
