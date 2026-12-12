import { FigureFrame, Choice, useParams } from 'omai-render/react'
import { Diagram } from '@/components/diagram/Diagram'
import type { DiagramNode, DiagramSpec } from '@/components/diagram/types'

type Stage = 'align' | 'instruct' | 'single' | 'encoder'
type Part = 'encoder' | 'projector' | 'model'

const STAGES: { value: Stage; label: string }[] = [
  { value: 'align', label: 'stage 1: alignment' },
  { value: 'instruct', label: 'stage 2: instruction tuning' },
  { value: 'single', label: 'single stage' },
  { value: 'encoder', label: 'encoder unfrozen' },
]

/** What each recipe trains, the data it sees and a typical learning rate (LLaVA-1.5 for the first two). */
const RECIPE: Record<Stage, { trained: Part[]; data: string; rate: string }> = {
  align: { trained: ['projector'], data: '558K image-caption pairs, 1 epoch', rate: 'learning rate 1e-3' },
  instruct: {
    trained: ['projector', 'model'],
    data: '665K image conversations and VQA, 1 epoch',
    rate: 'learning rate 2e-5',
  },
  single: { trained: ['projector', 'model'], data: 'instruction mixture only', rate: 'learning rate 2e-5' },
  encoder: {
    trained: ['encoder', 'projector', 'model'],
    data: 'instruction or interleaved data',
    rate: 'encoder rate below the rest',
  },
}

/** Parameters of LLaVA-1.5 with a 7-billion-parameter language model, in millions. */
const PARAMS: Record<Part, number> = { encoder: 304, projector: 21, model: 6740 }

function part(id: Part, x: number, label: string, trained: boolean): DiagramNode {
  return trained
    ? { id, x, y: 0, w: 2.2, h: 0.9, label, highlight: true }
    : { id, x, y: 0, w: 2.2, h: 0.9, label, tone: 'neutral' }
}

function spec(stage: Stage): DiagramSpec {
  const r = RECIPE[stage]
  const on = (p: Part) => r.trained.includes(p)
  return {
    unit: 40,
    nodes: [
      { id: 'img', x: 0, y: 0, shape: 'text', w: 1, label: 'image' },
      part('encoder', 2.2, 'vision encoder', on('encoder')),
      part('projector', 5.4, 'MLP projector', on('projector')),
      part('model', 8.8, 'language model', on('model')),
      { id: 'txt', x: 8.8, y: 1.35, shape: 'text', w: 2.2, small: true, label: 'prompt tokens' },
      { id: 'out', x: 11.6, y: 0, shape: 'text', w: 1.6, label: 'response' },
      { id: 'pe', x: 2.2, y: -0.9, shape: 'text', w: 2.2, small: true, label: '304M' },
      { id: 'pp', x: 5.4, y: -0.9, shape: 'text', w: 2.2, small: true, label: '21M' },
      { id: 'pm', x: 8.8, y: -0.9, shape: 'text', w: 2.2, small: true, label: '6.7B' },
      { id: 'data', x: 5.4, y: 2.3, shape: 'text', w: 9, small: true, label: `${r.data}; ${r.rate}` },
    ],
    edges: [
      { from: 'img', to: 'encoder' },
      { from: 'encoder', to: 'projector' },
      { from: 'projector', to: 'model' },
      { from: 'txt', to: 'model' },
      { from: 'model', to: 'out' },
    ],
  }
}

/** Which parts each training stage of a projector-connected model updates. */
export function TrainingStages() {
  const { values, set } = useParams({ stage: 'align' as Stage })
  const r = RECIPE[values.stage]
  const trained = r.trained.reduce((s, p) => s + PARAMS[p], 0)
  return (
    <FigureFrame
      width="fill"
      height="auto"
      exportFormats={[]}
      title="What each stage trains"
      caption="A LLaVA-1.5-style model: a CLIP ViT-L/14 encoder at 336 pixels (about 304 million parameters), a two-layer MLP projector (21 million) and a 7-billion-parameter language model. Trained parts are in the accent colour, frozen parts neutral. Stage 1 trains only the projector on captions; stage 2 also trains the language model on instruction data at a learning rate 50 times smaller. A single-stage recipe skips stage 1. Unfreezing the encoder lets it adapt to the language model's needs, at the risk of damaging its pretrained features. Choose a recipe to see what it updates."
      controls={
        <Choice label="recipe" value={values.stage} options={STAGES} onChange={(v) => set({ stage: v })} width="auto" />
      }
      readouts={[
        { label: 'trained parameters', value: trained >= 1000 ? `${(trained / 1000).toFixed(2)} B` : `${trained} M` },
        {
          label: 'share of the model',
          value: `${((100 * trained) / (PARAMS.encoder + PARAMS.projector + PARAMS.model)).toFixed(1)}%`,
        },
      ]}
    >
      <Diagram
        spec={spec(values.stage)}
        ariaLabel={`Image into a vision encoder, an MLP projector and a language model that also reads the prompt tokens and writes the response. Trained in this recipe: ${r.trained.join(', ')}.`}
      />
    </FigureFrame>
  )
}
