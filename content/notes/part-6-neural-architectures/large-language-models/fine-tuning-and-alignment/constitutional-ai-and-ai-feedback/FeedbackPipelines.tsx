import { useMemo } from 'react'
import { FigureFrame, useParams, Choice } from 'omai-render/react'
import { Diagram } from '@/components/diagram/Diagram'
import type { DiagramEdge, DiagramNode, DiagramSpec } from '@/components/diagram/types'

type Pipeline = 'rlhf' | 'cai' | 'direct'
const PIPELINES: { value: Pipeline; label: string }[] = [
  { value: 'rlhf', label: 'RLHF' },
  { value: 'cai', label: 'constitutional AI' },
  { value: 'direct', label: 'direct RLAIF' },
]

/** A step done by people: neutral and dashed. */
const human = (id: string, x: number, y: number, label: string): DiagramNode => ({
  id,
  x,
  y,
  label,
  tone: 'neutral',
  dashed: true,
  w: 2.3,
  h: 0.9,
})
/** A step done by a model. */
const model = (id: string, x: number, y: number, label: string): DiagramNode => ({
  id,
  x,
  y,
  label,
  tone: 0,
  w: 2.3,
  h: 0.9,
})
/** A model that is trained. */
const trained = (id: string, x: number, y: number, label: string): DiagramNode => ({
  id,
  x,
  y,
  label,
  highlight: true,
  w: 2.3,
  h: 0.9,
})
const data = (id: string, x: number, y: number, label: string): DiagramNode => ({
  id,
  x,
  y,
  label,
  shape: 'pill',
  tone: 'ink',
  small: true,
  w: 2.1,
  h: 0.6,
})
const stage = (id: string, y: number, label: string): DiagramNode => ({
  id,
  x: -1.9,
  y,
  shape: 'text',
  label,
  small: true,
  w: 1.4,
})

/** Rows of the two stages. */
const Y1 = 0
const Y2 = 2.6

function spec(pipeline: Pipeline): DiagramSpec {
  const nodes: DiagramNode[] = [stage('s1', Y1, 'supervised\nstage'), stage('s2', Y2, 'preference\nstage')]
  const edges: DiagramEdge[] = []
  if (pipeline === 'rlhf') {
    nodes.push(
      data('p1', 0.4, Y1, 'prompts'),
      human('demo', 3.3, Y1, 'people write\nresponses'),
      trained('sft', 6.4, Y1, 'supervised\nfine-tuning'),
      model('pair', 0.4, Y2, 'policy samples\ntwo responses'),
      human('label', 3.3, Y2, 'people choose\nthe better one'),
      trained('rm', 6.4, Y2, 'reward model\n(Bradley–Terry)'),
      trained('rl', 9.5, Y2, 'RL against the\nreward model'),
    )
    edges.push(
      { from: 'p1', to: 'demo' },
      { from: 'demo', to: 'sft' },
      {
        from: 'sft:s',
        to: 'pair:n',
        via: [
          [6.4, 1.3],
          [0.4, 1.3],
        ],
      },
      { from: 'pair', to: 'label' },
      { from: 'label', to: 'rm' },
      { from: 'rm', to: 'rl' },
    )
  } else {
    nodes.push(
      data('rules', 5.0, -1.7, 'constitution: principles'),
      data('p1', 0.0, Y1, 'prompts'),
      model('init', 2.4, Y1, 'model drafts\na response'),
      model('crit', 5.0, Y1, 'model critiques\nby a principle'),
      model('rev', 7.6, Y1, 'model revises\nthe response'),
      trained('sft', 10.4, Y1, 'supervised\nfine-tuning'),
      model('pair', 0.4, Y2, 'policy samples\ntwo responses'),
    )
    edges.push(
      { from: 'p1', to: 'init' },
      { from: 'init', to: 'crit' },
      { from: 'crit', to: 'rev' },
      { from: 'rev:n', to: 'crit:n', route: 'curve', bend: 0.7, label: 'repeat', labelOffset: 0.15 },
      { from: 'rev', to: 'sft' },
      { from: 'rules:s', to: 'crit:n', dashed: true, tone: 0 },
      {
        from: 'sft:s',
        to: 'pair:n',
        via: [
          [10.4, 1.3],
          [0.4, 1.3],
        ],
      },
    )
    if (pipeline === 'cai') {
      nodes.push(
        model('judge', 3.3, Y2, 'feedback model\npicks by a principle'),
        human('help', 6.4, Y2 + 1.6, 'people label\nhelpfulness'),
        trained('rm', 6.4, Y2, 'preference model\n(soft labels)'),
        trained('rl', 9.5, Y2, 'RL against the\npreference model'),
      )
      edges.push(
        { from: 'pair', to: 'judge' },
        { from: 'judge', to: 'rm' },
        { from: 'help', to: 'rm' },
        { from: 'rm', to: 'rl' },
      )
    } else {
      nodes.push(
        model('judge', 3.3, Y2, 'language model\nscores 1 to 10'),
        trained('rl', 6.4, Y2, 'RL against the\nscore'),
      )
      edges.push({ from: 'pair', to: 'judge' }, { from: 'judge', to: 'rl', label: 'reward' })
    }
    edges.push({
      from: 'rules:e',
      to: 'judge:n',
      via: [
        [12.0, -1.7],
        [12.0, 1.8],
        [3.3, 1.8],
      ],
      dashed: true,
      tone: 0,
    })
  }
  return { unit: 40, nodes, edges }
}

const CAPTIONS: Record<Pipeline, string> = {
  rlhf: 'Reinforcement learning from human feedback, as in InstructGPT. People write the demonstrations of the supervised stage and choose the better of two responses in the preference stage (dashed grey boxes). A reward model fitted to their choices then scores the policy during reinforcement learning.',
  cai: "Constitutional AI. People write the constitution, a short list of principles, and in Bai et al.'s version they still label helpfulness (dashed grey box). In the supervised stage the model drafts a response to a harmful prompt, critiques it against a principle drawn at random, and revises it, several times over; the revisions become fine-tuning data. In the preference stage a feedback model reads a principle and two responses and states which is better, and its normalised probabilities are soft labels for the preference model.",
  direct:
    'Direct reinforcement learning from AI feedback (d-RLAIF). The preference model is dropped: an off-the-shelf language model rates each sampled response from 1 to 10 during reinforcement learning, and the rating is the reward. The rater is never trained, so it does not go stale as the policy moves, and no preference labels are collected.',
}

export function FeedbackPipelines() {
  const { values: state, set } = useParams({ pipeline: 'cai' as Pipeline })
  const { pipeline } = state
  const diagram = useMemo(() => spec(pipeline), [pipeline])
  return (
    <FigureFrame
      width="fill"
      height="auto"
      exportFormats={[]}
      title="Who supplies the feedback"
      caption={`${CAPTIONS[pipeline]} Solid boxes are steps a model performs, boxes drawn in the accent colour with a heavier outline are the models being trained, and dashed grey boxes are steps people perform. Choose a pipeline to compare.`}
      controls={<Choice label="pipeline" value={pipeline} options={PIPELINES} onChange={(v) => set({ pipeline: v })} />}
    >
      <Diagram
        spec={diagram}
        ariaLabel={`The ${PIPELINES.find((p) => p.value === pipeline)?.label} pipeline: a supervised stage above a preference stage, with the steps people perform drawn dashed and grey.`}
      />
    </FigureFrame>
  )
}
