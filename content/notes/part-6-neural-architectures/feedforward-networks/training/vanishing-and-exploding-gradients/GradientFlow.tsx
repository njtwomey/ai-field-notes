import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useJob, useParams, useTokens, Select } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { decades } from '../_shared/heldAxes'
import {
  FLOW_INIT_LABEL,
  FLOW_INITS,
  N_TRAIN,
  type FlowActivation,
  type FlowData,
  type FlowInit,
  type FlowInput,
  type FlowStudy,
} from '../_shared/gradient-flow-run'

const WIDTH = 32

const ACTIVATIONS: { value: FlowActivation; label: string }[] = [
  { value: 'sigmoid', label: 'sigmoid' },
  { value: 'tanh', label: 'tanh' },
  { value: 'relu', label: 'ReLU' },
]
const INITS = FLOW_INITS.map((value) => ({ value, label: FLOW_INIT_LABEL[value] }))
const DATA: { value: FlowData; label: string }[] = [
  { value: 'moons', label: 'two moons' },
  { value: 'spirals', label: 'two spirals' },
]

/** Per-layer weight-gradient norms of a deep network over training, beside its training loss. */
export function GradientFlow() {
  const t = useTokens()
  const { values, set } = useParams({
    activation: 'sigmoid' as FlowActivation,
    init: 'xavier' as FlowInit,
    data: 'moons' as FlowData,
    depth: 10,
    steps: 300,
    learningRate: 0.05,
    seed: 1,
  })
  const input = useMemo(
    (): FlowInput => ({
      configs: [{ activation: values.activation, init: values.init }],
      data: values.data,
      depth: values.depth,
      width: WIDTH,
      steps: values.steps,
      learningRate: values.learningRate,
      seed: values.seed,
    }),
    [values],
  )
  const stages = useMemo(
    () => [
      contentStage<undefined, FlowStudy>({
        name: 'training',
        module: 'training/_shared/gradient-flow-run',
        fn: 'study',
        input: () => input,
      }),
    ],
    [input],
  )
  const job = useJob<FlowStudy>({ stages, inputs: [input] })
  // Keep showing the last finished study while the next one trains.
  const [last, setLast] = useState<FlowStudy | undefined>(undefined)
  const finished = job.phase === 'done' ? job.result : undefined
  if (finished !== undefined && finished !== last) setLast(finished)
  const run = (finished ?? last)?.runs[0]
  const status =
    job.phase === 'running'
      ? `training… ${Math.round(100 * job.progress)}%`
      : job.phase === 'error'
        ? `training failed: ${String(job.error)}`
        : 'done'

  // Three readouts: the start, the middle and the end of training.
  const shown = useMemo(() => {
    if (!run || run.gradNorms.length === 0) return []
    const n = run.gradNorms.length
    const picks = [...new Set([0, Math.floor((n - 1) / 2), n - 1])]
    return picks.map((i, k) => ({
      step: run.readSteps[i] ?? 0,
      norms: run.gradNorms[i] ?? [],
      colour: [t.tab0, t.tab1, t.tab2][k] ?? t.fg,
    }))
  }, [run, t])

  const buildNorms = useCallback(
    (fig: Figure) => {
      const range = decades(
        shown.flatMap((s) => s.norms),
        [1e-3, 1],
      )
      return cartesian(
        shown.length > 0
          ? [
              lines(
                shown.map((s) => ({
                  name: `step ${s.step}`,
                  x: s.norms.map((_, l) => l + 1),
                  y: s.norms.map((v) => Math.max(v, 1e-300)),
                  colour: s.colour,
                })),
              ),
            ]
          : [],
        {
          figure: fig,
          x: { label: 'layer $l$ (1 = input side)', limits: [1, values.depth + 1] },
          y: { label: '$\\|\\partial L/\\partial W_l\\|$', scale: 'log', limits: range },
        },
      )
    },
    [shown, values.depth],
  )

  const buildLoss = useCallback(
    (fig: Figure) => {
      const losses = run?.losses ?? []
      const steps = losses.map((_, s) => s)
      return cartesian(
        [
          lines([
            {
              name: 'chance, $\\ln 2$',
              x: [0, values.steps],
              y: [Math.LN2, Math.LN2],
              colour: t.muted,
              dash: 'dashed',
            },
          ]),
          ...(losses.length > 0 ? [lines([{ name: 'training loss', x: steps, y: losses, colour: t.tab0 }])] : []),
        ],
        {
          figure: fig,
          x: { label: 'step', limits: [0, values.steps] },
          y: { label: 'cross-entropy $L$', limits: [0, Math.max(1, ...losses.filter(Number.isFinite))] },
        },
      )
    },
    [run, values.steps, t],
  )

  const first = run?.gradNorms[0] ?? []
  const ratio = first.length > 1 ? (first[0] ?? 0) / (first[first.length - 1] ?? 1) : undefined

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Gradient norm by layer during training"
      caption={`A network with ${values.depth} hidden layers of width ${WIDTH}, trained on ${N_TRAIN} points of ${values.data === 'moons' ? 'two moons' : 'two spirals'} by full-batch gradient descent with momentum 0.9. Left: the Frobenius norm of the gradient of the training loss with respect to each layer's weight matrix, at the start, the middle and the end of training, on a log scale; layer 1 takes the input and the last layer produces the logits. Right: the training loss, with the loss of a constant prediction, $\\ln 2$, dashed. With sigmoid units the gradient shrinks by a factor of about 4 per layer, so the first layers receive updates millions of times smaller than the last, and the loss stalls near $\\ln 2$. ReLU with He initialisation keeps the norms within a factor of a few across depth.`}
      controls={
        <>
          <Select
            label="activation"
            value={values.activation}
            options={ACTIVATIONS}
            onChange={(v) => set({ activation: v })}
          />
          <Select label="initialisation" value={values.init} options={INITS} onChange={(v) => set({ init: v })} />
          <Select label="data" value={values.data} options={DATA} onChange={(v) => set({ data: v })} />
          <NumberField
            label="hidden layers"
            value={values.depth}
            onChange={(v) => set({ depth: v })}
            min={1}
            max={20}
            integer
            ladder={[2, 5, 10, 15, 20]}
          />
          <NumberField
            label="steps"
            value={values.steps}
            onChange={(v) => set({ steps: v })}
            min={10}
            max={2000}
            integer
            ladder={[100, 300, 1000]}
          />
          <NumberField
            label="learning rate"
            value={values.learningRate}
            onChange={(v) => set({ learningRate: v })}
            min={1e-3}
            max={1}
            log
            ladder={[0.01, 0.03, 0.05, 0.1, 0.3]}
          />
          <NumberField label="seed" value={values.seed} onChange={(v) => set({ seed: v })} min={0} max={999} integer />
        </>
      }
      readouts={[
        {
          label: '$\\|\\partial L/\\partial W_1\\| / \\|\\partial L/\\partial W_{\\mathrm{out}}\\|$ at step 0',
          value: ratio === undefined ? '…' : formatNumber(ratio),
        },
        { label: 'final training loss', value: run ? formatNumber(run.losses[run.losses.length - 1] ?? NaN) : '…' },
        { label: 'test accuracy', value: run ? formatNumber(run.testAccuracy) : '…' },
        { label: 'status', value: status },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={720 / 340} narrowAspect={350 / 300} build={buildNorms} />
        <ResponsiveChart className="min-w-0" aspect={720 / 340} narrowAspect={350 / 300} build={buildLoss} />
      </div>
    </FigureFrame>
  )
}
