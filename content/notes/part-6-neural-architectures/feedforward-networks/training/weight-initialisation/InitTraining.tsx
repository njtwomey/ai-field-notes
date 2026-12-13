import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useJob, useParams, useTokens, Select } from 'omai-render/react'
import { formatNumber, type Tokens } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { decades } from '../_shared/heldAxes'
import {
  FLOW_INIT_LABEL,
  FLOW_INITS,
  N_TRAIN,
  type FlowActivation,
  type FlowData,
  type FlowInput,
  type FlowStudy,
} from '../_shared/gradient-flow-run'

const WIDTH = 32

const ACTIVATIONS: { value: FlowActivation; label: string }[] = [
  { value: 'relu', label: 'ReLU' },
  { value: 'tanh', label: 'tanh' },
  { value: 'sigmoid', label: 'sigmoid' },
]
const DATA: { value: FlowData; label: string }[] = [
  { value: 'moons', label: 'two moons' },
  { value: 'spirals', label: 'two spirals' },
]

const slotColour = (t: Tokens, k: number): string => [t.tab0, t.tab1, t.tab2][k] ?? t.fg

/** The same deep network trained from three initialisations: loss curves and gradient norms at the start. */
export function InitTraining() {
  const t = useTokens()
  const { values, set } = useParams({
    activation: 'relu' as FlowActivation,
    data: 'moons' as FlowData,
    depth: 10,
    steps: 150,
    learningRate: 0.05,
    seed: 1,
  })
  const input = useMemo(
    (): FlowInput => ({
      configs: FLOW_INITS.map((init) => ({ activation: values.activation, init })),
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
  const [last, setLast] = useState<FlowStudy | undefined>(undefined)
  const finished = job.phase === 'done' ? job.result : undefined
  if (finished !== undefined && finished !== last) setLast(finished)
  const runs = (finished ?? last)?.runs ?? []
  const status =
    job.phase === 'running'
      ? `training… ${Math.round(100 * job.progress)}%`
      : job.phase === 'error'
        ? `training failed: ${String(job.error)}`
        : 'done'

  const buildLoss = useCallback(
    (fig: Figure) => {
      const all = runs.flatMap((r) => r.losses).filter(Number.isFinite)
      return cartesian(
        runs.length > 0
          ? [
              lines(
                runs.map((r, k) => ({
                  name: FLOW_INIT_LABEL[r.config.init],
                  x: r.losses.map((_, s) => s),
                  y: r.losses,
                  colour: slotColour(t, k),
                })),
              ),
            ]
          : [],
        {
          figure: fig,
          x: { label: 'step', limits: [0, values.steps] },
          // 5% above the highest loss, so a spike's peak shows as a peak rather than meeting the frame.
          y: { label: 'training cross-entropy', limits: [0, 1.05 * Math.max(1, ...all)] },
        },
      )
    },
    [runs, values.steps, t],
  )

  const buildNorms = useCallback(
    (fig: Figure) => {
      const start = runs.map((r) => r.gradNorms[0] ?? [])
      return cartesian(
        runs.length > 0
          ? [
              lines(
                runs.map((r, k) => ({
                  name: FLOW_INIT_LABEL[r.config.init],
                  x: (start[k] ?? []).map((_, l) => l + 1),
                  y: (start[k] ?? []).map((v) => Math.max(v, 1e-300)),
                  colour: slotColour(t, k),
                })),
              ),
            ]
          : [],
        {
          figure: fig,
          x: { label: 'layer $l$ (1 = input side)', limits: [1, values.depth + 1] },
          y: {
            label: '$\\|\\partial L/\\partial W_l\\|$ at step 0',
            scale: 'log',
            limits: decades(start.flat(), [1e-3, 1]),
          },
        },
      )
    },
    [runs, values.depth, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Training from three initialisations"
      caption={`The same network, ${values.depth} hidden layers of width ${WIDTH} with zero biases, trained on ${N_TRAIN} points by full-batch gradient descent with momentum 0.9 from three initialisations whose weights are scaled copies of one draw: a fixed standard deviation of 0.01, Xavier (variance $2/(n_{\\mathrm{in}} + n_{\\mathrm{out}})$) and He (variance $2/n_{\\mathrm{in}}$). Left: the training loss. Right: the gradient norm of each layer's weights at step 0, on a log scale. The fixed 0.01 scale shrinks the signal by a factor of at most $0.01 \\cdot \\sqrt{32} \\approx 0.06$ per layer, so its gradients start below $10^{-12}$ and the loss stays at $\\ln 2$, the loss of a constant prediction. With ReLU, Xavier starts with gradients tens of times smaller than He and trains more slowly.`}
      controls={
        <>
          <Select
            label="activation"
            value={values.activation}
            options={ACTIVATIONS}
            onChange={(v) => set({ activation: v })}
          />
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
            ladder={[50, 150, 500]}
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
        ...runs.map((r) => ({
          label: `${FLOW_INIT_LABEL[r.config.init]}: final loss, test accuracy`,
          value: `${formatNumber(r.losses[r.losses.length - 1] ?? NaN)}, ${formatNumber(r.testAccuracy)}`,
        })),
        { label: 'status', value: status },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={720 / 340} narrowAspect={350 / 300} build={buildLoss} />
        <ResponsiveChart className="min-w-0" aspect={720 / 340} narrowAspect={350 / 300} build={buildNorms} />
      </div>
    </FigureFrame>
  )
}
