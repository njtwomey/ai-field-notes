import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useJob,
  useParams,
  useTokens,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { useLastResult } from '../../_shared/figure'
import type { CoordinateCheckInput, CoordinateCheckResult, Layer } from '../_shared/mup'

const WIDTHS = [32, 64, 128, 256, 512, 1024]
const LOG_W = WIDTHS.map(Math.log2)
const LAYER_OPTIONS: { value: Layer; label: string }[] = [
  { value: 'input', label: 'input layer' },
  { value: 'hidden', label: 'hidden layer' },
  { value: 'output', label: 'output' },
]
const ratio = (v: readonly number[]) => (v[v.length - 1] ?? Number.NaN) / (v[0] ?? Number.NaN)

/** How far each layer's outputs move in the first Adam steps, against width, under SP and µP. */
export function CoordinateCheck() {
  const t = useTokens()
  const { values, set } = useParams({ learningRate: 0.01, steps: 1, logBase: 6, layer: 'hidden' as Layer, seed: 1 })
  const baseWidth = 2 ** Math.round(values.logBase)
  const input: CoordinateCheckInput = useMemo(
    () => ({ learningRate: values.learningRate, steps: values.steps, baseWidth, widths: WIDTHS, seed: values.seed }),
    [values.learningRate, values.steps, baseWidth, values.seed],
  )
  const stages = useMemo(
    () => [
      contentStage<undefined, CoordinateCheckResult>({
        name: 'training networks of six widths',
        module: 'training-and-analysis/_shared/mup',
        fn: 'check',
        input: () => input,
      }),
    ],
    [input],
  )
  const job = useJob<CoordinateCheckResult>({ stages, inputs: [input] })
  const result = useLastResult(job.phase === 'done' ? job.result : undefined)
  const stale = job.phase === 'running'
  const sp = result?.sp[values.layer] ?? []
  const mup = result?.mup[values.layer] ?? []

  const build = useCallback(
    (fig: Figure) => {
      const first = sp[0]
      const reference = first === undefined ? [] : WIDTHS.map((w) => first * (w / (WIDTHS[0] ?? 1)))
      return cartesian(
        [
          lines([
            ...(reference.length > 0
              ? [{ name: 'proportional to $n$', x: LOG_W, y: reference, colour: t.muted, dash: 'dashed' as const }]
              : []),
            ...(sp.length === WIDTHS.length
              ? [
                  {
                    name: 'standard parameterisation',
                    x: LOG_W,
                    y: sp,
                    colour: t.tab3,
                    width: 2,
                    markers: true,
                    opacity: stale ? 0.4 : 1,
                  },
                ]
              : []),
            ...(mup.length === WIDTHS.length
              ? [{ name: 'µP', x: LOG_W, y: mup, colour: t.tab0, width: 2, markers: true, opacity: stale ? 0.4 : 1 }]
              : []),
          ]),
        ],
        {
          figure: fig,
          x: { label: 'width $n$', limits: [5, 10], ticks: { interval: 1 }, format: (v) => formatNumber(2 ** v) },
          y: { label: 'RMS change of the layer output', scale: 'log', limits: [1e-3, 1e2] },
        },
      )
    },
    [sp, mup, stale, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A coordinate check: update size against width"
      purpose="Compare how far each layer's outputs move in the first Adam steps as the network widens, under the standard parameterisation and under µP."
      caption={`Networks with 8 inputs, two ReLU layers of width $n$ and 4 outputs, trained in the worker by Adam on squared error against random targets, for the chosen number of steps on one batch of 64 Gaussian inputs. Each curve is the root-mean-square change, over the batch and the coordinates, of one layer's output between initialisation and the last step: the first hidden layer's features (input layer), the second's (hidden layer) or the network's output. Under the standard parameterisation every matrix has initial variance 1/fan-in and the same learning rate; the hidden layer's change then grows in proportion to $n$ (the dashed line has slope 1) and the output's faster still. Under µP the hidden and output learning rates are scaled by $n_0/n$ and the output initialisation shrinks with width; every layer's change stays roughly flat. The input layer's fan-in is fixed at 8, so it moves the same amount under both. At the base width $n_0$ the two parameterisations coincide; drag the vertical line to move it. With more steps under SP, the widest networks overshoot and their changes oscillate.${stale ? ` (Training: ${Math.round(100 * job.progress)}%.)` : ''}${job.phase === 'error' ? ` (The training failed: ${String(job.error)}.)` : ''}`}
      controls={
        <>
          <Choice
            label="layer"
            value={values.layer}
            options={LAYER_OPTIONS}
            onChange={(v) => set({ layer: v })}
            width="auto"
          />
          <NumberField
            label="base learning rate"
            value={values.learningRate}
            onChange={(v) => set({ learningRate: v })}
            min={1e-4}
            max={0.1}
            log
            ladder={[0.001, 0.003, 0.01, 0.03]}
          />
          <NumberField
            label="Adam steps"
            value={values.steps}
            onChange={(v) => set({ steps: Math.max(1, Math.round(v)) })}
            min={1}
            max={10}
            step={1}
            integer
            ladder={[1, 2, 3, 5]}
          />
          <NumberField
            label="seed"
            value={values.seed}
            onChange={(v) => set({ seed: Math.max(0, Math.round(v)) })}
            min={0}
            max={999}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'base width n₀', value: String(baseWidth) },
        {
          label: 'width 1024 / width 32, SP',
          value: sp.length > 0 ? `${formatNumber(ratio(sp), { digits: 3 })}×` : '…',
        },
        {
          label: 'width 1024 / width 32, µP',
          value: mup.length > 0 ? `${formatNumber(ratio(mup), { digits: 3 })}×` : '…',
        },
        {
          label: 'hidden learning rate at $n = 1024$, µP',
          value: formatNumber((values.learningRate * baseWidth) / 1024, { digits: 3 }),
        },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 300}
        narrowAspect={1.2}
        build={build}
        overlay={
          <DraggableLine
            axis="x"
            value={Math.round(values.logBase)}
            onChange={(v) => set({ logBase: Math.min(10, Math.max(5, Math.round(v))) })}
            min={5}
            max={10}
            step={1}
            label="base width $n_0$"
            colour={t.tab1}
          />
        }
      />
    </FigureFrame>
  )
}
