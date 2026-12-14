import { useCallback, useMemo, useState } from 'react'
import palette from '@design/palette.json'
import { cartesian, heatmap, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useJob, useParams, useTokens, Select } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import type { ArFit, ArResult, ArTarget } from './autoregressive.stage'

const TARGETS: { value: ArTarget; label: string }[] = [
  { value: 'banana', label: 'banana' },
  { value: 'mixture', label: 'eight Gaussians' },
  { value: 'rings', label: 'two rings' },
]

/** The last finished result of a job, kept while a new one runs. */
function useLastResult<R>(result: R | undefined): R | undefined {
  const [held, setHeld] = useState(result)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

type Panel = 'truth' | 'maf' | 'iaf'
const TITLES: Record<Panel, string> = {
  truth: 'Target density and training samples',
  maf: 'MAF: maximum likelihood on samples',
  iaf: 'IAF: reverse KL on the log density',
}

/**
 * MAF and IAF of the same depth fitted to one 2-D target in the stage worker: MAF by maximum likelihood on samples,
 * IAF by the reverse KL divergence to the exact log density, each drawn as its density with its own samples.
 */
export function AutoregressiveFlowFit() {
  const { values, set } = useParams({ target: 'banana' as ArTarget, layers: 4, steps: 300, rate: 0.005 })
  const t = useTokens()
  const { target, layers, steps, rate } = values

  const stages = useMemo(
    () => [
      contentStage<undefined, ArResult>({
        name: 'training MAF and IAF',
        module: 'autoregressive-flows/autoregressive',
        fn: 'trainAutoregressiveFlows',
        input: () => ({ target, layers, steps, rate, seed: 0 }),
      }),
    ],
    [target, layers, steps, rate],
  )
  const job = useJob<ArResult>({ stages, inputs: [target, layers, steps, rate] })
  const run = useLastResult(job.phase === 'done' ? job.result : undefined)

  const builder = useCallback(
    (panel: Panel) => (fig: Figure) => {
      const gx = run?.gridX ?? []
      const gy = run?.gridY ?? []
      const fit: ArFit | undefined = run ? (panel === 'truth' ? undefined : run[panel]) : undefined
      const field = run ? (panel === 'truth' ? run.truth : (fit?.density ?? [])) : []
      const dots = run ? (panel === 'truth' ? run.data : (fit?.samples ?? [])) : []
      return cartesian(
        [
          ...(field.length ? [heatmap(field, { x: gx, y: gy, ramp: palette.sequential, colourBar: false })] : []),
          ...(dots.length
            ? [
                points([
                  {
                    name: panel === 'truth' ? 'training samples' : 'flow samples',
                    x: dots.map((p) => p[0] ?? 0),
                    y: dots.map((p) => p[1] ?? 0),
                    colour: panel === 'truth' ? t.fg : panel === 'maf' ? t.tab0 : t.tab1,
                    size: 3,
                    opacity: 0.6,
                  },
                ]),
              ]
            : []),
        ],
        {
          figure: fig,
          title: TITLES[panel],
          legend: false,
          x: {
            label: '$x_1$',
            ...(gx.length ? { limits: [gx[0] ?? 0, gx[gx.length - 1] ?? 1] as [number, number] } : {}),
          },
          y: {
            label: '$x_2$',
            ...(gy.length ? { limits: [gy[0] ?? 0, gy[gy.length - 1] ?? 1] as [number, number] } : {}),
          },
        },
      )
    },
    [run, t],
  )
  const buildTruth = useMemo(() => builder('truth'), [builder])
  const buildMaf = useMemo(() => builder('maf'), [builder])
  const buildIaf = useMemo(() => builder('iaf'), [builder])

  const ll = (v: number | undefined) => (v === undefined ? '·' : `${formatNumber(v)} nats`)
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The same autoregressive flow trained two ways"
      controls={
        <>
          <Select label="target" value={target} options={TARGETS} onChange={(v) => set({ target: v })} />
          <NumberField
            label="layers $K$"
            value={layers}
            onChange={(v) => set({ layers: v })}
            min={1}
            max={8}
            step={1}
            integer
            ladder={[2, 4, 6]}
          />
          <NumberField
            label="training steps"
            value={steps}
            onChange={(v) => set({ steps: v })}
            min={20}
            max={1500}
            step={1}
            integer
            ladder={[100, 300, 600]}
          />
          <NumberField
            label="learning rate"
            value={rate}
            onChange={(v) => set({ rate: v })}
            min={0.0005}
            max={0.05}
            step={0.0005}
            ladder={[0.002, 0.005, 0.01]}
          />
        </>
      }
      readouts={[
        { label: 'held-out log-likelihood: target', value: ll(run?.truthLogLik) },
        { label: 'MAF', value: ll(run?.maf.heldOutLogLik) },
        { label: 'IAF', value: ll(run?.iaf.heldOutLogLik) },
        { label: 'passes per density (MAF, IAF)', value: `${layers}, ${2 * layers}` },
        { label: 'passes per sample (MAF, IAF)', value: `${2 * layers}, ${layers}` },
        ...(job.phase === 'running' ? [{ label: 'training', value: `${Math.round(100 * job.progress)}%` }] : []),
        ...(job.phase === 'error' ? [{ label: 'error', value: String(job.error) }] : []),
      ]}
      caption="Left: the target density with its training samples (ink). Both flows stack $K$ masked autoregressive layers, each with a MADE conditioner of two hidden layers of 16 tanh units, and reverse the two coordinates between layers. MAF (middle) is fitted by maximum likelihood to 512 samples of the target, which needs only its cheap density pass. IAF (right) never sees a sample: it draws from itself in one pass and minimises the reverse KL divergence to the target's exact log density, the setting of variational inference. Each panel shades its density and scatters 400 of its own samples (MAF blue, IAF orange). The held-out log-likelihood is the mean log density of 512 fresh target samples; on the eight Gaussians the reverse KL lets IAF settle on a few modes and assign the others almost no density, so its value falls far below MAF's. A pass is one evaluation of a layer's conditioner; with $d = 2$ coordinates the sequential direction costs $d$ passes per layer."
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
        <ResponsiveChart className="min-w-0" square build={buildTruth} />
        <ResponsiveChart className="min-w-0" square build={buildMaf} />
        <ResponsiveChart className="min-w-0" square build={buildIaf} />
      </div>
    </FigureFrame>
  )
}
