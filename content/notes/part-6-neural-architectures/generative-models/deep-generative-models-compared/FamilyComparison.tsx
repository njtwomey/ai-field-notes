import { useCallback, useEffect, useMemo, useState } from 'react'
import { cartesian, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useJob, useParams, useTokens, Select } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import {
  FAMILIES,
  type Family,
  type FamilyDataset,
  type FamilyInput,
  type FamilyResult,
  type LikelihoodKind,
} from '../_shared/family-runs'

const DATASETS: { value: FamilyDataset; label: string }[] = [
  { value: 'ring', label: 'Eight Gaussians on a ring' },
  { value: 'moons', label: 'Two moons' },
]

const LABELS: Record<Family, string> = {
  vae: 'Variational autoencoder',
  flow: 'Normalising flow (RealNVP)',
  gan: 'Generative adversarial network',
  ebm: 'Energy-based model',
  diffusion: 'Diffusion model (DDPM)',
  'flow-matching': 'Flow matching',
}

/** How a family's held-out score is computed, for the table. */
function likelihoodLabel(family: Family, kind: LikelihoodKind): string {
  if (kind === 'exact') return family === 'flow-matching' ? 'exact (ODE)' : 'exact'
  if (kind === 'bound') return family === 'vae' ? 'bound (ELBO)' : 'bound (VLB)'
  return kind === 'grid' ? 'grid-normalised' : 'none'
}

/** The last finished result of a job, kept while a new one runs. */
function useLastResult<R>(result: R | undefined): R | undefined {
  const [held, setHeld] = useState(result)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

/** Where one family's job is: its last result and whether a new run is under way. */
interface FamilyState {
  readonly result: FamilyResult | undefined
  readonly running: boolean
  readonly progress: number
}

/** One family: its own training job in the stage worker and its panel of samples over the data. */
function FamilyPanel({
  family,
  input,
  onState,
}: {
  family: Family
  input: FamilyInput
  onState: (family: Family, state: FamilyState) => void
}) {
  const t = useTokens()
  const stages = useMemo(
    () => [
      contentStage<undefined, FamilyResult>({
        name: `training the ${LABELS[family].toLowerCase()}`,
        module: 'generative-models/_shared/family-runs',
        fn: 'trainFamily',
        input: () => ({ ...input, family }),
      }),
    ],
    [input, family],
  )
  const job = useJob<FamilyResult>({ stages, inputs: [input] })
  const result = useLastResult(job.phase === 'done' ? job.result : undefined)
  const running = job.phase === 'running'
  useEffect(() => {
    onState(family, { result, running, progress: job.progress })
  }, [family, result, running, job.progress, onState])

  const build = useCallback(
    (fig: Figure) => {
      const box = result?.box ?? 3.5
      const data = result?.data ?? []
      const samples = result?.run.samples ?? []
      const series = [
        {
          name: 'training data',
          x: data.map((p) => p[0] ?? 0),
          y: data.map((p) => p[1] ?? 0),
          colour: t.muted,
          size: 3,
        },
        {
          name: 'samples',
          x: samples.map((p) => p[0] ?? 0),
          y: samples.map((p) => p[1] ?? 0),
          colour: t.tab0,
          size: 3,
        },
      ].filter((s) => s.x.length > 0)
      return cartesian(series.length > 0 ? [points(series)] : [], {
        figure: fig,
        title: running ? `${LABELS[family]} (training ${Math.round(100 * job.progress)}%)` : LABELS[family],
        aspect: 'equal',
        x: { label: '$x_1$', limits: [-box, box] },
        y: { label: '$x_2$', limits: [-box, box] },
      })
    },
    [result, running, job.progress, family, t],
  )
  return <ResponsiveChart className="min-w-0" square build={build} />
}

const seconds = (ms: number) => `${formatNumber(ms / 1000)} s`

export function FamilyComparison() {
  const { values, set } = useParams({ dataset: 'ring' as FamilyDataset, steps: 1000, seed: 0 })
  const input: FamilyInput = useMemo(
    () => ({ dataset: values.dataset, steps: values.steps, seed: values.seed }),
    [values.dataset, values.steps, values.seed],
  )
  const [states, setStates] = useState<Partial<Record<Family, FamilyState>>>({})
  const onState = useCallback((family: Family, state: FamilyState) => {
    setStates((prev) => {
      const old = prev[family]
      if (old && old.result === state.result && old.running === state.running && old.progress === state.progress)
        return prev
      return { ...prev, [family]: state }
    })
  }, [])

  const done = FAMILIES.filter((f) => states[f]?.result && !states[f]?.running).length
  const reference = FAMILIES.map((f) => states[f]?.result?.referenceNll).find((v) => v !== undefined)

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Six families of deep generative model fitted to the same data"
      controls={
        <>
          <Select
            label="Training data"
            value={values.dataset}
            options={DATASETS}
            onChange={(v) => set({ dataset: v })}
          />
          <NumberField
            label="Updates per model"
            value={values.steps}
            onChange={(v) => set({ steps: v })}
            min={50}
            max={5000}
            step={50}
            integer
            ladder={[250, 500, 1000, 2000]}
          />
          <NumberField
            label="Seed"
            value={values.seed}
            onChange={(v) => set({ seed: v })}
            min={0}
            max={99}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'Models trained', value: `${done} / ${FAMILIES.length}` },
        {
          label: 'True density, held-out NLL',
          value: reference === undefined ? '—' : `${formatNumber(reference)} nats`,
        },
      ]}
      caption="Each panel trains one model of about the same size (two hidden layers) on 512 points, with minibatches of 128 and the number of updates set above, in its own background worker; a panel fills in when its model finishes. Grey points are the training data and blue points 400 samples from the model. The table scores each model on 512 held-out points: the negative log-likelihood in nats per point (exact, an upper bound, normalised on a grid, or not available), the network evaluations per sample, the training time on this machine, the share of samples in the data's high-density region (precision) and the number of modes that receive their share of those samples (coverage). Nothing on the charts can be dragged."
    >
      <div className="grid grid-cols-2 gap-3 lg:grid-cols-3">
        {FAMILIES.map((family) => (
          <FamilyPanel key={family} family={family} input={input} onState={onState} />
        ))}
      </div>
      {/* not-prose and the size on the wrapper: the note's prose table rule sets the table's own size (0.95em). */}
      <div className="not-prose mt-4 overflow-x-auto font-sans text-xs">
        <table className="w-full">
          <thead className="text-muted-foreground">
            <tr className="border-b">
              <th className="py-1 text-left font-normal">model</th>
              <th className="py-1 text-left font-normal">likelihood</th>
              <th className="py-1 text-right font-normal">held-out NLL (nats)</th>
              <th className="py-1 text-right font-normal">evaluations per sample</th>
              <th className="py-1 text-right font-normal">training time</th>
              <th className="py-1 text-right font-normal">precision</th>
              <th className="py-1 text-right font-normal">modes covered</th>
            </tr>
          </thead>
          <tbody className="font-mono tabular-nums">
            {FAMILIES.map((family) => {
              const run = states[family]?.result?.run
              return (
                <tr key={family} className="border-b border-border/50">
                  <td className="py-1 font-sans text-muted-foreground">{LABELS[family]}</td>
                  <td className="py-1 font-sans">{run ? likelihoodLabel(family, run.likelihood) : '—'}</td>
                  <td className="py-1 text-right">{run && run.nll !== null ? formatNumber(run.nll) : '—'}</td>
                  <td className="py-1 text-right">{run ? String(run.passes) : '—'}</td>
                  <td className="py-1 text-right whitespace-nowrap">{run ? seconds(run.trainMs) : '—'}</td>
                  <td className="py-1 text-right">{run ? formatNumber(run.precision) : '—'}</td>
                  <td className="py-1 text-right">{run ? `${run.modes.hit} / ${run.modes.total}` : '—'}</td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>
    </FigureFrame>
  )
}
