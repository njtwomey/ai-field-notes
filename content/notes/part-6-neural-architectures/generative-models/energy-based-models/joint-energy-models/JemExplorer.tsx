import { useCallback, useEffect, useMemo, useState } from 'react'
import palette from '@design/palette.json'
import { cartesian, heatmap, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  Player,
  ResponsiveChart,
  useJob,
  useParams,
  usePlayback,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { expit } from 'omai-engine/numerics/special'
import { fromStorage, logsumexp, neg, sub, take, toFlat } from 'omai-engine/tensor'
import type { JemDataset, JemInput, JemResult } from './jem.stage'

type Model = 'jem' | 'ce'
type View = 'energy' | 'prob'

const DATASETS: { value: JemDataset; label: string }[] = [
  { value: 'moons', label: 'Two moons (non-linear separation)' },
  { value: 'pinwheel', label: 'Pinwheel (multi-modal petals)' },
]

const MODELS: { value: Model; label: string }[] = [
  { value: 'jem', label: 'JEM (Cross-Entropy + Contrastive Divergence)' },
  { value: 'ce', label: 'Standard Cross-Entropy Classifier' },
]

const VIEWS: { value: View; label: string }[] = [
  { value: 'energy', label: 'Energy surface $E(x) = -\\log \\sum_y \\exp f(x)[y]$' },
  { value: 'prob', label: 'Predictive confidence $P(y = 1 \\mid x)$' },
]

const STEPS = 150

/** The last finished result of a job, kept while a new one runs. */
function useLastResult<R>(result: R | undefined): R | undefined {
  const [held, setHeld] = useState(result)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

export function JemExplorer() {
  const { values, set } = useParams({ dataset: 'moons' as JemDataset, model: 'jem' as Model, view: 'energy' as View })
  const t = useTokens()

  // Both models train in the stage worker; a new dataset replaces the run.
  const dataset = values.dataset
  const stages = useMemo(() => {
    const input: JemInput = { dataset, steps: STEPS, seed: 42 }
    return [
      contentStage<undefined, JemResult>({
        name: 'training both classifiers',
        module: 'joint-energy-models/jem',
        fn: 'trainJem',
        input: () => input,
      }),
    ]
  }, [dataset])
  const job = useJob<JemResult>({ stages, inputs: [dataset] })
  const run = useLastResult(job.phase === 'done' ? job.result : undefined)
  const track = run ? (values.model === 'jem' ? run.jem : run.ce) : undefined
  const checkpoints = track?.checkpoints ?? []

  const playback = usePlayback(Math.max(1, checkpoints.length), { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [run, pause, seek])
  const current = checkpoints[Math.min(playback.frame, checkpoints.length - 1)]

  // E(x) = -logsumexp(f0, f1) or p(y = 1 | x) = sigmoid(f1 - f0) on the grid, as a memoised heatmap layer.
  const surface = useMemo(() => {
    if (!run || !current) return null
    const g = run.gridX.length
    const f = take(fromStorage(Float64Array.from(current.logits), [g * g, run.classes], 'float64'), [0, 1], 1)
    const flat = toFlat(values.view === 'energy' ? neg(logsumexp(f, 1)) : expit(sub(take(f, 1, 1), take(f, 0, 1))))
    const z = Array.from({ length: g }, (_, i) => Array.from(flat.slice(i * g, (i + 1) * g)))
    const centre = values.view === 'energy' ? (Math.min(...flat) + Math.max(...flat)) / 2 : 0.5
    const half = Math.max(1e-9, ...Array.from(flat, (v) => Math.abs(v - centre)))
    return heatmap(z, {
      x: run.gridX,
      y: run.gridX,
      ramp: [...palette.diverging.negative, palette.diverging.midpoint[t.mode], ...palette.diverging.positive],
      centre,
      range: [centre - half, centre + half],
      label: values.view === 'energy' ? 'E(x)' : 'P(y = 1 | x)',
    })
  }, [run, current, values.view, t.mode])

  const buildPlane = useCallback(
    (fig: Figure) => {
      const box = run?.box ?? 3.5
      const shown = (run?.data ?? []).slice(0, 200)
      const labels = run?.labels ?? []
      const cls = (c: number) => shown.filter((_, i) => labels[i] === c)
      const negatives = values.model === 'jem' ? (current?.samples ?? []) : []
      const sets = [
        { name: 'class 1', pts: cls(0), colour: t.tab0, size: 4 },
        { name: 'class 2', pts: cls(1), colour: t.tab1, size: 4 },
        { name: 'SGLD samples', pts: negatives, colour: t.tab2, size: 5 },
      ]
        .filter((s) => s.pts.length > 0)
        .map((s) => ({
          name: s.name,
          x: s.pts.map((p) => p[0]),
          y: s.pts.map((p) => p[1]),
          colour: s.colour,
          size: s.size,
        }))
      return cartesian([...(surface ? [surface] : []), ...(sets.length ? [points(sets)] : [])], {
        figure: fig,
        title: 'State space, energy surface & SGLD negative samples',
        aspect: 'equal',
        x: { label: '$x_1$', limits: [-box, box] },
        y: { label: '$x_2$', limits: [-box, box] },
      })
    },
    [run, current, surface, values.model, t],
  )
  const buildLoss = useCallback(
    (fig: Figure) => {
      const ce = track?.crossEntropy ?? []
      return cartesian(
        [
          lines([
            { name: 'cross-entropy', x: ce.map((_, i) => i + 1), y: ce, colour: t.tab0 },
            ...(current
              ? [{ x: [current.step, current.step], y: [0, 2], colour: t.muted, dash: 'dashed' as const, width: 1 }]
              : []),
          ]),
        ],
        {
          figure: fig,
          title: 'Classification Cross-Entropy Loss',
          legend: false,
          x: { label: 'Update step', limits: [0, Math.max(1, ce.length)] },
          y: { label: 'Cross-entropy loss', limits: [0, 2] },
        },
      )
    },
    [track, current, t],
  )

  const meanDataEnergy = track?.dataEnergy.at(-1)

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Joint Energy-Based Models (JEM) & SGLD Sampling"
      playback={playback}
      controls={
        <>
          <Select label="Dataset" value={values.dataset} options={DATASETS} onChange={(v) => set({ dataset: v })} />
          <Select label="Model" value={values.model} options={MODELS} onChange={(v) => set({ model: v })} />
          <Select
            label="Surface visualisation"
            value={values.view}
            options={VIEWS}
            onChange={(v) => set({ view: v })}
          />
          <div className="w-full">
            <Player controller={playback} stamp={(f) => `step ${checkpoints[f]?.step ?? 0}`} />
          </div>
        </>
      }
      readouts={[
        { label: 'Accuracy', value: current ? `${formatNumber(100 * current.accuracy)}%` : '—' },
        { label: 'Calibration (ECE)', value: current ? formatNumber(current.ece) : '—' },
        { label: 'Mean Data Energy', value: meanDataEnergy === undefined ? '—' : formatNumber(meanDataEnergy) },
        { label: 'OOD AUROC', value: current ? formatNumber(current.oodAuroc) : '—' },
        ...(job.phase === 'running' ? [{ label: 'training', value: `${Math.round(100 * job.progress)}%` }] : []),
        ...(job.phase === 'error' ? [{ label: 'error', value: String(job.error) }] : []),
      ]}
      caption="Joint Energy-based Model against a standard cross-entropy classifier (Grathwohl et al., 2020). JEM reads the classifier logits $f(x)[y]$ as an unnormalised energy model $E(x) = -\log \sum_y \exp f(x)[y]$ and trains it alongside the classification cross-entropy. Left: the two classes (blue, orange) over the chosen surface, with the SGLD samples of JEM (green). Right: the classification cross-entropy over training, with the played step dashed. The player opens at the first checkpoint; play it to step through training. A standard classifier assigns confident probabilities far away from data, while JEM assigns high energy to out-of-distribution regions and samples data modes via Langevin dynamics (SGLD)."
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={360 / 300} build={buildPlane} />
        <ResponsiveChart className="min-w-0" aspect={360 / 300} build={buildLoss} />
      </div>
    </FigureFrame>
  )
}
