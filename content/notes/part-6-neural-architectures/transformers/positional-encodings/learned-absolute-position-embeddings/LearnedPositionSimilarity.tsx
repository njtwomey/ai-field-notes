import { useCallback, useMemo } from 'react'
import palette from '@design/palette.json'
import { cartesian, heatmap, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useJob,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { useLastResult } from '../../_shared/figure'
import { LENGTH, type LearnedPositionInput, type LearnedPositionResult } from '../_shared/learned-positions'

const INDEX = Array.from({ length: LENGTH }, (_, i) => i)
const PAIRS = INDEX.slice(0, -1)

/** Mean of the finite entries of a list, or NaN. */
const meanOf = (xs: readonly number[]) => {
  const f = xs.filter(Number.isFinite)
  return f.length === 0 ? Number.NaN : f.reduce((a, b) => a + b, 0) / f.length
}

/** Cosine similarity between the rows of a learned position table, at initialisation and after training a tiny GPT. */
export function LearnedPositionSimilarity() {
  const t = useTokens()
  const { values, set } = useParams({ steps: 200, learningRate: 0.01, trainLength: LENGTH, longShare: 0, seed: 1 })
  const input: LearnedPositionInput = useMemo(
    () => ({
      steps: values.steps,
      learningRate: values.learningRate,
      trainLength: values.trainLength,
      longShare: values.longShare,
      seed: values.seed,
    }),
    [values.steps, values.learningRate, values.trainLength, values.longShare, values.seed],
  )
  const stages = useMemo(
    () => [
      contentStage<undefined, LearnedPositionResult>({
        name: 'training the tiny GPT',
        module: 'positional-encodings/_shared/learned-positions',
        fn: 'learnedPositions',
        input: () => input,
      }),
    ],
    [input],
  )
  const job = useJob<LearnedPositionResult>({ stages, inputs: [input] })
  const result = useLastResult(job.phase === 'done' ? job.result : undefined)
  const stale = job.phase === 'running'
  const ramp = useMemo(
    () => [...palette.diverging.negative, palette.diverging.midpoint[t.mode], ...palette.diverging.positive],
    [t.mode],
  )

  const similarity = useCallback(
    (which: 'trained' | 'initial') => (fig: Figure) => {
      const map = result?.[which] ?? []
      return cartesian(
        map.length === 0
          ? []
          : [heatmap(map, { x: INDEX, y: INDEX, smooth: 'cells', ramp, range: [-1, 1], centre: 0, label: 'cosine' })],
        {
          figure: fig,
          aspect: 'equal',
          title: which === 'trained' ? 'after training' : 'at initialisation',
          x: { label: 'position $j$', limits: [-0.5, LENGTH - 0.5] },
          y: { label: 'position $i$', limits: [-0.5, LENGTH - 0.5], inverse: true },
        },
      )
    },
    [result, ramp],
  )
  const buildTrained = useMemo(() => similarity('trained'), [similarity])
  const buildInitial = useMemo(() => similarity('initial'), [similarity])

  const buildNeighbour = useCallback(
    (fig: Figure) => {
      const trained = result?.neighbour.trained ?? []
      const initial = result?.neighbour.initial ?? []
      const opacity = stale ? 0.4 : 1
      return cartesian(
        [
          lines([
            { name: 'zero', x: [0, LENGTH - 2], y: [0, 0], colour: t.muted, dash: 'dashed', width: 1 },
            ...(initial.length === PAIRS.length
              ? [{ name: 'at initialisation', x: PAIRS, y: initial, colour: t.muted, width: 1.5, opacity }]
              : []),
            ...(trained.length === PAIRS.length
              ? [{ name: 'after training', x: PAIRS, y: trained, colour: t.tab0, width: 2.5, opacity }]
              : []),
          ]),
        ],
        {
          figure: fig,
          title: 'each row against the next',
          x: { label: 'position $i$', limits: [0, LENGTH] },
          y: { label: 'cosine of rows $i$ and $i + 1$', limits: [-1, 1] },
        },
      )
    },
    [result, stale, t],
  )

  const cutAt = Math.min(LENGTH, Math.max(1, Math.round(values.trainLength)))
  const inside = result?.neighbour.trained.slice(0, Math.max(0, cutAt - 1)) ?? []
  const beyond = result?.neighbour.trained.slice(cutAt) ?? []
  const fmt = (v: number) => (Number.isFinite(v) ? formatNumber(v, { digits: 2 }) : '—')
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Learned position rows of a tiny GPT"
      purpose="Train a small causal language model with a learned position table and compare the cosine similarity of its rows before and after training."
      caption={`A one-block causal transformer (width 16, two heads, no other position information) with a learned table of ${LENGTH} position rows, trained in the worker with Adam on next-character prediction over windows of the nursery-rhyme corpus that start at random offsets. Left and middle: the cosine similarity of rows $i$ and $j$ after training and at initialisation, on a scale from −1 to 1. Right: the similarity of each row with the next one. The rows start as independent random vectors, so neighbours are unrelated. Training makes neighbouring rows similar and distant rows dissimilar, because the windows start at random offsets and only relative position carries information. Windows are cut to their first "trained length" targets, except a share that keeps all ${LENGTH}: rows past the cut get gradient only from that share, and with a share of 0 they stay exactly at their initial values. Drag the vertical line in the right panel to move the cut.${stale ? ` (Training: ${Math.round(100 * job.progress)}%.)` : ''}${job.phase === 'error' ? ` (The training failed: ${String(job.error)}.)` : ''}`}
      controls={
        <>
          <NumberField
            label="trained length"
            value={values.trainLength}
            onChange={(v) => set({ trainLength: v })}
            min={2}
            max={LENGTH}
            step={1}
            integer
          />
          <NumberField
            label="share of full windows"
            value={values.longShare}
            onChange={(v) => set({ longShare: v })}
            min={0}
            max={1}
            step={0.05}
            ladder={[0, 0.1, 0.5]}
          />
          <NumberField
            label="training steps"
            value={values.steps}
            onChange={(v) => set({ steps: v })}
            min={20}
            max={800}
            step={10}
            integer
            ladder={[100, 200, 400]}
          />
          <NumberField
            label="learning rate"
            value={values.learningRate}
            onChange={(v) => set({ learningRate: v })}
            min={0.001}
            max={0.1}
            log
            ladder={[0.003, 0.01, 0.03]}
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
        { label: 'held-out loss (nats per character)', value: fmt(result?.curve.at(-1)?.loss ?? Number.NaN) },
        { label: 'neighbour cosine, rows before the cut', value: fmt(meanOf(inside)) },
        { label: 'neighbour cosine, rows past the cut', value: fmt(meanOf(beyond)) },
        { label: 'neighbour cosine at initialisation', value: fmt(meanOf(result?.neighbour.initial ?? [])) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
        <ResponsiveChart className="min-w-0" square build={buildTrained} />
        <ResponsiveChart className="min-w-0" square build={buildInitial} />
        <ResponsiveChart
          className="min-w-0"
          aspect={1}
          build={buildNeighbour}
          overlay={
            <DraggableLine
              colour={t.tab1}
              axis="x"
              value={cutAt}
              onChange={(x) => set({ trainLength: Math.min(LENGTH, Math.max(2, Math.round(x))) })}
              min={2}
              max={LENGTH}
              step={1}
              label="cut"
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
