import { useCallback, useEffect, useMemo, useState } from 'react'
import { cartesian, lines, points, type PointSet } from 'omai-render/charts'
import { extentOf, niceRange, padRange, type Figure, type Range } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  Toggle,
  useJob,
  useParams,
  usePlayback,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber, type Tokens } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import type { DecDataset, DecInput, DecResult } from '../_shared/deep-clustering'

/** Palette slot k of the site's categorical palette. */
const slotColour = (t: Tokens, k: number): string =>
  [t.tab0, t.tab1, t.tab2, t.tab3, t.tab4, t.tab5, t.tab6, t.tab7][k % 8] ?? t.fg

const DATASETS = [
  { value: 'digits', label: 'handwritten digits 0 to 4 (300 images, 64 pixels)' },
  { value: 'moons', label: 'two moons in 10 dimensions' },
] as const satisfies readonly { value: DecDataset; label: string }[]

const limitsOf = (v: number[]): Range => niceRange(padRange(extentOf(v) ?? [-1, 1], 0.05))

/**
 * Deep embedded clustering after autoencoder pretraining, one recorded checkpoint per frame. Left: the two-dimensional
 * codes of the encoder coloured by their most probable cluster, and the centres. Right: the adjusted Rand index against
 * the true classes and the mean largest soft assignment, against the DEC step.
 */
export function DecTraining() {
  const t = useTokens()
  const { values, set } = useParams({
    dataset: 'digits' as DecDataset,
    steps: 150,
    learningRate: 0.005,
    power: 2,
    balance: true as boolean,
    gamma: 0,
    seed: 1,
  })
  const input = useMemo((): DecInput => ({ ...values, noise: 0.3 }), [values])
  const stages = useMemo(
    () => [
      contentStage<undefined, DecResult>({
        name: 'pretraining the autoencoder, then DEC',
        module: 'deep-clustering/dec',
        fn: 'decRun',
        input: () => input,
      }),
    ],
    [input],
  )
  const job = useJob<DecResult>({ stages, inputs: [input] })
  const [last, setLast] = useState<DecResult | undefined>(undefined)
  const finished = job.phase === 'done' ? job.result : undefined
  if (finished !== undefined && finished !== last) setLast(finished)
  const result = finished ?? last
  const stale = job.phase === 'running'
  const checkpoints = result?.checkpoints ?? []

  const pb = usePlayback(Math.max(1, checkpoints.length), { fps: 60 })
  const { pause, seek } = pb
  useEffect(() => {
    pause()
    seek(0)
  }, [result, pause, seek])
  const at = Math.min(pb.frame, Math.max(0, checkpoints.length - 1))
  const now = checkpoints[at]
  const first = checkpoints[0]

  // Fixed code-space limits over the whole run, so the view does not move as the codes do.
  const limits = useMemo(() => {
    const xs = checkpoints.flatMap((c) => c.z1)
    const ys = checkpoints.flatMap((c) => c.z2)
    return { x: limitsOf(xs.length ? xs : [-1, 1]), y: limitsOf(ys.length ? ys : [-1, 1]) }
  }, [checkpoints])

  const buildCodes = useCallback(
    (fig: Figure) => {
      const axes = {
        figure: fig,
        legend: false,
        x: { label: 'code $z_1$', limits: limits.x },
        y: { label: 'code $z_2$', limits: limits.y },
      }
      if (!now || !result) return cartesian([lines([{ name: 'waiting', x: [], y: [] }])], axes)
      const sets: PointSet[] = Array.from({ length: result.clusters }, (_, j) => {
        const idx = now.labels.flatMap((l, i) => (l === j ? [i] : []))
        return {
          name: `cluster ${j + 1}`,
          x: idx.map((i) => now.z1[i]),
          y: idx.map((i) => now.z2[i]),
          colour: slotColour(t, j),
          size: 5,
          opacity: stale ? 0.4 : 0.85,
        }
      }).filter((s) => s.x.length > 0)
      return cartesian(
        [
          ...(sets.length ? [points(sets)] : []),
          points([
            {
              name: 'centres',
              x: now.centres.map((c) => c[0]),
              y: now.centres.map((c) => c[1]),
              colour: t.fg,
              symbol: 'diamond',
              size: 16,
            },
          ]),
        ],
        axes,
      )
    },
    [now, result, limits, stale, t],
  )

  const buildScores = useCallback(
    (fig: Figure) => {
      const steps = checkpoints.map((c) => c.step)
      const top = values.steps
      return cartesian(
        [
          lines([
            ...(result
              ? [
                  {
                    name: 'k-means on the inputs',
                    x: [0, top],
                    y: [result.rawAri, result.rawAri],
                    colour: t.muted,
                    width: 1.5,
                    dash: 'dashed' as const,
                  },
                ]
              : []),
            {
              name: 'adjusted Rand index',
              x: steps,
              y: checkpoints.map((c) => c.ari),
              colour: t.tab0,
              width: 2,
              opacity: stale ? 0.4 : 1,
            },
            {
              name: 'mean largest soft assignment',
              x: steps,
              y: checkpoints.map((c) => c.confidence),
              colour: t.tab1,
              width: 2,
              opacity: stale ? 0.4 : 1,
            },
            ...(now ? [{ name: 'current step', x: [now.step, now.step], y: [0, 1], colour: t.fg, width: 1 }] : []),
          ]),
        ],
        { figure: fig, x: { label: 'DEC step', limits: [0, top] }, y: { label: 'score', limits: [0, 1] } },
      )
    },
    [checkpoints, result, now, values.steps, stale, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      playback={pb}
      title="Deep embedded clustering, step by step"
      caption="An autoencoder with a two-dimensional code is pretrained on reconstruction (400 Adam steps); k-means on the codes gives the starting centres (step 0). DEC then trains the encoder and the centres (ink diamonds) on $\mathrm{KL}(P \,\|\, Q)$, with the target $P$ recomputed from $Q$ every 10 steps. Play to watch the codes, coloured by cluster, contract towards the centres: the mean largest soft assignment (orange) rises, and on the digits the adjusted Rand index against the true classes (blue) rises past that of $k$-means on the raw pixels (dashed grey). Switch off the balance term and a cluster that starts too large stays too large. On the moons, k-means on the codes cuts across both moons and DEC sharpens that cut: confidence rises while the index stays low. Training runs in a background worker; the last result stays on screen while a new one computes."
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap items-end gap-3">
            <Select
              label="data"
              width="auto"
              value={values.dataset}
              options={DATASETS}
              onChange={(v) => set({ dataset: v })}
            />
            <NumberField
              label="DEC steps"
              value={values.steps}
              onChange={(v) => set({ steps: v })}
              min={10}
              max={400}
              step={10}
              integer
              ladder={[50, 150, 300]}
            />
            <NumberField
              label="learning rate"
              value={values.learningRate}
              onChange={(v) => set({ learningRate: v })}
              min={0.0005}
              max={0.05}
              step={0.0005}
              ladder={[0.001, 0.005, 0.01]}
            />
            <NumberField
              label="sharpening power"
              value={values.power}
              onChange={(v) => set({ power: v })}
              min={1}
              max={5}
              step={0.5}
              ladder={[1, 2, 3]}
            />
            <NumberField
              label="reconstruction weight $\gamma$ (IDEC)"
              value={values.gamma}
              onChange={(v) => set({ gamma: v })}
              min={0}
              max={2}
              step={0.05}
              ladder={[0, 0.1, 1]}
            />
            <Toggle
              label="balance term (divide by cluster frequency)"
              value={values.balance}
              onChange={(v) => set({ balance: v })}
            />
            <NumberField label="seed" value={values.seed} onChange={(v) => set({ seed: v })} min={1} max={99} integer />
          </div>
          <Player
            controller={pb}
            stamp={(f) => `step ${checkpoints[Math.min(f, checkpoints.length - 1)]?.step ?? 0}`}
          />
        </div>
      }
      readouts={[
        { label: 'DEC step', value: now ? String(now.step) : '…' },
        {
          label: 'adjusted Rand index',
          value: now && first ? `${formatNumber(first.ari)} → ${formatNumber(now.ari)}` : '…',
        },
        { label: 'k-means on the inputs', value: result ? formatNumber(result.rawAri) : '…' },
        { label: 'mean largest q', value: now ? formatNumber(now.confidence) : '…' },
        { label: 'cluster sizes', value: now ? now.sizes.join(', ') : '…' },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" square build={buildCodes} />
        <ResponsiveChart className="min-w-0" aspect={1} build={buildScores} />
      </div>
    </FigureFrame>
  )
}
