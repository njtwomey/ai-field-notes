import { useCallback, useMemo, useState } from 'react'
import { cartesian, histogram, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, Select, useJob, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import {
  BATCH,
  CLASSES,
  type ComparisonInput,
  type ComparisonResult,
  METHODS,
  type MethodName,
  MOMENTUM,
  TEST,
  TRAIN,
} from '../_shared/ssl-comparison'

/** The last finished result, kept while a new one runs. */
function useLastResult<R>(result: R | undefined): R | undefined {
  const [held, setHeld] = useState<R | undefined>(result)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

const SHORT: Record<MethodName, string> = {
  'raw coordinates': 'raw',
  'untrained encoder': 'untrained',
  SimCLR: 'SimCLR',
  BYOL: 'BYOL',
  DINO: 'DINO',
  'masked autoencoder': 'MAE',
}
const INDEX = METHODS.map((_, k) => k)
const OFFSETS = [-0.27, 0, 0.27]
const HALF = 0.12

/**
 * SimCLR, BYOL, DINO and a masked autoencoder trained on the same planted-factor data: how well each encoder's output
 * gives the class (linear probe, nearest neighbours) and how much of the augmented-away nuisance it keeps.
 */
export function MethodComparison() {
  const t = useTokens()
  const { values, set } = useParams({
    nuisance: 2,
    steps: 200,
    learningRate: 0.005,
    seed: 1,
    shown: 'SimCLR' as MethodName,
  })
  const { nuisance, steps, learningRate, seed, shown } = values
  const stages = useMemo(
    () => [
      contentStage<undefined, ComparisonResult>({
        name: 'training four methods',
        module: 'self-supervision/_shared/ssl-comparison',
        fn: 'sslComparison',
        input: (): ComparisonInput => ({ nuisance, steps, learningRate, seed }),
      }),
    ],
    [nuisance, steps, learningRate, seed],
  )
  const job = useJob<ComparisonResult>({ stages, inputs: [nuisance, steps, learningRate, seed] })
  const run = useLastResult(job.phase === 'done' ? job.result : undefined)
  const made = run?.input
  const stale =
    made === undefined ||
    made.nuisance !== nuisance ||
    made.steps !== steps ||
    made.learningRate !== learningRate ||
    made.seed !== seed
  const opacity = stale ? 0.4 : 1
  const pending = job.phase === 'error' ? 'failed' : 'training…'
  const scores = run?.scores
  const selected = scores?.find((s) => s.name === shown)

  const buildScores = useCallback(
    (fig: Figure) => {
      const metric = (name: string, slot: number, colour: string, read: (k: number) => number) =>
        histogram(
          INDEX.map((k) => k + (OFFSETS[slot] ?? 0)),
          {
            bins: INDEX.flatMap((k) => [k + (OFFSETS[slot] ?? 0) - HALF, k + (OFFSETS[slot] ?? 0) + HALF]),
            weights: INDEX.map(read),
            name,
            colour,
            opacity,
          },
        )
      return cartesian(
        scores
          ? [
              metric('linear-probe accuracy', 0, t.tab0, (k) => scores[k]?.linear ?? 0),
              metric('5-nearest-neighbour accuracy', 1, t.tab1, (k) => scores[k]?.knn ?? 0),
              metric('nuisance kept (R²)', 2, t.tab2, (k) => scores[k]?.nuisanceR2 ?? 0),
            ]
          : [],
        {
          figure: fig,
          title: 'held-out scores of each representation',
          x: {
            limits: [-0.5, METHODS.length - 0.5],
            ticks: { interval: 1 },
            format: (v: number) => (Number.isInteger(v) ? SHORT[METHODS[v] as MethodName] : ''),
          },
          y: { label: 'accuracy or R²', limits: [0, 1] },
        },
      )
    },
    [scores, opacity, t],
  )

  const buildScatter = useCallback(
    (fig: Figure) => {
      const classColours = [t.tab3, t.tab4, t.tab5]
      const layers = selected
        ? Array.from({ length: CLASSES }, (_, c) => {
            const keep = (run?.testClass ?? []).map((k, i) => (k === c ? i : -1)).filter((i) => i >= 0)
            return {
              name: `class ${c + 1}`,
              x: keep.map((i) => selected.projection.x[i] ?? 0),
              y: keep.map((i) => selected.projection.y[i] ?? 0),
              colour: classColours[c] ?? t.fg,
              size: 5,
              opacity,
            }
          }).filter((group) => group.x.length > 0)
        : []
      return cartesian(layers.length > 0 ? [points(layers)] : [], {
        figure: fig,
        title: `${shown}: held-out points on the first two principal components`,
        x: { label: 'component 1' },
        y: { label: 'component 2' },
      })
    },
    [selected, run, shown, opacity, t],
  )

  const trained = (scores ?? []).filter((s) => s.passes > 0)

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Four self-supervised methods on one planted problem"
      caption={`Each point has a two-dimensional content variable from one of six clusters on a circle, and its class is the cluster index modulo 3, so opposite clusters share a class and no line separates the classes in the content plane. A four-dimensional nuisance with standard deviation σ is mixed in with the content by a fixed random matrix into 16 coordinates. Two views of a point share its content and draw the nuisance afresh. SimCLR, BYOL, DINO and a masked autoencoder (half of one view's coordinates hidden and reconstructed) train the same encoder (16 → 32 → 16, ReLU) with Adam on the same ${TRAIN} points, ${BATCH} per step; BYOL's target and DINO's teacher are moving averages with rate ${MOMENTUM}. Left: on ${TEST} held-out points, a ridge linear probe and a 5-nearest-neighbour classifier for the class, and the R² of a ridge regression for the nuisance, from each encoder's output, the raw coordinates and the untrained encoder. Right: the held-out embeddings of one method on their first two principal components, coloured by class. The joint-embedding methods separate the classes and keep less of the nuisance; the masked autoencoder keeps the nuisance, which carries most of the variance it must reconstruct. BYOL learns slowest: on some seeds it needs several hundred steps.`}
      controls={
        <>
          <NumberField
            label="nuisance sd σ"
            value={nuisance}
            onChange={(v) => set({ nuisance: v })}
            min={0}
            max={5}
            step={0.25}
          />
          <NumberField
            label="training steps"
            value={steps}
            onChange={(v) => set({ steps: v })}
            min={10}
            max={2000}
            integer
            ladder={[100, 200, 400, 800]}
            slider={false}
          />
          <NumberField
            label="Adam step size"
            value={learningRate}
            onChange={(v) => set({ learningRate: v })}
            min={1e-4}
            max={0.05}
            ladder={[0.002, 0.005, 0.01]}
            slider={false}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={999} integer />
          <Select
            label="scatter of"
            value={shown}
            options={METHODS.map((m) => ({ value: m, label: m }))}
            onChange={(v) => set({ shown: v })}
          />
        </>
      }
      readouts={[
        {
          label: 'effective rank (SimCLR, BYOL, DINO, MAE)',
          value: trained.length > 0 ? trained.map((s) => s.effectiveRank.toFixed(1)).join(', ') : pending,
        },
        {
          label: 'encoder passes per example per step',
          value: trained.length > 0 ? trained.map((s) => String(s.passes)).join(', ') : pending,
        },
        {
          label: `${SHORT[shown]}: linear probe, kNN, nuisance R²`,
          value: selected
            ? [selected.linear, selected.knn, selected.nuisanceR2].map((v) => formatNumber(v)).join(', ')
            : pending,
        },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={480 / 320} narrowAspect={360 / 300} build={buildScores} />
        <ResponsiveChart className="min-w-0" aspect={480 / 320} narrowAspect={360 / 300} build={buildScatter} />
      </div>
    </FigureFrame>
  )
}
