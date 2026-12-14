import { useCallback, useMemo } from 'react'
import { bars, cartesian, matrix } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useJob, useParams, useTokens, Choice } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import palette from '@design/palette.json'
import { contentStage } from '@/workers/stage'
import { useLastResult } from '../_shared/figure'
import type { SaeInput, SaeResult } from '../_shared/sae-toy'

const FEATURES = 16
const DIM = 8
type Mode = 'l1' | 'topk'
const MODES: { value: Mode; label: string }[] = [
  { value: 'l1', label: 'L1 penalty' },
  { value: 'topk', label: 'top-$k$' },
]

/** Latents in display order: each planted feature's best match in turn, then the other live latents, then the dead. */
function latentOrder(result: SaeResult): number[] {
  const order: number[] = []
  for (const j of result.match) if (!order.includes(j)) order.push(j)
  const rest = result.firing.map((_, j) => j).filter((j) => !order.includes(j))
  return [
    ...order,
    ...rest.filter((j) => (result.firing[j] ?? 0) > 0),
    ...rest.filter((j) => (result.firing[j] ?? 0) === 0),
  ]
}

/**
 * A sparse autoencoder trained in the worker on vectors made from sixteen planted directions in eight dimensions.
 * Top: |cosine| between every planted direction and every learned decoder direction. Bottom: how often each latent
 * fires.
 */
export function SaeRecovery() {
  const t = useTokens()
  const { values, set } = useParams({
    mode: 'l1' as Mode,
    l1: 0.5,
    k: 2,
    latents: 24,
    sparsity: 0.9,
    steps: 500,
    learningRate: 0.02,
    seed: 1,
  })
  const { mode, l1, k, latents, sparsity, steps, learningRate, seed } = values

  const input: SaeInput = useMemo(
    () => ({ features: FEATURES, dim: DIM, sparsity, noise: 0.02, latents, mode, l1, k, steps, learningRate, seed }),
    [sparsity, latents, mode, l1, k, steps, learningRate, seed],
  )
  const stages = useMemo(
    () => [
      contentStage<undefined, SaeResult>({
        name: 'training the sparse autoencoder',
        module: 'interpreting-transformers/_shared/sae-toy',
        fn: 'sae',
        input: () => input,
      }),
    ],
    [input],
  )
  const job = useJob<SaeResult>({ stages, inputs: [input] })
  const result = useLastResult(job.phase === 'done' ? job.result : undefined)
  const stale = job.phase === 'running'

  const order = useMemo(() => (result ? latentOrder(result) : []), [result])
  const columnNames = useMemo(() => order.map((j) => `${j + 1}`), [order])
  const dead = useMemo(() => order.map((j) => (result?.firing[j] ?? 0) === 0), [order, result])

  const buildCosines = useCallback(
    (fig: Figure) => {
      const rows = result?.cosines ?? []
      const z = rows.map((r) => order.map((j) => r[j] ?? 0))
      const shown = z.length > 0 && order.length > 0
      return cartesian(
        shown
          ? [
              matrix(z, {
                rowLabels: Array.from({ length: z.length }, (_, i) => `f${i + 1}`),
                colLabels: columnNames,
                colColours: dead.map((d) => (d ? t.muted : undefined)),
                ramp: palette.sequential,
                range: [0, 1],
                annotate: false,
                label: '|cosine|',
              }),
            ]
          : [],
        { figure: fig, title: 'planted directions (rows) against learned latents (columns)' },
      )
    },
    [result, order, columnNames, dead, t],
  )

  const buildFiring = useCallback(
    (fig: Figure) =>
      cartesian(
        order.length > 0
          ? [
              bars(columnNames, [
                {
                  name: 'share of vectors on which the latent fires',
                  values: order.map((j) => result?.firing[j] ?? 0),
                  colour: t.tab0,
                },
              ]),
            ]
          : [],
        {
          figure: fig,
          legend: false,
          x: { label: 'latent (same order as above)' },
          y: { label: 'firing rate', limits: [0, 1] },
        },
      ),
    [order, columnNames, result, t],
  )

  const recovered = result?.similarity.filter((s) => s > 0.9).length
  const trueL0 = FEATURES * (1 - sparsity)

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Recovering planted features with a sparse autoencoder"
      caption={`Sixteen unit directions in eight dimensions are planted; each vector is a sum of them with non-negative weights, each weight zero with probability ${formatNumber(sparsity)} and otherwise uniform on [0.5, 1.5], plus noise of standard deviation 0.02, so a vector holds ${formatNumber(trueL0, { digits: 2 })} active features on average. A sparse autoencoder with the given number of latents is trained on 512 such vectors with Adam (batches of 128), its code kept sparse by an L1 penalty of weight $\\lambda$ or by keeping the $k$ largest pre-activations. Top: |cosine| between each planted direction (rows) and each learned decoder direction (columns); the columns are sorted so that each feature's best match comes first, then the other live latents, then the dead ones (grey labels). A dark cell (|cosine| near 1) in every row means every feature has a latent of its own. Bottom: the share of vectors on which each latent fires. A weak penalty reconstructs well with dense codes whose directions are mixtures of features; a stronger one recovers the features and shrinks the codes, so the reconstruction error grows. Top-$k$ fixes the number of active latents and leaves some latents dead.${stale ? ` (Training: ${Math.round(100 * job.progress)}%.)` : ''}${job.phase === 'error' ? ` (The training failed: ${String(job.error)}.)` : ''}`}
      controls={
        <>
          <Choice label="sparsity by" value={mode} options={MODES} onChange={(v) => set({ mode: v })} width="auto" />
          {mode === 'l1' ? (
            <NumberField
              label="L1 weight $\lambda$"
              value={l1}
              onChange={(v) => set({ l1: Math.max(0, v) })}
              min={0}
              max={3}
              step={0.01}
              ladder={[0.02, 0.1, 0.5, 1]}
            />
          ) : (
            <NumberField
              label="$k$"
              value={k}
              onChange={(v) => set({ k: Math.max(1, Math.round(v)) })}
              min={1}
              max={8}
              step={1}
              integer
            />
          )}
          <NumberField
            label="latents"
            value={latents}
            onChange={(v) => set({ latents: Math.max(4, Math.round(v)) })}
            min={4}
            max={64}
            step={1}
            integer
            ladder={[8, 16, 24, 48]}
          />
          <NumberField
            label="sparsity of the plant"
            value={sparsity}
            onChange={(v) => set({ sparsity: Math.min(0.99, Math.max(0.5, v)) })}
            min={0.5}
            max={0.99}
            step={0.01}
            ladder={[0.8, 0.9, 0.95]}
          />
          <NumberField
            label="training steps"
            value={steps}
            onChange={(v) => set({ steps: Math.max(50, Math.round(v)) })}
            min={50}
            max={3000}
            step={50}
            integer
            ladder={[200, 500, 1500]}
          />
          <NumberField
            label="learning rate"
            value={learningRate}
            onChange={(v) => set({ learningRate: v })}
            min={0.001}
            max={0.2}
            step={0.005}
            ladder={[0.005, 0.02, 0.05]}
          />
          <NumberField
            label="seed"
            value={seed}
            onChange={(v) => set({ seed: Math.max(0, Math.round(v)) })}
            min={0}
            max={999}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        {
          label: 'features recovered (|cos| > 0.9)',
          value: recovered === undefined ? '…' : `${recovered} of ${FEATURES}`,
        },
        {
          label: 'mean best |cos| (random dictionary)',
          value: result
            ? `${formatNumber(result.meanSimilarity, { digits: 3 })} (${formatNumber(result.chance, { digits: 2 })})`
            : '…',
        },
        { label: 'dead latents', value: result ? String(result.dead) : '…' },
        {
          label: 'active latents per vector (true)',
          value: result ? `${formatNumber(result.l0, { digits: 2 })} (${formatNumber(trueL0, { digits: 2 })})` : '…',
        },
        {
          label: 'unexplained variance',
          value: result ? formatNumber(result.reconstruction / Math.max(1e-12, result.variance), { digits: 2 }) : '…',
        },
      ]}
    >
      <div className="grid grid-cols-1 gap-4">
        <ResponsiveChart className="min-w-0" aspect={720 / 300} build={buildCosines} />
        <ResponsiveChart className="min-w-0" aspect={720 / 200} build={buildFiring} />
      </div>
    </FigureFrame>
  )
}
