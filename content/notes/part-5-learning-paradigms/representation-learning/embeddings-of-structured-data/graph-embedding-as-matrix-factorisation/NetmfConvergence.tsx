import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useJob, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import type { DeepWalkInput, DeepWalkResult } from '../_shared/deepwalk.stage'
import { adjacency, karate } from '../_shared/graphs'
import { alignedEmbeddings, compareWithClosedForm } from '../_shared/netmf'

const G = karate()
const A = adjacency(G.n, G.edges)
const FACTIONS = ["Mr. Hi's faction", "officer's faction"]

/** The last finished result of a job, kept while a new one runs. */
function useLastResult<R>(result: R | undefined): R | undefined {
  const [held, setHeld] = useState<R | undefined>(undefined)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

/**
 * DeepWalk against NetMF on Zachary's karate club: the window co-occurrence statistics of sampled walks and the
 * trained skip-gram dot products, each against the closed-form matrix they estimate, and the two embeddings overlaid.
 */
export function NetmfConvergence() {
  const t = useTokens()
  const { values, set } = useParams({ window: 5, negatives: 1, walksPerNode: 10, length: 40, dimension: 2, seed: 1 })
  const { negatives, walksPerNode, length, dimension, seed } = values
  const span = values.window

  const stages = useMemo(() => {
    const input: DeepWalkInput = {
      n: G.n,
      edges: G.edges,
      p: 1,
      q: 1,
      walksPerNode,
      length,
      window: span,
      dimension,
      negatives,
      epochs: 2,
      seed,
    }
    return [
      contentStage<undefined, DeepWalkResult>({
        name: 'sampling walks and fitting skip-gram',
        module: 'embeddings-of-structured-data/_shared/deepwalk',
        fn: 'deepWalk',
        input: () => input,
      }),
    ]
  }, [span, negatives, walksPerNode, length, dimension, seed])
  const job = useJob<DeepWalkResult>({ stages, inputs: [span, negatives, walksPerNode, length, dimension, seed] })
  const result = useLastResult(job.phase === 'done' ? job.result : undefined)
  const stale = job.phase === 'running'

  const comparison = useMemo(
    () =>
      result
        ? compareWithClosedForm(A, result, result.vectors, result.contexts, result.input.window, result.input.negatives)
        : undefined,
    [result],
  )
  const embeddings = useMemo(
    () => (result ? alignedEmbeddings(A, result.vectors, result.input.window, result.input.negatives) : undefined),
    [result],
  )

  const buildScatter = useCallback(
    (fig: Figure) => {
      const c = comparison
      const all = c ? [...c.closed, ...c.empirical, ...c.dots] : [0, 1]
      const lo = Math.min(...all)
      const hi = Math.max(...all)
      return cartesian(
        [
          lines([{ name: '$y = x$', x: [lo, hi], y: [lo, hi], colour: t.muted, dash: 'dashed' }]),
          ...(c && c.closed.length > 0
            ? [
                points([
                  {
                    name: 'walk statistic $\\log \\hat{M}$',
                    x: c.closedSeen,
                    y: c.empirical,
                    colour: t.tab0,
                    size: 4,
                    opacity: stale ? 0.25 : 0.55,
                  },
                  {
                    name: 'skip-gram dot product $z^\\top c$',
                    x: c.closed,
                    y: c.dots,
                    colour: t.tab1,
                    size: 4,
                    opacity: stale ? 0.25 : 0.55,
                  },
                ]),
              ]
            : []),
        ],
        {
          figure: fig,
          title: 'every pair of members',
          aspect: 'equal',
          x: { label: 'closed form $\\log M$' },
          y: { label: 'estimate' },
        },
      )
    },
    [comparison, stale, t],
  )

  const buildEmbedding = useCallback(
    (fig: Figure) => {
      const e = embeddings
      if (!e) return cartesian([], { figure: fig, title: 'NetMF and DeepWalk, aligned', aspect: 'equal' })
      const x2 = (z: number[][], i: number) => z[i][1] ?? 0
      const ex = e.netmf.flatMap((p, i) => [p[0], e.deepWalk[i][0], Number.NaN])
      const ey = e.netmf.flatMap((_, i) => [x2(e.netmf, i), x2(e.deepWalk, i), Number.NaN])
      const members = (f: number) => e.netmf.map((_, i) => i).filter((i) => G.community[i] === f)
      return cartesian(
        [
          lines([{ x: ex, y: ey, colour: t.muted, width: 1 }]),
          points([
            ...[0, 1].map((f) => ({
              name: `${FACTIONS[f]}, NetMF`,
              x: members(f).map((i) => e.netmf[i][0]),
              y: members(f).map((i) => x2(e.netmf, i)),
              colour: f === 0 ? t.tab0 : t.tab1,
              size: 9,
              opacity: stale ? 0.4 : 1,
            })),
            {
              name: 'DeepWalk, aligned',
              x: e.deepWalk.map((p) => p[0]),
              y: e.deepWalk.map((_, i) => x2(e.deepWalk, i)),
              colour: t.fg,
              symbol: 'triangle',
              size: 6,
              opacity: stale ? 0.4 : 1,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'NetMF and DeepWalk, aligned',
          aspect: 'equal',
          x: { label: 'coordinate 1' },
          y: { label: 'coordinate 2' },
        },
      )
    },
    [embeddings, stale, t],
  )

  const c = comparison
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="DeepWalk estimates a matrix that NetMF writes down"
      caption={`Zachary's karate club. DeepWalk samples walks from every member and fits skip-gram with $b$ negatives; NetMF computes the matrix $M = \\mathrm{vol}(G)/(bT) \\, (P + \\dots + P^T) D^{-1}$ directly. Left: for every pair of members, the closed-form $\\log M$ (horizontal) against the same quantity estimated from the walks' co-occurrence counts (blue) and against the trained dot product of the node and context vectors (orange). Points on the dashed line agree exactly. More walks per node pull the blue points onto the line: with one walk per node about a fifth of the pairs are never seen and the correlation is 0.85; with 40 it is 0.99. Right: the NetMF embedding (the top $d$ singular vectors of the truncated $\\log M$, scaled) coloured by faction, and the DeepWalk node vectors rotated and scaled onto it (triangles, joined to their NetMF partners); both show coordinates 1 and 2. The truncated logarithm sets every entry below 1 to 0: two thirds of the entries at $b = 1$, and almost all at $b = 5$, where the NetMF embedding loses the factions.${stale ? ` (Fitting: ${Math.round(100 * job.progress)}%.)` : ''}${job.phase === 'error' ? ` (The fit failed: ${String(job.error)}.)` : ''}`}
      controls={
        <>
          <NumberField
            label="window $T$"
            value={span}
            onChange={(v) => set({ window: v })}
            min={1}
            max={10}
            integer
            ladder={[1, 2, 5, 10]}
          />
          <NumberField
            label="negatives $b$"
            value={negatives}
            onChange={(v) => set({ negatives: v })}
            min={1}
            max={10}
            integer
            ladder={[1, 2, 5, 10]}
          />
          <NumberField
            label="walks per node"
            value={walksPerNode}
            onChange={(v) => set({ walksPerNode: v })}
            min={1}
            max={80}
            integer
            ladder={[1, 5, 10, 40, 80]}
          />
          <NumberField
            label="steps per walk"
            value={length}
            onChange={(v) => set({ length: v })}
            min={10}
            max={80}
            integer
            ladder={[10, 20, 40, 80]}
          />
          <NumberField
            label="dimension $d$"
            value={dimension}
            onChange={(v) => set({ dimension: v })}
            min={2}
            max={32}
            integer
            ladder={[2, 4, 8, 16, 32]}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={0} max={999} integer />
        </>
      }
      readouts={[
        {
          label: 'correlation, walk statistic vs closed form',
          value: c ? formatNumber(c.empiricalCorrelation, { digits: 3 }) : '—',
        },
        { label: 'pairs never seen in the walks', value: c ? `${c.unseen} of ${c.pairs}` : '—' },
        {
          label: 'correlation, skip-gram dot product vs closed form',
          value: c ? formatNumber(c.dotCorrelation, { digits: 3 }) : '—',
        },
        {
          label: 'share of $M$ set to 0 by the truncated log',
          value: c ? formatNumber(c.truncated, { digits: 2 }) : '—',
        },
        {
          label: 'Procrustes disparity, DeepWalk vs NetMF',
          value: embeddings ? formatNumber(embeddings.disparity, { digits: 3 }) : '—',
        },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" square build={buildScatter} />
        <ResponsiveChart className="min-w-0" square build={buildEmbedding} />
      </div>
    </FigureFrame>
  )
}
