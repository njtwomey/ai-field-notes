import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { batchRanges, incrementalPcaAlgorithm, pca } from 'omai-engine/decomposition'
import { haarOrthogonal, subspaceAngles } from 'omai-engine/numerics/linalg'
import { keyFromPath } from 'omai-engine/random'
import { toArray, toFlat, transpose } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'
import { centre, lowRankPlusNoise, ojaSubspace } from '../_shared/pca-studies'

const N = 2000
const D = 50
const K = 3
const degrees = (r: number) => (r * 180) / Math.PI
/** The largest principal angle between the spans of two sets of directions given as rows (engine `subspaceAngles`). */
const largestAngle = (a: number[][], b: number[][]) => toFlat(subspaceAngles(transpose(a), transpose(b)))[0]

export function IncrementalPcaAngle() {
  const { values: fig, set } = useParams({ batch: 100, rate: 0.001, seed: 0 })
  const t = useTokens()

  const data = useMemo(() => {
    // Six planted directions with variances 16, 7.8, 3.8, … plus noise of variance 0.25 in each of 50 features.
    const x = lowRankPlusNoise(fig.seed, { n: N, d: D, rank: 6, scale: 4 * Math.sqrt(N), decay: 0.7, noise: 0.5 })
    const full = pca.with({ nComponents: K }).fit({ x }).params.components
    return { x, full }
  }, [fig.seed])

  const run = useMemo(() => {
    const batches = batchRanges(N, fig.batch)
    const seen = batches.map(([, end]) => end)
    const incremental = Array.from(
      iterate(incrementalPcaAlgorithm(data.x, K, batches), { maxSteps: batches.length }),
      ({ state }) => state.components,
    )
      .filter((c) => c.length === K)
      .map((c) => degrees(largestAngle(c, data.full)))
    const start = toArray(haarOrthogonal(keyFromPath(0, 'oja-start', fig.seed), D, K)) as number[][]
    const oja = ojaSubspace(
      centre(data.x),
      start[0].map((_, c) => start.map((row) => row[c])),
      fig.rate,
      batches,
    ).map((w) => degrees(largestAngle(w, data.full)))
    return { seen, incremental, oja }
  }, [data, fig.batch, fig.rate, fig.seed])

  const build = useCallback(
    (f: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'incremental PCA',
              x: run.seen.slice(0, run.incremental.length),
              y: run.incremental,
              colour: t.tab0,
              width: 2,
            },
            { name: "Oja's rule", x: run.seen.slice(0, run.oja.length), y: run.oja, colour: t.tab1, width: 2 },
          ]),
        ],
        {
          figure: f,
          x: { label: 'rows seen', limits: [0, N] },
          y: { label: 'largest principal angle to batch PCA (degrees)', scale: 'log', limits: [0.1, 90] },
        },
      ),
    [run, t],
  )

  const last = (v: number[]) => (v.length ? formatNumber(v[v.length - 1]) + '°' : '–')
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Incremental PCA and Oja's rule on a stream of rows"
      controls={
        <>
          <NumberField
            label="rows per batch"
            value={fig.batch}
            onChange={(batch) => set({ batch })}
            min={20}
            max={1000}
            step={10}
            integer
            ladder={[50, 100, 400]}
          />
          <NumberField
            label="Oja step $\eta$"
            value={fig.rate}
            onChange={(rate) => set({ rate })}
            min={0.0001}
            max={0.02}
            step={0.0005}
            ladder={[0.0003, 0.001, 0.003, 0.01]}
          />
          <NumberField
            label="seed"
            value={fig.seed}
            onChange={(seed) => set({ seed })}
            min={0}
            max={50}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'incremental PCA after all rows', value: last(run.incremental) },
        {
          label: "Oja's rule after all rows",
          value: run.oja.length === run.seen.length ? last(run.oja) : 'diverged',
        },
      ]}
      caption="2000 rows in 50 dimensions with six planted directions of variance 16, 7.8, 3.8, 1.9, 0.9 and 0.5 plus noise of variance 0.25 in every feature arrive in batches. Each curve (blue for incremental PCA, orange for Oja's rule) is the largest principal angle between an estimate of the top three principal directions and those of PCA on all the rows at once. omai's incrementalPca folds each batch into a running SVD of three components; its estimate after all rows is close to, but not exactly, the batch answer, because the directions it discards at each batch are lost. Oja's subspace rule takes one stochastic step per row: a small $\eta$ converges slowly to a small error, a large $\eta$ converges fast to a noisy plateau, and too large an $\eta$ diverges."
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
