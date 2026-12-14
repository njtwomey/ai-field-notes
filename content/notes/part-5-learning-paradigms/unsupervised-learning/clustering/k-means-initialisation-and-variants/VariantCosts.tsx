import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import {
  bisectingKMeansAlgorithm,
  elkanAlgorithm,
  kmeansPlusPlus,
  lloydAlgorithm,
  miniBatchKMeansAlgorithm,
  nearestCentres,
} from 'omai-engine/cluster'
import { keyFromPath } from 'omai-engine/random'
import { iterate } from 'omai-engine/trace'
import { K, eightBlobs } from './seeding.stage'

const N = 3000

const percent = (v: number) => `${v >= 0 ? '+' : ''}${(100 * v).toFixed(2)}%`

/**
 * Lloyd's algorithm, mini-batch k-means, Elkan's algorithm and bisecting k-means on 3000 points in eight blobs, all
 * from the same k-means++ seeds (omai): inertia against the number of rows assigned, and what each variant saves.
 */
export function VariantCosts() {
  const t = useTokens()
  const { values, set } = useParams({ batch: 64, batches: 200, seed: 3 })
  const { batch, batches, seed } = values
  const x = useMemo(() => eightBlobs(N), [])
  const init = useMemo(() => kmeansPlusPlus(x, K, { key: keyFromPath(0, seed), nLocalTrials: 1 }).centres, [x, seed])

  const lloyd = useMemo(
    () => Array.from(iterate(lloydAlgorithm(x, init, { tol: 0 }), { maxSteps: 100 }), (s) => s.state),
    [x, init],
  )
  const best = lloyd[lloyd.length - 1].inertia
  const mini = useMemo(
    () =>
      Array.from(
        iterate(miniBatchKMeansAlgorithm(x, init, batch), { maxSteps: batches, key: keyFromPath(0, seed, 1) }),
        (s) => s.state.inertia,
      ),
    [x, init, batch, batches, seed],
  )
  const others = useMemo(() => {
    const elkan = Array.from(iterate(elkanAlgorithm(x, init, { tol: 0 }), { maxSteps: 100 }), (s) => s.state)
    const bisect = Array.from(
      iterate(bisectingKMeansAlgorithm(x, K), { maxSteps: K - 1, key: keyFromPath(0, seed, 2) }),
    )
    const split = bisect[bisect.length - 1].state.inertias
    return {
      elkanDistances: elkan.reduce((a, s) => a + s.computed, 0),
      elkanInertia: nearestCentres(x, elkan[elkan.length - 1].centres).inertia,
      bisectInertia: split.reduce((a, v) => a + v, 0),
    }
  }, [x, init, seed])
  const lloydDistances = lloyd.length * N * K

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: "Lloyd's algorithm",
              x: lloyd.map((_, i) => (i + 1) * N),
              y: lloyd.map((s) => s.inertia / best),
              colour: t.tab0,
              width: 2,
              markers: true,
            },
            {
              name: `mini-batch, $b = ${batch}$`,
              x: mini.slice(1).map((_, i) => (i + 1) * batch),
              y: mini.slice(1).map((v) => v / best),
              colour: t.tab1,
              width: 1.5,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'rows assigned to a centre so far', scale: 'log', limits: [10, 100000] },
          y: { label: "inertia / Lloyd's final inertia", limits: [1, 3.4] },
        },
      ),
    [lloyd, mini, best, batch, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="What a round of k-means costs"
      caption="Three thousand points in eight blobs, $k = 8$, every variant started from the same k-means++ seeds. Each round of Lloyd's algorithm assigns all 3000 rows; each step of mini-batch k-means assigns one random batch of $b$ rows and moves the centres towards it. The curves show the inertia of all the data, relative to Lloyd's final inertia, against the rows assigned so far (log scale), for Lloyd's algorithm (blue, a dot per round) and mini-batch k-means (orange); the readouts compare Elkan's algorithm and bisecting k-means. Mini-batch k-means gets close to Lloyd's result after a fraction of one pass over the data and then stalls slightly above it. Elkan's algorithm reaches exactly Lloyd's centres while computing about a tenth of the distances. Bisecting k-means splits one cluster at a time and reaches a partition of its own, worse than Lloyd's for some seeds and better for others. Change the batch size, the number of batches or the seed."
      controls={
        <>
          <NumberField
            label="batch size $b$"
            value={batch}
            onChange={(v) => set({ batch: v })}
            min={4}
            max={3000}
            integer
            ladder={[16, 64, 256, 1024]}
          />
          <NumberField
            label="batches"
            value={batches}
            onChange={(v) => set({ batches: v })}
            min={1}
            max={1000}
            integer
            ladder={[20, 50, 200, 500]}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={0} max={99} integer />
        </>
      }
      readouts={[
        { label: 'Lloyd: rounds, inertia', value: `${lloyd.length - 1}, ${formatNumber(best)}` },
        { label: 'mini-batch vs Lloyd', value: percent(mini[mini.length - 1] / best - 1) },
        {
          label: 'Elkan: distances computed',
          value: `${Math.round((100 * others.elkanDistances) / lloydDistances)}% of Lloyd's (${percent(others.elkanInertia / best - 1)})`,
        },
        { label: 'bisecting vs Lloyd', value: percent(others.bisectInertia / best - 1) },
      ]}
    >
      <ResponsiveChart aspect={720 / 300} narrowAspect={1.1} build={build} />
    </FigureFrame>
  )
}
