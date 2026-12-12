import { useCallback, useMemo } from 'react'
import { cartesian, histogram, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, Toggle, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { pca } from 'omai-engine/decomposition'
import { standardScaler } from 'omai-engine/learn/preprocessing'
import { Generator, keyFromPath, permutation } from 'omai-engine/random'
import { item, toArray, toFlat } from 'omai-engine/tensor'

const N = 200
const D = 10
const FACTORS = 3
/** Column permutations averaged for the parallel-analysis reference. */
const PERMUTATIONS = 20

/** Fixed loadings: feature m depends on the three latent factors with weights drawn once. */
const LOADINGS = (() => {
  const r = new Generator(12)
  return Array.from({ length: D }, () => Array.from({ length: FACTORS }, () => item(r.normal([]))))
})()

/** n points x = W z + noise·ε in 10 dimensions, with three latent factors z. */
function sample(noise: number, bigUnits: boolean): number[][] {
  const r = new Generator(3)
  return Array.from({ length: N }, () => {
    const z = Array.from({ length: FACTORS }, () => item(r.normal([])))
    return LOADINGS.map((w, m) => {
      const x = w.reduce((s, wk, k) => s + wk * z[k], 0) + noise * item(r.normal([]))
      // Feature 10 recorded in units 20 times smaller, so its values are 20 times larger.
      return bigUnits && m === D - 1 ? 20 * x : x
    })
  })
}

/**
 * Horn's parallel analysis: shuffle each column independently, which keeps every feature's variance and destroys the
 * correlations, and average the explained variance ratios of the shuffled data over several shuffles.
 */
function parallelAnalysis(x: number[][]): number[] {
  const mean = Array.from({ length: D }, () => 0)
  for (let r = 0; r < PERMUTATIONS; r++) {
    const order = Array.from({ length: D }, (_, j) => toFlat(permutation(keyFromPath(0, 'scree-parallel', r, j), N)))
    const shuffled = x.map((_, i) => order.map((o, j) => x[o[i]][j]))
    pca.fit({ x: shuffled }).params.explainedVarianceRatio.forEach((v, j) => (mean[j] += v / PERMUTATIONS))
  }
  return mean
}

export function ScreePlot() {
  const { values: state, set } = useParams({ noise: 0.6, bigUnits: false as boolean, scale: false as boolean })
  const tk = useTokens()
  const { ratio, largest, chance } = useMemo(() => {
    const raw = sample(state.noise, state.bigUnits)
    const x = state.scale ? (toArray(standardScaler().fit({ x: raw }).transform(raw)) as number[][]) : raw
    const fit = pca.fit({ x }).params
    return {
      ratio: fit.explainedVarianceRatio,
      // omai's explained variance divides by n − 1; the note's covariance divides by n.
      largest: (fit.explainedVariance[0] * (N - 1)) / N,
      // The reference is meaningful when every feature has the same variance, so only on standardised data.
      chance: state.scale ? parallelAnalysis(x) : null,
    }
  }, [state.noise, state.bigUnits, state.scale])
  const cumulative = ratio.map((_, j) => ratio.slice(0, j + 1).reduce((a, b) => a + b, 0))
  const needed = cumulative.findIndex((c) => c >= 0.9) + 1
  const ks = ratio.map((_, j) => j + 1)
  const aboveChance = chance ? ratio.findIndex((v, j) => v <= chance[j]) : -1

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          histogram(ks, {
            bins: ks.flatMap((k) => [k - 0.4, k + 0.4]),
            weights: ratio,
            name: 'explained variance ratio',
            colour: tk.tab0,
            opacity: 1,
          }),
          lines([
            { name: 'cumulative', x: ks, y: cumulative, colour: tk.tab1, width: 2 },
            ...(chance
              ? [
                  {
                    name: 'parallel analysis (shuffled columns)',
                    x: ks,
                    y: chance,
                    colour: tk.fg,
                    dash: 'dashed' as const,
                    width: 2,
                  },
                ]
              : []),
          ]),
        ],
        {
          figure: fig,
          x: { label: 'component', limits: [0.5, D + 0.5], ticks: { interval: 1 } },
          y: { label: 'share of variance', limits: [0, 1] },
          legend: true,
        },
      ),
    [ks, ratio, cumulative, chance, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Scree plot"
      controls={
        <>
          <NumberField
            label="noise standard deviation"
            value={state.noise}
            onChange={(noise) => set({ noise })}
            min={0.05}
            max={3}
            step={0.05}
          />
          <Toggle
            label="feature 10 in units 20× smaller"
            value={state.bigUnits}
            onChange={(bigUnits) => set({ bigUnits })}
          />
          <Toggle label="standardise features" value={state.scale} onChange={(scale) => set({ scale })} />
        </>
      }
      caption="Ten features generated from three latent factors plus independent noise. The bars are each component's share of the total variance; the line is the cumulative share. With little noise, three components hold almost everything and the bars drop sharply after the third. Record feature 10 in units 20 times smaller and the first component becomes that feature alone, until the features are standardised. On standardised features the dashed line is Horn's parallel analysis: the average share of each component after shuffling every column independently, 20 times, which keeps each feature's variance and removes the correlations. Components whose bar rises above the dashed line explain more than chance; at noise 0.6 and at noise 2 that is the first three."
      readouts={[
        { label: 'first three components explain', value: `${(100 * cumulative[2]).toFixed(1)}%` },
        { label: 'components for 90%', value: String(needed) },
        { label: 'largest eigenvalue', value: formatNumber(largest) },
        {
          label: 'components above parallel analysis',
          value: chance ? String(aboveChance < 0 ? D : aboveChance) : 'standardise first',
        },
      ]}
    >
      <ResponsiveChart aspect={720 / 320} narrowAspect={1.3} build={build} />
    </FigureFrame>
  )
}
