import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'

type Mode = 'split_generalization' | 'cluster_distribution' | 'distance_separation'

const MODES: { value: Mode; label: string }[] = [
  {
    value: 'split_generalization',
    label: 'Generalization Gap: Random vs Bemis-Murcko Scaffold vs Butina (Wu 2018)',
  },
  {
    value: 'cluster_distribution',
    label: 'Scaffold Heavy Tail: Cluster Size Distribution & Greedy Allocation (Bemis 1996)',
  },
  {
    value: 'distance_separation',
    label: 'Chemical Distance: Max Train-Test Tanimoto Similarity Distribution',
  },
]

export function ScaffoldAndSimilaritySplitsVisualizer() {
  const { values, set } = useParams({
    mode: 'split_generalization' as Mode,
    param1: 50,
    param2: 3,
  })

  const { mode, param1, param2 } = values

  const results = useMemo(() => {
    if (mode === 'split_generalization') {
      const tau = param1 // 20% to 80%
      // Compare 3 split paradigms across increasing model complexity or chemical distance
      const complexitySteps = [1, 2, 3, 4, 5, 6, 7, 8]
      const randomTestAUC: number[] = []
      const scaffoldTestAUC: number[] = []

      for (const step of complexitySteps) {
        // Random split test performance remains high (memorizes congeneric series)
        randomTestAUC.push(93.5 + 0.6 * step)
        // Scaffold split performance reflects genuine extrapolation, dropping with complexity/shift
        const baseDrop = 22.0 * (tau / 50)
        scaffoldTestAUC.push(Math.max(55, 88.0 - baseDrop * 0.4 + 1.2 * step - 0.25 * step * step))
      }

      const activeRandom = 93.5 + 0.6 * 5
      const baseDrop = 22.0 * (tau / 50)
      const activeScaffold = Math.max(55, 88.0 - baseDrop * 0.4 + 1.2 * 5 - 0.25 * 25)

      return {
        x: complexitySteps,
        y1: randomTestAUC,
        y2: scaffoldTestAUC,
        stat1: `Cutoff τ = ${tau}% similarity`,
        stat2: `Random Test AUC: ${activeRandom.toFixed(1)}% (inflated)`,
        stat3: `Scaffold Test AUC: ${activeScaffold.toFixed(1)}% (honest)`,
        insight: `Generalization deficit: ${(activeRandom - activeScaffold).toFixed(1)}% drop on novel chemotypes`,
        axisXLabel: 'Model Capacity / Scaffold Divergence Step',
        axisYLabel: 'Test ROC-AUC Score (%)',
        xRange: [0.5, 8.5] as [number, number],
        yRange: [50, 100] as [number, number],
      }
    } else if (mode === 'cluster_distribution') {
      // Power-law distribution of scaffold sizes in a typical 5,000 compound screening library
      // Rank 1 to 20 dominant scaffolds
      const ranks = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 16, 18, 20]
      const rawClusterSizes: number[] = []
      const cumulativeFractions: number[] = []

      let cumulative = 0
      const totalMols = 5000
      const superScaffoldFactor = param1 / 50 // 0.4 to 1.6

      for (const r of ranks) {
        // Zipfian distribution: size ~ C / r^gamma
        const size = Math.round((950 * superScaffoldFactor) / Math.pow(r, 0.85))
        cumulative += size
        rawClusterSizes.push(size)
        cumulativeFractions.push(Math.min(100, (cumulative / totalMols) * 100))
      }

      return {
        x: ranks,
        y1: rawClusterSizes,
        y2: cumulativeFractions,
        stat1: `Top scaffold: ${rawClusterSizes[0]} molecules`,
        stat2: `Top 10 hold ${cumulativeFractions[9]?.toFixed(0) ?? 40}% of library`,
        stat3: 'Greedy split: 80% train / 10% val / 10% test',
        insight: 'Super-scaffolds disrupt split ratios if cluster size exceeds test partition budget',
        axisXLabel: 'Scaffold Cluster Rank (1 = largest)',
        axisYLabel: 'Molecules per Scaffold & Cumulative Library (%)',
        xRange: [0.5, 21] as [number, number],
        yRange: [0, 1000] as [number, number],
      }
    } else {
      // Maximum pairwise Tanimoto similarity between test set and nearest training molecule
      // Histogram percentiles from 10% to 100%
      const similarityBins = [20, 30, 40, 50, 60, 70, 80, 90, 100]
      const randomNearSim: number[] = []
      const scaffoldNearSim: number[] = []

      for (const sim of similarityBins) {
        // Random split test molecules almost always have a near-identical analog (sim >= 0.85)
        const randProb = 100 / (1 + Math.exp(-0.15 * (sim - 75)))
        // Scaffold split enforces severe separation (sim rarely exceeds 0.50)
        const scafProb = 100 / (1 + Math.exp(-0.12 * (sim - 42)))
        randomNearSim.push(randProb)
        scaffoldNearSim.push(scafProb)
      }

      return {
        x: similarityBins,
        y1: randomNearSim,
        y2: scaffoldNearSim,
        stat1: 'Tanimoto: T(a, b) = |a ∩ b| / |a ∪ b|',
        stat2: 'Random max Sim: ~0.92 (near twins)',
        stat3: 'Scaffold max Sim: ~0.45 (distant)',
        insight: 'Scaffold splits eliminate chemical memorization shortcuts',
        axisXLabel: 'Nearest-Neighbor Tanimoto Similarity (%)',
        axisYLabel: 'Cumulative Compounds (%)',
        xRange: [15, 102] as [number, number],
        yRange: [0, 100] as [number, number],
      }
    }
  }, [mode, param1, param2])

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name:
                mode === 'split_generalization'
                  ? 'Random Train-Test Split (Inflated Test ROC-AUC %)'
                  : mode === 'cluster_distribution'
                    ? 'Cluster Size (Count of Molecules)'
                    : 'Random Split Nearest-Neighbor Cumulative CDF (%)',
              x: results.x,
              y: results.y1,
              colour: t.tab0,
              width: 2.5,
            },
            {
              name:
                mode === 'split_generalization'
                  ? 'Bemis-Murcko Scaffold Split (Honest Generalization %)'
                  : mode === 'cluster_distribution'
                    ? 'Cumulative Library Fraction (%)'
                    : 'Scaffold Split Nearest-Neighbor Cumulative CDF (%)',
              x: results.x,
              y: results.y2,
              colour: t.tab1,
              width: 2.0,
              dash: 'dashed',
            },
          ]),
          points([{ name: 'Evaluated Regimes', x: results.x, y: results.y1, colour: t.tab0, size: 7 }]),
        ],
        {
          figure: fig,
          title: 'Evaluation Fidelity and Chemical Cluster Partitioning Dynamics',
          x: { label: results.axisXLabel, limits: results.xRange },
          y: { label: results.axisYLabel, limits: results.yRange },
        },
      ),
    [results, mode, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Scaffold and Similarity Splits: Performance Leakage, Power-Law Scaffolds, and Chemical Distances"
      controls={
        <>
          <Select
            width="fill"
            label="split evaluation"
            value={mode}
            options={MODES}
            onChange={(v) => set({ mode: v })}
          />
          <NumberField
            label="similarity cutoff threshold tau (%) / super-scaffold proportion (%)"
            value={param1}
            onChange={(v) => set({ param1: v })}
            min={20}
            max={80}
            step={10}
            integer
          />
          <NumberField
            label="library scaffold diversity index / test holdout budget (%)"
            value={param2}
            onChange={(v) => set({ param2: v })}
            min={1}
            max={5}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'Split Criterion', value: results.stat1 },
        { label: 'Random Baseline', value: results.stat2 },
        { label: 'Rigorous Split Metric', value: results.stat3 },
        { label: 'Generalization Insight', value: results.insight },
      ]}
    >
      <ResponsiveChart aspect={2} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
