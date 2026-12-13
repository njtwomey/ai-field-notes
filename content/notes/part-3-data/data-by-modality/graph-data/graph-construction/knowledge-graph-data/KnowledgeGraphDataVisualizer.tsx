import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'

type Mode = 'inverse_leakage' | 'negative_sampling' | 'filtered_mrr'

const MODES: { value: Mode; label: string }[] = [
  {
    value: 'inverse_leakage',
    label: 'Inverse Leakage: FB15k vs FB15k-237 Benchmark Inflation (Dettmers 2018)',
  },
  {
    value: 'negative_sampling',
    label: 'Negative Sampling: Bernoulli Head/Tail Corruption vs 1-to-N Collisions',
  },
  {
    value: 'filtered_mrr',
    label: 'Open-World Evaluation: Raw vs Filtered MRR on Multi-Relational Triples',
  },
]

export function KnowledgeGraphDataVisualizer() {
  const { values, set } = useParams({
    kgMode: 'inverse_leakage' as Mode,
    param1: 20,
    param2: 4,
  })

  const { kgMode, param1, param2 } = values

  const results = useMemo(() => {
    if (kgMode === 'inverse_leakage') {
      // Leakage rate rho from 0% (clean FB15k-237) to 80% (contaminated FB15k)
      const leakageRates = [0, 10, 20, 30, 40, 50, 60, 70, 80]
      // Test MRR (%) artificially boosted by memorizing r_inv(t, h) <=> r(h, t)
      const testMrr = leakageRates.map((rho) => 31.5 + Math.pow(rho / 80, 1.3) * 52.0)
      // Hits@10 (%)
      const hitsAt10 = leakageRates.map((rho) => 49.0 + Math.pow(rho / 80, 1.2) * 39.5)

      const currRho = param1
      const currMrr = 31.5 + Math.pow(currRho / 80, 1.3) * 52.0
      const currHits = 49.0 + Math.pow(currRho / 80, 1.2) * 39.5

      return {
        x: leakageRates,
        y: testMrr,
        baseline: hitsAt10,
        stat1: `Leakage Share: rho = ${currRho}% of test triples`,
        stat2: `Empirical MRR: ${(currMrr / 100).toFixed(3)}`,
        stat3: `Hits@10: ${currHits.toFixed(1)}%`,
        warning:
          currRho > 30
            ? 'Severe inverse-relation leakage; the model trivially memorizes reciprocal rule patterns (e.g. parent/child), creating artificial performance gains without learning multi-hop reasoning'
            : 'Clean non-leaking benchmark (FB15k-237 standard); models must generalize across multi-hop relational path structures',
        axisXLabel: 'Reciprocal Inverse Relation Leakage into Test Set (%)',
        axisYLabel: 'Benchmark Test Link Prediction Metric (%)',
        xRange: [-2, 82] as [number, number],
        yRange: [20, 100] as [number, number],
      }
    } else if (kgMode === 'negative_sampling') {
      // Tails-per-head ratio tph from 0.1 (N-to-1 e.g. citizen_of) to 10.0 (1-to-N e.g. director_of)
      const tphRatios = [0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 6.0, 8.0, 10.0]
      // Bernoulli corruption probability of replacing HEAD: p_head = tph / (tph + hpt)
      // where hpt = 1.0 baseline
      const headCorruptProb = tphRatios.map((tph) => (tph / (tph + 1.0)) * 100)
      // Uniform 50/50 baseline
      const uniformBaseline = tphRatios.map(() => 50)

      const currTph = 0.1 + (param1 / 80) * 9.9
      const currHeadProb = (currTph / (currTph + 1.0)) * 100
      const currTailProb = 100 - currHeadProb

      return {
        x: tphRatios,
        y: headCorruptProb,
        baseline: uniformBaseline,
        stat1: `Relation Ratio: ${currTph.toFixed(1)} tails per head`,
        stat2: `Head Corrupt Prob: ${currHeadProb.toFixed(1)}%`,
        stat3: `Tail Corrupt Prob: ${currTailProb.toFixed(1)}%`,
        warning:
          currTph > 3.0
            ? 'Strong 1-to-N relation: corrupting the head with higher probability prevents severe false-negative collisions when sampling tails'
            : currTph < 0.33
              ? 'Strong N-to-1 relation: corrupting the tail with higher probability preserves balanced negative discrimination'
              : 'Balanced 1-to-1 relation: Bernoulli sampling degenerates naturally to symmetric 50/50 corruption',
        axisXLabel: 'Relation Multiplicity: Tails per Head Ratio (TPH / HPT)',
        axisYLabel: 'Bernoulli Probability of Corrupting HEAD Entity (%)',
        xRange: [0, 10.5] as [number, number],
        yRange: [0, 100] as [number, number],
      }
    } else {
      // True target ranking position from 1 to 20
      const ranks = [1, 2, 3, 4, 5, 7, 9, 12, 15, 20]
      // In 1-to-N relations, there are k other true facts with higher scores
      const competingTrueFacts = param2 // 1 to 10
      // Raw rank includes all competing true facts: rank_raw = rank + competingTrueFacts
      const rawMrr = ranks.map((r) => (1 / (r + competingTrueFacts)) * 100)
      // Filtered rank strips all other true facts: rank_filtered = rank
      const filteredMrr = ranks.map((r) => (1 / r) * 100)

      const currRank = Math.min(20, Math.max(1, Math.round((param1 / 80) * 19 + 1)))
      const currFiltMrr = (1 / currRank) * 100
      const currRawMrr = (1 / (currRank + competingTrueFacts)) * 100
      const rawPenaltyRatio = (currFiltMrr / currRawMrr).toFixed(1)

      return {
        x: ranks,
        y: filteredMrr,
        baseline: rawMrr,
        stat1: `True Fact Rank: #${currRank}`,
        stat2: `Filtered MRR: ${(currFiltMrr / 100).toFixed(3)}`,
        stat3: `Raw MRR: ${(currRawMrr / 100).toFixed(3)} (${rawPenaltyRatio}x penalized)`,
        warning:
          'Under the Open-World Assumption, un-annotated or valid competing true triples must be filtered out during link prediction evaluation; raw MRR unfairly penalizes models for predicting valid alternative facts',
        axisXLabel: 'Ground Truth Target Entity Rank Position',
        axisYLabel: 'Reciprocal Rank (MRR x100)',
        xRange: [0.5, 20.5] as [number, number],
        yRange: [0, 105] as [number, number],
      }
    }
  }, [kgMode, param1, param2])

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name:
                kgMode === 'inverse_leakage'
                  ? 'Hits@10 Accuracy Baseline (%)'
                  : kgMode === 'negative_sampling'
                    ? 'Uniform 50/50 Corruption Baseline (%)'
                    : 'Unfiltered Raw MRR Evaluation Curve',
              x: results.x,
              y: results.baseline,
              colour: t.tab2,
              width: 1.8,
              dash: 'dashed',
            },
            {
              name:
                kgMode === 'inverse_leakage'
                  ? 'Mean Reciprocal Rank MRR (%)'
                  : kgMode === 'negative_sampling'
                    ? 'Bernoulli Head Corruption Probability (%)'
                    : 'Standard Filtered MRR Evaluation Curve',
              x: results.x,
              y: results.y,
              colour: t.tab0,
              width: 2.5,
            },
          ]),
          points([{ name: 'Benchmark Data Points', x: results.x, y: results.y, colour: t.tab0, size: 7 }]),
        ],
        {
          figure: fig,
          title: 'Knowledge Graph Benchmark Integrity and Ranking Curve',
          x: { label: results.axisXLabel, limits: results.xRange },
          y: { label: results.axisYLabel, limits: results.yRange },
        },
      ),
    [results, kgMode, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Knowledge Graph Data: Inverse Relation Leakage, Negative Sampling, and Open-World MRR"
      controls={
        <>
          <Select
            width="fill"
            label="knowledge graph challenge"
            value={kgMode}
            options={MODES}
            onChange={(v) => set({ kgMode: v })}
          />
          <NumberField
            label="inverse leakage rate rho (%) / tails-per-head ratio / candidate rank"
            value={param1}
            onChange={(v) => set({ param1: v })}
            min={0}
            max={80}
            step={5}
            integer
          />
          <NumberField
            label="negative sample count / corruption weight / relation degree"
            value={param2}
            onChange={(v) => set({ param2: v })}
            min={1}
            max={10}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'Evaluation Perspective', value: results.stat1 },
        { label: 'Primary Link Metric', value: results.stat2 },
        { label: 'Secondary Diagnostic', value: results.stat3 },
        { label: 'Benchmarking Insight', value: results.warning },
      ]}
    >
      <ResponsiveChart aspect={2} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
