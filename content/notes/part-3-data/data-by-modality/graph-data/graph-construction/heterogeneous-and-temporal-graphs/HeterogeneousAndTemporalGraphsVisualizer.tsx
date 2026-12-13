import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'

type Mode = 'temporal_splits' | 'snapshot_tradeoff' | 'metapath_attention'

const MODES: { value: Mode; label: string }[] = [
  {
    value: 'temporal_splits',
    label: 'Temporal Splits: Random vs Chronological Leakage Inflation (Rossi 2020)',
  },
  {
    value: 'snapshot_tradeoff',
    label: 'Snapshot Granularity: Window Delta t vs Graph Sparsity (Pareja 2020)',
  },
  {
    value: 'metapath_attention',
    label: 'Heterogeneous Metapaths: Semantic Path Attention Weights (Wang 2019)',
  },
]

export function HeterogeneousAndTemporalGraphsVisualizer() {
  const { values, set } = useParams({
    graphMode: 'temporal_splits' as Mode,
    param1: 15,
    param2: 4,
  })

  const { graphMode, param1, param2 } = values

  const results = useMemo(() => {
    if (graphMode === 'temporal_splits') {
      // Future leakage fraction (%) from 0% to 50%
      const leakageFractions = [0, 5, 10, 15, 20, 25, 30, 35, 40, 50]
      // Offline evaluated test AUC (%) inflated by leaking future edges into past aggregations
      const leakedTestAuc = leakageFractions.map((l) => 72.0 + Math.pow(l / 50, 1.2) * 24.5)
      // True real-world forward-in-time deployment AUC (%) strictly without future leaks
      const deployAuc = leakageFractions.map((l) => Math.max(60, 72.0 - l * 0.18))

      const currLeak = param1
      const currEvalAuc = 72.0 + Math.pow(currLeak / 50, 1.2) * 24.5
      const currTrueAuc = Math.max(60, 72.0 - currLeak * 0.18)
      const inflationGap = currEvalAuc - currTrueAuc

      return {
        x: leakageFractions,
        y: leakedTestAuc,
        baseline: deployAuc,
        stat1: `Future Edge Leakage: ${currLeak}%`,
        stat2: `Inflated Eval AUC: ${currEvalAuc.toFixed(1)}%`,
        stat3: `True Deploy AUC: ${currTrueAuc.toFixed(1)}% (Gap: +${inflationGap.toFixed(1)}%)`,
        warning:
          currLeak > 10
            ? 'Random edge splitting allows future edges to participate in historical message passing; offline evaluation overestimates deployment performance by up to 25% AUC'
            : 'Chronological time-respecting split preserves the arrow of time; evaluation reflects realistic forward-in-time link prediction',
        axisXLabel: 'Future Edges Leaked into Historical Aggregation Graph (%)',
        axisYLabel: 'Dynamic Link Prediction Performance AUC (%)',
        xRange: [-2, 52] as [number, number],
        yRange: [55, 100] as [number, number],
      }
    } else if (graphMode === 'snapshot_tradeoff') {
      // Snapshot window size Delta t (days): 1 to 30 days
      const windowDays = [1, 2, 3, 5, 7, 10, 14, 21, 28, 30]
      // Graph sparsity / empty snapshot rate (% of snapshots with insufficient events)
      const emptySnapshotPct = windowDays.map((w) => Math.max(2, 85 * Math.exp(-0.25 * w)))
      // Temporal fine-grained dynamics blur / loss (% of sub-window velocity lost)
      const temporalBlurPct = windowDays.map((w) => Math.min(90, Math.pow(w / 30, 1.4) * 88))

      const currWin = Math.min(30, Math.max(1, Math.round((param1 / 50) * 29 + 1)))
      const currEmpty = Math.max(2, 85 * Math.exp(-0.25 * currWin))
      const currBlur = Math.min(90, Math.pow(currWin / 30, 1.4) * 88)

      return {
        x: windowDays,
        y: temporalBlurPct,
        baseline: emptySnapshotPct,
        stat1: `Snapshot Window: Delta t = ${currWin} days`,
        stat2: `Temporal Blur: ${currBlur.toFixed(1)}%`,
        stat3: `Empty Snapshots: ${currEmpty.toFixed(1)}%`,
        warning:
          currWin > 14
            ? 'Coarse snapshot window (Delta t > 14 days) collapses rapid temporal event orders into static aggregated edges, destroying event causality'
            : currWin < 3
              ? 'Ultra-fine snapshot window creates fragmented, empty graphs with high computational overhead; Continuous-Time TGN is preferable'
              : 'Balanced discrete snapshot pacing balances structural density with temporal evolution',
        axisXLabel: 'Discrete Graph Snapshot Window Interval Delta t (Days)',
        axisYLabel: 'Temporal Resolution Loss (%) / Empty Snapshot Fraction (%)',
        xRange: [0.5, 31] as [number, number],
        yRange: [0, 95] as [number, number],
      }
    } else {
      // Metapath candidate index: 1=APA, 2=APCPA, 3=APVPA, 4=APTPA, 5=APTPA-Extended
      const metapathIndices = [1, 2, 3, 4, 5]
      // Semantic Attention Weights (%) in HAN model across metapaths
      const attentionWeights = [48, 26, 15, 8, 3]
      // Feature divergence score (%)
      const featureDivergence = [10, 35, 60, 75, 90]

      const currIdx = Math.min(5, Math.max(1, Math.round((param1 / 50) * 4 + 1)))
      const names = [
        'Author-Paper-Author (APA)',
        'Author-Paper-Conference-Paper-Author (APCPA)',
        'Author-Paper-Venue-Paper-Author (APVPA)',
        'Author-Paper-Topic-Paper-Author (APTPA)',
        'Author-Paper-Year-Paper-Author (APYPA)',
      ]
      const currWeight = attentionWeights[currIdx - 1]
      const currDiv = featureDivergence[currIdx - 1]

      return {
        x: metapathIndices,
        y: attentionWeights,
        baseline: featureDivergence,
        stat1: `Metapath: ${names[currIdx - 1]}`,
        stat2: `Semantic Attention: ${currWeight}%`,
        stat3: `Semantic Divergence: ${currDiv}%`,
        warning:
          'Heterogeneous Graph Attention (HAN) automatically weights semantic metapaths via hierarchical attention; direct co-authorship (APA) dominates over noisy high-hop paths',
        axisXLabel: 'Heterogeneous Metapath Schema (1=APA, 2=APCPA, 3=APVPA, 4=APTPA, 5=APYPA)',
        axisYLabel: 'Learned Hierarchical Semantic Attention Weight (%)',
        xRange: [0.5, 5.5] as [number, number],
        yRange: [0, 100] as [number, number],
      }
    }
  }, [graphMode, param1, param2])

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name:
                graphMode === 'temporal_splits'
                  ? 'True Forward-in-Time Deployment AUC (%)'
                  : graphMode === 'snapshot_tradeoff'
                    ? 'Empty Snapshot Fraction (%)'
                    : 'Semantic Divergence Baseline (%)',
              x: results.x,
              y: results.baseline,
              colour: t.tab2,
              width: 1.8,
              dash: 'dashed',
            },
            {
              name:
                graphMode === 'temporal_splits'
                  ? 'Inflated Test Evaluation AUC under Leakage (%)'
                  : graphMode === 'snapshot_tradeoff'
                    ? 'Temporal Kinematic Resolution Loss (%)'
                    : 'Learned Metapath Semantic Attention (%)',
              x: results.x,
              y: results.y,
              colour: t.tab0,
              width: 2.5,
            },
          ]),
          points([{ name: 'Evaluated Topologies', x: results.x, y: results.y, colour: t.tab0, size: 7 }]),
        ],
        {
          figure: fig,
          title: 'Temporal Generalization and Metapath Semantic Weights',
          x: { label: results.axisXLabel, limits: results.xRange },
          y: { label: results.axisYLabel, limits: results.yRange },
        },
      ),
    [results, graphMode, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Heterogeneous and Temporal Graphs: Time-Respecting Splits, Snapshots, and Metapaths"
      controls={
        <>
          <Select
            width="fill"
            label="temporal/heterogeneous challenge"
            value={graphMode}
            options={MODES}
            onChange={(v) => set({ graphMode: v })}
          />
          <NumberField
            label="temporal leakage fraction (%) / window delta t / path hops"
            value={param1}
            onChange={(v) => set({ param1: v })}
            min={0}
            max={50}
            step={5}
            integer
          />
          <NumberField
            label="historical window / event density / attention temperature"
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
        { label: 'Temporal Parameter', value: results.stat1 },
        { label: 'Observed Benchmark Metric', value: results.stat2 },
        { label: 'Real-World Deployment Delta', value: results.stat3 },
        { label: 'Methodological Warning', value: results.warning },
      ]}
    >
      <ResponsiveChart aspect={2} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
