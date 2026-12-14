import { useCallback, useMemo } from 'react'
import { band, cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'

type VisualizerMode = 'pareto_taxonomy' | 'sampling_efficiency' | 'fix_roi'

const VISUALIZER_MODE_OPTIONS: { value: VisualizerMode; label: string }[] = [
  { value: 'pareto_taxonomy', label: 'Error Taxonomy & Pareto Distribution (Ng 2018)' },
  { value: 'sampling_efficiency', label: 'Sampling Strategy vs Tail Error Discovery' },
  { value: 'fix_roi', label: 'Intervention ROI: Data Curation vs Model Tweaks' },
]

type ConfidenceLevel = 'high' | 'marginal' | 'all'

const CONFIDENCE_LEVEL_OPTIONS: { value: ConfidenceLevel; label: string }[] = [
  { value: 'all', label: 'All Misclassifications' },
  { value: 'high', label: 'High-Confidence Blunders ($p > 0.90$)' },
  { value: 'marginal', label: 'Boundary Indecision ($0.45 < p < 0.55$)' },
]

export function ErrorAnalysisVisualizer() {
  const { values, set } = useParams({
    visualizerMode: 'pareto_taxonomy' as VisualizerMode,
    auditSampleSize: 100,
    confidenceLevel: 'all' as ConfidenceLevel,
  })

  const { visualizerMode, auditSampleSize, confidenceLevel } = values

  const results = useMemo(() => {
    if (visualizerMode === 'pareto_taxonomy') {
      // 6 failure categories
      const categories = [1, 2, 3, 4, 5, 6]
      let shares: number[]
      if (confidenceLevel === 'high') {
        // High confidence errors are dominated by label errors & spurious shortcuts
        shares = [44, 28, 14, 8, 4, 2]
      } else if (confidenceLevel === 'marginal') {
        // Marginal errors are dominated by boundary ambiguity and capacity
        shares = [8, 12, 19, 15, 31, 15]
      } else {
        // All errors
        shares = [29, 22, 18, 14, 11, 6]
      }

      // Pareto cumulative sum
      let running = 0
      const cum = shares.map((s) => {
        running += s
        return running
      })

      const topShare = shares[0]
      const top3Share = cum[2]
      // Standard error of proportion at chosen sample size: sqrt(p * (1-p) / N)
      const margin = (share: number) => 1.96 * Math.sqrt(((share / 100) * (1 - share / 100)) / auditSampleSize) * 100
      const marginErr = margin(topShare)

      return {
        x: categories,
        y: shares,
        baseline: cum,
        stat1: `Leading failure mode: ${topShare}%`,
        stat2: `Top-3 causes cover ${top3Share}% of errors`,
        stat3: `95% CI: ±${marginErr.toFixed(1)}% (N=${auditSampleSize})`,
        warning:
          topShare >= 40
            ? 'Concentrated failure bottleneck: targeted data fix eliminates over 40% of errors'
            : 'Distributed failure profile: multi-pronged data and pipeline interventions required',
        axisXLabel:
          'Taxonomy Category (1: Label Error, 2: Spurious Shortcut, 3: Rare Slice, 4: Sensor/Noise, 5: Ambiguous, 6: Model Capacity)',
        axisYLabel: 'Proportion of Total Errors (%)',
        xRange: [0.5, 6.5] as [number, number],
        yRange: [0, 105] as [number, number],
        ci: {
          lower: shares.map((v) => Math.max(0, v - margin(v))),
          upper: shares.map((v) => v + margin(v)),
        } as null | { lower: number[]; upper: number[] },
        marker: null as null | { x: number; ys: number[] },
      }
    } else if (visualizerMode === 'sampling_efficiency') {
      // Sample size from 25 to 300
      const sizes = [25, 50, 75, 100, 150, 200, 250, 300]
      // Tail failure modes discovered:
      // Stratified slice sampling discovers tail modes rapidly
      const stratifiedDiscovery = sizes.map((n) => Math.min(100, 100 * (1 - Math.exp(-n / 45))))
      // Uniform random sampling discovers tail modes much slower
      const randomDiscovery = sizes.map((n) => Math.min(100, 100 * (1 - Math.exp(-n / 130))))

      const currentStrat = Math.min(100, 100 * (1 - Math.exp(-auditSampleSize / 45)))
      const currentRand = Math.min(100, 100 * (1 - Math.exp(-auditSampleSize / 130)))

      return {
        x: sizes,
        y: stratifiedDiscovery,
        baseline: randomDiscovery,
        stat1: `Stratified yield: ${currentStrat.toFixed(0)}% tail modes`,
        stat2: `Random yield: ${currentRand.toFixed(0)}% tail modes`,
        stat3: `Discovery acceleration: ${(currentStrat / Math.max(1, currentRand)).toFixed(1)}x`,
        warning: 'Uniform random sampling overlooks critical tail slices; use stratified error sampling',
        axisXLabel: 'Audit Sample Size (Inspected Mistakes)',
        axisYLabel: 'Rare Failure Mode Discovery Coverage (%)',
        xRange: [20, 310] as [number, number],
        yRange: [0, 105] as [number, number],
        ci: null as null | { lower: number[]; upper: number[] },
        marker: { x: auditSampleSize, ys: [currentStrat, currentRand] } as null | { x: number; ys: number[] },
      }
    } else {
      // Interventions: 1 to 5
      // 1: Relabel Mislabeled Ground Truth (Data)
      // 2: Augment Underrepresented Slices (Data)
      // 3: Feature Engineering / Regularization (Pipeline)
      // 4: Deeper Architecture / Scaling (Model)
      // 5: Hyperparameter Grid Search (Tuning)
      const interventions = [1, 2, 3, 4, 5]
      // Expected Error Rate Reduction (%)
      const reduction = [28, 22, 14, 9, 3]
      // Engineering Effort in Days
      const effortDays = [3, 5, 8, 14, 7]
      // Efficiency ratio (Reduction % per Eng Day)
      const efficiency = reduction.map((r, i) => (r / effortDays[i]) * 10)

      return {
        x: interventions,
        y: reduction,
        baseline: efficiency,
        stat1: `Data cleaning ROI: ${(reduction[0] / effortDays[0]).toFixed(1)}% error drop/day`,
        stat2: `Model tuning ROI: ${(reduction[4] / effortDays[4]).toFixed(1)}% error drop/day`,
        stat3: `Data interventions offer ~${Math.round(reduction[0] / effortDays[0] / (reduction[4] / effortDays[4]))}x leverage`,
        warning: 'Engineers default to architecture tweaks; data fixes produce drastically higher ROI',
        axisXLabel: 'Intervention (1: Clean Labels, 2: Collect Slice, 3: Features, 4: Arch Scale, 5: Grid Search)',
        axisYLabel: 'Error Reduction Impact vs ROI Factor',
        xRange: [0.5, 5.5] as [number, number],
        yRange: [0, 35] as [number, number],
        ci: null as null | { lower: number[]; upper: number[] },
        marker: null as null | { x: number; ys: number[] },
      }
    }
  }, [visualizerMode, auditSampleSize, confidenceLevel])

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          ...(results.ci
            ? [
                band([
                  {
                    name: '95% interval at audit size $N$',
                    x: results.x,
                    lower: results.ci.lower,
                    upper: results.ci.upper,
                    colour: t.tab0,
                    opacity: 0.2,
                  },
                ]),
              ]
            : []),
          lines([
            {
              name:
                visualizerMode === 'pareto_taxonomy'
                  ? 'Cumulative Pareto Error Share'
                  : visualizerMode === 'sampling_efficiency'
                    ? 'Uniform Random Sampling Baseline'
                    : 'ROI Efficiency (Impact / Eng-Day)',
              x: results.x,
              y: results.baseline,
              colour: t.tab2,
              width: 1.8,
              dash: 'dashed',
            },
          ]),
          lines([
            {
              name:
                visualizerMode === 'pareto_taxonomy'
                  ? 'Discrete Category Share'
                  : visualizerMode === 'sampling_efficiency'
                    ? 'Stratified Slice Sampling Coverage'
                    : 'Error Reduction Potential (%)',
              x: results.x,
              y: results.y,
              colour: t.tab0,
              width: 2.5,
            },
          ]),
          points([{ name: 'Observation Bins', x: results.x, y: results.y, colour: t.tab0, size: 7 }]),
          ...(results.marker
            ? [
                points([
                  {
                    name: 'chosen audit size',
                    x: results.marker.ys.map(() => results.marker!.x),
                    y: results.marker.ys,
                    colour: t.fg,
                    symbol: 'diamond',
                    size: 10,
                  },
                ]),
              ]
            : []),
        ],
        {
          figure: fig,
          title: 'Failure Analysis Trajectory',
          x: { label: results.axisXLabel, limits: results.xRange },
          y: { label: results.axisYLabel, limits: results.yRange },
        },
      ),
    [results, visualizerMode, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Systematic Error Analysis & Failure Attribution Explorer"
      caption="Three views, chosen with the selector, each drawn from illustrative values. Error taxonomy: the share of errors in each of six categories (blue, with markers) and their cumulative share (green, dashed) for the chosen prediction slice; high-confidence errors concentrate in label errors, errors near the boundary spread across categories; the blue band is the 95% interval of each share for an audit of $N$ errors. Sampling: the coverage of rare failure modes against the number of errors inspected, for slice-stratified sampling (blue) and uniform random sampling (green, dashed); ink diamonds mark both at the audit size $N$, and the orange line can be dragged to change it. Intervention return: the error reduction of five interventions, from cleaning labels to a grid search (blue), and the reduction per engineering day (green, dashed)."
      controls={
        <>
          <Select
            label="analysis perspective"
            value={values.visualizerMode}
            options={VISUALIZER_MODE_OPTIONS}
            onChange={(v) => set({ visualizerMode: v })}
          />
          <NumberField
            label="audit sample size $N$"
            value={values.auditSampleSize}
            onChange={(v) => set({ auditSampleSize: v })}
            min={25}
            max={300}
            step={25}
            integer
          />
          <Select
            label="prediction slice filter"
            value={values.confidenceLevel}
            options={CONFIDENCE_LEVEL_OPTIONS}
            onChange={(v) => set({ confidenceLevel: v })}
          />
        </>
      }
      readouts={[
        { label: 'Attribution Metric', value: results.stat1 },
        { label: 'Coverage / Yield', value: results.stat2 },
        { label: 'Statistical Bounds', value: results.stat3 },
        {
          label: 'Engineering Direction',
          value: results.warning,
        },
      ]}
    >
      <ResponsiveChart
        aspect={2}
        narrowAspect={1.4}
        build={build}
        overlay={
          visualizerMode === 'sampling_efficiency' ? (
            <DraggableLine
              colour={t.tab1}
              axis="x"
              value={auditSampleSize}
              onChange={(v) => set({ auditSampleSize: Math.round(v / 25) * 25 })}
              min={25}
              max={300}
              step={25}
              label="audit sample size"
            />
          ) : undefined
        }
      />
    </FigureFrame>
  )
}
