import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'

type VisualizerMode = 'cartography_map' | 'epoch_trajectories' | 'forgetting_distribution'

const VISUALIZER_MODE_OPTIONS: { value: VisualizerMode; label: string }[] = [
  { value: 'cartography_map', label: 'Dataset Cartography Plane (Swayamdipta 2020)' },
  { value: 'epoch_trajectories', label: 'Per-Example True-Class Probabilities Across Epochs' },
  { value: 'forgetting_distribution', label: 'Forgetting Events & Unforgettable Data (Toneva 2019)' },
]

type SelectedCohort = 'easy' | 'ambiguous' | 'hard' | 'all'

const SELECTED_COHORT_OPTIONS: { value: SelectedCohort; label: string }[] = [
  { value: 'all', label: 'Full Dataset Landscape' },
  { value: 'ambiguous', label: 'Ambiguous Slice (High Generalization Value)' },
  { value: 'hard', label: 'Hard-to-Learn Slice (Enriched for Label Noise)' },
  { value: 'easy', label: 'Easy-to-Learn Slice (Prunable Canonical Data)' },
]

export function TrainingDynamicsDiagnosticsVisualizer() {
  const { values, set } = useParams({
    visualizerMode: 'cartography_map' as VisualizerMode,
    selectedCohort: 'all' as SelectedCohort,
    epochCount: 20,
  })

  const { visualizerMode, selectedCohort, epochCount } = values

  const results = useMemo(() => {
    if (visualizerMode === 'cartography_map') {
      // Confidence mu from 0.05 to 0.95
      const confidences = [0.05, 0.12, 0.22, 0.35, 0.45, 0.52, 0.62, 0.72, 0.82, 0.9, 0.96]
      // In cartography, variability peaks at intermediate confidence (inverted parabola)
      const maxVar = 0.42 * Math.sqrt(Math.min(1.0, epochCount / 20))
      const variabilities = confidences.map((c) => 4 * maxVar * c * (1 - c))

      // Envelope baseline for easy/hard division
      const envelope = confidences.map(() => 0.15)

      let stat1 = 'Cartography coordinate: (mu_i, sigma_i)'
      let stat2 = 'Total instances: 100% indexed'
      let stat3 = 'Ambiguous band: sigma > 0.25'
      let warning = 'Track example trajectories over training to expose data quality taxonomy'

      if (selectedCohort === 'ambiguous') {
        stat1 = 'Ambiguous slice: ~32% of dataset'
        stat2 = 'OOD transfer: drives generalization'
        stat3 = 'Boundary uncertainty: sigma_i in [0.25, 0.45]'
        warning = 'Ambiguous examples contain the highest gradient utility for out-of-domain transfer'
      } else if (selectedCohort === 'hard') {
        stat1 = 'Hard slice: ~14% of dataset'
        stat2 = 'Noise enrichment: >60% mislabeled'
        stat3 = 'Low confidence: mu_i < 0.25'
        warning = 'Hard-to-learn examples are prime candidates for label verification and cleaning'
      } else if (selectedCohort === 'easy') {
        stat1 = 'Easy slice: ~54% of dataset'
        stat2 = 'Pruning tolerance: up to 50% prunable'
        stat3 = 'Canonical stability: mu_i > 0.80'
        warning = 'Easy examples are learned immediately and contribute near-zero late training gradient'
      }

      // Instances in the chosen cohort: hard mu < 0.25, easy mu > 0.80, ambiguous sigma > 0.25
      const inCohort = confidences.map((c, i) =>
        selectedCohort === 'hard'
          ? c < 0.25
          : selectedCohort === 'easy'
            ? c > 0.8
            : selectedCohort === 'ambiguous'
              ? variabilities[i] > 0.25
              : false,
      )

      return {
        x: confidences.map((c) => c * 100),
        y: variabilities.map((v) => v * 100),
        baseline: envelope.map((e) => e * 100) as number[] | null,
        highlight: {
          name: 'chosen cohort',
          x: confidences.filter((_, i) => inCohort[i]).map((c) => c * 100),
          y: variabilities.filter((_, i) => inCohort[i]).map((v) => v * 100),
        } as null | { name: string; x: number[]; y: number[] },
        stat1,
        stat2,
        stat3,
        warning,
        axisXLabel: 'Model Confidence $\\mu_i$: Mean True-Class Probability (%)',
        axisYLabel: 'Variability $\\sigma_i$: Std Dev of Probability (%)',
        xRange: [0, 100] as [number, number],
        yRange: [0, 50] as [number, number],
      }
    } else if (visualizerMode === 'epoch_trajectories') {
      // Epochs from 1 to 20
      const epochs = [1, 2, 3, 4, 6, 8, 10, 12, 14, 16, 18, 20]
      // 1. Easy example: rapidly hits 98%
      const easyP = epochs.map((e) => 100 * (1 - Math.exp(-e / 1.2)))
      // 2. Ambiguous example: oscillates with high frequency
      const ambigP = epochs.map((e) => 50 + 28 * Math.sin(e * 1.1) * Math.exp(-e / 30))
      // 3. Mislabeled example: stays low, late memorization bump
      const mislabeledP = epochs.map((e) => 8 + (e > 14 ? (35 * (e - 14)) / 6 : 4 * Math.sin(e)))

      let currentCurve = ambigP
      let baselineCurve = easyP
      if (selectedCohort === 'hard') {
        currentCurve = mislabeledP
        baselineCurve = easyP
      } else if (selectedCohort === 'easy') {
        currentCurve = easyP
        baselineCurve = mislabeledP
      }

      return {
        x: epochs,
        y: currentCurve,
        baseline: baselineCurve as number[] | null,
        highlight: null as null | { name: string; x: number[]; y: number[] },
        stat1: 'Canonical: p > 0.90 within 3 epochs',
        stat2: 'Ambiguous: oscillates across epochs',
        stat3: 'Label error: resists fit until memorization',
        warning: 'Sudden late memorization of low-probability examples signals overfitting on label noise',
        axisXLabel: 'Training Epoch $e$',
        axisYLabel: 'True-Class Softmax Probability $P(y = y_i)$ [%]',
        xRange: [1, 21] as [number, number],
        yRange: [0, 105] as [number, number],
      }
    } else {
      // Forgetting events 0 to 10
      const events = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
      // Proportions in dataset: Unforgettable (0) is ~42%, then rapid decay
      const proportions = [42.0, 18.0, 12.0, 8.5, 6.0, 4.5, 3.2, 2.3, 1.6, 1.1, 0.8]
      const frequent = proportions.filter((_, i) => events[i] >= 4).reduce((s, v) => s + v, 0)

      return {
        x: events,
        y: proportions,
        baseline: null as number[] | null,
        highlight: { name: 'unforgettable ($F = 0$)', x: [events[0]], y: [proportions[0]] } as null | {
          name: string
          x: number[]
          y: number[]
        },
        stat1: `Unforgettable (F = 0): ${proportions[0].toFixed(1)}% of data`,
        stat2: `Frequently forgotten (F >= 4): ${frequent.toFixed(1)}%`,
        stat3: 'Pruning 30% unforgettable: zero accuracy drop',
        warning: 'Unforgettable examples can be safely pruned to drastically cut epoch training wall-time',
        axisXLabel: 'Count of Forgetting Events During Training',
        axisYLabel: 'Dataset Proportion (%)',
        xRange: [-0.5, 10.5] as [number, number],
        yRange: [0, 48] as [number, number],
      }
    }
  }, [visualizerMode, selectedCohort, epochCount])

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          ...(results.baseline
            ? [
                lines([
                  {
                    name:
                      visualizerMode === 'cartography_map'
                        ? 'Low Variability Partition Threshold'
                        : 'Reference Trajectory',
                    x: results.x,
                    y: results.baseline,
                    colour: t.tab2,
                    width: 1.8,
                    dash: 'dashed',
                  },
                ]),
              ]
            : []),
          lines([
            {
              name:
                visualizerMode === 'cartography_map'
                  ? 'Variability Envelope sigma(mu)'
                  : visualizerMode === 'epoch_trajectories'
                    ? 'Active Example Probability Path'
                    : 'Forgetting Event Distribution',
              x: results.x,
              y: results.y,
              colour: t.tab0,
              width: 2.5,
            },
          ]),
          points([{ name: 'Indexed Instances', x: results.x, y: results.y, colour: t.tab0, size: 7 }]),
          ...(results.highlight && results.highlight.x.length > 0
            ? [
                points([
                  {
                    name: results.highlight.name,
                    x: results.highlight.x,
                    y: results.highlight.y,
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
          title: 'Training Trajectory Space',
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
      title="Training Dynamics & Dataset Cartography Diagnostics"
      caption="Three views, chosen with the selector, each drawn from illustrative curves. Cartography: the largest variability $\sigma_i$ of an example's true-class probability across epochs against its mean confidence $\mu_i$ (blue, with markers), highest for ambiguous examples near 50% confidence, against a variability threshold of 15% (green, dashed); observing fewer than 20 epochs $E$ lowers the curve, and ink diamonds mark the instances of the chosen cohort (hard: $\mu_i < 0.25$, easy: $\mu_i > 0.8$, ambiguous: $\sigma_i > 0.25$). Trajectories: the true-class probability across epochs of one example from the chosen cohort (blue; an ambiguous one for the full dataset) against a reference example (green, dashed), an easy one for the ambiguous and hard cohorts and a mislabelled one for the easy cohort. Forgetting: the share of examples by the number of forgetting events (blue); the 42% never forgotten are marked by an ink diamond at zero events."
      controls={
        <>
          <Select
            label="diagnostic view"
            value={values.visualizerMode}
            options={VISUALIZER_MODE_OPTIONS}
            onChange={(v) => set({ visualizerMode: v })}
          />
          <Select
            label="cartography cohort"
            value={values.selectedCohort}
            options={SELECTED_COHORT_OPTIONS}
            onChange={(v) => set({ selectedCohort: v })}
          />
          <NumberField
            label="training observation epochs $E$"
            value={values.epochCount}
            onChange={(v) => set({ epochCount: v })}
            min={5}
            max={40}
            step={5}
            integer
          />
        </>
      }
      readouts={[
        { label: 'Dynamics Coordinate', value: results.stat1 },
        { label: 'Generalization / Utility', value: results.stat2 },
        { label: 'Diagnostic Threshold', value: results.stat3 },
        {
          label: 'Optimization Insight',
          value: results.warning,
        },
      ]}
    >
      <ResponsiveChart aspect={2} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
