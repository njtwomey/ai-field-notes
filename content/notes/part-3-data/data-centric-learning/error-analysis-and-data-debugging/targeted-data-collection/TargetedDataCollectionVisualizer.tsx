import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'

type VisualizerMode = 'collection_efficiency' | 'shortcut_attenuation' | 'flywheel_yield'

const VISUALIZER_MODE_OPTIONS: { value: VisualizerMode; label: string }[] = [
  { value: 'collection_efficiency', label: 'Targeted vs Uniform Collection Yield (Rare Slice)' },
  { value: 'shortcut_attenuation', label: 'Counterfactual Injection & Shortcut Mitigation (Kaushik 2020)' },
  { value: 'flywheel_yield', label: 'Active Deployment Trigger Utility & Signal Density' },
]

export function TargetedDataCollectionVisualizer() {
  const { values, set } = useParams({
    visualizerMode: 'collection_efficiency' as VisualizerMode,
    slicePrevalence: 2.0,
    counterfactualRatio: 20,
  })

  const { visualizerMode, slicePrevalence, counterfactualRatio } = values

  const results = useMemo(() => {
    if (visualizerMode === 'collection_efficiency') {
      // Desired slice sample size: 50 to 500
      const desiredSizes = [50, 100, 150, 200, 250, 300, 400, 500]
      const pi = slicePrevalence / 100

      // Uniform random collection required: N_slice / pi
      const uniformRequired = desiredSizes.map((n) => Math.round(n / pi))
      // Targeted collection required: N_slice * (1 + overhead ~1.15)
      const targetedRequired = desiredSizes.map((n) => Math.round(n * 1.15))

      const currentDesired = 200
      const currUniform = Math.round(currentDesired / pi)
      const currTargeted = Math.round(currentDesired * 1.15)
      const savings = (((currUniform - currTargeted) / currUniform) * 100).toFixed(0)

      return {
        x: desiredSizes,
        y: uniformRequired,
        baseline: targetedRequired,
        stat1: `Prevalence pi_k: ${slicePrevalence.toFixed(1)}%`,
        stat2: `Targeted yield: ${currTargeted} labelled`,
        stat3: `Uniform cost: ${currUniform} labelled (${savings}% savings)`,
        warning:
          slicePrevalence < 2.0
            ? 'Extreme tail slice: uniform random collection is economically non-viable'
            : 'Targeted query harvesting concentrates annotation budget on failing cohorts',
        axisXLabel: 'Target Slice Volume Required (Examples)',
        axisYLabel: 'Total Ingestion & Labelling Volume (Examples)',
        xRange: [40, 520] as [number, number],
        yRange: [0, Math.max(...uniformRequired) * 1.05] as [number, number],
      }
    } else if (visualizerMode === 'shortcut_attenuation') {
      // Counterfactual ratio: 0% to 50%
      const ratios = [0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50]
      // Reliance on spurious shortcut: drops from 95% down to 8%
      const shortcutReliance = ratios.map((r) => 95 * Math.exp(-r / 14))
      // Out-of-distribution (OOD) accuracy: rises from 40% to 88%
      const oodAccuracy = ratios.map((r) => 40 + 48 * (1 - Math.exp(-r / 12)))

      const currReliance = 95 * Math.exp(-counterfactualRatio / 14)
      const currOOD = 40 + 48 * (1 - Math.exp(-counterfactualRatio / 12))

      return {
        x: ratios,
        y: oodAccuracy,
        baseline: shortcutReliance,
        stat1: `Counterfactual injection: ${counterfactualRatio}%`,
        stat2: `OOD robust accuracy: ${currOOD.toFixed(1)}%`,
        stat3: `Spurious shortcut reliance: ${currReliance.toFixed(1)}%`,
        warning:
          counterfactualRatio < 10
            ? 'Model exploits non-causal background shortcuts; high vulnerability under shift'
            : 'Sufficient counterexamples: decision boundary aligns with invariant causal features',
        axisXLabel: 'Counterfactual / Anti-Shortcut Share in Training Set (%)',
        axisYLabel: 'Performance Metric Percentage (%)',
        xRange: [0, 52] as [number, number],
        yRange: [0, 105] as [number, number],
      }
    } else {
      // Production triggers: 1 to 4
      // 1: Random Stream Sampling
      // 2: Softmax Margin Uncertainty (|p1 - p2| < 0.1)
      // 3: Latent Embedding OOD Anomaly
      // 4: Direct User Friction (Undo / Re-query / Negative Feedback)
      const triggers = [1, 2, 3, 4]
      // Information density (% of triggered items that resolve error modes)
      const informativeYield = [3.5, 38.0, 56.0, 78.0]
      const randomBaseline = triggers.map(() => 3.5)

      return {
        x: triggers,
        y: informativeYield,
        baseline: randomBaseline,
        stat1: 'User friction yield: 78.0% error density',
        stat2: 'Uncertainty trigger yield: 38.0%',
        stat3: 'Random baseline: 3.5% informative',
        warning: 'Deploy user friction and latent anomaly triggers to maximize data flywheel ROI',
        axisXLabel: 'Trigger Mechanism (1: Random, 2: Uncertainty, 3: OOD Anomaly, 4: User Friction)',
        axisYLabel: 'High-Value Diagnostic Yield (%)',
        xRange: [0.5, 4.5] as [number, number],
        yRange: [0, 90] as [number, number],
      }
    }
  }, [visualizerMode, slicePrevalence, counterfactualRatio])

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name:
                visualizerMode === 'collection_efficiency'
                  ? 'Targeted Harvesting Requirement'
                  : visualizerMode === 'shortcut_attenuation'
                    ? 'Spurious Shortcut Reliance'
                    : 'Uniform Random Stream Baseline',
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
                visualizerMode === 'collection_efficiency'
                  ? 'Uniform Random Sampling Requirement'
                  : visualizerMode === 'shortcut_attenuation'
                    ? 'OOD Generalization Accuracy'
                    : 'High-Value Training Signal Density',
              x: results.x,
              y: results.y,
              colour: t.tab0,
              width: 2.5,
            },
          ]),
          points([{ name: 'Operating Metrics', x: results.x, y: results.y, colour: t.tab0, size: 7 }]),
        ],
        {
          figure: fig,
          title: 'Targeted Acquisition Trajectory',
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
      title="Targeted Data Collection & Flywheel Diagnostics"
      caption="Three views, chosen with the selector, each drawn from illustrative curves. Collection yield: the number of examples to collect and label for a given number from a rare slice, by uniform sampling (blue, with markers), which needs that number divided by the slice prevalence $\pi_k$, and by targeted collection (green, dashed), which needs 15% more than the target. Counterfactual injection: out-of-distribution accuracy (blue) rises and reliance on the shortcut (green, dashed) falls as the share of counterfactual examples grows; the share field moves only the readouts. Deployment triggers: the share of high-value examples collected by random, uncertainty, out-of-distribution and user-friction triggers (blue) against the random rate of 3.5% (green, dashed)."
      controls={
        <>
          <Select
            label="collection perspective"
            value={values.visualizerMode}
            options={VISUALIZER_MODE_OPTIONS}
            onChange={(v) => set({ visualizerMode: v })}
          />
          <NumberField
            label="rare slice natural prevalence $\pi_k$ (%)"
            value={values.slicePrevalence}
            onChange={(v) => set({ slicePrevalence: v })}
            min={0.5}
            max={10.0}
            step={0.5}
          />
          <NumberField
            label="counterfactual sample share in slice (%)"
            value={values.counterfactualRatio}
            onChange={(v) => set({ counterfactualRatio: v })}
            min={0}
            max={50}
            step={5}
            integer
          />
        </>
      }
      readouts={[
        { label: 'Acquisition Setting', value: results.stat1 },
        { label: 'Targeted Output', value: results.stat2 },
        { label: 'Comparative Leverage', value: results.stat3 },
        {
          label: (
            <>
              <span
                aria-hidden
                className="mr-1.5 inline-block size-2 rounded-full"
                style={{
                  background:
                    (visualizerMode === 'collection_efficiency' && slicePrevalence < 2.0) ||
                    (visualizerMode === 'shortcut_attenuation' && counterfactualRatio < 10)
                      ? t.tab7
                      : t.tab2,
                }}
              />
              Flywheel Directive
            </>
          ),
          value: results.warning,
        },
      ]}
    >
      <ResponsiveChart aspect={2} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
