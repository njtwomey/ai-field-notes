import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'

type VisualizerMode = 'pr_frontier' | 'tstr_matrix' | 'memorization_nndr'

const VISUALIZER_MODES: { value: VisualizerMode; label: string }[] = [
  { value: 'pr_frontier', label: 'Precision (Fidelity) vs Recall (Diversity) Frontier (Sajjadi 2018)' },
  { value: 'tstr_matrix', label: 'TSTR vs TRTR Downstream Utility Matrix' },
  { value: 'memorization_nndr', label: 'Nearest Neighbor Distance Ratio (NNDR) & Memorisation Risk' },
]

export function SyntheticDataEvaluationVisualizer() {
  const { values, set } = useParams({
    visualizerMode: 'pr_frontier' as VisualizerMode,
    truncationPsi: 0.7,
    nndrThreshold: 0.25,
  })

  const { visualizerMode, truncationPsi, nndrThreshold } = values

  const results = useMemo(() => {
    if (visualizerMode === 'pr_frontier') {
      // Recall values from 20% to 95%
      const recalls = [20, 30, 40, 50, 60, 70, 80, 85, 90, 95]
      // SOTA Diffusion/Autoregressive frontier (convex trade-off)
      // High precision at low recall (truncated psi); lower precision at high recall
      const sotaPrecision = recalls.map((r) => Math.max(30, 96 - 0.007 * Math.pow(r - 20, 2)))
      // Mode-dropping GAN baseline: precision high initially, collapses past 55% recall
      const ganPrecision = recalls.map((r) => {
        if (r <= 50) return 92 - (r - 20) * 0.4
        return Math.max(10, 80 - Math.pow(r - 50, 1.8) * 1.6)
      })

      // Point at selected truncation psi
      // Low psi (0.2): Precision ~95%, Recall ~35% (Mode dropping)
      // High psi (1.0): Precision ~65%, Recall ~92% (High diversity, lower fidelity)
      const currRecall = 30 + (truncationPsi - 0.2) * 75
      const currPrecision = Math.max(30, 96 - 0.007 * Math.pow(currRecall - 20, 2))

      return {
        x: recalls,
        y: sotaPrecision,
        baseline: ganPrecision,
        stat1: `Truncation psi = ${truncationPsi.toFixed(1)}`,
        stat2: `Generative Precision (Fidelity): ${currPrecision.toFixed(1)}%`,
        stat3: `Generative Recall (Diversity): ${currRecall.toFixed(1)}%`,
        warning:
          truncationPsi <= 0.4
            ? 'Severe mode dropping: high image fidelity but omits major distribution modes'
            : truncationPsi >= 0.9
              ? 'High diversity, but tail generations contain unrealistic artifacts'
              : 'Balanced operational regime: high fidelity with robust support coverage',
        axisXLabel: 'Generative Recall (Diversity & Mode Coverage) [%]',
        axisYLabel: 'Generative Precision (Fidelity & Realism) [%]',
        xRange: [15, 100] as [number, number],
        yRange: [0, 105] as [number, number],
      }
    } else if (visualizerMode === 'tstr_matrix') {
      // 4 utility regimes:
      // 1: TRTR (Train on Real, Test on Real - Gold standard)
      // 2: TSTR (Train on Synthetic, Test on Real - True utility)
      // 3: TRTS (Train on Real, Test on Synthetic - Coverage check)
      // 4: TSTS (Train on Synthetic, Test on Synthetic - Dangerous illusion)
      const regimes = [1, 2, 3, 4]
      const accuracies = [88.5, 82.2, 79.4, 94.8]
      const trtrCeiling = regimes.map(() => 88.5)

      return {
        x: regimes,
        y: accuracies,
        baseline: trtrCeiling,
        stat1: 'TRTR Baseline: 88.5% accuracy',
        stat2: 'TSTR Utility: 82.2% (92.9% retention)',
        stat3: 'TSTS Overconfidence: 94.8% (+6.3% gap)',
        warning: 'CRITICAL TRAP: TSTS yields artificially high scores; always evaluate TSTR on pristine real data',
        axisXLabel: 'Evaluation Paradigm (1: TRTR, 2: TSTR, 3: TRTS, 4: TSTS)',
        axisYLabel: 'Downstream Task Evaluation Accuracy (%)',
        xRange: [0.5, 4.5] as [number, number],
        yRange: [65, 100] as [number, number],
      }
    } else {
      // NNDR distance ratio bins from 0.05 to 0.95
      const nndrs = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
      // Clean generator distribution: unimodal around 0.55
      const cleanDensity = nndrs.map(
        (d) => (1 / (0.16 * Math.sqrt(2 * Math.PI))) * Math.exp(-0.5 * Math.pow((d - 0.55) / 0.16, 2)) * 30,
      )
      // Overfitted generator copying data: sharp spike at d < 0.15
      const overfittedDensity = nndrs.map((d) => {
        if (d <= 0.2) return 55 * Math.exp(-d / 0.06)
        return 12 * Math.exp(-d / 0.3)
      })

      return {
        x: nndrs.map((d) => d * 100),
        y: cleanDensity,
        baseline: overfittedDensity,
        stat1: 'Clean generator mode: NNDR ~ 0.55',
        stat2: 'Overfitted copy peak: NNDR < 0.15',
        stat3: `Cutoff threshold: ${(nndrThreshold * 100).toFixed(0)}%`,
        warning: 'Samples with NNDR < 0.2 represent verbatim copying of training subjects, violating privacy',
        axisXLabel: 'Nearest Neighbor Distance Ratio (NNDR) [%]',
        axisYLabel: 'Empirical Sample Frequency Density',
        xRange: [0, 100] as [number, number],
        yRange: [0, 85] as [number, number],
      }
    }
  }, [visualizerMode, truncationPsi, nndrThreshold])

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name:
                visualizerMode === 'pr_frontier'
                  ? 'Mode-Dropping GAN Baseline'
                  : visualizerMode === 'tstr_matrix'
                    ? 'Real-Data Performance Ceiling (TRTR)'
                    : 'Overfitted Memorisation Profile',
              x: results.x,
              y: results.baseline,
              colour: t.tab2,
              dash: 'dashed',
              width: 1.8,
            },
            {
              name:
                visualizerMode === 'pr_frontier'
                  ? 'SOTA Generative Precision-Recall Frontier'
                  : visualizerMode === 'tstr_matrix'
                    ? 'Empirical Task Accuracy'
                    : 'Generalizing Synthetic Generator',
              x: results.x,
              y: results.y,
              colour: t.tab0,
              width: 2.5,
            },
          ]),
          points([{ name: 'Operating Knots', x: results.x, y: results.y, colour: t.tab0, size: 7 }]),
        ],
        {
          figure: fig,
          title: 'Evaluation Trajectory',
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
      title="Synthetic Data Evaluation & Fidelity-Diversity Inspector"
      caption="Three views, chosen with the selector, each drawn from illustrative curves. Precision against recall: the precision-recall frontier of a current generator (blue, with markers) against a mode-dropping GAN (green, dashed) whose precision collapses beyond 50% recall; the truncation $\psi$ moves the operating point in the readouts. Utility matrix: accuracy for the four combinations of training and testing on real or synthetic data (TRTR, TSTR, TRTS, TSTS; blue) against the real-data ceiling (green, dashed); TSTS scores highest although it never touches real data. Memorisation: the distribution of nearest-neighbour distance ratios (NNDR) for a generalising generator (blue), centred near 55%, and for one that copies training rows (green, dashed), which piles up near zero; the cutoff field changes only a readout."
      controls={
        <>
          <Select
            label="evaluation perspective"
            value={visualizerMode}
            options={VISUALIZER_MODES}
            onChange={(v) => set({ visualizerMode: v })}
          />
          <NumberField
            label="generator truncation $\psi$"
            value={truncationPsi}
            onChange={(v) => set({ truncationPsi: v })}
            min={0.2}
            max={1.0}
            step={0.1}
          />
          <NumberField
            label="memorisation distance cutoff threshold"
            value={nndrThreshold}
            onChange={(v) => set({ nndrThreshold: v })}
            min={0.1}
            max={0.6}
            step={0.05}
          />
        </>
      }
      readouts={[
        { label: 'Evaluation Domain', value: results.stat1 },
        { label: 'Primary Metric', value: results.stat2 },
        { label: 'Comparative Leverage', value: results.stat3 },
        {
          label: (
            <>
              <span
                aria-hidden
                className="mr-1.5 inline-block size-2 rounded-full"
                style={{
                  background:
                    (visualizerMode === 'pr_frontier' && truncationPsi <= 0.4) || visualizerMode === 'tstr_matrix'
                      ? t.tab0
                      : t.tab2,
                }}
              />
              Evaluation Notice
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
