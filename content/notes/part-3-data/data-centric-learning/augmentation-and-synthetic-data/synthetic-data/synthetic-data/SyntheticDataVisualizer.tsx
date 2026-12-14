import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { erf } from 'omai-engine/numerics/special'
import { item } from 'omai-engine/tensor'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'

type VisualizerMode = 'model_collapse' | 'tstr_utility' | 'privacy_tradeoff'

const VISUALIZER_MODES: { value: VisualizerMode; label: string }[] = [
  { value: 'model_collapse', label: 'Recursive Model Collapse & Tail Erasure (Shumailov 2024)' },
  { value: 'tstr_utility', label: 'Train on Synthetic, Test on Real (TSTR) Frontier' },
  { value: 'privacy_tradeoff', label: 'Differential Privacy Epsilon vs Synthetic Utility (Dwork 2014)' },
]

export function SyntheticDataVisualizer() {
  const { values, set } = useParams({
    visualizerMode: 'model_collapse' as VisualizerMode,
    recursiveGen: 2,
    dpEpsilon: 3.0,
  })

  const { visualizerMode, recursiveGen, dpEpsilon } = values

  const results = useMemo(() => {
    if (visualizerMode === 'model_collapse') {
      // 17 domain support bins from -4.0 to +4.0
      const xs = [-4.0, -3.5, -3.0, -2.5, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]
      const g = recursiveGen

      // Original Real distribution (g=0): standard normal mu=0, sigma=1.0
      const baseSigma = 1.0
      const origDensities = xs.map(
        (x) => (1 / (baseSigma * Math.sqrt(2 * Math.PI))) * Math.exp(-0.5 * Math.pow(x / baseSigma, 2)) * 100,
      )

      // Contracted distribution at generation g: sigma_g = 1.0 * (0.82)^g
      const currSigma = Math.max(0.18, 1.0 * Math.pow(0.82, g))
      // Mean drift delta = 0.08 * g
      const currMu = 0.08 * g
      const collapsedDensities = xs.map((x) => {
        const exponent = -0.5 * Math.pow((x - currMu) / currSigma, 2)
        return (1 / (currSigma * Math.sqrt(2 * Math.PI))) * Math.exp(exponent) * 100
      })

      // Mass beyond |x| > 2 at generation g, as a share of the original tail mass
      const normalCdf = (z: number) => 0.5 * (1 + item(erf(z / Math.SQRT2)))
      const tailMass = (mu: number, sigma: number) => 1 - normalCdf((2 - mu) / sigma) + normalCdf((-2 - mu) / sigma)
      const tailCover = (100 * tailMass(currMu, currSigma)) / tailMass(0, 1)
      const varianceRatio = (Math.pow(currSigma, 2) * 100).toFixed(1)

      return {
        x: xs,
        y: collapsedDensities,
        baseline: origDensities,
        stat1: `Generation g = ${g} ${g === 0 ? '(Original Real Ground Truth)' : '(Recursive Synthetic)'}`,
        stat2: `Residual variance: ${varianceRatio}% of original`,
        stat3: `Tail event coverage: ${tailCover.toFixed(1)}%`,
        warning:
          g >= 5
            ? 'CATASTROPHIC MODEL COLLAPSE: Distribution has collapsed into a degenerate mode'
            : g >= 2
              ? 'Early model collapse: long-tail rare concepts and minority expressions erased'
              : 'Uncontaminated distribution: full support coverage maintained',
        axisXLabel: 'Latent Semantic Data Manifold Coordinate $x$',
        axisYLabel: 'Probability Density Distribution $p_g(x)$ [%]',
        xRange: [-4.2, 4.2] as [number, number],
        yRange: [0, 230] as [number, number],
        marker: null as null | { x: number; ys: number[] },
      }
    } else if (visualizerMode === 'tstr_utility') {
      // Synthetic data mix ratio from 0% (pure real) to 100% (pure synthetic)
      const synMix = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
      // High-quality calibrated generator TSTR accuracy: drops gently from 88% down to 81%
      const highQAcc = synMix.map((m) => 88.0 - 7.0 * Math.pow(m / 100, 1.3))
      // Uncalibrated / naive generator TSTR accuracy: plummets from 88% down to 52%
      const lowQAcc = synMix.map((m) => 88.0 - 36.0 * Math.pow(m / 100, 0.9))

      return {
        x: synMix,
        y: highQAcc,
        baseline: lowQAcc,
        stat1: `100% Real (TRTR): ${highQAcc[0].toFixed(1)}% accuracy`,
        stat2: `100% Synthetic (TSTR): ${highQAcc[highQAcc.length - 1].toFixed(1)}% accuracy`,
        stat3: `Fidelity retention: ${((100 * highQAcc[highQAcc.length - 1]) / highQAcc[0]).toFixed(1)}% of real`,
        warning: 'High-quality conditional synthesis retains >90% of downstream predictive utility',
        axisXLabel: 'Synthetic Data Share in Training Set (%)',
        axisYLabel: 'Real Test Set Evaluation Accuracy (%)',
        xRange: [0, 100] as [number, number],
        yRange: [45, 95] as [number, number],
        marker: null as null | { x: number; ys: number[] },
      }
    } else {
      // DP epsilon budget from 0.5 to 10.0
      const epsilons = [0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0]
      // Synthetic data utility (% of unconstrained performance)
      const utility = epsilons.map((e) => 92.0 * (1 - Math.exp(-e / 1.8)))
      // Privacy leakage / Membership inference risk (%)
      const privacyRisk = epsilons.map((e) => 5.0 + 72.0 * (1 - Math.exp(-e / 3.5)))

      const currUtil = 92.0 * (1 - Math.exp(-dpEpsilon / 1.8))
      const currRisk = 5.0 + 72.0 * (1 - Math.exp(-dpEpsilon / 3.5))

      return {
        x: epsilons,
        y: utility,
        baseline: privacyRisk,
        stat1: `Privacy budget epsilon = ${dpEpsilon.toFixed(1)}`,
        stat2: `Downstream utility: ${currUtil.toFixed(1)}%`,
        stat3: `Empirical re-id risk: ${currRisk.toFixed(1)}%`,
        warning:
          dpEpsilon < 1.5
            ? 'High privacy protection, but heavy Gaussian noise injection degrades statistical utility'
            : dpEpsilon > 6.0
              ? 'Weak privacy protection: memorization permits training record reconstruction'
              : 'Balanced DP regime: provable privacy guarantees with robust downstream utility',
        axisXLabel: 'Differential Privacy Parameter $\\varepsilon$',
        axisYLabel: 'Utility & Re-Identification Risk (%)',
        xRange: [0, 10.5] as [number, number],
        yRange: [0, 105] as [number, number],
        marker: { x: dpEpsilon, ys: [currUtil, currRisk] } as null | { x: number; ys: number[] },
      }
    }
  }, [visualizerMode, recursiveGen, dpEpsilon])

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name:
                visualizerMode === 'model_collapse'
                  ? 'Original Real Ground Truth (Gen 0)'
                  : visualizerMode === 'tstr_utility'
                    ? 'Uncalibrated Generator Baseline'
                    : 'Membership Inference Re-ID Risk',
              x: results.x,
              y: results.baseline,
              colour: t.tab2,
              dash: 'dashed',
              width: 1.8,
            },
            {
              name:
                visualizerMode === 'model_collapse'
                  ? 'Recursive Generation Density $p_g(x)$'
                  : visualizerMode === 'tstr_utility'
                    ? 'Calibrated Generator TSTR Accuracy'
                    : 'Statistical Downstream Utility',
              x: results.x,
              y: results.y,
              colour: t.tab0,
              width: 2.5,
            },
          ]),
          points([{ name: 'Operating States', x: results.x, y: results.y, colour: t.tab0, size: 7 }]),
          ...(results.marker
            ? [
                points([
                  {
                    name: 'chosen $\\varepsilon$',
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
          title: 'Synthesis Characteristic Curve',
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
      title="Synthetic Data Dynamics, Model Collapse & Privacy Inspector"
      caption="Three views, chosen with the selector, each drawn from illustrative curves. Model collapse: the density after $g$ rounds of training on the previous generation's output (blue, with markers), narrower and shifted, against the original standard normal (green, dashed); the generation field sets $g$, and the tail readout gives the mass beyond $|x| > 2$ as a share of the original's. Synthetic share: real-test accuracy as the share of synthetic training data grows, for a calibrated generator (blue) and an uncalibrated one (green, dashed). Differential privacy: downstream utility (blue) and membership-inference risk (green, dashed) both rise with the budget $\varepsilon$; ink diamonds mark both at the chosen $\varepsilon$, and the orange line can be dragged to change it."
      controls={
        <>
          <Select
            label="synthesis perspective"
            value={visualizerMode}
            options={VISUALIZER_MODES}
            onChange={(v) => set({ visualizerMode: v })}
          />
          <NumberField
            label="recursive synthetic training generation $g$ (0: Real Data)"
            value={recursiveGen}
            onChange={(v) => set({ recursiveGen: v })}
            min={0}
            max={8}
            step={1}
            integer
          />
          <NumberField
            label="differential privacy $\varepsilon$ budget"
            value={dpEpsilon}
            onChange={(v) => set({ dpEpsilon: v })}
            min={0.5}
            max={10.0}
            step={0.5}
          />
        </>
      }
      readouts={[
        { label: 'Generation / Setting', value: results.stat1 },
        { label: 'Preservation State', value: results.stat2 },
        { label: 'Integrity Metric', value: results.stat3 },
        {
          label: 'Methodological Directive',
          value: results.warning,
        },
      ]}
    >
      <ResponsiveChart
        aspect={2}
        narrowAspect={1.4}
        build={build}
        overlay={
          visualizerMode === 'privacy_tradeoff' ? (
            <DraggableLine
              colour={t.tab1}
              axis="x"
              value={dpEpsilon}
              onChange={(v) => set({ dpEpsilon: Math.round(v * 2) / 2 })}
              min={0.5}
              max={10}
              step={0.5}
              label="privacy budget epsilon"
            />
          ) : undefined
        }
      />
    </FigureFrame>
  )
}
