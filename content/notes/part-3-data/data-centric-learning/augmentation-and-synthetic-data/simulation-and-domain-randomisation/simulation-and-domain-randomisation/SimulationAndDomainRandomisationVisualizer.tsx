import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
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

type VisualizerMode = 'randomization_breadth' | 'adversarial_alignment' | 'ablation_synergy'

const VISUALIZER_MODES: { value: VisualizerMode; label: string }[] = [
  { value: 'randomization_breadth', label: 'Domain Randomisation Breadth vs Real-World Transfer (Tobin 2017)' },
  { value: 'adversarial_alignment', label: 'Domain Adversarial Adaptation Feature Alignment (Ganin 2016)' },
  { value: 'ablation_synergy', label: 'Visual vs Dynamics Randomisation Factor Synergy' },
]

export function SimulationAndDomainRandomisationVisualizer() {
  const { values, set } = useParams({
    visualizerMode: 'randomization_breadth' as VisualizerMode,
    randomizationRange: 6,
    adversarialLambda: 0.5,
  })

  const { visualizerMode, randomizationRange, adversarialLambda } = values

  const results = useMemo(() => {
    if (visualizerMode === 'randomization_breadth') {
      // Randomization range sigma from 0 to 10
      const sigmas = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
      // Synthetic simulation training accuracy: decays slowly as variance expands task difficulty
      const simAcc = sigmas.map((s) => Math.max(70, 99 - s * 2.2))
      // Real-world zero-shot transfer accuracy: starts at ~12% (photorealism gap), peaks at sigma=6-7, drops if over-randomized
      const realAcc = sigmas.map((s) => {
        if (s === 0) return 12.0
        if (s <= 6) return 12.0 + 76.0 * (1 - Math.exp(-s / 2.2))
        // Peak and slight decay past 7
        return 88.0 - Math.pow(s - 6.5, 2) * 1.8
      })

      const currSim = Math.max(70, 99 - randomizationRange * 2.2)
      const currReal =
        randomizationRange <= 6
          ? 12.0 + 76.0 * (1 - Math.exp(-randomizationRange / 2.2))
          : 88.0 - Math.pow(randomizationRange - 6.5, 2) * 1.8

      return {
        x: sigmas,
        y: realAcc,
        baseline: simAcc,
        stat1: `Randomization breadth: ${randomizationRange} / 10`,
        stat2: `Real-world zero-shot accuracy: ${currReal.toFixed(1)}%`,
        stat3: `Sim-to-real gap: ${(currSim - currReal).toFixed(1)}%`,
        warning:
          randomizationRange <= 2
            ? 'Reality Gap: clean simulator models fail catastrophically on physical hardware'
            : randomizationRange >= 9
              ? 'Over-randomisation: extreme unphysical variance degrades policy capability'
              : 'Optimal Domain Randomisation: real world appears as one more simulation variation',
        axisXLabel: 'Randomisation Breadth $\\sigma$ (Textures, Lighting, Dynamics)',
        axisYLabel: 'Task Performance Accuracy (%)',
        xRange: [-0.5, 10.5] as [number, number],
        yRange: [0, 105] as [number, number],
        marker: { x: randomizationRange, y: currReal } as null | { x: number; y: number },
      }
    } else if (visualizerMode === 'adversarial_alignment') {
      // Training steps 0 to 100
      const steps = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
      const l = adversarialLambda

      // Domain discrepancy without adaptation (remains high ~78%)
      const unadaptedDiscrepancy = steps.map(() => 78.0)
      // Domain discrepancy with gradient reversal: drops smoothly
      const adaptedDiscrepancy = steps.map((s) => 78.0 * Math.exp(-s * (0.015 + 0.035 * l)))

      const finalDiscrepancy = (78.0 * Math.exp(-100 * (0.015 + 0.035 * l))).toFixed(1)

      return {
        x: steps,
        y: adaptedDiscrepancy,
        baseline: unadaptedDiscrepancy,
        stat1: `Adaptation weight lambda = ${l.toFixed(1)}`,
        stat2: `Residual domain gap: ${finalDiscrepancy}%`,
        stat3: 'Gradient Reversal Layer (GRL)',
        warning: 'Adversarial feature alignment forces latent space to be invariant to sim vs real origin',
        axisXLabel: 'Domain Adaptation Steps (% of Training)',
        axisYLabel: 'Empirical Domain Discrepancy ($d_{\\mathcal{H}}$) [%]',
        xRange: [0, 100] as [number, number],
        yRange: [0, 90] as [number, number],
        marker: null as null | { x: number; y: number },
      }
    } else {
      // 4 ablation regimes:
      // 1: Photorealistic Sim Only (No DR)
      // 2: Visual Randomisation Only (Textures & Lights)
      // 3: Dynamics Randomisation Only (Mass, Friction, Latency)
      // 4: Joint Visual + Dynamics Randomisation
      const regimes = [1, 2, 3, 4]
      const successRates = [14.0, 48.0, 38.0, 89.5]
      const simUpperLimit = regimes.map(() => 98.0)

      return {
        x: regimes,
        y: successRates,
        baseline: simUpperLimit,
        stat1: `Visual only: ${successRates[1].toFixed(1)}% real success`,
        stat2: `Dynamics only: ${successRates[2].toFixed(1)}% real success`,
        stat3: `Joint Visual+Dynamics: ${successRates[3].toFixed(1)}% success`,
        warning: 'Physical robotic deployment requires simultaneous visual and physical parameter randomisation',
        axisXLabel: 'Randomisation Setup (1: None, 2: Visual, 3: Dynamics, 4: Joint)',
        axisYLabel: 'Real-World Task Success Rate (%)',
        xRange: [0.5, 4.5] as [number, number],
        yRange: [0, 105] as [number, number],
        marker: null as null | { x: number; y: number },
      }
    }
  }, [visualizerMode, randomizationRange, adversarialLambda])

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name:
                visualizerMode === 'randomization_breadth'
                  ? 'Simulated Training Accuracy'
                  : visualizerMode === 'adversarial_alignment'
                    ? 'Unadapted Domain Discrepancy Baseline'
                    : 'Ideal Simulation Performance Ceiling',
              x: results.x,
              y: results.baseline,
              colour: t.tab2,
              dash: 'dashed',
              width: 1.8,
            },
            {
              name:
                visualizerMode === 'randomization_breadth'
                  ? 'Real-World Zero-Shot Transfer Accuracy'
                  : visualizerMode === 'adversarial_alignment'
                    ? 'Adapted Domain Discrepancy'
                    : 'Empirical Real-World Success Rate',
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
                    name: 'chosen breadth',
                    x: [results.marker.x],
                    y: [results.marker.y],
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
          title: 'Sim-to-Real Trajectory',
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
      title="Simulation-to-Real Transfer & Domain Randomisation Inspector"
      caption="Three views, chosen with the selector, each drawn from illustrative curves. Randomisation breadth: real-world zero-shot accuracy (blue, with markers) rises with the randomisation breadth $\sigma$ to a peak near $\sigma = 7$ and then falls, while accuracy in simulation (green, dashed) declines slowly; the ink diamond marks the chosen breadth, and the orange line can be dragged to change it. Domain adversarial adaptation: the domain discrepancy under gradient reversal (blue) decays over training, faster for a larger weight $\lambda$, against the unadapted discrepancy (green, dashed). Factor synergy: real-world success with no randomisation, visual only, dynamics only and both (blue), against a simulation ceiling of 98% (green, dashed)."
      controls={
        <>
          <Select
            label="sim-to-real regime"
            value={visualizerMode}
            options={VISUALIZER_MODES}
            onChange={(v) => set({ visualizerMode: v })}
          />
          <NumberField
            label="randomisation breadth $\sigma$"
            value={randomizationRange}
            onChange={(v) => set({ randomizationRange: v })}
            min={1}
            max={10}
            step={1}
            integer
          />
          <NumberField
            label="gradient reversal weight $\lambda$"
            value={adversarialLambda}
            onChange={(v) => set({ adversarialLambda: v })}
            min={0.0}
            max={1.0}
            step={0.1}
          />
        </>
      }
      readouts={[
        { label: 'Transfer State', value: results.stat1 },
        { label: 'Target Accuracy', value: results.stat2 },
        { label: 'Gap Metric', value: results.stat3 },
        {
          label: 'Engineering Directive',
          value: results.warning,
        },
      ]}
    >
      <ResponsiveChart
        aspect={2}
        narrowAspect={1.4}
        build={build}
        overlay={
          visualizerMode === 'randomization_breadth' ? (
            <DraggableLine
              colour={t.tab1}
              axis="x"
              value={randomizationRange}
              onChange={(v) => set({ randomizationRange: Math.round(v) })}
              min={1}
              max={10}
              step={1}
              label="randomisation breadth"
            />
          ) : undefined
        }
      />
    </FigureFrame>
  )
}
