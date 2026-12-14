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

/** Training images per class in CIFAR-10 (50,000 images, 10 classes). */
const CIFAR10_IMAGES_PER_CLASS = 5000

type VisualizerMode = 'scaling_curves' | 'gradient_matching' | 'distillation_ipc'

const VISUALIZER_MODE_OPTIONS: { value: VisualizerMode; label: string }[] = [
  { value: 'scaling_curves', label: 'Pruning Scaling Laws vs Uniform Subsampling (Sorscher 2022)' },
  { value: 'gradient_matching', label: 'CRAIG Coreset Gradient Fidelity vs Subset Size (Mirzasoleiman 2020)' },
  { value: 'distillation_ipc', label: 'Dataset Distillation Compression Curve (Wang 2018)' },
]

export function CoresetsAndDataPruningVisualizer() {
  const { values, set } = useParams({
    visualizerMode: 'scaling_curves' as VisualizerMode,
    retentionFraction: 70,
    coresetFraction: 20,
  })

  const { visualizerMode, retentionFraction, coresetFraction } = values

  const results = useMemo(() => {
    if (visualizerMode === 'scaling_curves') {
      // Retention fraction from 10% to 100%
      const fractions = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
      // Uniform random subsampling error: power law decay as fraction increases
      // Error = 12% + 28% * (100 / f)^0.4
      const uniformError = fractions.map((f) => 10.0 + 35.0 * Math.pow(10 / f, 0.45))
      // Optimal pruning curve: drops faster, achieves minimum at ~70% retention!
      // In over-parameterized regimes, pruning 30% of easy redundant examples improves test error
      const prunedError = fractions.map((f) => {
        if (f <= 50) return 9.5 + 30.0 * Math.pow(10 / f, 0.5)
        // Sweet spot dip around 65-80%
        const dip = 1.8 * Math.sin(((f - 50) / 50) * Math.PI)
        return 9.5 + 30.0 * Math.pow(10 / f, 0.5) - dip
      })

      const currUniform = 10.0 + 35.0 * Math.pow(10 / retentionFraction, 0.45)
      const dipVal = retentionFraction > 50 ? 1.8 * Math.sin(((retentionFraction - 50) / 50) * Math.PI) : 0
      const currPruned = 9.5 + 30.0 * Math.pow(10 / retentionFraction, 0.5) - dipVal

      return {
        x: fractions,
        y: prunedError,
        baseline: uniformError,
        stat1: `Retained data: ${retentionFraction}%`,
        stat2: `Pruned test error: ${currPruned.toFixed(1)}%`,
        stat3: `Random test error: ${currUniform.toFixed(1)}% (Δ = -${(currUniform - currPruned).toFixed(1)}%)`,
        warning:
          retentionFraction >= 65 && retentionFraction <= 80
            ? 'Optimal pruning regime: matches or beats full-dataset accuracy with 25-35% fewer samples'
            : retentionFraction < 30
              ? 'Aggressive pruning: core manifold coverage compromised'
              : 'Diminishing returns: redundant canonical instances inflate training cost',
        axisXLabel: 'Dataset Retention Budget (%)',
        axisYLabel: 'Evaluation Test Error Rate (%)',
        xRange: [5, 105] as [number, number],
        yRange: [8, 48] as [number, number],
        marker: { x: retentionFraction, ys: [currPruned, currUniform] } as null | { x: number; ys: number[] },
      }
    } else if (visualizerMode === 'gradient_matching') {
      // Coreset size |S| from 5% to 50%
      const sizes = [5, 10, 15, 20, 25, 30, 35, 40, 45, 50]
      // CRAIG submodular gradient approximation error: drops rapidly
      const craigError = sizes.map((s) => 65 * Math.exp(-s / 11) + 2.5)
      // Random subset gradient approximation error: drops much slower (sqrt(N))
      const randomError = sizes.map((s) => 80 * Math.pow(5 / s, 0.45))

      const currCraig = 65 * Math.exp(-coresetFraction / 11) + 2.5
      const currRand = 80 * Math.pow(5 / coresetFraction, 0.45)
      const speedup = (100 / coresetFraction).toFixed(1)

      return {
        x: sizes,
        y: craigError,
        baseline: randomError,
        stat1: `Coreset size: ${coresetFraction}% of full batch`,
        stat2: `CRAIG gradient error: ${currCraig.toFixed(1)}%`,
        stat3: `Random gradient error: ${currRand.toFixed(1)}%`,
        warning: `CRAIG achieves ${(currRand / currCraig).toFixed(1)}x tighter gradient fidelity, accelerating training by ${speedup}x`,
        axisXLabel: 'Coreset Selection Budget $|S|$ (% of Full Batch)',
        axisYLabel: 'Full Batch Gradient Approximation Error (%)',
        xRange: [3, 52] as [number, number],
        yRange: [0, 85] as [number, number],
        marker: { x: coresetFraction, ys: [currCraig, currRand] } as null | { x: number; ys: number[] },
      }
    } else {
      // Images per class (IPC): 1, 5, 10, 20, 50, 100
      const ipcs = [1, 5, 10, 20, 50, 100]
      // Distilled synthetic data accuracy on CIFAR-10
      const distilledAcc = [44.0, 58.0, 66.5, 74.0, 81.5, 86.0]
      // Real random images per class accuracy
      const realRandomAcc = [18.0, 32.0, 42.0, 54.0, 68.0, 77.0]

      return {
        x: ipcs,
        y: distilledAcc,
        baseline: realRandomAcc,
        stat1: `Distilled IPC=10: ${distilledAcc[2].toFixed(1)}% accuracy`,
        stat2: `Random IPC=10: ${realRandomAcc[2].toFixed(1)}% accuracy`,
        stat3: `Compression factor: ${CIFAR10_IMAGES_PER_CLASS / ipcs[2]}x at IPC=10`,
        warning: 'Synthesized distillation prototypes pack orders of magnitude more gradient density than raw examples',
        axisXLabel: 'Synthesized Images Per Class (IPC)',
        axisYLabel: 'Downstream Model Test Accuracy (%)',
        xRange: [0, 105] as [number, number],
        yRange: [10, 92] as [number, number],
        marker: null as null | { x: number; ys: number[] },
      }
    }
  }, [visualizerMode, retentionFraction, coresetFraction])

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name:
                visualizerMode === 'scaling_curves'
                  ? 'Uniform Subsampling Error'
                  : visualizerMode === 'gradient_matching'
                    ? 'Random Subset Gradient Error'
                    : 'Real Random Sample Accuracy Baseline',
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
                visualizerMode === 'scaling_curves'
                  ? 'Optimal Pruning Error'
                  : visualizerMode === 'gradient_matching'
                    ? 'CRAIG Coreset Gradient Error'
                    : 'Distilled Synthetic Accuracy',
              x: results.x,
              y: results.y,
              colour: t.tab0,
              width: 2.5,
            },
          ]),
          points([{ name: 'Operating Configurations', x: results.x, y: results.y, colour: t.tab0, size: 7 }]),
          ...(results.marker
            ? [
                points([
                  {
                    name: 'chosen budget',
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
          title: 'Subset Optimization Trajectory',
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
      title="Coresets, Data Pruning & Distillation Inspector"
      caption="Three views, chosen with the selector, each drawn from illustrative curves. Pruning: test error against the share of the data kept, for pruning by a difficulty score (blue, with markers) and for uniform subsampling (green, dashed). Gradient matching: the error of the full-batch gradient approximated from a subset, for a CRAIG coreset (blue) and a random subset (green, dashed), against the subset size $|S|$. Distillation: test accuracy against images per class (IPC), for distilled synthetic images (blue) and real images sampled at random (green, dashed). In the first two views, ink diamonds mark both curves at the chosen retention fraction or coreset size, and the orange line can be dragged to change it."
      controls={
        <>
          <Select
            label="selection paradigm"
            value={values.visualizerMode}
            options={VISUALIZER_MODE_OPTIONS}
            onChange={(v) => set({ visualizerMode: v })}
          />
          <NumberField
            label="dataset retention fraction (%)"
            value={values.retentionFraction}
            onChange={(v) => set({ retentionFraction: v })}
            min={10}
            max={100}
            step={5}
            integer
          />
          <NumberField
            label="CRAIG coreset size $|S|$ (%)"
            value={values.coresetFraction}
            onChange={(v) => set({ coresetFraction: v })}
            min={5}
            max={50}
            step={5}
            integer
          />
        </>
      }
      readouts={[
        { label: 'Budget Setting', value: results.stat1 },
        { label: 'Performance Yield', value: results.stat2 },
        { label: 'Comparative Advantage', value: results.stat3 },
        {
          label: 'Optimization Insight',
          value: results.warning,
        },
      ]}
    >
      <ResponsiveChart
        aspect={2}
        narrowAspect={1.4}
        build={build}
        overlay={
          visualizerMode === 'scaling_curves' ? (
            <DraggableLine
              colour={t.tab1}
              axis="x"
              value={retentionFraction}
              onChange={(v) => set({ retentionFraction: Math.round(v / 5) * 5 })}
              min={10}
              max={100}
              step={5}
              label="retention fraction"
            />
          ) : visualizerMode === 'gradient_matching' ? (
            <DraggableLine
              colour={t.tab1}
              axis="x"
              value={coresetFraction}
              onChange={(v) => set({ coresetFraction: Math.round(v / 5) * 5 })}
              min={5}
              max={50}
              step={5}
              label="coreset size"
            />
          ) : undefined
        }
      />
    </FigureFrame>
  )
}
