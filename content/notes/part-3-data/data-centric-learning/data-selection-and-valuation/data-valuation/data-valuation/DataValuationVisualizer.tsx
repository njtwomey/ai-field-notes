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

type VisualizerMode = 'valuation_distribution' | 'loo_vs_shapley' | 'influence_test'

const VISUALIZER_MODES: { value: VisualizerMode; label: string }[] = [
  { value: 'valuation_distribution', label: 'Data Shapley Distribution & Noise Identification (Ghorbani 2019)' },
  { value: 'loo_vs_shapley', label: 'Leave-One-Out (LOO) Failure on Redundant Duplicates' },
  { value: 'influence_test', label: 'Influence Function Attribution to Test Point (Koh 2017)' },
]

export function DataValuationVisualizer() {
  const { values, set } = useParams({
    visualizerMode: 'valuation_distribution' as VisualizerMode,
    noisePercentage: 15,
    duplicateCount: 2,
  })

  const { visualizerMode, noisePercentage, duplicateCount } = values

  const results = useMemo(() => {
    if (visualizerMode === 'valuation_distribution') {
      // 20 ranked percentiles from 1 to 100
      const ranks = [1, 5, 10, 15, 20, 30, 40, 50, 60, 70, 80, 85, 90, 93, 96, 98, 100]
      const noise = noisePercentage

      // Shapley values: top instances have positive value, middle are zero, bottom (noise) are negative
      const shapleyValues = ranks.map((r) => {
        if (r <= 20) return 0.08 * Math.exp(-r / 7)
        if (r <= 100 - noise) return 0.002 * (1 - (r - 20) / 70)
        // Negative values for corrupted label instances in bottom noise tail
        const depth = (r - (100 - noise)) / noise
        return -0.06 * Math.pow(depth, 1.4)
      })

      const zeroLine = ranks.map(() => 0)

      // Evaluation stats
      const negativePoints = shapleyValues.filter((v) => v < 0).length
      const potentialGain = (noise * 0.28).toFixed(1)

      return {
        x: ranks,
        y: shapleyValues.map((v) => v * 1000), // milli-units
        baseline: zeroLine,
        stat1: `Noise tail: ${noise}% of corpus`,
        stat2: `Toxic points detected: ${negativePoints} cohorts`,
        stat3: `Pruning toxic points: +${potentialGain}% test accuracy`,
        warning:
          noise > 20
            ? 'Heavy label contamination: negative Shapley tail drags down optimization'
            : 'Clear valuation separation: high-value anchors separate sharply from noise',
        axisXLabel: 'Dataset Centile Rank (1: Highest Value, 100: Lowest Value)',
        axisYLabel: 'Data Shapley Marginal Contribution $\\phi_i$ ($\\times 10^{-3}$)',
        xRange: [0, 102] as [number, number],
        yRange: [-65, 85] as [number, number],
        marker: null as null | { x: number; ys: number[] },
      }
    } else if (visualizerMode === 'loo_vs_shapley') {
      // Duplicate count from 1 to 5
      const counts = [1, 2, 3, 4, 5]
      const trueBaseValue = 10.0 // Value of the underlying unique information

      // LOO value: if k = 1, removing it loses 10.0. If k >= 2, removing 1 leaves k-1, so LOO drops to 0!
      const looValues = counts.map((k) => (k === 1 ? trueBaseValue : 0))
      // Shapley value: fairly splits the value among all k copies: 10 / k
      const shapleyValues = counts.map((k) => trueBaseValue / k)

      const currLOO = duplicateCount === 1 ? trueBaseValue : 0
      const currShapley = trueBaseValue / duplicateCount

      return {
        x: counts,
        y: shapleyValues,
        baseline: looValues,
        stat1: `Duplicates k = ${duplicateCount}`,
        stat2: `Shapley value: ${currShapley.toFixed(2)} (fair split)`,
        stat3: `LOO value: ${currLOO.toFixed(2)} (complete blind spot)`,
        warning:
          duplicateCount > 1
            ? 'CRITICAL LOO FLAW: Leave-One-Out assigns 0 value to critical data whenever duplicates exist'
            : 'Single copy: LOO and Shapley coincide',
        axisXLabel: 'Identical Duplicate Copies Present ($k$)',
        axisYLabel: 'Assigned Value per Copy',
        xRange: [0.5, 5.5] as [number, number],
        yRange: [-1, 12] as [number, number],
        marker: { x: duplicateCount, ys: [currShapley, currLOO] } as null | { x: number; ys: number[] },
      }
    } else {
      // 10 training samples evaluated against a test query
      // Samples 1 to 5: helpful (negative influence = decreases test loss)
      // Samples 6 to 10: harmful/confusing (positive influence = increases test loss)
      const samples = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
      const influenceValues = [-8.5, -6.2, -4.8, -3.1, -1.5, 1.2, 2.8, 4.4, 6.7, 9.2]
      const neutralLine = samples.map(() => 0)

      return {
        x: samples,
        y: influenceValues,
        baseline: neutralLine,
        stat1: `Top helper: ${Math.min(...influenceValues).toFixed(1)} influence`,
        stat2: `Top spoiler: +${Math.max(...influenceValues).toFixed(1)} influence`,
        stat3: 'Approximation: iHVP via LiSSA',
        warning: 'Harmful training samples often reveal subtle misclassifications or opposing class artifacts',
        axisXLabel: 'Ranked Training Exemplar (1-5: Helpful, 6-10: Harmful)',
        axisYLabel: 'Loss Influence $I_{\\mathrm{loss}}(z_{\\mathrm{train}}, z_{\\mathrm{test}})$',
        xRange: [0.5, 10.5] as [number, number],
        yRange: [-10, 11] as [number, number],
        marker: null as null | { x: number; ys: number[] },
      }
    }
  }, [visualizerMode, noisePercentage, duplicateCount])

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name:
                visualizerMode === 'valuation_distribution'
                  ? 'Zero Value Threshold'
                  : visualizerMode === 'loo_vs_shapley'
                    ? 'Leave-One-Out (LOO) Assigned Value'
                    : 'Neutral Influence Baseline',
              x: results.x,
              y: results.baseline,
              colour: t.tab2,
              dash: 'dashed',
              width: 1.8,
            },
            {
              name:
                visualizerMode === 'valuation_distribution'
                  ? 'Data Shapley Value Curve'
                  : visualizerMode === 'loo_vs_shapley'
                    ? 'Data Shapley Fair Value'
                    : 'Per-Sample Test Influence',
              x: results.x,
              y: results.y,
              colour: t.tab0,
              width: 2.5,
            },
          ]),
          points([{ name: 'Evaluated Points', x: results.x, y: results.y, colour: t.tab0, size: 7 }]),
          ...(results.marker
            ? [
                points([
                  {
                    name: 'chosen $k$',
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
          title: 'Valuation Trajectory',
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
      title="Data Valuation, Shapley Values & Influence Function Explorer"
      caption="Three views, chosen with the selector, each drawn from illustrative values. Shapley distribution: the Data Shapley values of training rows ranked from most to least valuable (blue, with markers) against zero (green, dashed); a few anchors carry large positive values, and the share of rows set by the label noise rate takes negative values. Leave-one-out against Shapley: for $k$ identical copies of one informative row, leave-one-out (green, dashed) gives each copy zero once $k > 1$, while Data Shapley (blue) splits the value equally, $10/k$ per copy; ink diamonds mark both values at the chosen $k$, and the orange line can be dragged to change it. Influence: the influence of ten training rows on the loss at one test point (blue) against zero (green, dashed); the five with negative influence lower that loss and the five with positive influence raise it."
      controls={
        <>
          <Select
            label="valuation framework"
            value={visualizerMode}
            options={VISUALIZER_MODES}
            onChange={(v) => set({ visualizerMode: v })}
          />
          <NumberField
            label="synthetic label noise rate in corpus (%)"
            value={noisePercentage}
            onChange={(v) => set({ noisePercentage: v })}
            min={5}
            max={30}
            step={5}
            integer
          />
          <NumberField
            label="identical duplicate exemplar copies $k$"
            value={duplicateCount}
            onChange={(v) => set({ duplicateCount: v })}
            min={1}
            max={5}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'Valuation Mode', value: results.stat1 },
        { label: 'Primary Metric', value: results.stat2 },
        { label: 'Comparative Leverage', value: results.stat3 },
        {
          label: 'Methodological Warning',
          value: results.warning,
        },
      ]}
    >
      <ResponsiveChart
        aspect={2}
        narrowAspect={1.4}
        build={build}
        overlay={
          visualizerMode === 'loo_vs_shapley' ? (
            <DraggableLine
              colour={t.tab1}
              axis="x"
              value={duplicateCount}
              onChange={(v) => set({ duplicateCount: Math.round(v) })}
              min={1}
              max={5}
              step={1}
              label="duplicate copies k"
            />
          ) : undefined
        }
      />
    </FigureFrame>
  )
}
