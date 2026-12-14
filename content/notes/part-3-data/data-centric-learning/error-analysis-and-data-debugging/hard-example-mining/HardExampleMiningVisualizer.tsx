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

type VisualizerMode = 'triplet_zones' | 'ohem_selection' | 'false_negative_hazard'

const VISUALIZER_MODE_OPTIONS: { value: VisualizerMode; label: string }[] = [
  { value: 'triplet_zones', label: 'Triplet Mining Geometry & Semi-Hard Zones (Schroff 2015)' },
  { value: 'ohem_selection', label: 'OHEM Batch Pruning & Gradient Concentration (Shrivastava 2016)' },
  { value: 'false_negative_hazard', label: 'Hard Negative Similarity vs False-Negative Contamination' },
]

export function HardExampleMiningVisualizer() {
  const { values, set } = useParams({ visualizerMode: 'triplet_zones' as VisualizerMode, margin: 0.4, miningTopK: 32 })

  const { visualizerMode, margin, miningTopK } = values

  const results = useMemo(() => {
    if (visualizerMode === 'triplet_zones') {
      // Negative distances from 0.1 to 1.8. Fixed positive distance d(a,p) = 0.60
      const dists = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.4, 1.6, 1.8]
      const posDist = 0.6
      const alpha = margin

      // Triplet loss: max(0, posDist^2 - d^2 + alpha)
      const losses = dists.map((d) => Math.max(0, Math.pow(posDist, 2) - Math.pow(d, 2) + alpha))
      const lossZero = dists.map(() => 0)

      // Evaluation at d_neg = 0.75 (semi-hard example)
      const testD = 0.75
      const testLoss = Math.max(0, Math.pow(posDist, 2) - Math.pow(testD, 2) + alpha)

      return {
        x: dists,
        y: losses,
        baseline: lossZero as number[] | null,
        selected: null as null | { x: number[]; upper: number[] },
        knots: true,
        stat1: `Positive anchor distance: d(a,p) = ${posDist.toFixed(2)}`,
        stat2: `Semi-hard band: [${posDist.toFixed(2)}, ${Math.sqrt(Math.pow(posDist, 2) + alpha).toFixed(2)}]`,
        stat3: `Active loss at d=0.75: ${testLoss.toFixed(3)}`,
        warning:
          alpha > 0.6
            ? 'Large margin: admits too many hard negatives, risking training instability and collapse'
            : 'Balanced semi-hard regime: non-zero gradients without local minima traps',
        axisXLabel: 'Negative Distance $d(a, n)$',
        axisYLabel: 'Triplet Margin Loss Value',
        xRange: [0.05, 1.85] as [number, number],
        yRange: [0, 1.2] as [number, number],
      }
    } else if (visualizerMode === 'ohem_selection') {
      // 128 proposal candidates sorted by loss from highest (1) to lowest (128)
      const ranks = Array.from({ length: 128 }, (_, i) => i + 1)
      // Exponential loss decay: easy negatives have near-zero loss
      const losses = ranks.map((r) => 2.5 * Math.exp(-r / 22))

      // Share of the total loss carried by the K selected candidates
      const selectedLossSum = losses.filter((_, i) => ranks[i] <= miningTopK).reduce((sum, v) => sum + v, 0)
      const totalLossSum = losses.reduce((sum, v) => sum + v, 0)
      const gradFrac = (selectedLossSum / totalLossSum) * 100
      const selected = ranks.filter((r) => r <= miningTopK)

      return {
        x: ranks,
        y: losses,
        baseline: null as number[] | null,
        selected: { x: selected, upper: losses.slice(0, selected.length) } as null | { x: number[]; upper: number[] },
        knots: false,
        stat1: `Retained: ${miningTopK} / 128 (${((miningTopK / 128) * 100).toFixed(0)}% batch)`,
        stat2: `Share of total loss selected: ${gradFrac.toFixed(1)}%`,
        stat3: `Backward pass speedup: ${(128 / miningTopK).toFixed(1)}x`,
        warning:
          miningTopK < 16
            ? 'Extreme pruning: risk of memorizing noisy outliers and gradient variance spikes'
            : 'Effective OHEM: suppresses flood of uninformative background proposals',
        axisXLabel: 'Candidate Proposal Rank (Sorted by Descending Loss)',
        axisYLabel: 'Per-Candidate Loss Magnitude',
        xRange: [0, 130] as [number, number],
        yRange: [0, 2.7] as [number, number],
      }
    } else {
      // Cosine similarity between anchor query and candidate negative: 0.1 to 0.95
      const similarities = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95]
      // False negative contamination rate (% of unlabelled candidates that are actually relevant)
      const fnRate = similarities.map((s) => {
        if (s < 0.5) return 0.5
        return 0.5 + 48.0 * Math.pow((s - 0.5) / 0.45, 2.5)
      })
      const acceptable = 5.0
      const baselineSafe = similarities.map(() => acceptable)
      // Similarity at which the contamination rate reaches the acceptable rate
      const safeSimilarity = 0.5 + 0.45 * Math.pow((acceptable - 0.5) / 48.0, 1 / 2.5)

      return {
        x: similarities,
        y: fnRate,
        baseline: baselineSafe as number[] | null,
        selected: null as null | { x: number[]; upper: number[] },
        knots: true,
        stat1: `Safe threshold: similarity < ${safeSimilarity.toFixed(2)}`,
        stat2: `At sim=0.90: ${fnRate[9].toFixed(1)}% false negatives`,
        stat3: 'True negative purity degrades sharply',
        warning:
          'Top-1 hard negatives frequently retrieve unlabelled true positives; requires cross-encoder verification',
        axisXLabel: 'Embedding Cosine Similarity with Anchor Query',
        axisYLabel: 'False Negative Contamination Rate (%)',
        xRange: [0.05, 1.0] as [number, number],
        yRange: [0, 55] as [number, number],
      }
    }
  }, [visualizerMode, margin, miningTopK])

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          ...(results.selected
            ? [
                band([
                  {
                    name: 'loss of the $K$ selected candidates',
                    x: results.selected.x,
                    lower: results.selected.x.map(() => 0),
                    upper: results.selected.upper,
                    colour: t.tab0,
                    opacity: 0.25,
                  },
                ]),
              ]
            : []),
          ...(results.baseline
            ? [
                lines([
                  {
                    name:
                      visualizerMode === 'triplet_zones' ? 'Zero Loss Boundary' : 'Acceptable Contamination Baseline',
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
                visualizerMode === 'triplet_zones'
                  ? 'Triplet Margin Loss'
                  : visualizerMode === 'ohem_selection'
                    ? 'Proposal Loss Curve'
                    : 'False Negative Contamination',
              x: results.x,
              y: results.y,
              colour: t.tab0,
              width: 2.5,
            },
          ]),
          ...(results.knots
            ? [points([{ name: 'Operating Samples', x: results.x, y: results.y, colour: t.tab0, size: 7 }])]
            : []),
        ],
        {
          figure: fig,
          title: 'Mining Characteristics',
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
      title="Hard-Example Mining & Negative Sampling Dynamics"
      caption="Three views, chosen with the selector, each drawn from illustrative curves. Triplet geometry: the triplet loss against the anchor-negative distance $d(a, n)$ for a positive at distance 0.6 (blue, with markers), against zero (green, dashed); the margin $\alpha$ moves the distance at which the loss reaches zero. Online hard example mining (OHEM): the loss of 128 candidate proposals sorted from largest to smallest (blue); the orange line is the cutoff rank $K$ (drag it), and the shaded area is the loss of the $K$ candidates kept for the backward pass. False negatives: the rate at which mined negatives are in fact positives rises steeply with their similarity to the anchor (blue), against an acceptable rate of 5% (green, dashed)."
      controls={
        <>
          <Select
            label="mining architecture"
            value={values.visualizerMode}
            options={VISUALIZER_MODE_OPTIONS}
            onChange={(v) => set({ visualizerMode: v })}
          />
          <NumberField
            label="triplet margin $\alpha$"
            value={values.margin}
            onChange={(v) => set({ margin: v })}
            min={0.2}
            max={0.8}
            step={0.05}
          />
          <NumberField
            label="OHEM selected hard samples $K$ (from 128 proposals)"
            value={values.miningTopK}
            onChange={(v) => set({ miningTopK: v })}
            min={8}
            max={64}
            step={4}
            integer
          />
        </>
      }
      readouts={[
        { label: 'Operating Metric', value: results.stat1 },
        { label: 'Mining Profile', value: results.stat2 },
        { label: 'Gradient / Hazard', value: results.stat3 },
        {
          label: 'Optimization Notice',
          value: results.warning,
        },
      ]}
    >
      <ResponsiveChart
        aspect={2}
        narrowAspect={1.4}
        build={build}
        overlay={
          visualizerMode === 'ohem_selection' ? (
            <DraggableLine
              colour={t.tab1}
              axis="x"
              value={miningTopK}
              onChange={(v) => set({ miningTopK: Math.round(v / 4) * 4 })}
              min={8}
              max={64}
              step={4}
              label="cutoff rank K"
            />
          ) : undefined
        }
      />
    </FigureFrame>
  )
}
