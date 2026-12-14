import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'

type MetricLens = 'kappa_paradox' | 'iou_overlap' | 'human_ceiling'

const METRIC_LENS_OPTIONS: { value: MetricLens; label: string }[] = [
  { value: 'kappa_paradox', label: 'Kappa Prevalence Paradox (High Agreement, Low Kappa)' },
  { value: 'iou_overlap', label: 'Bounding Box & Span Overlap (IoU Thresholds)' },
  { value: 'human_ceiling', label: 'Agreement as Model Performance Ceiling' },
]

export function AnnotatorAgreementVisualizer() {
  const { values, set } = useParams({ metricLens: 'kappa_paradox' as MetricLens, prevalence: 85, boundaryJitter: 0.15 })

  const { metricLens, prevalence, boundaryJitter } = values

  const results = useMemo(() => {
    if (metricLens === 'kappa_paradox') {
      // Sweep prevalence from 50% to 98%
      const pGrid = Array.from({ length: 49 }, (_, i) => 50 + i)
      // Assume a constant high observed agreement p_o = 92%
      // Expected agreement under marginal symmetry: p_e = p^2 + (1-p)^2
      const obsCurve = pGrid.map(() => 92.0)
      const kappaCurve = pGrid.map((pVal) => {
        const p = pVal / 100
        const pe = p * p + (1 - p) * (1 - p)
        const po = 0.92
        const k = (po - pe) / (1 - pe)
        return Math.max(0, k * 100)
      })

      const curP = prevalence / 100
      const curPe = curP * curP + (1 - curP) * (1 - curP)
      const curKappa = Math.max(0, (0.92 - curPe) / (1 - curPe))

      return {
        x: pGrid,
        y: kappaCurve,
        baseline: obsCurve,
        marker: { x: prevalence, y: curKappa * 100 },
        readout1: '92.0% observed agreement',
        readout2: `κ = ${curKappa.toFixed(2)} (Prevalence = ${prevalence}%)`,
        warning:
          curKappa < 0.4
            ? 'PARADOX ALERT: High agreement (92%) masked by extreme prevalence'
            : 'Kappa within expected bounds',
      }
    } else if (metricLens === 'iou_overlap') {
      // IoU across jitter levels 0.0 to 0.45
      const jitters = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45]
      // 1D/2D overlap: (1 - jitter)^2 / (1 + 2*jitter - jitter^2)
      const ious = jitters.map((j) => {
        const inter = Math.pow(1 - j, 2)
        const union = 1 + 2 * j
        return (inter / union) * 100
      })
      const thresh75 = jitters.map(() => 75.0)

      const curInter = Math.pow(1 - boundaryJitter, 2)
      const curUnion = 1 + 2 * boundaryJitter
      const curIoU = (curInter / curUnion) * 100

      return {
        x: jitters.map((j) => j * 100),
        y: ious,
        baseline: thresh75,
        marker: { x: boundaryJitter * 100, y: curIoU },
        readout1: `Mean IoU: ${curIoU.toFixed(1)}%`,
        readout2: curIoU >= 75 ? 'Passes Strict COCO IoU ≥ 0.75' : 'Fails Strict IoU; passes relaxed 0.50',
        warning:
          curIoU < 60
            ? 'High span boundary disagreement; annotators select inconsistent token offsets'
            : 'Reproducible bounding boundaries',
      }
    } else {
      // Model test accuracy vs human agreement (Human agreement 60% to 95%)
      const humAgrees = [60, 65, 70, 75, 80, 85, 90, 95]
      // Ceiling line y = x
      const ceiling = humAgrees.map((h) => h)
      // Realistic model accuracy tops out slightly below human ceiling
      const plausible = (h: number) => Math.min(h - 2, h * 0.95)
      const modelMax = humAgrees.map(plausible)
      const consensus = 85

      return {
        x: humAgrees,
        y: modelMax,
        baseline: ceiling,
        marker: { x: consensus, y: plausible(consensus) },
        readout1: `Human Consensus = ${consensus.toFixed(1)}%`,
        readout2: `Max Plausible Model Accuracy = ${plausible(consensus).toFixed(1)}%`,
        warning: 'Demanding >85% model accuracy against single-rater labels overfits human noise',
      }
    }
  }, [metricLens, prevalence, boundaryJitter])

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'Observed Metric / Model Trajectory', x: results.x, y: results.y, colour: t.tab0, width: 2.5 },
          ]),
          lines([
            {
              name: 'Baseline / Theoretical Ceiling Line',
              x: results.x,
              y: results.baseline,
              colour: t.tab2,
              width: 1.8,
              dash: 'dashed',
            },
          ]),
          points([
            {
              name: 'Operating Diagnostic State',
              x: [results.marker.x],
              y: [results.marker.y],
              colour: t.fg,
              symbol: 'diamond',
              size: 10,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'Agreement Diagnostic Profile',
          x: {
            label:
              metricLens === 'kappa_paradox'
                ? 'Majority Class Prevalence (%)'
                : metricLens === 'iou_overlap'
                  ? 'Boundary Spatial / Token Jitter (%)'
                  : 'Inter-Annotator Consensus Rate (%)',
            limits: metricLens === 'kappa_paradox' ? [48, 100] : metricLens === 'iou_overlap' ? [0, 48] : [58, 98],
          },
          y: {
            label:
              metricLens === 'kappa_paradox'
                ? 'Cohen’s Kappa Metric Scale (κ × 100)'
                : metricLens === 'iou_overlap'
                  ? 'Intersection over Union (IoU %)'
                  : 'Model Validation Test Accuracy (%)',
            limits: [0, 102],
          },
        },
      ),
    [results, metricLens, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Annotator Agreement & Reliability Explorer"
      caption="Three views, chosen with the selector, each drawn from illustrative values; an ink diamond marks the chosen setting on the blue curve (85% agreement in the ceiling view). Kappa paradox: with observed agreement fixed at 92% (green, dashed), Cohen's $\kappa$ (blue, scaled by 100) falls as the prevalence of the majority class rises. Overlap: the intersection over union (IoU) of two annotators' boxes against the boundary jitter between them (blue), against the strict threshold of 0.75 (green, dashed). Ceiling: the highest plausible model accuracy against human agreement (blue), just under the human agreement itself (green, dashed)."
      controls={
        <>
          <Select
            label="agreement evaluation lens"
            value={values.metricLens}
            options={METRIC_LENS_OPTIONS}
            onChange={(v) => set({ metricLens: v })}
          />
          <NumberField
            label="majority class prevalence (%)"
            value={values.prevalence}
            onChange={(v) => set({ prevalence: v })}
            min={50}
            max={98}
            step={2}
            integer
          />
          <NumberField
            label="annotator boundary jitter fraction"
            value={values.boundaryJitter}
            onChange={(v) => set({ boundaryJitter: v })}
            min={0.0}
            max={0.45}
            step={0.05}
          />
        </>
      }
      readouts={[
        { label: 'Agreement Metric', value: results.readout1 },
        { label: 'Reliability Index', value: results.readout2 },
        {
          label: 'Methodological Warning',
          value: results.warning,
        },
      ]}
    >
      <ResponsiveChart aspect={2} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
