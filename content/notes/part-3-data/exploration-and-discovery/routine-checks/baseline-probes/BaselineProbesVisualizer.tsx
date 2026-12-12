import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, Select, useParams, useTokens } from 'omai-render/react'

type ProbeTypeOption = 'single_feature' | 'shuffled_labels'

const PROBE_TYPE_OPTIONS: { value: ProbeTypeOption; label: string }[] = [
  { value: 'single_feature', label: 'Single-Feature Probing (Detecting Leaky Super-Features)' },
  { value: 'shuffled_labels', label: 'Shuffled-Label Permutation Probe (Testing Null Hygiene)' },
]

export function BaselineProbesVisualizer() {
  const { values, set } = useParams({ probeType: 'single_feature' as ProbeTypeOption, leakageStrength: 0.6 })

  const results = useMemo(() => {
    // 6 candidate features:
    // F1: Age (58% acc)
    // F2: Prior visits (64% acc)
    // F3: Device type (52% acc)
    // F4: "Leaky Column" (e.g., account_closed_reason / post-event timestamp)
    // F5: Zip code median income (61% acc)
    // F6: Random Gaussian noise (50% acc)
    const features = [1, 2, 3, 4, 5, 6]
    const leak = values.leakageStrength

    const singleFeatureAcc = [58.0, 64.0, 52.0, 50.0 + 49.5 * leak, 61.0, 50.2]

    // Shuffled label accuracy on training vs validation
    // If leak > 0 (e.g., cross-split duplicate row IDs), validation accuracy on shuffled labels > 50%
    const shuffledValAcc = 50.0 + 38.0 * leak
    const shuffledTrainAcc = 50.0 + 48.0 * leak

    const f4Acc = singleFeatureAcc[3]
    const isLeaky = f4Acc > 88.0

    // Threshold suspicion line at 85%
    const suspicionLine = features.map(() => 85.0)

    const plotY =
      values.probeType === 'single_feature' ? singleFeatureAcc : [50.0, 50.0, 50.0, shuffledValAcc, 50.0, 50.0]

    return {
      features,
      singleFeatureAcc,
      shuffledValAcc,
      shuffledTrainAcc,
      f4Acc,
      isLeaky,
      suspicionLine,
      plotY,
    }
  }, [values.leakageStrength, values.probeType])

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([
            {
              name: 'Probe Accuracy',
              x: results.features,
              y: results.plotY,
              colour: results.isLeaky ? t.tab1 : t.tab0,
              size: 8,
            },
          ]),
          lines([
            {
              name: 'Suspicion Threshold (85%)',
              x: results.features,
              y: results.suspicionLine,
              colour: t.tab2,
              width: 2,
              dash: 'dashed',
            },
          ]),
        ],
        {
          figure: fig,
          title: 'Diagnostic Probe Accuracy Across Features',
          x: {
            label: 'Feature Index (1: Age, 2: Visits, 3: Device, 4: Leaky Candidate, 5: Income, 6: Noise)',
            limits: [0.5, 6.5] as [number, number],
          },
          y: { label: 'Validation Accuracy (%)', limits: [45, 102] as [number, number] },
        },
      ),
    [results, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Baseline Models as Diagnostic Probes: Detecting Leakage and Trivialities"
      caption="A simple 1-variable baseline acts as a sensor for data integrity. If Feature 4 achieves 95%+ accuracy in isolation, it is almost certainly a post-event label leak rather than a true predictive feature. Shuffling labels confirms whether cross-split entity leakage exists."
      controls={
        <>
          <Select
            label="diagnostic probe"
            value={values.probeType}
            options={PROBE_TYPE_OPTIONS}
            onChange={(v) => set({ probeType: v })}
          />
          <NumberField
            label="target leakage injection severity into feature 4"
            value={values.leakageStrength}
            onChange={(v) => set({ leakageStrength: v })}
            min={0.0}
            max={1.0}
            step={0.1}
          />
        </>
      }
      readouts={[
        { label: 'Feature 4 Probe Accuracy', value: `${results.f4Acc.toFixed(1)}%` },
        {
          label: 'Leakage Alarm',
          value: results.isLeaky ? 'CRITICAL LEAK DETECTED (Feature 4)' : 'Normal Signal Range',
        },
        {
          label: 'Shuffled-Label Probe',
          value: `${results.shuffledValAcc.toFixed(1)}% val accuracy (${results.shuffledValAcc > 55 ? 'Memory Leak!' : 'Clean Null'})`,
        },
        { label: 'Noise Baseline (F6)', value: '50.2% (Matches random chance)' },
      ]}
    >
      <ResponsiveChart aspect={2} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
