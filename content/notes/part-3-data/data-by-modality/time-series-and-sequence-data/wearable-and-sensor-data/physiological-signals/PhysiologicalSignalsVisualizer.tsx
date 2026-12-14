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

type VisualizerMode = 'ecg_filtering' | 'subject_split' | 'artefact_snr'

const VISUALIZER_MODES: { value: VisualizerMode; label: string }[] = [
  {
    value: 'ecg_filtering',
    label: 'Signal Conditioning: Raw ECG with Wander vs Pan-Tompkins Filtered (Pan 1985)',
  },
  {
    value: 'subject_split',
    label: 'Evaluation Integrity: Random Window Leakage vs Subject-Wise Split (Saeb 2017)',
  },
  { value: 'artefact_snr', label: 'Motion Artefact Rejection: Motion Intensity vs Clinical Usable Signal (%)' },
]

export function PhysiologicalSignalsVisualizer() {
  const { values, set } = useParams({
    visualizerMode: 'ecg_filtering' as VisualizerMode,
    subjectCohort: 30,
    artefactIntensity: 4,
  })

  const { visualizerMode, subjectCohort, artefactIntensity } = values

  const results = useMemo(() => {
    if (visualizerMode === 'ecg_filtering') {
      // Two cardiac cycles of 50 samples each on a regular grid (one sample per unit of time).
      const samples = Array.from({ length: 101 }, (_, i) => i)
      // Synthetic clean beat as Gaussian waves: P at 10, Q at 18, R at 20, S at 22, T at 35 within each cycle.
      const waves = [
        { at: 10, height: 2.0, width: 2.5 },
        { at: 18, height: -2.0, width: 0.8 },
        { at: 20, height: 15.0, width: 0.8 },
        { at: 22, height: -4.0, width: 0.8 },
        { at: 35, height: 3.5, width: 3.5 },
      ]
      const cleanECG = samples.map((t) =>
        waves.reduce((s, w) => {
          const d = ((t % 50) - w.at) / w.width
          return s + w.height * Math.exp(-0.5 * d * d)
        }, 0),
      )

      // Raw ECG corrupted by respiratory baseline wander + powerline hum (period of four samples)
      const rawECG = samples.map(
        (t, idx) =>
          cleanECG[idx] +
          Math.sin((t / 100) * Math.PI * 2) * (artefactIntensity * 2.5) +
          Math.sin((t / 4) * Math.PI * 2 + Math.PI / 4) * (artefactIntensity * 0.8),
      )
      const lo = Math.min(...rawECG, ...cleanECG)
      const hi = Math.max(...rawECG, ...cleanECG)

      const wanderPeak = artefactIntensity * 2.5

      return {
        x: samples,
        y: rawECG,
        baseline: cleanECG,
        stat1: `Wander intensity: Level ${artefactIntensity}`,
        stat2: `Peak wander offset: ±${wanderPeak.toFixed(1)} mV`,
        stat3: 'Pan-Tompkins 0.5-40Hz Pass',
        warning:
          wanderPeak > 10
            ? 'Severe baseline wander: Distorts ST-segment elevation, inducing false myocardial infarction classifications'
            : 'Linear-phase high-pass filter (>0.5 Hz) removes respiratory drift without shifting QRS phase',
        axisXLabel: 'Cardiac Cycle Time Samples (Arbitrary Sampling Grid)',
        axisYLabel: 'Electrophysiological Amplitude (mV)',
        xRange: [-2, 102] as [number, number],
        yRange: [lo - 2, hi + 2] as [number, number],
        marker: null as null | { x: number; y: number },
      }
    } else if (visualizerMode === 'subject_split') {
      // Subject cohort sizes N from 10 to 100
      const cohorts = [10, 20, 30, 40, 50, 60, 80, 100]
      // Random window split accuracy: stays artificially high ~98% across all cohort sizes because individual identity leaks
      const randomSplitAcc = cohorts.map(() => 98.2)
      // Subject-wise split: true clinical generalization improves with cohort size N
      const subjectWiseAcc = cohorts.map((n) => Math.min(92.0, 72.0 + Math.log2(n / 5) * 4.5))

      const currSubjectAcc = Math.min(92.0, 72.0 + Math.log2(subjectCohort / 5) * 4.5)
      const leakageGap = 98.2 - currSubjectAcc

      return {
        x: cohorts,
        y: subjectWiseAcc,
        baseline: randomSplitAcc,
        stat1: `Cohort size N = ${subjectCohort}`,
        stat2: `Subject-split accuracy: ${currSubjectAcc.toFixed(1)}%`,
        stat3: `Random-split leakage gap: +${leakageGap.toFixed(1)}%`,
        warning:
          'CRITICAL VALIDATION FLAW: Random window splitting overfits individual patient electrophysiology; only subject-wise splits assess clinical generalization',
        axisXLabel: 'Patient Cohort Sample Size (Unique Subjects N)',
        axisYLabel: 'Diagnostic Model Accuracy (%)',
        xRange: [5, 105] as [number, number],
        yRange: [65, 102] as [number, number],
        marker: { x: subjectCohort, y: currSubjectAcc } as null | { x: number; y: number },
      }
    } else {
      // Motion artefact vs usable clean recording fraction
      const intensities = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
      // Usable signal fraction (% of epochs passing signal quality index SQI)
      const usableFraction = intensities.map((i) => Math.max(10, Math.round(100 * Math.exp(-0.22 * i))))
      const clinicalMinThreshold = intensities.map(() => 70)

      const currUsable = Math.max(10, Math.round(100 * Math.exp(-0.22 * artefactIntensity)))

      return {
        x: intensities,
        y: usableFraction,
        baseline: clinicalMinThreshold,
        stat1: `Motion artefact level: ${artefactIntensity}`,
        stat2: `Retained signal epochs: ${currUsable}%`,
        stat3: currUsable >= 70 ? 'Clinical SQI Passed' : 'High Rejection Rate',
        warning:
          currUsable < 70
            ? 'Excessive motion contamination: Over 30% of recording rejected; PPG/EEG sensors require active accelerometer cancellation'
            : 'Acceptable signal-to-noise ratio: Sufficient clean physiological epochs for downstream diagnostic classification',
        axisXLabel: 'Physical Motion Artefact Severity Index',
        axisYLabel: 'Retained Usable Signal Fraction (% Epochs)',
        xRange: [0.5, 10.5] as [number, number],
        yRange: [0, 105] as [number, number],
        marker: { x: artefactIntensity, y: currUsable } as null | { x: number; y: number },
      }
    }
  }, [visualizerMode, subjectCohort, artefactIntensity])

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name:
                visualizerMode === 'ecg_filtering'
                  ? 'Filtered Diagnostic ECG (Pan-Tompkins Reference)'
                  : visualizerMode === 'subject_split'
                    ? 'Naive Random Window Split (Identity Leakage ~98%)'
                    : 'Clinical 70% Retained Data Threshold',
              x: results.x,
              y: results.baseline,
              colour: t.tab2,
              dash: 'dashed',
              width: 1.8,
            },
            {
              name:
                visualizerMode === 'ecg_filtering'
                  ? 'Raw Corrupted ECG with Respiratory Wander & Hum'
                  : visualizerMode === 'subject_split'
                    ? 'Subject-Wise Cross-Validation Generalization'
                    : 'Observed Usable Epoch Fraction (Post-SQI)',
              x: results.x,
              y: results.y,
              colour: t.tab0,
              width: 2.5,
            },
          ]),
          ...(results.marker
            ? [
                points([
                  {
                    name: 'operating point',
                    x: [results.marker.x],
                    y: [results.marker.y],
                    colour: t.fg,
                    symbol: 'diamond',
                    size: 9,
                  },
                ]),
              ]
            : []),
        ],
        {
          figure: fig,
          title: 'Electrophysiological Signal Profile',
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
      title="Physiological Signals: Signal Conditioning, Subject-Wise Generalization, and Artefact Screening"
      caption="Three views, chosen with the selector, each drawn from illustrative curves. Signal conditioning: a synthetic ECG with respiratory baseline wander and powerline hum (blue) over the clean trace with its P, Q, R, S and T waves (green, dashed); the wander level sets the size of both artefacts. Evaluation integrity: accuracy against cohort size for a subject-wise split (blue), which rises with the number of subjects, and for a random window split (green, dashed), which stays at 98% because windows of one subject fall on both sides of the split; the ink diamond marks the chosen cohort size, and the orange line can be dragged to change it. Motion artefact rejection: the share of epochs that pass a signal quality index (SQI) screen (blue) falls as motion grows, against a 70% usable threshold (green, dashed); the ink diamond marks the chosen motion level, and the orange line can be dragged to change it."
      controls={
        <>
          <Select
            label="signal processing perspective"
            value={visualizerMode}
            options={VISUALIZER_MODES}
            onChange={(v) => set({ visualizerMode: v })}
          />
          <NumberField
            label="patient cohort size $N$"
            value={subjectCohort}
            onChange={(v) => set({ subjectCohort: v })}
            min={10}
            max={100}
            step={5}
            integer
          />
          <NumberField
            label="motion artefact / baseline wander level"
            value={artefactIntensity}
            onChange={(v) => set({ artefactIntensity: v })}
            min={1}
            max={10}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'Conditioning Setup', value: results.stat1 },
        { label: 'Performance Metric', value: results.stat2 },
        {
          label:
            visualizerMode === 'ecg_filtering'
              ? 'Filter Specification'
              : visualizerMode === 'subject_split'
                ? 'Evaluation Bias'
                : 'Signal Quality',
          value: results.stat3,
        },
        {
          label: 'Clinical Directive',
          value: results.warning,
        },
      ]}
    >
      <ResponsiveChart
        aspect={2}
        narrowAspect={1.4}
        build={build}
        overlay={
          visualizerMode === 'subject_split' ? (
            <DraggableLine
              colour={t.tab1}
              axis="x"
              value={subjectCohort}
              onChange={(v) => set({ subjectCohort: Math.round(v / 5) * 5 })}
              min={10}
              max={100}
              step={5}
              label="cohort size"
            />
          ) : visualizerMode === 'artefact_snr' ? (
            <DraggableLine
              colour={t.tab1}
              axis="x"
              value={artefactIntensity}
              onChange={(v) => set({ artefactIntensity: Math.round(v) })}
              min={1}
              max={10}
              step={1}
              label="motion level"
            />
          ) : undefined
        }
      />
    </FigureFrame>
  )
}
