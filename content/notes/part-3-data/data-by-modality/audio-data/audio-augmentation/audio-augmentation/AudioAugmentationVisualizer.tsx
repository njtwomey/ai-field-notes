import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'

type VisualizerMode = 'snr_mixing' | 'specaugment' | 'speed_perturbation'

const VISUALIZER_MODE_OPTIONS: { value: VisualizerMode; label: string }[] = [
  { value: 'snr_mixing', label: 'Additive Noise: SNR Scaling vs Intelligibility & Noise Power (Ko 2015)' },
  { value: 'specaugment', label: 'SpecAugment: Frequency & Time Masking vs Information Retention (Park 2019)' },
  { value: 'speed_perturbation', label: 'Speed Perturbation: Tempo Rescaling vs Formant Shift Dynamics' },
]

export function AudioAugmentationVisualizer() {
  const tokens = useTokens()
  const { values, set } = useParams({ visualizerMode: 'snr_mixing' as VisualizerMode, snrTargetDb: 10, maskSize: 20 })

  const { visualizerMode, snrTargetDb, maskSize } = values

  const results = useMemo(() => {
    if (visualizerMode === 'snr_mixing') {
      // SNR sweep from -10 dB to 30 dB
      const snrs = [-10, -5, 0, 5, 10, 15, 20, 25, 30]
      // Relative noise-to-signal power ratio: 10^(-SNR / 10) * 100
      const noisePowerShare = snrs.map((s) => {
        const pNoise = Math.pow(10, -s / 10)
        return (pNoise / (1 + pNoise)) * 100
      })
      // Clean speech power share: 100 - noisePowerShare
      const speechPowerShare = noisePowerShare.map((np) => 100 - np)

      const currNoiseRatio = Math.pow(10, -snrTargetDb / 10)
      const currSpeechShare = (1 / (1 + currNoiseRatio)) * 100

      return {
        x: snrs,
        y: speechPowerShare,
        baseline: noisePowerShare,
        stat1: `Target SNR = ${snrTargetDb} dB`,
        stat2: `Speech energy: ${currSpeechShare.toFixed(1)}%`,
        stat3: `Noise energy: ${(100 - currSpeechShare).toFixed(1)}%`,
        warning:
          snrTargetDb < 0
            ? 'Extreme noise regime: Noise power exceeds speech energy; tests acoustic feature robustness under severe distortion'
            : snrTargetDb > 20
              ? 'Mild noise regime: Minimal perceptual disruption; models learn invariance to light background room hum'
              : 'Balanced industrial noise regime: Realistic simulation of cafeteria, traffic, or factory environments',
        axisXLabel: 'Signal-to-Noise Ratio SNR (dB)',
        axisYLabel: 'Relative Power Share (%)',
        xRange: [-12, 32] as [number, number],
        yRange: [0, 105] as [number, number],
      }
    } else if (visualizerMode === 'specaugment') {
      // 80 Mel frequency channels (standard filterbank)
      // Vary mask parameter F from 5 to 40
      const maskWidths = [5, 10, 15, 20, 25, 30, 35, 40]
      const totalBins = 80
      // Information retention %: (1 - 2 * F / 80) * 100 (assuming 2 masks)
      const retentionPercent = maskWidths.map((w) => Math.max(10, (1 - (2 * w) / totalBins) * 100))
      const safeBaseline = maskWidths.map(() => 50)

      const currRetention = Math.max(10, (1 - (2 * maskSize) / totalBins) * 100)

      return {
        x: maskWidths,
        y: retentionPercent,
        baseline: safeBaseline,
        stat1: `Mask width F = ${maskSize} channels`,
        stat2: `Channels masked: ${maskSize * 2} / 80`,
        stat3: `Retained spectrum: ${currRetention.toFixed(1)}%`,
        warning:
          maskSize >= 30
            ? 'Heavy spectral masking: Zeroing over 60% of frequency channels forces model to exploit broad temporal context'
            : 'Moderate SpecAugment: Standard speech regularization preventing co-adaptation to narrow frequency bands',
        axisXLabel: 'SpecAugment Mask Width Parameter (Channels / Frames)',
        axisYLabel: 'Spectrogram Retention Ratio (%)',
        xRange: [3, 42] as [number, number],
        yRange: [0, 105] as [number, number],
      }
    } else {
      // Speed perturbation factor: 0.9, 0.95, 1.0, 1.05, 1.1
      const speedFactors = [0.85, 0.9, 0.95, 1.0, 1.05, 1.1, 1.15]
      // Effective duration scaling: 100 / factor (%)
      const durationScalings = speedFactors.map((s) => (1 / s) * 100)
      // Formant frequency shift: s * 100 (%)
      const formantShifts = speedFactors.map((s) => s * 100)

      return {
        x: speedFactors.map((s) => Math.round(s * 100)),
        y: durationScalings,
        baseline: formantShifts,
        stat1: 'Standard perturbation: ±10% speed',
        stat2: 'Transcript text preserved',
        stat3: '3x Dataset Expansion',
        warning:
          'Resampling at 0.9x and 1.1x speed scales duration while naturally shifting formants, simulating diverse vocal tract lengths',
        axisXLabel: 'Speed Perturbation Factor (% Baseline)',
        axisYLabel: 'Normalized Duration / Pitch Shift (%)',
        xRange: [82, 118] as [number, number],
        yRange: [80, 125] as [number, number],
      }
    }
  }, [visualizerMode, snrTargetDb, maskSize])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name:
                visualizerMode === 'snr_mixing'
                  ? 'Noise Energy Share (%)'
                  : visualizerMode === 'specaugment'
                    ? '50% Minimum Retention Threshold'
                    : 'Formant Frequency Shift (%)',
              x: results.x,
              y: results.baseline,
              colour: tokens.tab2,
              width: 1.8,
              dash: 'dashed',
            },
            {
              name:
                visualizerMode === 'snr_mixing'
                  ? 'Clean Speech Energy Share (%)'
                  : visualizerMode === 'specaugment'
                    ? 'Spectrogram Information Retention Ratio (%)'
                    : 'Utterance Duration Scaling (% Baseline)',
              x: results.x,
              y: results.y,
              colour: tokens.tab0,
              width: 2.5,
            },
          ]),
          points([{ name: 'Configuration Points', x: results.x, y: results.y, colour: tokens.tab0, size: 7 }]),
        ],
        {
          figure: fig,
          title: 'Audio Augmentation Dynamics',
          x: {
            label: results.axisXLabel,
            limits: results.xRange,
          },
          y: {
            label: results.axisYLabel,
            limits: results.yRange,
          },
        },
      ),
    [results, visualizerMode, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Audio Augmentation: Additive Noise SNR, SpecAugment Masking, and Speed Perturbation"
      caption="Evaluating audio data augmentation: Calibrated SNR additive noise mixing, time and frequency masking in SpecAugment, and speed perturbation duration vs formant scaling."
      controls={
        <>
          <Select
            width="fill"
            label="augmentation strategy"
            value={values.visualizerMode}
            onChange={(v) => set({ visualizerMode: v })}
            options={VISUALIZER_MODE_OPTIONS}
          />
          <NumberField
            label="target signal-to-noise ratio SNR (dB)"
            value={values.snrTargetDb}
            onChange={(v) => set({ snrTargetDb: v })}
            min={-10}
            max={25}
            step={5}
          />
          <NumberField
            label="SpecAugment mask width (bins / frames)"
            value={values.maskSize}
            onChange={(v) => set({ maskSize: v })}
            min={5}
            max={40}
            step={5}
          />
        </>
      }
      readouts={[
        { label: 'Augmentation Mode', value: results.stat1 },
        { label: 'Transformation Scale', value: results.stat2 },
        {
          label: (
            <>
              <span
                aria-hidden
                className="mr-1.5 inline-block size-2 rounded-full"
                style={{ background: visualizerMode === 'specaugment' ? tokens.tab0 : tokens.tab3 }}
              />
              {visualizerMode === 'snr_mixing'
                ? 'Speech Energy'
                : visualizerMode === 'specaugment'
                  ? 'Spectrogram Kept'
                  : 'Data Diversity'}
            </>
          ),
          value: results.stat3,
        },
        {
          label: (
            <>
              <span
                aria-hidden
                className="mr-1.5 inline-block size-2 rounded-full"
                style={{ background: tokens.tab7 }}
              />
              {'Training Directive'}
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
