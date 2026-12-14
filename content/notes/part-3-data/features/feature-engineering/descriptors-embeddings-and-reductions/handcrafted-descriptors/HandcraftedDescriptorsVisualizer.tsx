import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'
import { Generator } from 'omai-engine/random'
import { item } from 'omai-engine/tensor'

type SignalTypeOption = 'harmonic' | 'transient_shock' | 'chaotic_drift'

const SIGNAL_TYPE_OPTIONS: { value: SignalTypeOption; label: string }[] = [
  { value: 'harmonic', label: 'Periodic harmonic vibration (motor/bearing)' },
  { value: 'transient_shock', label: 'Transient shock impulse (impact/fault)' },
  { value: 'chaotic_drift', label: 'Stochastic random walk (drift/wear)' },
]

export function HandcraftedDescriptorsVisualizer() {
  const { values, set } = useParams({ signalType: 'harmonic' as SignalTypeOption, noiseLevel: 0.1 })

  const results = useMemo(() => {
    const rng = new Generator(99)
    const N = 80
    const tValues: number[] = []
    const signalValues: number[] = []

    for (let i = 0; i < N; i++) {
      const t = (i / (N - 1)) * 4 * Math.PI
      let val = 0

      if (values.signalType === 'harmonic') {
        val = Math.sin(2.0 * t) + 0.3 * Math.sin(4.0 * t)
      } else if (values.signalType === 'transient_shock') {
        const dt = t - 1.5 * Math.PI
        val = 2.5 * Math.exp(-0.8 * dt * dt) * Math.cos(5.0 * dt)
      } else {
        const prev = signalValues.length > 0 ? signalValues[signalValues.length - 1] : 0
        val = 0.85 * prev + item(rng.normal([], 0, 0.4))
      }

      const noisyVal = val + item(rng.normal([], 0, values.noiseLevel))
      tValues.push(i)
      signalValues.push(noisyVal)
    }

    const mean = signalValues.reduce((a, b) => a + b, 0) / N
    let variance = 0
    let m3 = 0
    let m4 = 0
    let zeroCrossings = 0
    let minVal = Infinity
    let maxVal = -Infinity

    for (let i = 0; i < N; i++) {
      const d = signalValues[i] - mean
      variance += d * d
      m3 += d * d * d
      m4 += d * d * d * d
      if (signalValues[i] < minVal) minVal = signalValues[i]
      if (signalValues[i] > maxVal) maxVal = signalValues[i]

      if (i > 0 && Math.sign(signalValues[i]) !== Math.sign(signalValues[i - 1])) {
        zeroCrossings++
      }
    }

    variance /= N
    const std = Math.sqrt(variance)
    const skewness = std > 1e-5 ? m3 / N / std ** 3 : 0
    const kurtosis = std > 1e-5 ? m4 / N / std ** 4 - 3 : 0
    const peakToPeak = maxVal - minVal

    let autoCorrNum = 0
    for (let i = 0; i < N - 1; i++) {
      autoCorrNum += (signalValues[i] - mean) * (signalValues[i + 1] - mean)
    }
    const lag1AutoCorr = variance > 1e-5 ? autoCorrNum / (N - 1) / variance : 0

    return {
      tValues,
      signalValues,
      mean,
      std,
      skewness,
      kurtosis,
      zeroCrossings,
      peakToPeak,
      lag1AutoCorr,
    }
  }, [values.signalType, values.noiseLevel])

  const tk = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'continuous waveform interpolation',
              x: results.tValues,
              y: results.signalValues,
              colour: tk.tab0,
              width: 2,
            },
          ]),
          points([
            {
              name: 'discrete telemetry observations',
              x: results.tValues,
              y: results.signalValues,
              colour: tk.tab0,
              size: 3,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'Raw continuous signal and discrete sample points',
          x: { label: 'discrete time sample index t', limits: [0, 80] as [number, number] },
          y: { label: 'sensor waveform amplitude', limits: [-3.0, 3.0] as [number, number] },
        },
      ),
    [results, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Deterministic hand-built statistical and dynamical signal descriptors"
      caption="Hand-built time-series descriptors (statistical moments, zero-crossing rate, peak-to-peak amplitude, and lag-1 autocorrelation) computed on one simulated signal. These deterministic transforms reduce high-dimensional raw telemetry into lightweight, interpretable features that separate signal dynamics without requiring neural training."
      controls={
        <>
          <Select
            label="signal source"
            value={values.signalType}
            options={SIGNAL_TYPE_OPTIONS}
            onChange={(v) => set({ signalType: v })}
          />
          <NumberField
            label="additive noise $\sigma$"
            value={values.noiseLevel}
            onChange={(v) => set({ noiseLevel: v })}
            min={0.0}
            max={0.5}
            step={0.05}
          />
        </>
      }
      readouts={[
        { label: 'standard deviation (scale)', value: results.std.toFixed(2) },
        { label: 'skewness (asymmetry)', value: results.skewness.toFixed(2) },
        { label: 'excess kurtosis (peakedness)', value: results.kurtosis.toFixed(2) },
        { label: 'zero-crossing count', value: `${results.zeroCrossings} crossings` },
        { label: 'peak-to-peak amplitude', value: results.peakToPeak.toFixed(2) },
        { label: 'lag-1 autocorrelation', value: results.lag1AutoCorr.toFixed(2) },
      ]}
    >
      <ResponsiveChart aspect={2} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
