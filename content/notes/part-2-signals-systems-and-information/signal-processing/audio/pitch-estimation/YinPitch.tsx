import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  Toggle,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { harmonicTone } from '../_shared/audio'

const FS = 16000
const W = 512
const MAX_LAG = 400 // down to 40 Hz
const MIN_LAG = 32 // up to 500 Hz
const LAGS = Array.from({ length: MAX_LAG }, (_, t) => t)

/**
 * YIN's cumulative mean normalised difference d′(τ) for one frame of a harmonic tone, with the plain autocorrelation
 * for comparison. YIN takes the first dip below the threshold and refines it by parabolic interpolation.
 */
export function YinPitch() {
  const tk = useTokens()
  const { values, set } = useParams({ f0: 220, noise: 0.1, threshold: 0.1, drop: false as boolean })

  const r = useMemo(() => {
    // Harmonics 1..10 at amplitude 1/h, optionally without the fundamental, plus white noise.
    const x = harmonicTone(values.f0, FS, W + MAX_LAG + 2, 10, values.noise, 4, (h) =>
      values.drop && h === 1 ? 0 : 1 / h,
    )
    const d = Array.from({ length: MAX_LAG }, (_, tau) => {
      let s = 0
      for (let j = 0; j < W; j++) s += (x[j] - x[j + tau]) ** 2
      return s
    })
    let running = 0
    const dPrime = d.map((v, tau) => {
      if (tau === 0) return 1
      running += v
      return (v * tau) / running
    })
    let tau = -1
    for (let t = MIN_LAG; t < MAX_LAG - 1; t++) {
      if (dPrime[t] < values.threshold) {
        while (t + 1 < MAX_LAG - 1 && dPrime[t + 1] < dPrime[t]) t++
        tau = t
        break
      }
    }
    if (tau < 0) tau = dPrime.slice(MIN_LAG).reduce((best, v, i) => (v < dPrime[best] ? i + MIN_LAG : best), MIN_LAG)
    const [a, b, c] = [dPrime[tau - 1], dPrime[tau], dPrime[tau + 1]]
    const refined = tau + (0.5 * (a - c)) / (a - 2 * b + c)
    // Plain autocorrelation over the same window, largest peak in the search range.
    const acf = Array.from({ length: MAX_LAG }, (_, t) => {
      let s = 0
      for (let j = 0; j < W; j++) s += x[j] * x[j + t]
      return s
    })
    const acfLag = acf.slice(MIN_LAG).reduce((best, v, i) => (v > acf[best] ? i + MIN_LAG : best), MIN_LAG)
    return { dPrime, tau, refined, acf: acf.map((v) => v / acf[0]), acfLag }
  }, [values.f0, values.noise, values.threshold, values.drop])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'YIN d′(τ)', x: LAGS, y: r.dPrime, colour: tk.tab0 },
            { name: 'normalised autocorrelation', x: LAGS, y: r.acf, colour: tk.tab1 },
            {
              name: 'threshold',
              x: [0, MAX_LAG],
              y: [values.threshold, values.threshold],
              dash: 'dashed',
              colour: tk.tab2,
            },
          ]),
          points([{ name: 'YIN choice', x: [r.tau], y: [r.dPrime[r.tau]], colour: tk.fg, size: 9 }]),
        ],
        {
          figure: fig,
          x: { label: 'lag τ (samples)', limits: [0, MAX_LAG] },
          y: { label: 'value', limits: [-1, 2] },
        },
      ),
    [r, values.threshold, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="YIN against the autocorrelation"
      caption="One 512-sample frame of a harmonic tone at 16 kHz with added noise. The autocorrelation (orange) has nearly equal peaks at every multiple of the period, and its largest peak in the search range is often a multiple, an octave or sub-harmonic error. YIN's cumulative mean normalised difference (blue) is 1 at lag 0 and dips towards 0 at each period; taking the first dip below the threshold picks the period itself, and parabolic interpolation refines it below one sample. Removing the fundamental does not change the period, and YIN still finds it. Drag the dashed threshold line to move it."
      controls={
        <>
          <NumberField
            label="f₀ (Hz)"
            value={values.f0}
            onChange={(v) => set({ f0: v })}
            min={60}
            max={450}
            step={1}
            integer
          />
          <NumberField
            label="noise level"
            value={values.noise}
            onChange={(v) => set({ noise: v })}
            min={0}
            max={1.5}
            step={0.05}
          />
          <NumberField
            label="YIN threshold"
            value={values.threshold}
            onChange={(v) => set({ threshold: v })}
            min={0.02}
            max={0.5}
            step={0.01}
          />
          <Toggle label="remove the fundamental" value={values.drop} onChange={(v) => set({ drop: v })} />
        </>
      }
      readouts={[
        { label: 'true period', value: `${formatNumber(FS / values.f0)} samples` },
        { label: 'YIN', value: `${formatNumber(FS / r.refined)} Hz` },
        { label: 'autocorrelation peak', value: `${formatNumber(FS / r.acfLag)} Hz` },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 320}
        narrowAspect={1.4}
        build={build}
        overlay={
          <DraggableLine
            axis="y"
            value={values.threshold}
            onChange={(v) => set({ threshold: v })}
            min={0.02}
            max={0.5}
            step={0.01}
            label="threshold"
            colour={tk.tab2}
          />
        }
      />
    </FigureFrame>
  )
}
