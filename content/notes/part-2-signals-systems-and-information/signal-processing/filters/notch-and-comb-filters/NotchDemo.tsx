import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  type ReadoutItem,
  ResponsiveChart,
  useParams,
  useTokens,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { applyFilter, db, response as freqz } from '../_shared/design'

const FS = 1000
const N = 600
const SHOW = 400

type Mode = 'notch' | 'comb'
const MODES: { value: Mode; label: string }[] = [
  { value: 'notch', label: 'single notch' },
  { value: 'comb', label: 'comb (all harmonics)' },
]

/**
 * Removing mains hum sampled at 1 kHz: a second-order notch at one frequency, or a comb that notches every harmonic
 * of 50 Hz. The signal of interest is a 7 Hz sinusoid.
 */
export function NotchDemo() {
  const tk = useTokens()
  const { values, set } = useParams({ mode: 'notch' as Mode, f0: 50, r: 0.98 })

  const out = useMemo(() => {
    const w0 = (2 * Math.PI * values.f0) / FS
    let b: number[]
    let a: number[]
    if (values.mode === 'notch') {
      b = [1, -2 * Math.cos(w0), 1]
      a = [1, -2 * values.r * Math.cos(w0), values.r * values.r]
      // Normalise the gain at DC to 1.
      const g = (a[0] + a[1] + a[2]) / (b[0] + b[1] + b[2])
      b = b.map((v) => v * g)
    } else {
      // Comb notch: zeros at every multiple of f0 (including DC), poles just inside at radius r.
      const D = Math.round(FS / values.f0)
      b = new Array<number>(D + 1).fill(0)
      a = new Array<number>(D + 1).fill(0)
      b[0] = 1
      b[D] = -1
      a[0] = 1
      a[D] = -(values.r ** D)
      const g = (1 + values.r ** D) / 2
      b = b.map((v) => v * g)
    }
    const resp = freqz(b, a, 2048)
    const hz = resp.omega.map((w) => (w * FS) / (2 * Math.PI))
    const magDb = resp.magnitude.map((m) => db(m, -80))
    // −3 dB bandwidth of the notch around f0 (single-notch mode).
    let bw = NaN
    if (values.mode === 'notch') {
      const i0 = hz.findIndex((f) => f >= values.f0)
      let lo = i0
      let hi = i0
      while (lo > 0 && resp.magnitude[lo] < Math.SQRT1_2) lo--
      while (hi < hz.length - 1 && resp.magnitude[hi] < Math.SQRT1_2) hi++
      bw = hz[hi] - hz[lo]
    }
    const t = Array.from({ length: N }, (_, n) => n / FS)
    const signal = t.map((s) => Math.sin(2 * Math.PI * 7 * s))
    const hum = t.map((s) => 0.8 * Math.sin(2 * Math.PI * 50 * s) + 0.4 * Math.sin(2 * Math.PI * 150 * s + 1))
    const x = signal.map((v, i) => v + hum[i])
    const y = applyFilter(b, a, x)
    const n = Array.from({ length: SHOW }, (_, i) => N - SHOW + i)
    return { hz, magDb, bw, n, x: n.map((i) => x[i]), y: n.map((i) => y[i]), s: n.map((i) => signal[i]) }
  }, [values.mode, values.f0, values.r])

  const freq = useCallback(
    (fig: Figure) =>
      cartesian([lines([{ name: '$|H|$ (dB)', x: out.hz, y: out.magDb, colour: tk.tab0 }])], {
        figure: fig,
        x: { label: 'frequency (Hz)', limits: [0, 500] },
        y: { label: 'magnitude (dB)', limits: [-80, 5] },
      }),
    [out, tk],
  )
  const time = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: '7 Hz signal + 50 and 150 Hz hum', x: out.n, y: out.x, colour: tk.muted, width: 1, opacity: 0.7 },
            { name: 'filtered', x: out.n, y: out.y, colour: tk.tab0 },
            { name: '7 Hz signal alone', x: out.n, y: out.s, colour: tk.tab1, dash: 'dashed' },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'sample $n$', limits: [N - SHOW, N - 1] },
          y: { label: 'amplitude', limits: [-2.5, 2.5] },
        },
      ),
    [out, tk],
  )

  const readouts: ReadoutItem[] = [{ label: '$\\omega_0$ ($\\times\\pi$)', value: formatNumber((2 * values.f0) / FS) }]
  if (values.mode === 'notch')
    readouts.push(
      { label: '−3 dB bandwidth', value: `${formatNumber(out.bw)} Hz` },
      { label: 'approximation $(1 - r) f_s/\\pi$', value: `${formatNumber(((1 - values.r) * FS) / Math.PI)} Hz` },
    )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Notching out mains hum"
      caption="Sampled at 1 kHz, a 7 Hz signal is contaminated by 50 Hz mains hum and its third harmonic at 150 Hz. A notch filter puts a pair of zeros on the unit circle at $f_0$ and a pair of poles just inside at radius $r$; the closer $r$ is to 1, the narrower the notch. It opens with $f_0$ at 50 Hz, which removes the fundamental and leaves the 150 Hz harmonic; drag $f_0$ to move the notch. The comb filter notches every multiple of $f_0$ at once, including 0 Hz, which also removes any constant offset."
      controls={
        <>
          <Choice label="filter" value={values.mode} options={MODES} onChange={(v) => set({ mode: v })} />
          <NumberField
            label="notch frequency $f_0$ (Hz)"
            value={values.f0}
            onChange={(v) => set({ f0: v })}
            min={10}
            max={400}
            step={1}
            integer
            format={(v) => `${v} Hz`}
          />
          <NumberField
            label="pole radius $r$"
            value={values.r}
            onChange={(v) => set({ r: v })}
            min={0.8}
            max={0.999}
            step={0.001}
            format={(v) => v.toFixed(3)}
          />
        </>
      }
      readouts={readouts}
    >
      <div className="flex flex-col gap-4">
        <ResponsiveChart
          aspect={720 / 240}
          narrowAspect={1.6}
          build={freq}
          overlay={
            <DraggableLine
              colour={tk.tab2}
              axis="x"
              value={values.f0}
              onChange={(v) => set({ f0: Math.round(v) })}
              min={10}
              max={400}
              step={1}
              label="$f_0$"
            />
          }
        />
        <ResponsiveChart aspect={720 / 240} narrowAspect={1.6} build={time} />
      </div>
    </FigureFrame>
  )
}
