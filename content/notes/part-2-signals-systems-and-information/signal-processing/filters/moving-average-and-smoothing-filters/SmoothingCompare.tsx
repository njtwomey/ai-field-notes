import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { convolve } from 'omai-engine/numerics/convolution'
import { Generator } from 'omai-engine/random'
import { savgolCoeffs } from 'omai-engine/signal'
import { toFlat } from 'omai-engine/tensor'
import { db, response as freqz } from '../_shared/design'

const N = 300
const INDEX = Array.from({ length: N }, (_, i) => i)

/** Moving average against Savitzky–Golay on a narrow peak and a broad bump, with their frequency responses. */
export function SmoothingCompare() {
  const tk = useTokens()
  const { values, set } = useParams({ half: 7, degree: 2 })
  const L = 2 * values.half + 1

  const r = useMemo(() => {
    const noise = toFlat(new Generator(8).normal([N]))
    const clean = Array.from(
      { length: N },
      (_, n) => Math.exp(-0.5 * ((n - 90) / 4) ** 2) + 0.6 * Math.exp(-0.5 * ((n - 200) / 25) ** 2),
    )
    const x = clean.map((v, n) => v + 0.08 * noise[n])
    const ma = new Array<number>(L).fill(1 / L)
    // Savitzky–Golay: the centre value of the least-squares polynomial of the given degree through 2m + 1 points.
    const sg = toFlat(savgolCoeffs(L, Math.min(values.degree, L - 1)))
    // Centre the convolution so outputs line up with inputs (both filters are symmetric).
    const apply = (h: number[]) => toFlat(convolve(x, h)).slice(values.half, values.half + N)
    const resp = (h: number[]) => freqz(h, [1], 512)
    const rm = resp(ma)
    const rs = resp(sg)
    return {
      x,
      clean,
      ma: apply(ma),
      sg: apply(sg),
      w: rm.omega.map((v) => v / Math.PI),
      maDb: rm.magnitude.map((m) => db(m, -60)),
      sgDb: rs.magnitude.map((m) => db(m, -60)),
      maPeak: Math.max(...apply(ma).slice(70, 110)),
      sgPeak: Math.max(...apply(sg).slice(70, 110)),
      noiseGain: [ma, sg].map((h) => h.reduce((s, v) => s + v * v, 0)),
    }
  }, [values.half, values.degree, L])

  const time = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'noisy input', x: INDEX, y: r.x, colour: tk.muted, width: 1, opacity: 0.7 },
            { name: `moving average (${L} points)`, x: INDEX, y: r.ma, colour: tk.tab2 },
            { name: `Savitzky–Golay (${L} points, degree ${values.degree})`, x: INDEX, y: r.sg, colour: tk.tab0 },
            { name: 'clean', x: INDEX, y: r.clean, colour: tk.tab1, dash: 'dashed' },
          ]),
        ],
        { figure: fig, x: { label: 'n', limits: [0, N - 1] }, y: { label: 'amplitude', limits: [-0.3, 1.2] } },
      ),
    [r, L, values.degree, tk],
  )
  const freq = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'moving average', x: r.w, y: r.maDb, colour: tk.tab2 },
            { name: 'Savitzky–Golay', x: r.w, y: r.sgDb, colour: tk.tab0 },
          ]),
        ],
        { figure: fig, x: { label: 'ω / π', limits: [0, 1] }, y: { label: 'magnitude (dB)', limits: [-60, 5] } },
      ),
    [r, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Moving average against Savitzky–Golay"
      caption="A narrow peak (height 1) and a broad bump in noise, smoothed with the same window length. The moving average flattens the narrow peak; Savitzky–Golay fits a local polynomial and keeps the peak's height much better, at the price of passing more high-frequency noise. The frequency responses show why: Savitzky–Golay has a flatter passband and a less attenuating stopband. Both filters are symmetric, so neither shifts the features."
      controls={
        <>
          <NumberField
            label="half-width m (window 2m + 1)"
            value={values.half}
            onChange={(v) => set({ half: v })}
            min={1}
            max={25}
            step={1}
            integer
            format={(v) => `${v}  (${2 * v + 1} points)`}
          />
          <NumberField
            label="Savitzky–Golay degree"
            value={values.degree}
            onChange={(v) => set({ degree: v })}
            min={2}
            max={6}
            step={2}
            integer
            format={(v) => String(v)}
          />
        </>
      }
      readouts={[
        { label: 'peak height, moving average', value: formatNumber(r.maPeak) },
        { label: 'peak height, Savitzky–Golay', value: formatNumber(r.sgPeak) },
        { label: 'white-noise variance gain Σh² (MA, SG)', value: r.noiseGain.map((v) => v.toFixed(3)).join(', ') },
      ]}
    >
      <div className="flex flex-col gap-2">
        <ResponsiveChart aspect={720 / 280} narrowAspect={1.4} build={time} />
        <ResponsiveChart aspect={720 / 200} narrowAspect={2} build={freq} />
      </div>
    </FigureFrame>
  )
}
