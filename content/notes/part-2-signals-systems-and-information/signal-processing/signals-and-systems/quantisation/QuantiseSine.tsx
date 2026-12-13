import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, Toggle, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Generator } from 'omai-engine/random'
import { item } from 'omai-engine/tensor'

const N = 8192
const SHOWN = 160
// A frequency that is not a simple fraction of f_s, so the error does not repeat in a short cycle.
const F0 = 0.01237
const X = Array.from({ length: N }, (_, n) => Math.sin(2 * Math.PI * F0 * n))
const INDEX = Array.from({ length: SHOWN }, (_, n) => n)
const X_SHOWN = X.slice(0, SHOWN)

/** Mid-rise uniform quantiser with 2^b levels on [−1, 1]: step Δ = 2/2^b, outputs at odd multiples of Δ/2. */
const quantiser = (bits: number) => {
  const step = 2 / 2 ** bits
  return {
    step,
    q: (v: number) => Math.min(1 - step / 2, Math.max(-1 + step / 2, step * (Math.floor(v / step) + 0.5))),
  }
}

/** A full-scale sine quantised to b bits: the error, its size, and the measured SNR against 6.02b + 1.76 dB. */
export function QuantiseSine() {
  const tk = useTokens()
  const { values, set } = useParams({ bits: 3, dither: false as boolean })
  const { bits, dither } = values

  const r = useMemo(() => {
    const { step, q } = quantiser(bits)
    const g = new Generator(11)
    // Triangular (TPDF) dither: the sum of two independent uniforms on [−Δ/2, Δ/2].
    const noise = () => (item(g.uniform([])) - 0.5) * step + (item(g.uniform([])) - 0.5) * step
    const out = X.map((v) => q(dither ? v + noise() : v))
    const err = out.map((v, n) => v - X[n])
    const power = (a: number[]) => a.reduce((s, v) => s + v * v, 0) / a.length
    const snr = 10 * Math.log10(power(X) / power(err))
    return { out, err, step, snr }
  }, [bits, dither])

  const theory = 6.02 * bits + 1.76 - (dither ? 4.77 : 0)
  const bound = Math.max(r.step, 1e-3)

  const buildSignal = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: '$x[n]$', x: INDEX, y: X_SHOWN, colour: tk.tab0 },
            { name: 'quantised', x: INDEX, y: r.out.slice(0, SHOWN), colour: tk.tab1 },
          ]),
        ],
        { figure: fig, x: { label: '$n$', limits: [0, SHOWN - 1] }, y: { label: 'amplitude', limits: [-1.1, 1.1] } },
      ),
    [r, tk],
  )
  const buildError = useCallback(
    (fig: Figure) =>
      cartesian([lines([{ name: 'error', x: INDEX, y: r.err.slice(0, SHOWN), colour: tk.tab2 }])], {
        figure: fig,
        x: { label: '$n$', limits: [0, SHOWN - 1] },
        y: { label: 'error', limits: [-bound, bound] },
      }),
    [r, bound, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Quantising a sine"
      caption="A full-scale sine is rounded to one of $2^b$ levels. The error stays within $\pm\Delta/2$ and, for enough bits, behaves like white noise of power $\Delta^2/12$, which gives an SNR of about $6.02b + 1.76$ dB. At few bits the error is visibly correlated with the signal. Dither adds a little random noise before quantising: it decorrelates the error from the signal at the cost of about 4.8 dB."
      controls={
        <>
          <NumberField
            label="bits $b$"
            value={bits}
            onChange={(v) => set({ bits: v })}
            min={1}
            max={16}
            step={1}
            integer
            format={(v) => String(v)}
          />
          <Toggle label="triangular dither" value={dither} onChange={(v) => set({ dither: v })} />
        </>
      }
      readouts={[
        { label: 'levels', value: 2 ** bits },
        { label: 'step $\\Delta$', value: formatNumber(r.step) },
        { label: 'measured SNR', value: `${formatNumber(r.snr)} dB` },
        { label: 'theory', value: `${formatNumber(theory)} dB` },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart aspect={1.4} build={buildSignal} />
        <ResponsiveChart aspect={1.4} build={buildError} />
      </div>
    </FigureFrame>
  )
}
