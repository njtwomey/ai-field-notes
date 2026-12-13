import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, Toggle, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { halfSpectrum, whiteNoise, windowOf } from '../_shared/spectra'

const N = 8192
const SEG = 128

/**
 * Welch estimates of the cross-spectrum and coherence between white noise x and y = x delayed by d samples plus
 * independent noise. Coherence is 1/(1 + noise variance) at every frequency; the cross-spectrum's phase is −ωd.
 */
export function CoherenceDemo() {
  const tk = useTokens()
  const { values, set } = useParams({ delay: 5, noise: 0.5, overlap: 0.5, single: false as boolean })
  const { delay, noise, overlap, single } = values

  const r = useMemo(() => {
    const x = whiteNoise(N + 32, 11)
    const e = whiteNoise(N + 32, 12)
    const y = x.map((_, n) => (n >= delay ? x[n - delay] : 0) + noise * e[n])
    const w = windowOf('hann', SEG)
    const half = SEG / 2 + 1
    const sxx = new Array<number>(half).fill(0)
    const syy = new Array<number>(half).fill(0)
    const sxyRe = new Array<number>(half).fill(0)
    const sxyIm = new Array<number>(half).fill(0)
    const step = Math.max(1, Math.round(SEG * (1 - overlap)))
    // With "one segment", only the first segment is used: coherence is then identically 1.
    const last = single ? 0 : N - SEG
    let count = 0
    for (let s = 32; s <= 32 + last; s += step) {
      const X = halfSpectrum(
        x.slice(s, s + SEG).map((v, i) => v * w[i]),
        SEG,
      )
      const Y = halfSpectrum(
        y.slice(s, s + SEG).map((v, i) => v * w[i]),
        SEG,
      )
      for (let k = 0; k < half; k++) {
        sxx[k] += X.re[k] ** 2 + X.im[k] ** 2
        syy[k] += Y.re[k] ** 2 + Y.im[k] ** 2
        // S_xy = conj(X) · Y, so that y = h ∗ x gives S_xy = H S_xx.
        sxyRe[k] += X.re[k] * Y.re[k] + X.im[k] * Y.im[k]
        sxyIm[k] += X.re[k] * Y.im[k] - X.im[k] * Y.re[k]
      }
      count++
    }
    const omega = Array.from({ length: half }, (_, k) => (2 * k) / SEG)
    const coherence = omega.map((_, k) => (sxyRe[k] ** 2 + sxyIm[k] ** 2) / (sxx[k] * syy[k]))
    const phase = omega.map((_, k) => Math.atan2(sxyIm[k], sxyRe[k]))
    const mean = coherence.slice(1, -1).reduce((s, v) => s + v, 0) / (half - 2)
    return { omega, coherence, phase, mean, count }
  }, [delay, noise, overlap, single])

  const theory = 1 / (1 + noise ** 2)
  const wrap = (p: number) => Math.atan2(Math.sin(p), Math.cos(p))

  const buildCoherence = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'estimated coherence', x: r.omega, y: r.coherence, colour: tk.tab0 },
            { name: 'theory $1/(1 + \\sigma^2)$', x: [0, 1], y: [theory, theory], colour: tk.tab1, dash: 'dashed' },
          ]),
        ],
        { figure: fig, x: { label: '$\\omega / \\pi$', limits: [0, 1] }, y: { label: 'coherence', limits: [0, 1.05] } },
      ),
    [r, theory, tk],
  )
  const buildPhase = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([{ name: 'estimated phase of $S_{xy}$', x: r.omega, y: r.phase, colour: tk.tab0 }]),
          lines([
            {
              name: 'theory $-\\omega d$ (wrapped)',
              x: r.omega,
              y: r.omega.map((w) => wrap(-w * Math.PI * delay)),
              colour: tk.tab1,
              dash: 'dashed',
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: '$\\omega / \\pi$', limits: [0, 1] },
          y: { label: 'phase (rad)', limits: [-3.3, 3.3] },
        },
      ),
    [r, delay, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Coherence and cross-phase"
      caption="White noise $x$ and $y = x$ delayed by $d$ samples plus independent noise of standard deviation $\sigma$. Welch-averaged cross-spectra give a coherence near $1/(1 + \sigma^2)$ at every frequency, the fraction of $y$'s power linearly explained by $x$, and a cross-spectrum phase that falls linearly with slope $-d$, the delay. Estimate from one segment and the coherence is exactly 1 everywhere, whatever the noise: coherence needs averaging."
      controls={
        <>
          <NumberField
            label="delay $d$ (samples)"
            value={delay}
            onChange={(v) => set({ delay: v })}
            min={0}
            max={20}
            step={1}
            integer
            format={(v) => String(v)}
          />
          <NumberField
            label="noise standard deviation $\sigma$"
            value={noise}
            onChange={(v) => set({ noise: v })}
            min={0}
            max={3}
            step={0.1}
          />
          <NumberField
            label="segment overlap"
            value={overlap}
            onChange={(v) => set({ overlap: v })}
            min={0}
            max={0.75}
            step={0.25}
            format={(v) => `${Math.round(v * 100)}%`}
          />
          <Toggle label="estimate from a single segment" value={single} onChange={(v) => set({ single: v })} />
        </>
      }
      readouts={[
        { label: 'segments averaged', value: r.count },
        { label: 'mean estimated coherence', value: formatNumber(r.mean) },
        { label: 'theory', value: formatNumber(theory) },
      ]}
    >
      <div className="space-y-4">
        <ResponsiveChart aspect={3} narrowAspect={1.6} build={buildCoherence} />
        <ResponsiveChart aspect={3} narrowAspect={1.6} build={buildPhase} />
      </div>
    </FigureFrame>
  )
}
