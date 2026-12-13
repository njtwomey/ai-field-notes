import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Choice } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { arProcess, arSpectrum, autocovariance, burg, levinsonDurbin, periodogram, powerDb } from '../_shared/spectra'
import { linspace, toFlat } from 'omai-engine/tensor'

const OMEGA = toFlat(linspace(0, Math.PI, 513))
// AR(4) with two sharp peaks close together at 0.20π and 0.26π (pole radius 0.97).
const TRUE_A = (() => {
  let p = [1]
  for (const theta of [0.2 * Math.PI, 0.26 * Math.PI]) {
    const q = [1, -2 * 0.97 * Math.cos(theta), 0.97 * 0.97]
    const next = new Array<number>(p.length + 2).fill(0)
    p.forEach((pv, i) => q.forEach((qv, j) => (next[i + j] += pv * qv)))
    p = next
  }
  return p.slice(1).map((v) => -v)
})()
const TRUE_S = arSpectrum(TRUE_A, 1, OMEGA)
const OMEGA_PI = OMEGA.map((w) => w / Math.PI)
const TRUE_DB = TRUE_S.map((v) => powerDb(v))

type Method = 'burg' | 'yw'
const METHODS: { value: Method; label: string }[] = [
  { value: 'burg', label: 'Burg' },
  { value: 'yw', label: 'Yule–Walker' },
]

/** AR spectra fitted by Yule–Walker or Burg at a chosen order, against the periodogram and the true AR(4) spectrum. */
export function ArSpectrumFit() {
  const tk = useTokens()
  const { values, set } = useParams({ n: 128, order: 4, method: 'burg' as Method, seed: 5 })
  const { n, order, method, seed } = values

  const r = useMemo(() => {
    const x = arProcess(TRUE_A, n, seed)
    const acov = autocovariance(x, 24)
    const fit = (p: number) => (method === 'burg' ? burg(x, p) : levinsonDurbin(acov, p))
    const chosen = fit(order)
    // AIC(p) = N log σ̂²_p + 2p over orders 1..24.
    const aic = Array.from({ length: 24 }, (_, i) => n * Math.log(fit(i + 1).sigma2) + 2 * (i + 1))
    const best = aic.indexOf(Math.min(...aic)) + 1
    const raw = periodogram(x, 'hann', 1024)
    return {
      estimate: arSpectrum(chosen.a, chosen.sigma2, OMEGA),
      raw,
      best,
      sigma2: chosen.sigma2,
    }
  }, [n, order, method, seed])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'periodogram (Hann)',
              x: r.raw.omega.map((w) => w / Math.PI),
              y: r.raw.psd.map((v) => powerDb(v)),
              colour: tk.muted,
              width: 1,
            },
            { name: `AR(${order}) estimate`, x: OMEGA_PI, y: r.estimate.map((v) => powerDb(v)), colour: tk.tab0 },
            { name: 'true AR(4) spectrum', x: OMEGA_PI, y: TRUE_DB, colour: tk.tab1, dash: 'dashed' },
          ]),
        ],
        {
          figure: fig,
          x: { label: '$\\omega / \\pi$', limits: [0, 1] },
          y: { label: 'power (dB)', limits: [-30, 70] },
        },
      ),
    [r, order, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Fitting an AR model to estimate a spectrum"
      caption="An AR(4) process with two sharp peaks $0.06\pi$ apart. The parametric estimate fits an AR($p$) model to $N$ samples and evaluates its spectrum $\hat{\sigma}^2 / |1 - \sum_k \hat{a}_k e^{-i\omega k}|^2$. With short records it resolves the peaks that the periodogram (grey) smears together. Too low an order merges the peaks; too high an order adds spurious ones. Burg's method is usually better than Yule–Walker on short records."
      controls={
        <>
          <NumberField
            label="samples $N$"
            value={n}
            onChange={(v) => set({ n: v })}
            min={32}
            max={1024}
            step={32}
            integer
            format={(v) => String(v)}
          />
          <NumberField
            label="model order $p$"
            value={order}
            onChange={(v) => set({ order: v })}
            min={1}
            max={24}
            step={1}
            integer
            format={(v) => String(v)}
          />
          <Choice label="method" value={method} onChange={(v) => set({ method: v })} options={METHODS} />
          <NumberField
            label="seed"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={30}
            step={1}
            integer
            format={(v) => String(v)}
          />
        </>
      }
      readouts={[
        { label: 'order chosen by AIC', value: r.best },
        { label: 'estimated driving variance $\\hat{\\sigma}^2$', value: formatNumber(r.sigma2) },
        { label: 'true $\\sigma^2$', value: '1' },
      ]}
    >
      <ResponsiveChart aspect={2.25} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
