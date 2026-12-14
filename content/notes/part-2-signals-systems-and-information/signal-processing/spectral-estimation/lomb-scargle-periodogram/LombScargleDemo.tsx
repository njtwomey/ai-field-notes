import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { periodogram, powerDb } from '../_shared/spectra'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item, linspace, toFlat } from 'omai-engine/tensor'

const N = 240
const W1 = 0.3 * Math.PI
const W2 = 0.8 * Math.PI
const GRID = toFlat(linspace(0.005 * Math.PI, 1.2 * Math.PI, 900))

/** Lomb–Scargle periodogram P(ω) = ½[(Σ y c)²/Σ c² + (Σ y s)²/Σ s²], with c, s at the time offset τ. */
function lombScargle(t: number[], y: number[], omega: number[]): number[] {
  return omega.map((w) => {
    let s2 = 0
    let c2 = 0
    for (const tj of t) {
      s2 += Math.sin(2 * w * tj)
      c2 += Math.cos(2 * w * tj)
    }
    const tau = Math.atan2(s2, c2) / (2 * w)
    let yc = 0
    let ys = 0
    let cc = 0
    let ss = 0
    t.forEach((tj, j) => {
      const c = Math.cos(w * (tj - tau))
      const s = Math.sin(w * (tj - tau))
      yc += y[j] * c
      ys += y[j] * s
      cc += c * c
      ss += s * s
    })
    return 0.5 * ((yc * yc) / cc + (ys * ys) / ss)
  })
}

/** Peak value of y within ±width of x0 on the grid x. */
const localPeak = (x: number[], y: number[], x0: number, width: number) =>
  Math.max(...y.filter((_, i) => Math.abs(x[i] - x0) < width))

/**
 * An irregularly sampled signal with a strong component at 0.3π and a half-amplitude one at 0.8π rad/s (mean spacing
 * 1 s). Lomb–Scargle fits sinusoids at the sample times; the alternative interpolates to a grid first.
 */
export function LombScargleDemo() {
  const tk = useTokens()
  const { values, set } = useParams({ jitter: 0.45, gap: 0.2, seed: 2 })
  const { jitter, gap, seed } = values

  const r = useMemo(() => {
    const g = new Generator(keyFromPath(0, seed))
    // Nominal times 0..N−1, jittered, then a contiguous gap removed from the middle of the record.
    const all = Array.from({ length: N }, (_, j) => j + jitter * (2 * item(g.uniform([])) - 1))
    const gapStart = Math.floor((N * (1 - gap)) / 2)
    const gapEnd = gapStart + Math.floor(N * gap)
    const t = all.filter((_, j) => j < gapStart || j >= gapEnd).sort((a, b) => a - b)
    const raw = t.map((tj) => Math.cos(W1 * tj) + 0.5 * Math.cos(W2 * tj) + 0.2 * item(g.normal([])))
    const mean = raw.reduce((s, v) => s + v, 0) / raw.length
    const y = raw.map((v) => v - mean)
    const ls = lombScargle(t, y, GRID)
    // Naive alternative: linear interpolation onto a unit grid, then a Hann-windowed periodogram.
    const grid: number[] = []
    const yi: number[] = []
    let k = 0
    for (let tg = Math.ceil(t[0]); tg <= t[t.length - 1]; tg++) {
      while (t[k + 1] < tg) k++
      const frac = (tg - t[k]) / (t[k + 1] - t[k])
      grid.push(tg)
      yi.push(y[k] + frac * (y[k + 1] - y[k]))
    }
    const p = periodogram(yi, 'hann', 4096)
    const lsMax = Math.max(...ls)
    const pMax = Math.max(...p.psd)
    const lsDb = ls.map((v) => powerDb(v / lsMax))
    const pDb = p.psd.map((v) => powerDb(v / pMax))
    const gridPi = GRID.map((w) => w / Math.PI)
    const pPi = p.omega.map((w) => w / Math.PI)
    const ratio = (x: number[], v: number[]) => localPeak(x, v, 0.8, 0.03) - localPeak(x, v, 0.3, 0.03)
    return { gridPi, lsDb, pPi, pDb, count: t.length, lsRatio: ratio(gridPi, lsDb), interpRatio: ratio(pPi, pDb) }
  }, [jitter, gap, seed])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'periodogram of interpolated signal', x: r.pPi, y: r.pDb, colour: tk.tab2 },
            { name: 'Lomb–Scargle', x: r.gridPi, y: r.lsDb, colour: tk.tab0 },
          ]),
        ],
        {
          figure: fig,
          x: { label: '$\\omega / \\pi$ (rad/s)', limits: [0, 1.2] },
          y: { label: 'normalised power (dB)', limits: [-50, 5] },
        },
      ),
    [r, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Irregular samples: fit, don't interpolate"
      caption="Samples at jittered times with a gap, mean spacing 1 s, of $\cos(0.3\pi t) + 0.5\cos(0.8\pi t)$ plus noise; the $0.8\pi$ component should sit 6 dB below the $0.3\pi$ one. Lomb–Scargle fits sinusoids at the actual sample times and keeps that ratio. Interpolating onto a regular grid first acts as a low-pass filter, attenuating the high-frequency component, and invents data in the gap. Lomb–Scargle is also defined above the pseudo-Nyquist frequency $\pi$ rad/s, where it shows aliases whose strength depends on how irregular the sampling is."
      controls={
        <>
          <NumberField
            label="timing jitter (× mean spacing)"
            value={jitter}
            onChange={(v) => set({ jitter: v })}
            min={0}
            max={0.5}
            step={0.05}
          />
          <NumberField
            label="gap (fraction of record)"
            value={gap}
            onChange={(v) => set({ gap: v })}
            min={0}
            max={0.5}
            step={0.05}
          />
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
        { label: 'samples', value: r.count },
        { label: '$0.8\\pi$ vs $0.3\\pi$, Lomb–Scargle', value: `${formatNumber(r.lsRatio)} dB` },
        { label: '$0.8\\pi$ vs $0.3\\pi$, interpolated', value: `${formatNumber(r.interpRatio)} dB` },
        { label: 'true', value: '−6.0 dB' },
      ]}
    >
      <ResponsiveChart aspect={2.25} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
