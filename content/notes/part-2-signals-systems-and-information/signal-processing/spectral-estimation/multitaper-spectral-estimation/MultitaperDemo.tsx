import { useCallback, useMemo, useState } from 'react'
import { cartesian, type Curve, lines } from 'omai-render/charts'
import { extentOf, type Figure, niceRange, padRange, type Range, unionRange } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { arProcess, arSpectrum, multitaper, periodogram, powerDb } from '../_shared/spectra'
import { linspace, toFlat } from 'omai-engine/tensor'

const N = 128
const OMEGA = toFlat(linspace(0, Math.PI, 257))

/** AR coefficients (x[n] = Σ a_k x[n−k] + e[n]) with pole pairs r e^{±iθ}. */
function arFromPoles(pairs: [number, number][]): number[] {
  let p = [1]
  for (const [r, theta] of pairs) {
    const q = [1, -2 * r * Math.cos(theta), r * r]
    const next = new Array<number>(p.length + 2).fill(0)
    p.forEach((pv, i) => q.forEach((qv, j) => (next[i + j] += pv * qv)))
    p = next
  }
  return p.slice(1).map((v) => -v)
}

// A sharp peak and a weaker, broader one: a spectrum with about 50 dB of dynamic range.
const A = arFromPoles([
  [0.98, 0.25 * Math.PI],
  [0.85, 0.65 * Math.PI],
])
const TRUE = arSpectrum(A, 1, OMEGA)
const OMEGA_PI = OMEGA.map((v) => v / Math.PI)
const TRUE_DB = TRUE.map((v) => powerDb(v))
const SAMPLES = Array.from({ length: N }, (_, n) => n)

/** An axis range that grows to cover each new fit of the data and never shrinks, so the axis holds still. */
function useHeldRange(fit: Range): Range {
  const [held, setHeld] = useState<Range>(fit)
  const next = unionRange([held, fit]) ?? fit
  if (next[0] !== held[0] || next[1] !== held[1]) setHeld(next)
  return next
}

/** Thomson's multitaper estimate against the raw periodogram, with the Slepian tapers it uses. */
export function MultitaperDemo() {
  const tk = useTokens()
  const { values, set } = useParams({ nw: 4, k: 7, seed: 2 })
  const { nw, k, seed } = values
  const tapers = Math.min(k, Math.max(1, Math.floor(2 * nw - 1)))

  const r = useMemo(() => {
    const x = arProcess(A, N, seed)
    const mt = multitaper(x, nw, tapers, 256)
    const raw = periodogram(x, 'rectangular', 256)
    return {
      mt: mt.psd.map((v) => powerDb(v)),
      raw: raw.psd.map((v) => powerDb(v)),
      omega: mt.omega.map((v) => v / Math.PI),
      tapers: mt.tapers,
    }
  }, [nw, tapers, seed])

  const slots = useMemo(() => [tk.tab0, tk.tab1, tk.tab2, tk.tab3, tk.tab4, tk.tab5, tk.tab6], [tk])
  const buildSpectra = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'periodogram (rectangular)', x: r.omega, y: r.raw, colour: tk.muted, width: 1 },
            { name: 'multitaper estimate', x: r.omega, y: r.mt, colour: tk.tab0 },
            { name: 'true spectrum', x: OMEGA_PI, y: TRUE_DB, colour: tk.tab1, dash: 'dashed' },
          ]),
        ],
        { figure: fig, x: { label: 'ω / π', limits: [0, 1] }, y: { label: 'power (dB)', limits: [-30, 50] } },
      ),
    [r, tk],
  )
  const taperRange = useHeldRange(niceRange(padRange(extentOf(r.tapers.flat()) ?? [-1, 1], 0.04)))
  const buildTapers = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(
            r.tapers.map((v, i): Curve =>
              i < 7
                ? { name: `taper ${i}`, x: SAMPLES, y: v, colour: slots[i] }
                : { name: 'higher tapers', x: SAMPLES, y: v, colour: tk.muted, width: 1 },
            ),
          ),
        ],
        {
          figure: fig,
          x: { label: 'n', limits: [0, N - 1] },
          y: { label: 'taper v_k[n]', limits: taperRange },
        },
      ),
    [r, slots, taperRange, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Averaging over orthogonal tapers"
      caption="An AR(4) process of N = 128 samples with a sharp peak and a weaker broad one. The multitaper estimate averages the eigenspectra of K Slepian tapers with time-bandwidth product NW, whose bandwidth W = NW/N sets the resolution. Up to 2NW − 1 tapers keep their energy concentrated in the band; the slider stops there. More tapers lower the variance, a wider bandwidth smooths the peaks, and the low sidelobes of the tapers keep the weak parts of the spectrum clear of leakage, unlike the raw periodogram (grey)."
      controls={
        <>
          <NumberField
            label="time-bandwidth product NW"
            value={nw}
            onChange={(v) => set({ nw: v })}
            min={1}
            max={6}
            step={0.5}
          />
          <NumberField
            label="tapers K (capped at 2NW − 1)"
            value={k}
            onChange={(v) => set({ k: v })}
            min={1}
            max={11}
            step={1}
            integer
            format={(v) => String(v)}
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
        { label: 'tapers used', value: tapers },
        { label: 'half-bandwidth 2πW (rad/sample, ×π)', value: ((2 * nw) / N).toFixed(4) },
        { label: 'degrees of freedom ≈ 2K', value: 2 * tapers },
      ]}
    >
      <div className="space-y-4">
        <ResponsiveChart aspect={2.4} narrowAspect={1.4} build={buildSpectra} />
        <ResponsiveChart aspect={3.3} narrowAspect={1.7} build={buildTapers} />
      </div>
    </FigureFrame>
  )
}
