import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Choice } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { periodogram, powerDb, welch, whiteNoise } from '../_shared/spectra'

const N = 4096
// Two sinusoids 0.02π apart plus a weak one, in unit-variance white noise.
const COMPONENTS = [
  { omega: 0.3 * Math.PI, amp: 1 },
  { omega: 0.32 * Math.PI, amp: 1 },
  { omega: 0.6 * Math.PI, amp: 0.1 },
]

type Overlap = '0' | '50'
const OVERLAPS: { value: Overlap; label: string }[] = [
  { value: '0', label: 'none' },
  { value: '50', label: '50%' },
]

/**
 * Welch's method on two close sinusoids and a weak one in white noise. Long segments resolve the pair but average few
 * periodograms; short segments give a smooth estimate that merges the pair.
 */
export function WelchTradeoff() {
  const tk = useTokens()
  const { values, set } = useParams({ logL: 8, overlap: '50' as Overlap, seed: 3 })
  const { logL, overlap, seed } = values
  const seg = 2 ** logL

  const r = useMemo(() => {
    const noise = whiteNoise(N, seed)
    const x = noise.map((e, n) => e + COMPONENTS.reduce((s, c) => s + c.amp * Math.cos(c.omega * n), 0))
    const w = welch(x, seg, overlap === '50' ? seg / 2 : 0, 'hann')
    const p = periodogram(x)
    return {
      welch: { x: w.omega.map((v) => v / Math.PI), y: w.psd.map((v) => powerDb(v)) },
      raw: { x: p.omega.map((v) => v / Math.PI), y: p.psd.map((v) => powerDb(v)) },
      segments: w.segments,
    }
  }, [seg, overlap, seed])

  // Hann: −3 dB main-lobe width is about 1.44 bins of 2π/L, and a pair is resolved when it exceeds the separation.
  const resolution = (1.44 * 2) / seg
  const dof = 2 * r.segments

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'periodogram (all $N$ samples)', x: r.raw.x, y: r.raw.y, colour: tk.muted, width: 1 },
            { name: 'Welch estimate', x: r.welch.x, y: r.welch.y, colour: tk.tab0 },
          ]),
        ],
        {
          figure: fig,
          x: { label: '$\\omega / \\pi$', limits: [0, 1] },
          y: { label: 'power (dB)', limits: [-30, 40] },
        },
      ),
    [r, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Resolution against variance"
      caption="Two equal sinusoids at $0.30\pi$ and $0.32\pi$ rad/sample, a weak one at $0.60\pi$, and white noise, $N = 4096$. Welch's method splits the record into Hann-windowed segments of length $L$ and averages their periodograms. Long segments resolve the close pair but average few periodograms, so the noise floor is jagged; short segments give a smooth floor that merges the pair into one peak. The grey line is the raw periodogram of the whole record."
      controls={
        <>
          <NumberField
            label="segment length $L = 2^k$, $k$"
            value={logL}
            onChange={(v) => set({ logL: v })}
            min={5}
            max={12}
            step={1}
            integer
            format={(v) => `${v}  (L = ${2 ** v})`}
          />
          <Choice label="overlap" value={overlap} onChange={(v) => set({ overlap: v })} options={OVERLAPS} />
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
        { label: 'segments averaged $K$', value: r.segments },
        { label: 'resolution $\\approx 1.44 \\cdot 2\\pi/L$ ($\\times\\pi$)', value: formatNumber(resolution) },
        { label: 'pair separation ($\\times\\pi$)', value: '0.02' },
        { label: 'degrees of freedom $\\approx 2K$', value: dof },
      ]}
    >
      <ResponsiveChart aspect={2.25} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
