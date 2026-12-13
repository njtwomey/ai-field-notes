import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { periodogram, whiteNoise } from '../_shared/spectra'

/**
 * Periodograms of unit-variance white noise at increasing N. The true spectrum is flat at 1, but the estimate scatters
 * with the same spread at every N: the periodogram is not consistent.
 */
export function PeriodogramNoise() {
  const tk = useTokens()
  const { values, set } = useParams({ logN: 8, seed: 1 })
  const { logN, seed } = values
  const n = 2 ** logN

  const r = useMemo(() => {
    const x = whiteNoise(n, seed)
    const p = periodogram(x)
    // Interior bins only: DC and Nyquist are real-valued and follow a χ² with one degree of freedom.
    const interior = p.psd.slice(1, -1)
    const mean = interior.reduce((s, v) => s + v, 0) / interior.length
    const sd = Math.sqrt(interior.reduce((s, v) => s + (v - mean) ** 2, 0) / interior.length)
    return { omega: p.omega.map((w) => w / Math.PI), psd: p.psd, mean, sd }
  }, [n, seed])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'periodogram', x: r.omega, y: r.psd, colour: tk.tab0 },
            { name: 'true spectrum $S(\\omega) = 1$', x: [0, 1], y: [1, 1], colour: tk.tab1, dash: 'dashed' },
          ]),
        ],
        {
          figure: fig,
          x: { label: '$\\omega / \\pi$', limits: [0, 1] },
          y: { label: '$\\hat{S}(\\omega)$', limits: [0, 8] },
        },
      ),
    [r, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="More data, same scatter"
      caption="The periodogram of $N$ samples of unit-variance white noise, whose true spectrum is flat at 1. As $N$ grows the frequency grid gets finer, but each value still scatters as an exponential variable with mean 1 and standard deviation 1. The periodogram is asymptotically unbiased but not consistent."
      controls={
        <>
          <NumberField
            label="$N = 2^k$ samples, $k$"
            value={logN}
            onChange={(v) => set({ logN: v })}
            min={6}
            max={12}
            step={1}
            integer
            format={(v) => `${v}  (N = ${2 ** v})`}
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
        { label: 'frequency bins', value: r.psd.length },
        { label: 'mean of estimate', value: formatNumber(r.mean) },
        { label: 'std of estimate', value: formatNumber(r.sd) },
        { label: 'theory (both)', value: '1' },
      ]}
    >
      <ResponsiveChart aspect={2.4} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
