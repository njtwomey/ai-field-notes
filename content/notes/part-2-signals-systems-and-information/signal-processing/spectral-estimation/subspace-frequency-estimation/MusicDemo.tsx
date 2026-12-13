import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { periodogram, powerDb, symmetricEigen } from '../_shared/spectra'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item, linspace, toFlat } from 'omai-engine/tensor'

const GRID = toFlat(linspace(0, Math.PI, 2001))
const CENTRE = 0.3 * Math.PI

/** Local maxima of y, largest first. */
function topPeaks(y: number[], count: number): number[] {
  const peaks: number[] = []
  for (let i = 1; i < y.length - 1; i++) if (y[i] > y[i - 1] && y[i] >= y[i + 1]) peaks.push(i)
  return peaks.sort((a, b) => y[b] - y[a]).slice(0, count)
}
const GRID_PI = GRID.map((w) => w / Math.PI)

/**
 * Two sinusoids closer than the Fourier resolution limit. MUSIC projects steering vectors onto the noise subspace of
 * the sample correlation matrix; the pseudospectrum peaks where a steering vector is orthogonal to it.
 */
export function MusicDemo() {
  const tk = useTokens()
  const { values, set } = useParams({ sep: 0.02, snr: 20, n: 64, seed: 3 })
  const { sep, snr, n, seed } = values

  const r = useMemo(() => {
    const g = new Generator(keyFromPath(0, seed))
    const freqs = [CENTRE - (sep * Math.PI) / 2, CENTRE + (sep * Math.PI) / 2]
    const phases = freqs.map(() => 2 * Math.PI * item(g.uniform([])))
    const sigma = Math.sqrt(0.5 / 10 ** (snr / 10))
    const x = Array.from({ length: n }, (_, t) =>
      freqs.reduce((s, w, k) => s + Math.cos(w * t + phases[k]), sigma * item(g.normal([]))),
    )
    // Forward–backward averaged M × M sample correlation matrix of overlapping snapshots.
    const m = Math.min(24, Math.floor(n / 2))
    const snapshots = n - m + 1
    const R = Array.from({ length: m }, () => new Array<number>(m).fill(0))
    for (let s = 0; s < snapshots; s++)
      for (let i = 0; i < m; i++) for (let j = 0; j < m; j++) R[i][j] += (x[s + i] * x[s + j]) / snapshots
    const fb = R.map((row, i) => row.map((v, j) => (v + R[m - 1 - i][m - 1 - j]) / 2))
    const { values, vectors } = symmetricEigen(fb)
    // Two real sinusoids are four complex exponentials: a four-dimensional signal subspace.
    const noise = vectors.slice(4)
    const music = GRID.map((w) => {
      let denom = 0
      for (const e of noise) {
        let re = 0
        let im = 0
        for (let k = 0; k < m; k++) {
          re += e[k] * Math.cos(w * k)
          im += e[k] * Math.sin(w * k)
        }
        denom += re * re + im * im
      }
      return 1 / denom
    })
    const maxMusic = Math.max(...music)
    const p = periodogram(x, 'hann', 4096)
    const maxP = Math.max(...p.psd)
    const est = topPeaks(music, 2)
      .map((i) => GRID[i] / Math.PI)
      .sort((a, b) => a - b)
    return {
      music: music.map((v) => 10 * Math.log10(v / maxMusic)),
      pOmega: p.omega.map((w) => w / Math.PI),
      pDb: p.psd.map((v) => powerDb(v / maxP)),
      freqs: freqs.map((w) => w / Math.PI),
      est,
      eig: values.slice(0, 6),
    }
  }, [sep, snr, n, seed])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'periodogram (Hann)', x: r.pOmega, y: r.pDb, colour: tk.muted, width: 1 },
            { name: 'MUSIC pseudospectrum', x: GRID_PI, y: r.music, colour: tk.tab0 },
            {
              name: 'true frequencies',
              x: r.freqs.flatMap((f) => [f, f, f]),
              y: r.freqs.flatMap(() => [-60, 5, Number.NaN]),
              colour: tk.tab1,
              dash: 'dashed',
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: '$\\omega / \\pi$', limits: [0.15, 0.45] },
          y: { label: 'normalised level (dB)', limits: [-60, 5] },
        },
      ),
    [r, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Resolving sinusoids below the Fourier limit"
      caption="Two unit-amplitude sinusoids centred on $0.3\pi$ rad/sample, in white noise. The periodogram (grey) cannot separate them when they are closer than about $2\pi/N$. MUSIC estimates the correlation matrix of 24-sample snapshots, splits its eigenvectors into a four-dimensional signal subspace and a noise subspace, and peaks where the steering vector $(1, e^{i\omega}, \ldots)$ is orthogonal to the noise subspace. Its resolution improves with SNR, not only with $N$."
      controls={
        <>
          <NumberField
            label="separation ($\times\pi$ rad/sample)"
            value={sep}
            onChange={(v) => set({ sep: v })}
            min={0.005}
            max={0.1}
            step={0.005}
          />
          <NumberField
            label="SNR per sinusoid (dB)"
            value={snr}
            onChange={(v) => set({ snr: v })}
            min={0}
            max={40}
            step={1}
            integer
            format={(v) => `${v} dB`}
          />
          <NumberField
            label="samples $N$"
            value={n}
            onChange={(v) => set({ n: v })}
            min={32}
            max={256}
            step={16}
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
        { label: 'true ($\\times\\pi$)', value: r.freqs.map((f) => f.toFixed(4)).join(', ') },
        { label: 'MUSIC estimates ($\\times\\pi$)', value: r.est.map((f) => f.toFixed(4)).join(', ') },
        { label: 'Fourier limit $2/N$ ($\\times\\pi$)', value: (2 / n).toFixed(4) },
        { label: 'largest eigenvalues', value: r.eig.map((v) => v.toFixed(3)).join(', ') },
      ]}
    >
      <ResponsiveChart aspect={2.25} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
