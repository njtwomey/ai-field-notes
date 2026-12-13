import { useCallback, useMemo } from 'react'
import { wasserstein1d } from 'omai-engine/optim'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item, toFlat } from 'omai-engine/tensor'
import { band, cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'

const SIZES: { value: number; label: string }[] = [
  { value: 100, label: '100 samples' },
  { value: 200, label: '200 samples' },
  { value: 400, label: '400 samples' },
]

export function WassersteinExplorer() {
  const tokens = useTokens()
  const { values: state, set } = useParams({ shift: 1.0, scale: 1.5, sampleSize: 200 })
  const { shift, scale } = state
  const n = state.sampleSize

  const levels = useMemo(() => Array.from({ length: n }, (_, i) => (i + 0.5) / n), [n])

  const u = useMemo(() => toFlat(new Generator(keyFromPath(0, 'w1-u-explorer')).normal([n])).sort((a, b) => a - b), [n])
  const v = useMemo(
    () =>
      toFlat(new Generator(keyFromPath(0, 'w1-v-explorer')).normal([n]))
        .map((z) => shift + scale * z)
        .sort((a, b) => a - b),
    [n, shift, scale],
  )

  const w1 = useMemo(() => item(wasserstein1d(u, v)), [u, v])
  const w2 = useMemo(() => item(wasserstein1d(u, v, { p: 2 })), [u, v])
  const w2Gaussian = Math.sqrt(shift ** 2 + (scale - 1) ** 2)

  const buildQuantiles = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          band([
            {
              name: '$|F_u^{-1} - F_v^{-1}|$ ($W_1$ area)',
              x: levels,
              lower: u.map((ui, i) => Math.min(ui, v[i])),
              upper: u.map((ui, i) => Math.max(ui, v[i])),
              colour: tokens.muted,
              opacity: 0.2,
            },
          ]),
          lines([
            { name: '$F_u^{-1}(q)$ (Source $\\mathcal{N}(0, 1)$)', x: levels, y: u, colour: tokens.tab0 },
            { name: '$F_v^{-1}(q)$ (Target $\\mathcal{N}(\\mu, \\sigma^2)$)', x: levels, y: v, colour: tokens.tab1 },
          ]),
        ],
        {
          figure: fig,
          title: 'Quantile functions $F^{-1}(q)$ & $W_1$ area',
          x: { label: 'quantile level $q \\in [0, 1]$', limits: [0, 1] },
          y: { label: 'value $x$' },
        },
      ),
    [levels, u, v, tokens],
  )

  const buildMap = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'Monotone assignment', x: u, y: v, colour: tokens.tab1 }]),
          points([{ name: 'Coupled pairs $(u_i, v_i)$', x: u, y: v, colour: tokens.tab0, size: 5 }]),
        ],
        {
          figure: fig,
          title: 'Optimal Monotone Transport Map $T(u)$',
          x: { label: 'source sample $u_{(i)}$' },
          y: { label: 'matched target $v_{(i)}$' },
        },
      ),
    [u, v, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="1D Wasserstein distance & quantile matching"
      purpose="Visualize the 1D optimal transport problem where the optimal plan is the monotone quantile map and $W_1$ equals the integrated area between inverse CDFs."
      caption="On the real line, the optimal transport plan is uniquely given by the monotone coupling matching quantiles. Left: quantile functions $F^{-1}(q)$ for source and target distributions; $W_1$ is exactly the shaded area between the two curves: $\int_0^1 |F_u^{-1}(q) - F_v^{-1}(q)| \, dq$. Right: optimal transport map pairing each sorted source point $u_{(i)}$ directly with $v_{(i)}$."
      controls={
        <>
          <NumberField
            label="Target mean shift"
            value={shift}
            onChange={(v) => set({ shift: v })}
            min={-2.5}
            max={2.5}
            step={0.1}
          />
          <NumberField
            label="Target scale $\sigma$"
            value={scale}
            onChange={(v) => set({ scale: v })}
            min={0.3}
            max={2.5}
            step={0.1}
          />
          <Select label="Sample size $N$" value={n} options={SIZES} onChange={(v) => set({ sampleSize: v })} />
        </>
      }
      readouts={[
        { label: '$W_1$ (area)', value: formatNumber(w1) },
        { label: '$W_2$ (empirical)', value: formatNumber(w2) },
        { label: '$W_2$ (Gaussian truth)', value: formatNumber(w2Gaussian) },
        { label: '$\\Delta\\mu$', value: formatNumber(shift) },
        { label: 'ratio $\\sigma/\\sigma_0$', value: formatNumber(scale) },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart aspect={1.2} build={buildQuantiles} />
        <ResponsiveChart aspect={1.2} build={buildMap} />
      </div>
    </FigureFrame>
  )
}
