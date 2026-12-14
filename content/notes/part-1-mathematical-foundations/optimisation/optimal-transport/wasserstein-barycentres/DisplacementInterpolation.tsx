import { useCallback, useMemo } from 'react'
import { Generator } from 'omai-engine/random'
import { interp } from 'omai-engine/numerics/interpolate'
import { normalPdf } from 'omai-engine/numerics/special'
import { cumsum, item, linspace, toFlat } from 'omai-engine/tensor'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, Player, ResponsiveChart, useParams, usePlayback, useTokens, Choice } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { costMatrix, hungarian, type Pt } from '../_shared/ot'

type View = 'densities' | 'clouds'

// ---------- One dimension: quantile averaging ----------

const XS = toFlat(linspace(-7, 7, 1401))
const DX = XS[1] - XS[0]
const gauss = (x: number, m: number, s: number) => item(normalPdf((x - m) / s)) / s
const P0 = XS.map((x) => 0.5 * gauss(x, -3.5, 0.45) + 0.5 * gauss(x, -1, 0.45))
const P1 = XS.map((x) => gauss(x, 3, 0.8))
const US = toFlat(linspace(0.001, 0.999, 999))

/** Quantile function of a density on the grid XS, evaluated at the levels US: its cumulative sum inverted by interp. */
function quantiles(p: number[]): number[] {
  const cdf = toFlat(cumsum(p.map((v) => v * DX)))
  const total = cdf[cdf.length - 1]
  return toFlat(
    interp(
      US.map((u) => u * total),
      cdf,
      XS,
    ),
  )
}
const Q0 = quantiles(P0)
const Q1 = quantiles(P1)

const moments = (p: number[]) => {
  const m = p.reduce((s, v, i) => s + v * XS[i] * DX, 0)
  const v = p.reduce((s, w, i) => s + w * (XS[i] - m) ** 2 * DX, 0)
  return { m, v }
}
const M0 = moments(P0)
const M1 = moments(P1)

// ---------- Two dimensions: moving matched points ----------

const NPTS = 40
const CLOUDS = (() => {
  const r = new Generator(8)
  const src: Pt[] = Array.from({ length: NPTS }, () => [
    -2.2 + 0.45 * item(r.normal([])),
    -1 + 0.45 * item(r.normal([])),
  ])
  const tgt: Pt[] = Array.from({ length: NPTS }, () => {
    const a = 2 * Math.PI * item(r.uniform([]))
    const rad = 1.1 + 0.08 * item(r.normal([]))
    return [2 + rad * Math.cos(a), 1 + rad * Math.sin(a)]
  })
  const col = hungarian(costMatrix(src, tgt, 2))
  return { src, tgt, col }
})()
const RANGE: [number, number] = [-3.5, 3.5]
/** The player runs t from 0 to 1 in FRAMES − 1 equal steps. */
const FRAMES = 121

const VIEWS: { value: View; label: string }[] = [
  { value: 'densities', label: '1-D densities' },
  { value: 'clouds', label: '2-D point clouds' },
]

/**
 * McCann's displacement interpolation moves mass along the optimal plan; the mixture fades one distribution out and the
 * other in. In 1-D the displacement interpolant has quantile function (1 − t)Q₀ + tQ₁.
 */
export function DisplacementInterpolation() {
  const tokens = useTokens()
  const { values: params, set } = useParams({ view: 'densities' as View })
  const playback = usePlayback(FRAMES, { fps: 60 })
  const state = { view: params.view, t: playback.frame / (FRAMES - 1) }

  const oneD = useMemo(() => {
    const q = US.map((_, k) => (1 - state.t) * Q0[k] + state.t * Q1[k])
    // Density of the pushed-forward quantile: du / dq at the midpoints.
    const dx: number[] = []
    const dy: number[] = []
    for (let k = 0; k < q.length - 1; k++) {
      const dq = q[k + 1] - q[k]
      if (dq <= 1e-9) continue
      dx.push((q[k] + q[k + 1]) / 2)
      dy.push(Math.min((US[k + 1] - US[k]) / dq, 0.7))
    }
    const mixture = XS.map((_, i) => (1 - state.t) * P0[i] + state.t * P1[i])
    const mean = q.reduce((s, v) => s + v, 0) / q.length
    const sdDisp = Math.sqrt(q.reduce((s, v) => s + (v - mean) ** 2, 0) / q.length)
    const mm = (1 - state.t) * M0.m + state.t * M1.m
    const sdMix = Math.sqrt((1 - state.t) * M0.v + state.t * M1.v + state.t * (1 - state.t) * (M0.m - M1.m) ** 2)
    const displaced = { x: [XS[0], ...dx, XS[XS.length - 1]], y: [0, ...dy, 0] }
    return { displaced, mixture, mean: mm, sdDisp, sdMix }
  }, [state.t])

  const twoD = useMemo(() => {
    const { src, tgt, col } = CLOUDS
    const moved = src.map((p, i): Pt => {
      const q = tgt[col[i]]
      return [(1 - state.t) * p[0] + state.t * q[0], (1 - state.t) * p[1] + state.t * q[1]]
    })
    // The mixture keeps each cloud intact and changes how much of each is present.
    const k0 = Math.round((1 - state.t) * NPTS)
    const mix = [...src.slice(0, k0), ...tgt.slice(0, NPTS - k0)]
    return { moved, mix }
  }, [state.t])

  const buildDensities = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'μ₀', x: XS, y: P0, colour: tokens.muted, dash: 'dashed', width: 1 },
            { name: 'μ₁', x: XS, y: P1, colour: tokens.muted, dash: 'dashed', width: 1 },
            { name: 'displacement interpolation', ...oneD.displaced, colour: tokens.tab0, area: 0.25 },
            { name: 'mixture (1 − t)μ₀ + tμ₁', x: XS, y: oneD.mixture, colour: tokens.tab1 },
          ]),
        ],
        { figure: fig, x: { label: 'x', limits: [-6, 6] }, y: { label: 'density', limits: [0, 0.7] } },
      ),
    [oneD, tokens],
  )

  const buildClouds = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([
            {
              name: 'displacement interpolation',
              x: twoD.moved.map((p) => p[0]),
              y: twoD.moved.map((p) => p[1]),
              colour: tokens.tab0,
            },
            { name: 'mixture sample', x: twoD.mix.map((p) => p[0]), y: twoD.mix.map((p) => p[1]), colour: tokens.tab1 },
          ]),
        ],
        { figure: fig, aspect: 'equal', x: { label: 'x₁', limits: RANGE }, y: { label: 'x₂', limits: RANGE } },
      ),
    [twoD, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Displacement interpolation against mixing"
      playback={playback}
      caption="Play to run $t$ from 0 to 1. The displacement interpolant moves every piece of mass along the optimal plan at constant speed: the two bumps of $\mu_0$ slide together and merge into $\mu_1$, and in the two-dimensional view the blob travels and spreads into the ring. The mixture never has mass in between: it fades $\mu_0$ out and $\mu_1$ in, and its spread at $t = 0.5$ is far larger than either end."
      controls={
        <>
          <Choice label="view" value={state.view} options={VIEWS} onChange={(view) => set({ view })} />
          <div className="w-full">
            <Player controller={playback} stamp={(f) => `$t$ = ${formatNumber(f / (FRAMES - 1))}`} />
          </div>
        </>
      }
      readouts={
        state.view === 'densities'
          ? [
              { label: 'mean (both)', value: formatNumber(oneD.mean) },
              { label: 'sd, displacement', value: formatNumber(oneD.sdDisp) },
              { label: 'sd, mixture', value: formatNumber(oneD.sdMix) },
            ]
          : [{ label: 'points moved along the exact matching', value: NPTS }]
      }
    >
      {state.view === 'densities' ? (
        <ResponsiveChart aspect={2.2} narrowAspect={1.3} build={buildDensities} />
      ) : (
        <div className="mx-auto w-full max-w-lg">
          <ResponsiveChart square build={buildClouds} />
        </div>
      )}
    </FigureFrame>
  )
}
