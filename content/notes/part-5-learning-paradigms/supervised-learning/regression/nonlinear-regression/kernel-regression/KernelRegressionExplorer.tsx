import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  Toggle,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Generator, keyFromPath } from 'omai-engine/random'
import { localLinear, nadarayaWatson, type SmoothingKernel, smootherWeights } from 'omai-engine/stats/smoothing'
import { item, linspace, toFlat } from 'omai-engine/tensor'
import { stems } from '../_shared/linear-smoothers'

const GRID = Array.from(toFlat(linspace(0, 1, 201)))
const NOISE = 0.3
const truth = (x: number) => Math.sin(2 * Math.PI * x)
const KERNELS: { value: SmoothingKernel; label: string }[] = [
  { value: 'gaussian', label: 'Gaussian' },
  { value: 'epanechnikov', label: 'Epanechnikov' },
  { value: 'tricube', label: 'tricube' },
  { value: 'uniform', label: 'uniform (boxcar)' },
]

/** Mean squared distance to the true curve over the grid, skipping points where a compact kernel saw no data. */
function integratedError(fit: number[]): number {
  let s = 0
  let m = 0
  fit.forEach((v, i) => {
    if (Number.isFinite(v)) {
      s += (v - truth(GRID[i])) ** 2
      m += 1
    }
  })
  return m > 0 ? s / m : NaN
}

export function KernelRegressionExplorer() {
  const t = useTokens()
  const { values: p, set } = useParams({
    bandwidth: 0.08,
    kernel: 'gaussian' as SmoothingKernel,
    x0: 1,
    n: 100,
    seed: 0,
    localLinear: true as boolean,
  })

  // A skewed design: x = u² for uniform u has density 1/(2√x), dense near 0 and sparse near 1.
  const data = useMemo(() => {
    const r = new Generator(keyFromPath(0, p.seed))
    const x = Array.from({ length: p.n }, () => item(r.uniform([])) ** 2).sort((a, b) => a - b)
    return { x, y: x.map((xi) => truth(xi) + NOISE * item(r.normal([]))) }
  }, [p.n, p.seed])

  const opts = useMemo(() => ({ bandwidth: p.bandwidth, kernel: p.kernel }), [p.bandwidth, p.kernel])
  const nw = useMemo(() => Array.from(toFlat(nadarayaWatson(data.x, data.y, GRID, opts))), [data, opts])
  const ll = useMemo(() => Array.from(toFlat(localLinear(data.x, data.y, GRID, opts))), [data, opts])

  // The weights lⱼ(x₀) of each estimator at the target (omai's smootherWeights: the estimators applied to unit responses).
  const weights = useMemo(() => {
    const n = data.x.length
    // A weight that comes back NaN (a compact kernel with no point in its window) is 0.
    const row = (w: Parameters<typeof toFlat>[0]) => Array.from(toFlat(w), (v) => (Number.isFinite(v) ? v : 0))
    const nwW = row(smootherWeights((e) => nadarayaWatson(data.x, e, [p.x0], opts), n))
    const llW = row(smootherWeights((e) => localLinear(data.x, e, [p.x0], opts), n))
    const dot = (w: number[], v: number[]) => w.reduce((s, wi, i) => s + wi * v[i], 0)
    const offset = data.x.map((xi) => xi - p.x0)
    // A compact kernel narrower than the gap around x₀ sees no data: the estimate is undefined there.
    const seen = nwW.some((w) => w !== 0)
    return {
      nw: nwW,
      ll: llW,
      nwAt: seen ? dot(nwW, data.y) : NaN,
      llAt: seen ? dot(llW, data.y) : NaN,
      nwOffset: seen ? dot(nwW, offset) : NaN,
      nwEffective: seen ? 1 / nwW.reduce((s, w) => s + w * w, 0) : NaN,
    }
  }, [data, opts, p.x0])

  const errors = useMemo(() => ({ nw: integratedError(nw), ll: integratedError(ll) }), [nw, ll])
  const setX0 = (v: number) => set({ x0: Math.round(Math.min(1, Math.max(0, v)) * 200) / 200 })

  const buildFit = useCallback(
    (fig: Figure) => {
      const marks = (p.localLinear ? [weights.nwAt, weights.llAt] : [weights.nwAt]).filter(Number.isFinite)
      return cartesian(
        [
          points([{ name: 'data', x: data.x, y: data.y, colour: t.tab0, size: 5, opacity: 0.7 }]),
          lines([
            { name: 'true curve', x: GRID, y: GRID.map(truth), colour: t.muted, dash: 'dashed', width: 1 },
            { name: 'Nadaraya–Watson', x: GRID, y: nw, colour: t.tab1 },
            ...(p.localLinear ? [{ name: 'local linear', x: GRID, y: ll, colour: t.tab2 }] : []),
          ]),
          ...(marks.length
            ? [
                points([
                  {
                    name: 'estimates at $x_0$',
                    x: marks.map(() => p.x0),
                    y: marks,
                    colour: t.fg,
                    symbol: 'diamond',
                    size: 10,
                  },
                ]),
              ]
            : []),
        ],
        { figure: fig, x: { label: '$x$', limits: [0, 1] }, y: { label: '$y$', limits: [-2, 2] } },
      )
    },
    [data, nw, ll, weights, p.localLinear, p.x0, t],
  )

  const buildWeights = useCallback(
    (fig: Figure) => {
      const s = stems(data.x, weights.nw)
      return cartesian(
        [
          lines([{ name: 'Nadaraya–Watson weights', x: s.x, y: s.y, colour: t.tab1, width: 1.5 }]),
          ...(p.localLinear
            ? [points([{ name: 'local linear weights', x: data.x, y: weights.ll, colour: t.tab2, size: 5 }])]
            : []),
        ],
        { figure: fig, x: { label: '$x_j$', limits: [0, 1] }, y: { label: 'weight $l_j(x_0)$' } },
      )
    },
    [data, weights, p.localLinear, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Kernel regression on a skewed design"
      caption="Noisy draws (blue) of $\sin(2\pi x)$ (dashed grey) at inputs $x = u^2$ for uniform $u$, so the data crowd towards 0 and thin out towards 1. Drag the vertical line to move the target $x_0$; the ink diamonds are the two estimates there. The lower panel shows the weight each response gets in the estimate at $x_0$. Nadaraya–Watson weights (orange) are a normalised kernel and never negative; near $x = 1$ they all lie to the left of $x_0$, so the estimate is pulled towards the values there. Local linear weights (green) turn negative on the far side and cancel that pull. Widen the bandwidth to see the boundary bias of Nadaraya–Watson grow."
      controls={
        <>
          <NumberField
            label="bandwidth $h$"
            value={p.bandwidth}
            onChange={(v) => set({ bandwidth: v })}
            min={0.005}
            max={0.5}
            step={0.005}
            ladder={[0.02, 0.05, 0.1, 0.2]}
          />
          <Select label="kernel" value={p.kernel} options={KERNELS} onChange={(v) => set({ kernel: v })} />
          <NumberField label="$x_0$" value={p.x0} onChange={(v) => set({ x0: v })} min={0} max={1} step={0.005} />
          <NumberField
            label="points $n$"
            integer
            value={p.n}
            onChange={(v) => set({ n: v })}
            min={20}
            max={400}
            ladder={[50, 100, 200]}
          />
          <NumberField label="seed" integer value={p.seed} onChange={(v) => set({ seed: v })} min={0} />
          <Toggle label="local linear" value={p.localLinear} onChange={(v) => set({ localLinear: v })} />
        </>
      }
      readouts={[
        // sin(2π) is −2.4e-16 in floating point: round-off below 1e-9 shows as 0.
        { label: 'f(x₀)', value: formatNumber(Math.abs(truth(p.x0)) < 1e-9 ? 0 : truth(p.x0)) },
        { label: 'Nadaraya–Watson at x₀', value: formatNumber(weights.nwAt) },
        { label: 'local linear at x₀', value: formatNumber(weights.llAt) },
        { label: 'Σ lⱼ (xⱼ − x₀), Nadaraya–Watson', value: formatNumber(weights.nwOffset) },
        { label: 'effective points 1/Σ lⱼ²', value: formatNumber(weights.nwEffective) },
        { label: 'mean squared error, Nadaraya–Watson', value: formatNumber(errors.nw) },
        { label: 'mean squared error, local linear', value: formatNumber(errors.ll) },
      ]}
    >
      <div className="flex flex-col gap-2">
        <ResponsiveChart
          aspect={720 / 280}
          narrowAspect={1.3}
          build={buildFit}
          overlay={
            <DraggableLine
              colour={t.tab3}
              axis="x"
              value={p.x0}
              onChange={setX0}
              min={0}
              max={1}
              step={0.005}
              label="x₀"
            />
          }
        />
        <ResponsiveChart aspect={720 / 180} narrowAspect={2} build={buildWeights} />
      </div>
    </FigureFrame>
  )
}
