import { useCallback, useMemo } from 'react'
import { cartesian, histogram } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  useHeldRange,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { pdist } from 'omai-engine/numerics/geometry'
import { randomProjectionMatrix } from 'omai-engine/numerics/linalg'
import { Generator, keyFromPath } from 'omai-engine/random'
import { div, item, matmul, type Tensor, tensor, toArray, toFlat, transpose } from 'omai-engine/tensor'
import { jlEpsilon } from './jl'

const N = 60
const D = 1000
const BINS = 40
const RANGE: [number, number] = [0, 2]

const MATRICES = [
  { value: 'gauss', label: 'Gaussian' },
  { value: 'sign', label: 'random signs' },
  { value: 'achlioptas', label: 'Achlioptas (2/3 zeros)' },
  { value: 'very-sparse', label: 'very sparse ($s = \\sqrt{D}$)' },
] as const
type MatrixKind = (typeof MATRICES)[number]['value']

const DATA = [
  { value: 'dense', label: 'dense points' },
  { value: 'sparse', label: 'sparse points (5 non-zeros)' },
] as const
type DataKind = (typeof DATA)[number]['value']

/** Fourth moment of one matrix entry, scaled to unit variance: it sets the extra variance on sparse vectors. */
const KURTOSIS: Record<MatrixKind, number> = { gauss: 3, sign: 1, achlioptas: 3, 'very-sparse': Math.sqrt(D) }

/** The engine's projection options per kind: Gaussian entries, or ±1/√(sk) with probability 1/s each and 0 otherwise. */
const OPTIONS: Record<MatrixKind, { kind?: 'sparse'; density?: number }> = {
  gauss: {},
  sign: { kind: 'sparse', density: 1 },
  achlioptas: { kind: 'sparse', density: 1 / 3 },
  'very-sparse': { kind: 'sparse', density: 1 / Math.sqrt(D) },
}

/** N points in D dimensions: dense Gaussian, or five Gaussian coordinates at random places. */
function points(kind: DataKind): Tensor {
  const r = new Generator(11)
  if (kind === 'dense') return r.normal([N, D])
  return tensor(
    Array.from({ length: N }, () => {
      const x = new Array<number>(D).fill(0)
      for (let m = 0; m < 5; m++) x[Math.floor(item(r.uniform([])) * D)] = item(r.normal([]))
      return x
    }),
  )
}

/** Σu⁴ / ‖u‖⁴ for the difference u of every pair (condensed order): how concentrated each difference is. */
function peakedness(x: Tensor): number[] {
  const rows = toArray(x) as number[][]
  const out: number[] = []
  for (let i = 0; i < N; i++)
    for (let j = i + 1; j < N; j++) {
      let sq = 0
      let fourth = 0
      for (let m = 0; m < D; m++) {
        const u = rows[i][m] - rows[j][m]
        sq += u * u
        fourth += u ** 4
      }
      out.push(fourth / (sq * sq))
    }
  return out
}

export function DistortionHistogram() {
  const { values: state, set } = useParams({ k: 100, kind: 'gauss' as MatrixKind, dataKind: 'dense' as DataKind })
  const tk = useTokens()
  const data = useMemo(() => {
    const x = points(state.dataKind)
    return { x, before: pdist(x, 'sqeuclidean'), peaked: peakedness(x) }
  }, [state.dataKind])
  const result = useMemo(() => {
    const R = randomProjectionMatrix(keyFromPath(0, 'distortion-histogram', 5), state.k, D, OPTIONS[state.kind])
    const ratios = toFlat(div(pdist(matmul(data.x, transpose(R)), 'sqeuclidean'), data.before))
    const n = ratios.length
    const mean = ratios.reduce((a, b) => a + b, 0) / n
    const sd = Math.sqrt(ratios.reduce((s, v) => s + (v - mean) ** 2, 0) / n)
    const worst = Math.max(...ratios.map((v) => Math.abs(v - 1)))
    // Var(‖Ru‖²/‖u‖²) = (2 + (κ − 3) Σu⁴/‖u‖⁴) / k for entries with fourth moment κ.
    const predicted = data.peaked.reduce((s, f) => s + (2 + (KURTOSIS[state.kind] - 3) * f) / state.k, 0) / n
    // Ratios beyond the range count in the end bins.
    const width = (RANGE[1] - RANGE[0]) / BINS
    const clamped = ratios.map((v) => Math.min(RANGE[1] - width / 2, Math.max(RANGE[0], v)))
    return { clamped, weight: 1 / (n * width), sd, predicted: Math.sqrt(predicted), worst }
  }, [data, state.kind, state.k])
  const epsilon = jlEpsilon(N, state.k)

  const layer = useMemo(
    () =>
      histogram(result.clamped, {
        bins: BINS,
        range: RANGE,
        weights: result.clamped.map(() => result.weight),
        name: 'pairs',
        colour: tk.tab0,
        opacity: 1,
      }),
    [result, tk],
  )
  const top = useHeldRange([0, Math.max(1e-9, ...(layer.extent.y ?? [0, 1]))])
  const build = useCallback(
    (fig: Figure) =>
      cartesian([layer], {
        figure: fig,
        x: { label: '$\\lVert R(x - x^{\\prime}) \\rVert^2 / \\lVert x - x^{\\prime} \\rVert^2$', limits: RANGE },
        y: { label: 'density', limits: [0, top[1] * 1.05] },
      }),
    [layer, top],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="How much a random projection distorts squared distances"
      controls={
        <>
          <NumberField
            label="$k$ (target dimension)"
            value={state.k}
            onChange={(k) => set({ k })}
            min={5}
            max={400}
            step={5}
            integer
          />
          <Select label="matrix" value={state.kind} options={MATRICES} onChange={(kind) => set({ kind })} />
          <Select label="data" value={state.dataKind} options={DATA} onChange={(dataKind) => set({ dataKind })} />
        </>
      }
      caption="60 points in 1000 dimensions are projected to $k$ dimensions. The histogram shows, for all 1770 pairs, the squared distance after projection divided by the squared distance before. The spread shrinks as $1/\sqrt{k}$ for every matrix on dense points. On sparse points, very sparse matrices often miss the few coordinates where two points differ, and the spread grows, while random signs give a smaller spread than Gaussian entries."
      readouts={[
        { label: 'spread of ratios (sd)', value: formatNumber(result.sd) },
        { label: 'predicted sd', value: formatNumber(result.predicted) },
        { label: 'worst pair |ratio − 1|', value: formatNumber(result.worst) },
        {
          label: 'JL guarantee $\\varepsilon$ at this $k$',
          value: Number.isFinite(epsilon) ? formatNumber(epsilon) : 'none (k < 99)',
        },
      ]}
    >
      <ResponsiveChart aspect={720 / 300} narrowAspect={1.3} build={build} />
    </FigureFrame>
  )
}
