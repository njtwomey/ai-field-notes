import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  Toggle,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { dist2, kmeans1d, nearest1d, type P } from './geometry'
import { orthogonalProcrustes } from 'omai-engine/numerics/geometry'
import { eigh } from 'omai-engine/numerics/linalg'
import { Generator } from 'omai-engine/random'
import { div, matmul, toArray, transpose } from 'omai-engine/tensor'

const N = 400
const RANGE: [number, number] = [-5, 5]

const rotate = ([x, y]: P, phi: number): P => [
  x * Math.cos(phi) - y * Math.sin(phi),
  x * Math.sin(phi) + y * Math.cos(phi),
]

/** Four elongated clusters strung along a line at 35 degrees. */
function makeData(): P[] {
  const g = new Generator(11)
  const a = (35 * Math.PI) / 180
  const u: P = [Math.cos(a), Math.sin(a)]
  const v: P = [-u[1], u[0]]
  const offsets = [-2.7, -0.9, 0.9, 2.7]
  const cluster = g.uniform([N]).data
  const along = g.normal([N], 0, 0.3).data
  const across = g.normal([N], 0, 0.8).data
  return Array.from({ length: N }, (_, i): P => {
    const t = offsets[Math.floor(cluster[i] * 4)] + along[i]
    const s = across[i]
    return [t * u[0] + s * v[0], t * u[1] + s * v[1]]
  })
}

/**
 * Product quantisation with two one-dimensional sub-quantisers, after rotating the data by -phi. Returns the two
 * codebooks, each point's codes and its reconstruction in the original coordinates.
 */
function pq(data: P[], k: number, phi: number) {
  const z = data.map((p) => rotate(p, -phi))
  const books = [0, 1].map((m) =>
    kmeans1d(
      z.map((p) => p[m]),
      k,
    ),
  )
  const codes = z.map((p) => [nearest1d(books[0], p[0]), nearest1d(books[1], p[1])])
  const zhat = codes.map(([i, j]): P => [books[0][i], books[1][j]])
  return { books, codes, zhat, recon: zhat.map((p) => rotate(p, phi)) }
}

/** OPQ in the plane: start from the principal axes, then alternate PQ codebooks and the best rotation. */
function learnRotation(data: P[], k: number): number {
  // The second-moment matrix XᵀX / n of the (nearly centred) data; omai's eigh is ascending with eigenvectors as
  // columns, so the principal axis is the second column.
  const V = toArray(eigh(div(matmul(transpose(data), data), data.length)).eigenvectors) as number[][]
  let phi = Math.atan2(V[1][1], V[0][1])
  for (let it = 0; it < 15; it++) {
    const { zhat } = pq(data, k, phi)
    // Orthogonal Procrustes: the R minimising ‖ẑ R − X‖ is R(φ)ᵀ for the rotation taking the codewords closest to the data.
    const R = toArray(orthogonalProcrustes(zhat, data).rotation) as number[][]
    phi = Math.atan2(R[0][1], R[0][0])
  }
  return phi
}

/** Product quantisation in the plane, with an optional learned rotation (OPQ), and asymmetric distances to a query. */
export function PqPlane({ rotateByDefault = false }: { rotateByDefault?: boolean }) {
  const t = useTokens()
  const { values, set } = useParams({ kParam: 4, learn: rotateByDefault as boolean })
  const k = values.kParam
  const [query, setQuery] = useState<P>([1.2, -1.6])
  const data = useMemo(() => makeData(), [])

  const model = useMemo(() => {
    const phi = values.learn ? learnRotation(data, k) : 0
    const q = pq(data, k, phi)
    const mse = q.recon.reduce((s, r, i) => s + dist2(r, data[i]), 0) / N
    const baseline = values.learn ? pq(data, k, 0) : q
    const mse0 = baseline.recon.reduce((s, r, i) => s + dist2(r, data[i]), 0) / N
    const grid = q.books[0].flatMap((a) => q.books[1].map((b) => rotate([a, b], phi)))
    const used = new Set(q.codes.map(([i, j]) => i * k + j)).size
    return { phi, ...q, mse, mse0, grid, used }
  }, [data, k, values.learn])

  // Asymmetric distance: the exact query against each point's reconstruction.
  const adc = model.recon.map((r) => dist2(r, query))
  const exact = data.map((p) => dist2(p, query))
  const argmin = (v: number[]) => v.reduce((b, x, i) => (x < v[b] ? i : b), 0)
  const trueNn = argmin(exact)
  const adcNn = argmin(adc)
  const truthRank = adc.filter((d) => d < adc[trueNn]).length + 1
  const bits = 2 * Math.log2(k)

  const build = useCallback(
    (fig: Figure) => {
      // A thin segment from each point to its reconstruction, as one curve broken by NaN.
      const sx = data.flatMap((p, i) => [p[0], model.recon[i][0], NaN])
      const sy = data.flatMap((p, i) => [p[1], model.recon[i][1], NaN])
      return cartesian(
        [
          lines([{ name: 'point to reconstruction', x: sx, y: sy, colour: t.muted, width: 1, opacity: 0.7 }]),
          points([
            { name: 'data', x: data.map((p) => p[0]), y: data.map((p) => p[1]), colour: t.tab0, size: 5 },
            {
              name: `codewords ($${k} \\times ${k}$)`,
              x: model.grid.map((p) => p[0]),
              y: model.grid.map((p) => p[1]),
              colour: t.fg,
              symbol: 'diamond',
              size: 12,
            },
            { name: 'true nearest', x: [data[trueNn][0]], y: [data[trueNn][1]], colour: t.tab1, size: 10 },
            { name: 'nearest by ADC', x: [data[adcNn][0]], y: [data[adcNn][1]], colour: t.tab2, size: 10 },
          ]),
        ],
        { figure: fig, aspect: 'equal', x: { label: '$x_1$', limits: RANGE }, y: { label: '$x_2$', limits: RANGE } },
      )
    },
    [data, model, k, trueNn, adcNn, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title={values.learn ? 'Optimised product quantisation in the plane' : 'Product quantisation in the plane'}
      caption={`Each 2-D point is split into two 1-D sub-vectors, and each sub-vector is replaced by the nearest of $k$ values learnt by $k$-means on that coordinate. The $k \\times k$ ink codewords (diamonds) form a grid; thin lines join each point to its reconstruction. The clusters lie along a diagonal, so an axis-aligned grid wastes most codewords on empty space. Switch on the learned rotation to align the grid with the data (OPQ). Drag the query (amber handle): the asymmetric distance compares the exact query with each reconstruction, and its nearest point (green) can differ from the true nearest (orange).`}
      controls={
        <>
          <NumberField
            label="codewords per sub-quantiser $k$"
            value={k}
            onChange={(v) => set({ kParam: v })}
            min={2}
            max={8}
            step={1}
            integer
          />
          <Toggle label="learned rotation (OPQ)" value={values.learn} onChange={(v) => set({ learn: v })} />
        </>
      }
      readouts={[
        { label: 'code size', value: `${formatNumber(bits)} bits` },
        { label: 'mean squared error', value: formatNumber(model.mse) },
        ...(values.learn
          ? [
              { label: 'without rotation', value: formatNumber(model.mse0) },
              { label: 'rotation', value: `${formatNumber((model.phi * 180) / Math.PI)}°` },
            ]
          : []),
        { label: 'codewords used', value: `${model.used} of ${k * k}` },
        { label: 'ADC rank of true nearest', value: String(truthRank) },
      ]}
    >
      <div className="mx-auto w-full max-w-lg">
        <ResponsiveChart
          square
          build={build}
          overlay={
            <DraggablePoints
              points={[query]}
              colour={t.tab3}
              labels={['query']}
              onChange={(moved) => {
                const q = moved[0]
                if (q) setQuery([q[0], q[1]])
              }}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
