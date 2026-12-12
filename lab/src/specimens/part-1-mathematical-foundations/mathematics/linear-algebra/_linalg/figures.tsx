import { gram as kernelGram, rbfKernel } from 'omai-engine/kernels'
import { choleskyJitter, cond, eigh, lu, matrixRank, qr, svd } from 'omai-engine/numerics/linalg'
import {
  add,
  arange,
  cos,
  diag,
  exp,
  item,
  linspace,
  matmul,
  mul,
  norm,
  reshape,
  sin,
  slice,
  square,
  tensor,
  toArray,
  toFlat,
  transpose,
  type Tensor,
} from 'omai-engine/tensor'
import { useCallback, useMemo } from 'react'
import { cartesian, heatmap, lines, matrix, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { live, tex } from 'omai-render/maths'
import {
  DraggableLine,
  Equation,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatValue } from '@lab/views/format'

/** The rows of a 2-D tensor as numbers. */
const rows2 = (t: Tensor): number[][] => toArray(t) as number[][]

/** A squared-exponential Gram matrix on n evenly spaced points in [0, 1], lengthscale ℓ. */
function gram(n: number, lengthscale: number): Tensor {
  return kernelGram(rbfKernel({ lengthScale: lengthscale }), reshape(linspace(0, 1, n), [n, 1])) as Tensor
}

/** A positive number as TeX m × 10^e, with three significant digits. */
const powerTex = (v: number) => {
  const [m, e] = v.toExponential(2).split('e')
  return `${m} \\times 10^{${Number(e)}}`
}

/** One named matrix as labelled cells (row 0 at the top) on a diverging ramp centred on 0; values written when small. */
function MatrixView({ name, z }: { name: string; z: number[][] }) {
  const m = z.length
  const n = z[0]?.length ?? 0
  const limit = Math.max(1e-12, ...z.flat().map(Math.abs))
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          matrix(z, {
            ramp: 'rdbu',
            centre: 0,
            range: [-limit, limit],
            annotate: m * n <= 36,
            format: (v) => (Math.abs(v) < 5e-13 ? '0' : v.toPrecision(3).replace(/\.?0+$/, '')),
            colourBar: false,
          }),
        ],
        { figure: fig, title: `${name}  [${m} × ${n}]`, legend: false },
      ),
    [z, m, n, limit, name],
  )
  return <ResponsiveChart aspect={Math.min(2.2, Math.max(0.55, (n + 1.5) / (m + 2)))} build={build} />
}

/** A row of matrices side by side, wrapping on narrow screens. */
function Matrices({ items }: { items: { name: string; z: number[][] }[] }) {
  return (
    <div className="grid w-full grid-cols-1 gap-2 sm:grid-cols-2 lg:grid-cols-[repeat(auto-fit,minmax(10rem,1fr))]">
      {items.map((it) => (
        <div key={it.name} className="min-w-0">
          <MatrixView name={it.name} z={it.z} />
        </div>
      ))}
    </div>
  )
}

/** Cholesky of a kernel matrix: long lengthscales make it numerically singular, and the jitter needed is reported. */
export function CholeskyJitterSpecimen() {
  const { values, set } = useParams({ lengthscale: 1.2 })
  const lengthscale = values.lengthscale
  const n = 12
  const K = useMemo(() => gram(n, lengthscale), [lengthscale])
  const result = useMemo(() => {
    try {
      const r = choleskyJitter(K)
      return { L: r.l as Tensor, jitter: r.jitter, failed: false }
    } catch {
      return { L: null, jitter: NaN, failed: true }
    }
  }, [K])
  const kappa = useMemo(() => item(cond(K)), [K])
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="K + jitter·I = L Lᵀ"
      purpose="A long lengthscale makes a kernel matrix numerically singular; choleskyJitter then adds the smallest diagonal jitter on its ladder that lets it factor, and reports it."
      controls={
        <div className="flex w-full flex-col gap-3">
          <Equation>
            {tex`K + ${live(result.jitter, { digits: 3, strong: true })}\, I = L L^\top, \qquad \kappa(K) \approx ${powerTex(kappa)}`}
          </Equation>
          <NumberField
            label="lengthscale ℓ"
            value={lengthscale}
            onChange={(v) => set({ lengthscale: v })}
            min={0.02}
            max={1.5}
            step={0.01}
          />
        </div>
      }
      readouts={[
        { label: 'jitter', value: formatValue(result.jitter) },
        { label: 'failed', value: String(result.failed) },
      ]}
      caption="A squared-exponential Gram matrix on 12 evenly spaced points in [0, 1], factored by omai-engine's choleskyJitter, which tries jitter 0, then 10⁻¹⁰, 10⁻⁹, … times the mean diagonal up to 10⁻⁴. A short ℓ leaves K close to the identity and it factors with jitter 0; K still factors with jitter 0 at ℓ = 0.5, where its condition number is about 3 × 10¹⁵, and from about ℓ = 1 it needs jitter 10⁻¹⁰. The rows of L below the first few are nearly zero: K has low numerical rank."
    >
      <Matrices
        items={[
          { name: 'K', z: rows2(K) },
          ...(result.L === null
            ? []
            : [
                { name: 'L', z: rows2(result.L) },
                { name: 'Lᵀ', z: rows2(transpose(result.L) as Tensor) },
              ]),
        ]}
      />
    </FigureFrame>
  )
}

/** LU with partial pivoting of a matrix that becomes singular as ε → 0. */
export function LuSpecimen() {
  const { values, set } = useParams({ epsilon: 0.5 })
  const epsilon = values.epsilon
  const A = useMemo(
    () =>
      tensor([
        [1, 2, 3],
        [4, 5, 6],
        [7, 8, 9 + epsilon],
      ]),
    [epsilon],
  )
  const f = useMemo(() => lu(A), [A])
  const U = rows2(f.u as Tensor)
  const u33 = U[2]?.[2] ?? NaN
  const rank = useMemo(() => matrixRank(A), [A])
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A = P L U"
      purpose="Partial pivoting swaps rows so each pivot is the largest available; at ε = 0 the last pivot is zero up to rounding, and A has rank 2."
      controls={
        <div className="flex w-full flex-col gap-3">
          <Equation>{tex`A = P L U, \qquad U_{33} = ${live(u33, { digits: 4, strong: true })}`}</Equation>
          <NumberField
            label="ε (A₃₃ = 9 + ε)"
            value={epsilon}
            onChange={(v) => set({ epsilon: v })}
            min={0}
            max={2}
            step={0.01}
          />
        </div>
      }
      readouts={[
        { label: 'rank (matrixRank)', value: String(rank) },
        { label: 'singular', value: String(rank < 3) },
      ]}
      caption="omai-engine's lu returns P, L and U with A = P L U (scipy's convention). The rows of [[1, 2, 3], [4, 5, 6], [7, 8, 9]] are linearly dependent, so A is singular at ε = 0. U₃₃ is proportional to ε: slide ε to 0 and U₃₃ drops to rounding noise (about 10⁻¹⁶) rather than exactly 0, which is why singularity is read from the rank."
    >
      <Matrices
        items={[
          { name: 'A', z: rows2(A) },
          { name: 'P', z: rows2(f.p as Tensor) },
          { name: 'L', z: rows2(f.l as Tensor) },
          { name: 'U', z: U },
        ]}
      />
    </FigureFrame>
  )
}

/** Symmetric eigendecomposition: eigenvalues descending, eigenvectors as columns. */
export function EighSpecimen() {
  const t = useTokens()
  const { values, set } = useParams({ lengthscale: 0.2 })
  const lengthscale = values.lengthscale
  const K = useMemo(() => gram(24, lengthscale), [lengthscale])
  const r = useMemo(() => {
    const e = eigh(K)
    // eigh returns the eigenvalues in ascending order; reverse them (and the eigenvector columns) to read largest first.
    const ascending = toFlat(e.eigenvalues as Tensor)
    const vectors = rows2(e.eigenvectors as Tensor)
    const order = ascending.map((_, i) => ascending.length - 1 - i)
    const index = order.map((_, i) => i)
    return {
      index,
      logValues: order.map((j) => Math.log10(Math.max(ascending[j] ?? 0, 1e-18))),
      leading: order.slice(0, 4).map((j) => vectors.map((row) => row[j] ?? 0)),
    }
  }, [K])
  const colours = [t.tab0, t.tab1, t.tab2, t.tab3]
  const buildSpectrum = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'log₁₀ eigenvalue', x: r.index, y: r.logValues, colour: t.tab0 }]),
          points([{ name: 'eigenvalues', x: r.index, y: r.logValues, colour: t.tab0 }]),
        ],
        {
          figure: fig,
          x: { label: 'index (largest first)', limits: [-0.5, 23.5] },
          y: { label: 'log₁₀ eigenvalue', limits: [-18, 2] },
          legend: false,
        },
      ),
    [r, t],
  )
  const buildVectors = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(
            r.leading.map((v, k) => ({
              name: `eigenvector ${k + 1}`,
              x: r.index,
              y: v,
              colour: colours[k] ?? t.fg,
            })),
          ),
        ],
        { figure: fig, x: { label: 'point i (x = i/23)' }, y: { label: 'component' } },
      ),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [r, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Spectrum and leading eigenvectors of K"
      purpose="A smooth kernel's eigenvalues fall off geometrically, faster for a longer lengthscale; its leading eigenvectors are smooth, each with one more sign change than the last."
      controls={
        <NumberField
          label="lengthscale ℓ"
          value={lengthscale}
          onChange={(v) => set({ lengthscale: v })}
          min={0.03}
          max={0.6}
          step={0.01}
        />
      }
      caption="omai-engine's eigh of a 24 × 24 squared-exponential Gram matrix. Eigenvalues below about 10⁻¹⁶ of the largest are rounding noise (floored at 10⁻¹⁸ here). Raise ℓ and fewer eigenvalues stand above the noise. Below, the four leading eigenvectors over the 24 points; each eigenvector's sign is arbitrary."
    >
      <div className="flex w-full flex-col gap-2">
        <ResponsiveChart aspect={720 / 240} narrowAspect={1.5} build={buildSpectrum} />
        <ResponsiveChart aspect={720 / 240} narrowAspect={1.5} build={buildVectors} />
      </div>
    </FigureFrame>
  )
}

const SVD_ROWS = 24
const SVD_COLS = 32

/** A field drawn as cells on a diverging ramp with a fixed symmetric range. */
function Field({ z, title, limit }: { z: number[][]; title: string; limit: number }) {
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          heatmap([...z].reverse(), {
            x: [0, SVD_COLS - 1],
            y: [0, SVD_ROWS - 1],
            smooth: 'cells',
            ramp: 'rdbu',
            centre: 0,
            range: [-limit, limit],
            colourBar: false,
          }),
        ],
        {
          figure: fig,
          title,
          aspect: 'equal',
          x: { label: 'column', limits: [-0.5, SVD_COLS - 0.5] },
          y: { label: 'row', limits: [-0.5, SVD_ROWS - 0.5], format: (v: number) => String(SVD_ROWS - 1 - v) },
        },
      ),
    [z, title, limit],
  )
  return <ResponsiveChart aspect={SVD_COLS / SVD_ROWS} build={build} />
}

/** Truncated SVD of a small pattern: the rank-k reconstruction and the singular values. */
export function SvdSpecimen() {
  const t = useTokens()
  const image = useMemo(() => {
    const y = reshape(linspace(-1, 1, SVD_ROWS), [SVD_ROWS, 1])
    const x = reshape(linspace(-1, 1, SVD_COLS), [1, SVD_COLS])
    const r = add(square(x), square(y))
    return add(mul(cos(mul(6, r)), exp(mul(-1.5, r))), mul(0.3, sin(mul(4, add(x, y))))) as Tensor
  }, [])
  const { u, s, vh } = useMemo(() => {
    const f = svd(image)
    return { u: f.u as Tensor, s: f.s as Tensor, vh: f.vh as Tensor }
  }, [image])
  const last = s.shape[0] ?? 1
  const { values, set } = useParams({ rank: 3 })
  const rank = Math.min(Math.max(1, Math.round(values.rank)), last)
  const approx = useMemo(() => {
    const Uk = slice(u, [0, 0], [SVD_ROWS, rank])
    const Vk = slice(vh, [0, 0], [rank, SVD_COLS])
    return matmul(matmul(Uk, diag(slice(s, [0], [rank]))), Vk) as Tensor
  }, [u, s, vh, rank])
  // Eckart–Young: the Frobenius error of the best rank-k approximation is the norm of the discarded singular values.
  const error = useMemo(() => (rank >= last ? 0 : item(norm(slice(s, [rank], [last])))), [s, rank, last])
  const sv = useMemo(() => {
    const y = toFlat(s)
    return { x: y.map((_, i) => i), y: y.map((v) => (v > 0 ? v : NaN)) }
  }, [s])
  const limit = useMemo(() => Math.max(...toFlat(image).map(Math.abs)), [image])
  const buildValues = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'σⱼ', x: sv.x, y: sv.y, colour: t.tab0 }]),
          points([{ name: 'singular values', x: sv.x, y: sv.y, colour: t.tab0 }]),
        ],
        {
          figure: fig,
          x: { label: 'j', limits: [-0.5, last - 0.5] },
          y: { label: 'σⱼ', scale: 'log' },
          legend: false,
        },
      ),
    [sv, last, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A pattern and its rank-k reconstruction"
      purpose="Keeping the k largest singular values gives the best rank-k approximation, and its error is exactly the size of the singular values dropped (Eckart–Young)."
      controls={
        <div className="flex w-full flex-col gap-3">
          <Equation>
            {tex`\lVert A - A_{${rank}} \rVert_F = \sqrt{\textstyle\sum_{j > ${rank}} \sigma_j^2} = ${live(error, { digits: 4, strong: true })}`}
          </Equation>
          <NumberField
            label="rank k"
            value={rank}
            onChange={(v) => set({ rank: v })}
            min={1}
            max={last}
            step={1}
            integer
          />
        </div>
      }
      caption="omai-engine's svd of a 24 × 32 pattern. Drag the line on the singular values (log scale) to choose k: the values left of it are kept, and the error in the equation is the root sum of squares of those right of it. The error falls fastest while k passes the few large values."
    >
      <div className="flex w-full flex-col gap-2">
        <div className="grid w-full grid-cols-1 gap-2 md:grid-cols-2">
          <div className="min-w-0">
            <Field z={rows2(image)} title="A" limit={limit} />
          </div>
          <div className="min-w-0">
            <Field z={rows2(approx)} title={`A_${rank}`} limit={limit} />
          </div>
        </div>
        <ResponsiveChart
          aspect={720 / 220}
          narrowAspect={1.6}
          build={buildValues}
          overlay={
            <DraggableLine
              axis="x"
              value={rank - 0.5}
              onChange={(v) => set({ rank: Math.min(Math.max(Math.round(v + 0.5), 1), last) })}
              min={0.5}
              max={last - 0.5}
              step={1}
              label="k"
            />
          }
        />
      </div>
    </FigureFrame>
  )
}

/** Householder QR of a tall matrix: orthonormal Q and upper-triangular R. */
export function QrSpecimen() {
  const A = useMemo(() => reshape(sin(mul(0.7, arange(8 * 4))), [8, 4]) as Tensor, [])
  const {
    Q,
    R,
    gram: QtQ,
  } = useMemo(() => {
    const f = qr(A)
    const q = f.q as Tensor
    return { Q: q, R: f.r as Tensor, gram: matmul(transpose(q), q) as Tensor }
  }, [A])
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A = Q R (reduced), QᵀQ = I"
      purpose="Householder reflections turn a tall matrix into an orthonormal Q times an upper-triangular R; QᵀQ is the identity to rounding."
      caption="omai-engine's qr of an 8 × 4 matrix A = sin(0.7 k) laid out row by row: Q is 8 × 4 with orthonormal columns, R is 4 × 4 upper triangular, and QᵀQ is the 4 × 4 identity to rounding."
    >
      <Matrices
        items={[
          { name: 'A', z: rows2(A) },
          { name: 'Q', z: rows2(Q) },
          { name: 'R', z: rows2(R) },
          { name: 'QᵀQ', z: rows2(QtQ) },
        ]}
      />
    </FigureFrame>
  )
}
