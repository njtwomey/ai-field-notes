import { useCallback, useMemo } from 'react'
import { cartesian, lines, points, referenceLines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  useHeldRange,
  useSettled,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import {
  discrepancyPrinciple,
  secondDifference,
  spectralData,
  tikhonov,
  tikhonovGeneral,
  tikhonovPath,
  type SpectralData,
} from 'omai-engine/numerics/inverse'
import { norm, toeplitz } from 'omai-engine/numerics/linalg'
import { Generator, keyFromPath } from 'omai-engine/random'
import { gaussianKernel1d } from 'omai-engine/signal/image'
import { abs, add, eye, item, matmul, mul, sub, tensor, toFlat, type Value } from 'omai-engine/tensor'
import { decadeRange } from '../../_shared/figureHooks'

const N = 64
const T = Array.from({ length: N }, (_, i) => (i + 0.5) / N)
const LOG_LAMBDAS = Array.from({ length: 41 }, (_, i) => -8 + i * 0.25)
const LAMBDAS = LOG_LAMBDAS.map((l) => 10 ** l)
const PENALTIES = [
  { value: '0', label: 'size, $L = I$' },
  { value: '1', label: 'slope, first differences' },
  { value: '2', label: 'curvature, second differences' },
] as const
type Order = (typeof PENALTIES)[number]['value']
const fmt = (v: number) => (Number.isFinite(v) ? formatNumber(Number(v.toPrecision(3))) : '—')

/** The signal to recover: a smooth bump plus a plateau, on [0, 1]. */
const truth = (t: number) => Math.exp(-((t - 0.3) ** 2) / 0.008) + (t > 0.6 && t < 0.85 ? 0.6 : 0)
const X_TRUE = T.map(truth)
const X_TRUE_T = tensor(X_TRUE)

/** ‖x − x_true‖ of one solution. */
const errorNorm = (x: Value) => item(norm(sub(x, X_TRUE_T)))
/** The first-difference (rows −1, 1) or second-difference (rows 1, −2, 1) matrix on n unknowns. */
const differenceMatrix = (n: number, order: 1 | 2) =>
  order === 1 ? sub(eye(n - 1, n, 1), eye(n - 1, n)) : secondDifference(n)
/**
 * The blur as a matrix: a kernel of k taps centred at c = ⌊k/2⌋, (Ax)ᵢ = Σₜ wₜ x_{i + c − t}, cut off at the ends; a
 * Toeplitz matrix with first column (w_c, w_{c+1}, …) and first row (w_c, w_{c−1}, …).
 */
function convolutionMatrix(kernel: Float64Array, n: number) {
  const c = Math.floor(kernel.length / 2)
  const column = Array.from({ length: n }, (_, i) => kernel[c + i] ?? 0)
  const row = Array.from({ length: n }, (_, j) => kernel[c - j] ?? 0)
  return toeplitz(column, row)
}
/**
 * Morozov's discrepancy principle for the size penalty at noise level σ: the λ whose residual is σ√n. Not attained
 * when even least squares leaves a larger residual, or when the zero solution already meets it. omai's parameter
 * multiplies ‖x‖ (Hansen's λ²‖x‖²), so the figure's λ is its square.
 */
function morozov(data: SpectralData, b: readonly number[], sigma: number) {
  const target = sigma * Math.sqrt(b.length)
  if (target >= item(norm(tensor(b)))) return { lambda: Infinity, attained: false }
  try {
    return { lambda: discrepancyPrinciple(data, target) ** 2, attained: true }
  } catch {
    return { lambda: 0, attained: false }
  }
}

/**
 * Deblurring a one-dimensional signal by Tikhonov regularisation on the engine: the solution at a chosen λ, its error
 * and residual along the path, and the Picard plot of the blur matrix.
 */
export function Deblurring() {
  const { values: state, set } = useParams({ width: 2, noise: 0.01, order: '0' as Order, seed: 1, logLambda: -3 })
  const { width, noise, order, seed } = state
  const problem = useMemo(() => {
    // The blur: a Gaussian kernel's taps as a convolution matrix, cut off at the ends.
    const A = convolutionMatrix(gaussianKernel1d(width), N)
    const e = new Generator(keyFromPath(0, 'deblur', seed)).normal([N])
    const b = Array.from(toFlat(add(matmul(A, X_TRUE_T), mul(e, noise))))
    return { A, b }
  }, [width, noise, seed])
  // The path reruns once the controls come to rest.
  const inputs = useMemo(() => ({ problem, order, noise }), [problem, order, noise])
  const settled = useSettled(inputs)
  const v = useMemo(() => {
    const { A, b } = settled.problem
    // The SVD of A with the data coefficients uᵢᵀb; omai's parameter multiplies ‖x‖, so it is √λ.
    const spectral = spectralData(A, b)
    const s = Array.from(toFlat(spectral.s))
    // The Picard plot's data coefficients |uᵢᵀb|: b in the left singular vectors of A.
    const beta = Array.from(toFlat(abs(spectral.beta)))
    const roots = LAMBDAS.map(Math.sqrt)
    // A difference penalty: the stacked least-squares problem [A; √λ L]x ≈ [b; 0] at each λ.
    const path: { x: Value; residualNorm: number }[] =
      settled.order === '0'
        ? tikhonovPath(spectral, b, roots).map((p) => ({ x: p.x, residualNorm: p.residualNorm }))
        : roots.map((r) => {
            const x = tikhonovGeneral(A, b, r, { l: differenceMatrix(N, settled.order === '1' ? 1 : 2) })
            return { x, residualNorm: item(norm(sub(matmul(A, x), tensor(b)))) }
          })
    const solutions = path.map((p) => Array.from(toFlat(p.x)))
    const residual = path.map((p) => p.residualNorm)
    const error = path.map((p) => errorNorm(p.x))
    const naiveError = errorNorm(tikhonov(spectral, 0))
    return { s, beta, solutions, residual, error, naiveError, morozov: morozov(spectral, b, settled.noise) }
  }, [settled])
  const stale = settled !== inputs
  const j = Math.max(0, Math.min(LAMBDAS.length - 1, Math.round((state.logLambda + 8) / 0.25)))
  const best = v.error.reduce((k, e, i) => (e < v.error[k] ? i : k), 0)
  const index = Array.from({ length: v.s.length }, (_, i) => i + 1)
  const sFloor = v.s.map((x) => Math.max(x, 1e-16))
  const betaFloor = v.beta.map((x) => Math.max(x, 1e-16))

  const normRange = useHeldRange(
    decadeRange([...v.error, ...v.residual, noise * Math.sqrt(N)]),
    `${width}/${noise}/${order}/${seed}`,
  )
  const picardRange = useHeldRange(decadeRange([...sFloor, ...betaFloor]), `${width}/${noise}`)
  const t = useTokens()
  const opacity = stale ? 0.4 : 1
  const buildSignal = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([{ name: 'blurred, noisy data $b$', x: T, y: problem.b, colour: t.muted, size: 4 }]),
          lines([
            { name: 'true signal', x: T, y: X_TRUE, colour: t.fg, width: 2, dash: 'dashed' },
            { name: 'Tikhonov solution', x: T, y: v.solutions[j], colour: t.tab0, width: 2, opacity },
          ]),
        ],
        {
          figure: fig,
          title: 'signal',
          x: { label: '$t$', limits: [0, 1] },
          y: { label: 'signal', limits: [-0.5, 1.5] },
        },
      ),
    [problem, v, j, opacity, t],
  )
  const buildPath = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'error $\\|x_\\lambda - x_{\\mathrm{true}}\\|$',
              x: LOG_LAMBDAS,
              y: v.error,
              colour: t.tab0,
              width: 2,
              opacity,
            },
            {
              name: 'residual $\\|Ax_\\lambda - b\\|$',
              x: LOG_LAMBDAS,
              y: v.residual,
              colour: t.tab1,
              width: 2,
              opacity,
            },
          ]),
          referenceLines(
            { y: [{ value: noise * Math.sqrt(N), label: '$\\sigma\\sqrt{n}$' }] },
            { colour: t.fg, dash: 'dashed' },
          ),
        ],
        {
          figure: fig,
          title: 'error and residual',
          x: { label: '$\\log_{10} \\lambda$', limits: [-8, 2] },
          y: { label: 'norm (log scale)', scale: 'log', limits: normRange },
        },
      ),
    [v, noise, opacity, normRange, t],
  )
  const buildPicard = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([
            { name: 'singular value $s_i$', x: index, y: sFloor, colour: t.tab2, opacity },
            { name: 'data coefficient $|u_i^\\top b|$', x: index, y: betaFloor, colour: t.tab1, opacity },
          ]),
          referenceLines({ y: [Math.sqrt(LAMBDAS[j])] }, { colour: t.fg, dash: 'dashed' }),
          referenceLines({ y: [noise] }, { colour: t.fg, dash: 'solid' }),
          // The two lines' labels at the left end, where the coefficients are still far above both: the higher line's
          // label above it, the lower one's below, so they never stack.
          ...(
            [
              [Math.sqrt(LAMBDAS[j]), '$\\sqrt{\\lambda}$'],
              [noise, '$\\sigma$'],
            ] as const
          ).map(([y, label]) =>
            points([
              {
                x: [0],
                y: [y],
                labels: [label],
                labelColour: t.fg,
                labelPosition: 'right',
                labelOffset: [2, y >= Math.max(Math.sqrt(LAMBDAS[j]), noise) ? -9 : 9],
                symbol: 'none',
              },
            ]),
          ),
        ],
        {
          figure: fig,
          title: 'Picard plot',
          x: { label: 'index $i$', limits: [0, N + 1] },
          y: { label: 'value (log scale)', scale: 'log', limits: picardRange },
        },
      ),
    [index, sFloor, betaFloor, j, noise, opacity, picardRange, t],
  )
  const setLambda = (x: number) => set({ logLambda: Math.max(-8, Math.min(2, Math.round(x * 4) / 4)) })

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Deblurring a signal by Tikhonov regularisation"
      caption={`A signal on ${N} samples (a bump and a plateau) blurred by a Gaussian kernel and observed with white noise of standard deviation $\\sigma$. Left: the true signal (ink, dashed), the data (grey), and the Tikhonov solution at the chosen $\\lambda$ (blue). Middle: along the path, the error $\\|x_\\lambda - x_{\\mathrm{true}}\\|$ (blue) and the residual $\\|Ax_\\lambda - b\\|$ (orange), with the noise level $\\sigma\\sqrt{n}$ that the discrepancy principle matches (dashed horizontal line). Right: the Picard plot. The singular values $s_i$ of the blur matrix (green) fall steadily; the data coefficients $|u_i^\\top b|$ (orange) follow them down until they reach the noise floor $\\sigma$ (solid line) and then level off, so components beyond that index carry only noise. The dashed line $\\sqrt{\\lambda}$ is Tikhonov's soft cutoff: components with $s_i$ above it pass, those below are damped. Wider blur makes the singular values fall faster, so fewer components can be recovered at a given noise level. A size penalty pulls the plateau and the bump towards zero; difference penalties leave constants or lines free and smooth the plateau's edges into ramps. Least squares ($\\lambda = 0$) is off the scale. Drag the vertical line in the middle panel to move $\\lambda$.`}
      controls={
        <>
          <NumberField
            label="blur width (samples)"
            value={state.width}
            onChange={(x) => set({ width: x })}
            min={0.5}
            max={4}
            step={0.25}
          />
          <NumberField
            label="noise $\sigma$"
            value={state.noise}
            onChange={(x) => set({ noise: x })}
            min={0.001}
            max={0.1}
            step={0.001}
          />
          <Select
            label="penalty $\|Lx\|^2$"
            value={state.order}
            options={PENALTIES}
            onChange={(x) => set({ order: x })}
          />
          <NumberField
            label="noise draw"
            value={state.seed}
            onChange={(x) => set({ seed: x })}
            min={1}
            max={999}
            integer
          />
          <NumberField
            label="$\log_{10} \lambda$"
            value={state.logLambda}
            onChange={(x) => set({ logLambda: x })}
            min={-8}
            max={2}
            step={0.25}
          />
        </>
      }
      readouts={[
        {
          label: '$\\lambda$ / cutoff $\\sqrt{\\lambda}$',
          value: `${fmt(LAMBDAS[j])} / ${fmt(Math.sqrt(LAMBDAS[j]))}`,
        },
        {
          label: 'error at this $\\lambda$ / smallest on the path',
          value: `${fmt(v.error[j])} / ${fmt(v.error[best])}`,
        },
        { label: '$\\lambda$ with the smallest error', value: fmt(LAMBDAS[best]) },
        { label: 'least-squares error ($\\lambda = 0$)', value: fmt(v.naiveError) },
        {
          label: 'discrepancy principle $\\lambda$ (size penalty)',
          value: v.morozov.attained ? fmt(v.morozov.lambda) : 'not attained',
        },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
        <ResponsiveChart className="min-w-0" aspect={240 / 280} build={buildSignal} />
        <ResponsiveChart
          className="min-w-0"
          aspect={240 / 280}
          build={buildPath}
          overlay={
            <DraggableLine
              colour={t.tab3}
              axis="x"
              value={LOG_LAMBDAS[j]}
              onChange={setLambda}
              min={-8}
              max={2}
              step={0.25}
              label="$\lambda$"
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={240 / 280} build={buildPicard} />
      </div>
    </FigureFrame>
  )
}
