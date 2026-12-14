import { basisPursuit, basisPursuitDenoising, iterativeHardThresholding } from 'omai-engine/optim'
import { dct } from 'omai-engine/numerics/fourier'
import { Generator, keyFromPath } from 'omai-engine/random'
import { eye, toFlat } from 'omai-engine/tensor'
import { useCallback, useMemo } from 'react'
import { cartesian, histogram, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  useSettled,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { guideLine } from '../_shared/rows'

/** Signal length m; the dictionary holds the m DCT cosines and the m spikes, k = 2m atoms. */
const M = 64
const K = 2 * M
/** The λ values and sparsities at which the error is swept. */
const LAMBDAS = Array.from({ length: 15 }, (_, i) => 0.02 * 250 ** (i / 14))
const SPARSITIES = [...Array.from({ length: 20 }, (_, i) => i + 1), 25, 30, 35, 40]
/** Coefficients below this size count as zero (the solvers return exact zeros except basis pursuit's interior point). */
const ZERO = 1e-6

/** The orthonormal DCT-II matrix, one cosine per row: the DCT of every column of the identity. */
const COS = toFlat(dct(eye(M), 2, { norm: 'ortho', axis: 0 }))
/** D[i][j]: entry i of atom j, cosines first (COS holds one cosine per row), then spikes. */
const D: number[][] = Array.from({ length: M }, (_, i) => [
  ...Array.from({ length: M }, (_, j) => COS[j * M + i]),
  ...Array.from({ length: M }, (_, j) => (i === j ? 1 : 0)),
])
/** Three cosines and two spikes. */
const TRUTH = new Map([
  [3, 4],
  [9, -3],
  [17, 2],
  [M + 20, 1.5],
  [M + 45, -2],
])
const TRUE_X = Array.from({ length: K }, (_, j) => TRUTH.get(j) ?? 0)
const TRUE_AT = [...TRUTH.keys()]
const apply = (x: ArrayLike<number>) => D.map((row) => row.reduce((s, v, j) => s + v * x[j], 0))
const CLEAN = apply(TRUE_X)
const NOISE = toFlat(new Generator(keyFromPath(0, 'basis-pursuit/denoising', 'noise')).normal([M]))
const SAMPLES = Array.from({ length: M }, (_, i) => i)
const ATOMS = Array.from({ length: K }, (_, j) => j)
const norm = (v: readonly number[]) => Math.hypot(...v)

type Method = 'lasso' | 'iht' | 'bp'

const METHODS: { value: Method; label: string }[] = [
  { value: 'lasso', label: 'basis pursuit denoising (lasso)' },
  { value: 'iht', label: 'iterative hard thresholding' },
  { value: 'bp', label: 'basis pursuit (exact fit)' },
]
const LAMBDA = { min: 0.02, max: 5 }

/** Bars of width 0.8 at the atoms' positions. */
const atomBars = (ys: readonly number[], name: string, colour: string) =>
  histogram(ATOMS, { bins: ATOMS.flatMap((j) => [j - 0.4, j + 0.4]), weights: [...ys], name, colour, opacity: 0.85 })

const noisy = (sd: number) => CLEAN.map((c, i) => c + sd * NOISE[i])
const error = (x: ArrayLike<number>) => norm(apply(x).map((r, i) => r - CLEAN[i])) / norm(CLEAN)

function code(method: Method, y: number[], lambda: number, s: number) {
  if (method === 'lasso') return toFlat(basisPursuitDenoising(D, y, lambda).coef)
  // A fixed step 1/σ²max(D) = 1/2 (the dictionary is two orthonormal bases), as plain iterative hard thresholding.
  if (method === 'iht') return toFlat(iterativeHardThresholding(D, y, s, { normalized: false, stepSize: 0.5 }).coef)
  // Basis pursuit as the linear program x = u − v, u, v ≥ 0, min 1ᵀ(u + v) subject to D(u − v) = y: an exact vertex
  // (ADMM stops far from one on this coherent dictionary).
  return toFlat(basisPursuit(D, y, { method: 'linprog' }).coef)
}

/** One solve, with the atoms' correlations with the noisy signal and the error measures. */
function solve(method: Method, lambda: number, s: number, sd: number) {
  const y = noisy(sd)
  const corr = ATOMS.map((j) => Math.abs(D.reduce((acc, row, i) => acc + row[j] * y[i], 0)))
  const x = code(method, y, lambda, s)
  return {
    y,
    corr,
    x,
    recon: apply(x),
    nonZeros: x.filter((v) => Math.abs(v) > ZERO).length,
    found: TRUE_AT.filter((j) => Math.abs(x[j]) > ZERO).length,
    lambdaMax: Math.max(...corr),
    kept: [...corr].sort((a, b) => b - a)[Math.min(s, K) - 1],
    error: error(x),
    noise: norm(y.map((v, i) => v - CLEAN[i])) / norm(CLEAN),
  }
}

/** The reconstruction error across λ (the lasso; basis pursuit is its limit as λ → 0) or across s (IHT). */
function sweep(method: Method, sd: number) {
  const y = noisy(sd)
  if (method === 'iht') return { x: SPARSITIES, y: SPARSITIES.map((s) => error(code('iht', y, 0, s))) }
  return { x: LAMBDAS, y: LAMBDAS.map((lambda) => error(code('lasso', y, lambda, 0))) }
}

/** A noisy signal that is sparse over cosines and spikes, denoised by the lasso, hard thresholding or an exact fit. */
export function SparseDenoising() {
  const tk = useTokens()
  const { values, set } = useParams({ method: 'lasso' as Method, lambda: 0.3, s: 5, sd: 0.15 })
  const { method, lambda, s, sd } = values
  const r = useMemo(() => solve(method, lambda, s, sd), [method, lambda, s, sd])
  // The sweep depends only on the method family and the noise, so dragging λ or s does not redo it.
  const family: Method = method === 'iht' ? 'iht' : 'lasso'
  // It runs once the noise slider settles (it ran on release before).
  const sweepInput = useMemo(() => ({ family, sd }), [family, sd])
  const settled = useSettled(sweepInput)
  const swept = useMemo(() => sweep(settled.family, settled.sd), [settled])
  const sweptStale = settled !== sweepInput

  const buildSignal = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([{ name: 'noisy signal $y$', x: SAMPLES, y: r.y, colour: tk.muted, size: 4 }]),
          lines([
            { name: 'clean signal', x: SAMPLES, y: CLEAN, colour: tk.fg, dash: 'dashed' },
            { name: 'reconstruction $D\\hat{x}$', x: SAMPLES, y: r.recon, colour: tk.tab0 },
          ]),
        ],
        { figure: fig, x: { label: 'sample $i$', limits: [-1, M] }, y: { label: 'signal', limits: [-2.2, 2.2] } },
      ),
    [r, tk],
  )
  const buildCoefficients = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          atomBars(r.x, 'coefficients $\\hat{x}$', tk.tab0),
          points([{ name: 'true coefficients', x: TRUE_AT, y: TRUE_AT.map((j) => TRUE_X[j]), colour: tk.fg, size: 7 }]),
          ...guideLine([M - 0.5, M - 0.5], [-5, 5], 'cosines | spikes', tk.muted),
        ],
        {
          figure: fig,
          x: { label: 'atom $j$ (cosines, then spikes)', limits: [-1, K] },
          y: { label: 'coefficient', limits: [-5, 5] },
        },
      ),
    [r, tk],
  )
  const buildCorrelations = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          atomBars(r.corr, '$|d_j^\\top y|$', tk.muted),
          ...(method === 'iht'
            ? guideLine([-1, K], [r.kept, r.kept], `the first step keeps the ${s} atoms on or above`, tk.fg)
            : []),
        ],
        {
          figure: fig,
          // Room past the last atom for the λ handle and its label, clear of the bars.
          x: { label: 'atom $j$ (cosines, then spikes)', limits: [-1, K + 12] },
          y: { label: '$|d_j^\\top y|$', limits: [0, 6] },
        },
      ),
    [r, method, s, tk],
  )
  const errorX = useMemo<[number, number]>(() => (method === 'iht' ? [0, 41] : [0.01, 10]), [method])
  const buildError = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'reconstruction error',
              x: swept.x,
              y: swept.y,
              colour: tk.tab0,
              markers: true,
              opacity: sweptStale ? 0.4 : 1,
            },
          ]),
          // The noise level: labelled above the line at the left end for λ (where the error curve runs below it),
          // at the right end for s (where it does).
          lines([{ x: [...errorX], y: [r.noise, r.noise], colour: tk.muted, width: 1, dash: 'dashed' }]),
          points([
            {
              x: [method === 'iht' ? errorX[1] : errorX[0]],
              y: [r.noise],
              labels: ['the noise: error of y itself'],
              labelColour: tk.muted,
              labelPosition: method === 'iht' ? 'left' : 'right',
              labelOffset: [0, -9],
              symbol: 'none',
            },
          ]),
          method === 'bp'
            ? points([
                {
                  x: [LAMBDAS[0]],
                  y: [r.error],
                  labels: ['basis pursuit: the limit $\\lambda \\to 0$'],
                  labelColour: tk.fg,
                  labelOffset: [0, -24],
                  colour: tk.fg,
                  size: 6,
                },
              ])
            : points([
                { name: 'current setting', x: [method === 'iht' ? s : lambda], y: [r.error], colour: tk.fg, size: 10 },
              ]),
        ],
        {
          figure: fig,
          x:
            method === 'iht'
              ? { label: 'sparsity $s$', limits: errorX }
              : { label: '$\\lambda$', scale: 'log', limits: errorX },
          y: { label: '$\\|D\\hat{x} - \\text{clean}\\| / \\|\\text{clean}\\|$', limits: [0, 1.1] },
        },
      ),
    [swept, sweptStale, r, method, s, lambda, errorX, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Denoising a signal that is sparse over cosines and spikes"
      caption="The clean signal (dashed) is three cosines and two spikes: five atoms of a dictionary of 64 cosines and 64 spikes. Top left: the noisy samples and the reconstruction. Top right: the coefficients found (bars) and the true ones (dots). Bottom left: how strongly each atom correlates with the noisy signal; for the lasso, drag the horizontal line to set $\lambda$, and with the line above the tallest bar every coefficient is zero. Bottom right: the reconstruction error across $\lambda$ (or across $s$ for hard thresholding), with the current setting marked; the dashed line is the error of the noisy signal itself. The exact fit of basis pursuit uses 64 atoms and reproduces the noise. As $\lambda$ grows the lasso drops atoms until about the five true ones remain, but it also shrinks every kept coefficient towards zero, so its error climbs again. Hard thresholding at $s = 5$ keeps the five true atoms at full size and has the smallest error."
      controls={
        <>
          <Select width="auto" label="method" value={method} onChange={(v) => set({ method: v })} options={METHODS} />
          {method === 'lasso' && (
            <NumberField
              label="$\lambda$"
              value={lambda}
              onChange={(v) => set({ lambda: v })}
              min={LAMBDA.min}
              max={LAMBDA.max}
              log
              ladder={[0.03, 0.1, 0.3, 1, 3]}
            />
          )}
          {method === 'iht' && (
            <NumberField
              label="sparsity $s$"
              value={s}
              onChange={(v) => set({ s: v })}
              min={1}
              max={40}
              integer
              ladder={[1, 3, 5, 10, 20]}
            />
          )}
          <NumberField
            label="noise standard deviation"
            value={sd}
            onChange={(v) => set({ sd: v })}
            min={0}
            max={0.5}
            step={0.01}
          />
        </>
      }
      readouts={[
        { label: 'non-zero coefficients', value: `${r.nonZeros} of ${K} (true: ${TRUTH.size})` },
        { label: 'true atoms found', value: `${r.found} of ${TRUTH.size}` },
        { label: '$\\|D\\hat{x} - \\text{clean}\\| / \\|\\text{clean}\\|$', value: formatNumber(r.error) },
        { label: '$\\|y - \\text{clean}\\| / \\|\\text{clean}\\|$ (the noise)', value: formatNumber(r.noise) },
        ...(method === 'lasso'
          ? [
              {
                label: '$\\lambda$ at which $\\hat{x} = 0$: $\\|D^\\top y\\|_\\infty$',
                value: formatNumber(r.lambdaMax),
              },
            ]
          : []),
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart aspect={1.45} build={buildSignal} />
        <ResponsiveChart aspect={1.45} build={buildCoefficients} />
        <ResponsiveChart
          aspect={1.45}
          build={buildCorrelations}
          overlay={
            method === 'lasso' ? (
              <DraggableLine
                colour={tk.tab1}
                axis="y"
                span={[-1, K + 12]}
                value={lambda}
                onChange={(v) => set({ lambda: v })}
                min={LAMBDA.min}
                max={LAMBDA.max}
                label="$\lambda$"
              />
            ) : undefined
          }
        />
        <ResponsiveChart aspect={1.45} build={buildError} />
      </div>
    </FigureFrame>
  )
}
