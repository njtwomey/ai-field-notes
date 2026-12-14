import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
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
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { fitRange } from 'omai-render/figure'
import { solve } from 'omai-engine/numerics/linalg'
import { proxL1, proxTv1d } from 'omai-engine/optim'
import { Generator, keyFromPath } from 'omai-engine/random'
import { differencePenalty } from 'omai-engine/stats/smoothing'
import { add, eye, mul, toFlat } from 'omai-engine/tensor'

const N = 100
const T = Array.from({ length: N }, (_, i) => i)
// A piecewise-constant truth: zero, a high block, zero, a low block.
const TRUTH: number[] = T.map((i) => (i >= 20 && i < 45 ? 2 : i >= 65 && i < 80 ? 1 : 0))
const LOG_LAMBDAS = Array.from({ length: 41 }, (_, i) => -1 + i * 0.1)
const LAMBDAS = LOG_LAMBDAS.map((l) => 10 ** l)
const IDENTITY = eye(N)
/** DᵀD for the first differences D, so that θᵀDᵀDθ = ‖Dθ‖². */
const D1_PENALTY = differencePenalty(N, 1)
const fmt = (v: number) => (Number.isFinite(v) ? formatNumber(Number(v.toPrecision(3))) : '—')
const rms = (x: ArrayLike<number>) => Math.sqrt(TRUTH.reduce((a, v, i) => a + (x[i] - v) ** 2, 0) / N)
const pieces = (x: ArrayLike<number>) => {
  let count = 1
  for (let i = 1; i < N; i++) if (Math.abs(x[i] - x[i - 1]) > 1e-9) count++
  return count
}

/**
 * Total variation (`proxTv1d`) and the fused lasso (its soft thresholding by `proxL1`) against the quadratic
 * first-difference penalty (the normal equations (I + λDᵀD)θ = y, with `differencePenalty`) on a noisy
 * piecewise-constant signal, each scored against the truth.
 */
export function TotalVariationDenoising() {
  const { values: state, set } = useParams({ noise: 0.5, seed: 1, lambda1: 0, logLambda: 0 })
  const { noise, seed, lambda1 } = state
  const y = useMemo(() => {
    const e = new Generator(keyFromPath(0, 'tv', seed)).normal([N]).data
    return TRUTH.map((v, i) => v + noise * e[i])
  }, [noise, seed])
  // Both paths rerun once the controls come to rest.
  const inputs = useMemo(() => ({ y, lambda1 }), [y, lambda1])
  const settled = useSettled(inputs)
  const run = useMemo(() => {
    // The fused lasso signal approximator: the total variation fit at λ, then soft thresholded at λ₁.
    const tvFits = LAMBDAS.map((lambda2) => Array.from(toFlat(proxL1(proxTv1d(settled.y, lambda2), settled.lambda1))))
    return { tv: tvFits, tvError: tvFits.map(rms) }
  }, [settled])
  const quadRun = useMemo(() => {
    // ‖y − θ‖² + λ‖Dθ‖² is minimised by the solution of (I + λDᵀD)θ = y, one solve per λ.
    const quad = LAMBDAS.map((lambda) => Array.from(toFlat(solve(add(IDENTITY, mul(D1_PENALTY, lambda)), settled.y))))
    return { quad, quadError: quad.map(rms) }
  }, [settled.y])
  const stale = settled !== inputs
  const v = { ...run, ...quadRun }
  const j = Math.max(0, Math.min(LAMBDAS.length - 1, Math.round((state.logLambda + 1) / 0.1)))
  const argmin = (a: number[]) => a.reduce((k, e, i) => (e < a[k] ? i : k), 0)
  const bestQuad = argmin(v.quadError)
  const bestTv = argmin(v.tvError)

  const signalRange = useHeldRange(fitRange([...y, ...TRUTH, ...v.tv[j], ...v.quad[bestQuad]]), `${noise}/${seed}`)
  const errorRange = useHeldRange(fitRange([...v.tvError, ...v.quadError]), `${noise}/${seed}/${lambda1}`)
  const fitName = lambda1 > 0 ? 'fused lasso' : 'total variation'
  const t = useTokens()
  const opacity = stale ? 0.4 : 1
  const buildSignal = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([{ name: 'data $y$', x: T, y, colour: t.muted, size: 4 }]),
          lines([
            { name: 'truth', x: T, y: TRUTH, colour: t.fg, width: 2, dash: 'dashed' },
            { name: fitName, x: T, y: v.tv[j], colour: t.tab0, width: 2, opacity },
            { name: 'quadratic, best $\\lambda$', x: T, y: v.quad[bestQuad], colour: t.tab1, width: 2, opacity },
          ]),
        ],
        {
          figure: fig,
          title: 'signal',
          x: { label: 'position $i$', limits: [0, N - 1] },
          y: { label: 'value', limits: signalRange },
        },
      ),
    [y, v, j, bestQuad, fitName, opacity, signalRange, t],
  )
  const buildError = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: fitName, x: LOG_LAMBDAS, y: v.tvError, colour: t.tab0, width: 2, opacity },
            { name: 'quadratic', x: LOG_LAMBDAS, y: v.quadError, colour: t.tab1, width: 2, opacity },
          ]),
        ],
        {
          figure: fig,
          title: 'error along the path',
          x: { label: '$\\log_{10} \\lambda$', limits: [-1, 3] },
          y: { label: 'RMS error against the truth', limits: errorRange },
        },
      ),
    [v, fitName, opacity, errorRange, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Total variation keeps the jumps"
      caption={`A piecewise-constant signal of ${N} values with four jumps, observed with Gaussian noise of standard deviation $\\sigma$. Left: the truth (ink, dashed), the data (grey), the total variation fit $\\tfrac{1}{2}\\norm{y - \\theta}^2 + \\lambda \\sum_i |\\theta_{i+1} - \\theta_i|$ at the chosen $\\lambda$ (blue; exact, by Condat's algorithm), and the quadratic penalty $\\norm{y - \\theta}^2 + \\lambda\\norm{D\\theta}^2$ at its own best $\\lambda$ (orange). With $\\lambda_1 > 0$ the total variation fit becomes the fused lasso, soft thresholded at $\\lambda_1$, and its small pieces are set to zero. Right: the RMS error of both fits against the truth along their paths. Total variation returns flat pieces with sharp jumps, each jump shrunk by $\\lambda$ over the lengths of its neighbours; the quadratic penalty cannot have both flat pieces and sharp jumps, so its best fit is either noisy or ramped. Drag the vertical line on the right to move the total variation $\\lambda$.`}
      controls={
        <>
          <NumberField
            label="noise $\sigma$"
            value={state.noise}
            onChange={(x) => set({ noise: x })}
            min={0.1}
            max={1.5}
            step={0.05}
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
            label="sparsity weight $\lambda_1$ (fused lasso)"
            value={state.lambda1}
            onChange={(x) => set({ lambda1: x })}
            min={0}
            max={1.5}
            step={0.05}
          />
          <NumberField
            label="$\log_{10}$ fusion weight $\lambda$"
            value={state.logLambda}
            onChange={(x) => set({ logLambda: x })}
            min={-1}
            max={3}
            step={0.1}
          />
        </>
      }
      readouts={[
        { label: 'total variation: RMS error / pieces', value: `${fmt(v.tvError[j])} / ${pieces(v.tv[j])}` },
        {
          label: 'total variation: best $\\lambda$ / its error',
          value: `${fmt(LAMBDAS[bestTv])} / ${fmt(v.tvError[bestTv])}`,
        },
        {
          label: 'quadratic: best $\\lambda$ / its error',
          value: `${fmt(LAMBDAS[bestQuad])} / ${fmt(v.quadError[bestQuad])}`,
        },
        { label: 'true pieces', value: '5' },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={360 / 280} build={buildSignal} />
        <ResponsiveChart
          className="min-w-0"
          aspect={360 / 280}
          build={buildError}
          overlay={
            <DraggableLine
              colour={t.tab2}
              axis="x"
              value={LOG_LAMBDAS[j]}
              onChange={(x) => set({ logLambda: Math.max(-1, Math.min(3, Math.round(x * 10) / 10)) })}
              min={-1}
              max={3}
              step={0.1}
              label="λ"
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
