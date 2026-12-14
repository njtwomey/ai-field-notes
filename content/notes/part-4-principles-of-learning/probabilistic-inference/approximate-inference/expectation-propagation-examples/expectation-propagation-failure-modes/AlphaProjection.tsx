import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Choice } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { trapezoid } from 'omai-engine/numerics/quadrature'
import { nelderMead } from 'omai-engine/optim'
import { item, tensor, toFlat, type Value } from 'omai-engine/tensor'
import { grid, normalLogPdf, normalPdf } from '../_shared/ep'

// Integrate well beyond the plotted range: a broad q (variance about 5.5) has mass past ±8 that would bias D_α.
const XS = grid(-14, 14, 1121)
const H = XS[1] - XS[0]
const X_RANGE: [number, number] = [-8, 8]
const Y_LIMITS = { kind: 'auto', includeZero: true } as const
const TARGET = XS.map((x) => 0.35 * normalPdf(x, -3, 0.36) + 0.65 * normalPdf(x, 2, 0.64))
const LOG_TARGET = TARGET.map((p) => Math.log(Math.max(p, 1e-300)))
type Start = 'wide' | 'left' | 'right'
const STARTS: Record<Start, [number, number]> = {
  wide: [0.25, Math.log(2.5)],
  left: [-3, Math.log(0.6)],
  right: [2, Math.log(0.8)],
}
const START_OPTIONS: { value: Start; label: string }[] = [
  { value: 'wide' as const, label: 'wide' },
  { value: 'left' as const, label: 'left mode' },
  { value: 'right' as const, label: 'right mode' },
]

/** The α-divergence D_α(p ‖ q) for a Gaussian q = N(m, s²), by the trapezoid rule; α = 0 and 1 are the two KLs. */
function divergence(alpha: number, [m, logS]: [number, number]): number {
  const v = Math.exp(2 * logS)
  const integrand = XS.map((x, i) => {
    const lq = normalLogPdf(x, m, v)
    const p = TARGET[i]
    const q = Math.exp(lq)
    if (alpha >= 1) return p > 0 ? p * (LOG_TARGET[i] - lq) : 0
    if (alpha <= 0) return q > 0 ? q * (lq - LOG_TARGET[i]) : 0
    return (alpha * p + (1 - alpha) * q - Math.exp(alpha * LOG_TARGET[i] + (1 - alpha) * lq)) / (alpha * (1 - alpha))
  })
  return item(trapezoid(integrand, { dx: H }))
}

/**
 * omai's Nelder–Mead in two dimensions: a local minimiser, so the answer depends on the start, as it does for VB. The
 * objective is flat near its minimum, so a stop on function values alone ends early; the search also requires the
 * simplex to shrink and restarts once from its best point.
 */
function minimise(f: (p: [number, number]) => number, start: [number, number]): [number, number] {
  const run = (s: [number, number]): [number, number] => {
    const r = nelderMead(
      (x) => {
        const [m, logS] = toFlat(x as Value)
        return tensor(f([m, logS]))
      },
      s,
      {
        initialSimplex: [s, [s[0] + 0.5, s[1]], [s[0], s[1] + 0.3]],
        xatol: 1e-6,
        fatol: 1e-12,
        maxIterations: 2000,
        maxEvaluations: 10000,
      },
    )
    const [m, logS] = toFlat(r.x as Value)
    return [m, logS]
  }
  return run(run(start))
}

/**
 * The Gaussian closest to a bimodal target under the α-divergence. α = 1 is KL(p ‖ q), EP's local objective; α = 0 is
 * KL(q ‖ p), the objective of variational Bayes.
 */
export function AlphaProjection() {
  const { values: state, set } = useParams({ alpha: 1, start: 'wide' as Start })
  const t = useTokens()

  const r = useMemo(() => {
    const [m, logS] = minimise((p) => divergence(state.alpha, p), STARTS[state.start])
    const v = Math.exp(2 * logS)
    return { m, v, d: divergence(state.alpha, [m, logS]), q: XS.map((x) => normalPdf(x, m, v)) }
  }, [state.alpha, state.start])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'target $p$', x: XS, y: TARGET, colour: t.fg },
            { name: 'closest Gaussian $q$', x: XS, y: r.q, colour: t.tab0 },
          ]),
        ],
        { figure: fig, x: { label: '$\\theta$', limits: X_RANGE }, y: { label: 'density', limits: Y_LIMITS } },
      ),
    [r.q, t],
  )
  const label =
    state.alpha >= 1
      ? 'KL(p ‖ q): EP'
      : state.alpha <= 0
        ? 'KL(q ‖ p): VB'
        : state.alpha === 0.5
          ? 'Hellinger (α = ½)'
          : 'α-divergence'

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Mass-covering to mode-seeking: the $\alpha$-divergence"
      controls={
        <>
          <NumberField
            label="$\alpha$"
            value={state.alpha}
            onChange={(v) => set({ alpha: v })}
            min={0}
            max={1}
            step={0.05}
          />
          <Choice
            label="search starts at"
            value={state.start}
            options={START_OPTIONS}
            onChange={(v) => set({ start: v })}
          />
        </>
      }
      caption="A two-mode target $p$ (ink) and the Gaussian $q$ (blue) that minimises $D_\alpha(p \,\|\, q)$, found by local search from the chosen start. At $\alpha = 1$ (EP's divergence, $\mathrm{KL}(p \,\|\, q)$) $q$ matches the mean and variance of $p$ and covers both modes, with much of its mass in the valley. As $\alpha$ falls, $q$ narrows. Started wide, the search locks onto a mode below about $\alpha = 0.3$; started at a mode, it stays there for $\alpha$ up to about 0.5. Which mode depends on the start. $\alpha = 0$ is $\mathrm{KL}(q \,\|\, p)$, the divergence that variational Bayes minimises."
      readouts={[
        { label: 'divergence', value: label },
        { label: '$q$ mean, variance', value: `${formatNumber(r.m)}, ${formatNumber(r.v)}` },
        { label: '$D_\\alpha$ at the optimum', value: formatNumber(r.d) },
      ]}
    >
      <ResponsiveChart aspect={720 / 280} build={build} />
    </FigureFrame>
  )
}
