import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, useHeldRange } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { zeroRange } from '../../_shared/figure'
import { normal } from 'omai-engine/dists'
import { nelderMead } from 'omai-engine/optim'
import { linspace, tensor, toFlat, type Value } from 'omai-engine/tensor'

const ZS_T = linspace(-10, 10, 401)
const ZS = toFlat(ZS_T)
const DZ = ZS[1] - ZS[0]
// Standard normal quadrature grid for expectations under q = N(m, s²): z = m + s u, weight φ(u) du.
const US = toFlat(linspace(-6, 6, 121))
const WU = US.map((u) => (Math.exp(-0.5 * u * u) / Math.sqrt(2 * Math.PI)) * (US[1] - US[0]))
const MS = toFlat(linspace(-6, 6, 121))
const SS = toFlat(linspace(Math.log(0.3), Math.log(5), 60)).map(Math.exp)
const LOG_2PI = Math.log(2 * Math.PI)

/**
 * Fit a Gaussian q to the mixture p = (1 − w) N(−d, 1) + w N(d, 1) under each direction of the KL divergence. KL(p ‖ q)
 * is minimised by matching the mean and variance of p. KL(q ‖ p) has no closed form; it is minimised by a grid search
 * over the mean and log standard deviation of q, with E_q[log p] by quadrature, refined by Nelder–Mead.
 */
export function KlDirections() {
  const t = useTokens()
  const { values: state, set } = useParams({ d: 3, w: 0.6 })

  const fit = useMemo(() => {
    const logp = (z: number) => {
      const a = Math.log(1 - state.w) - 0.5 * (z + state.d) ** 2
      const b = Math.log(state.w) - 0.5 * (z - state.d) ** 2
      const top = Math.max(a, b)
      return top + Math.log(Math.exp(a - top) + Math.exp(b - top)) - 0.5 * LOG_2PI
    }
    // KL(q ‖ p) = E_q[log q] − E_q[log p], with E_q[log q] = −½ log(2π e s²).
    const reverseKl = (m: number, s: number) => {
      let cross = 0
      US.forEach((u, i) => (cross += WU[i] * logp(m + s * u)))
      return -0.5 * (LOG_2PI + 1) - Math.log(s) - cross
    }
    // The grid picks the basin (the mode q locks onto); Nelder–Mead on (m, log s) refines it.
    let grid = { m: 0, s: 1, kl: Infinity }
    for (const m of MS)
      for (const s of SS) {
        const kl = reverseKl(m, s)
        if (kl < grid.kl) grid = { m, s, kl }
      }
    const l0 = Math.log(grid.s)
    const refined = nelderMead(
      (p) => {
        const [m, l] = toFlat(p as Value)
        return tensor(reverseKl(m, Math.exp(l)))
      },
      [grid.m, l0],
      {
        xatol: 1e-6,
        fatol: 1e-10,
        initialSimplex: [
          [grid.m, l0],
          [grid.m + 0.05, l0],
          [grid.m, l0 + 0.05],
        ],
      },
    )
    const [rm, rl] = toFlat(refined.x as Value)
    const best = refined.fun < grid.kl ? { m: rm, s: Math.exp(rl), kl: refined.fun } : grid
    // Moment matching gives the forward fit.
    const mean = (2 * state.w - 1) * state.d
    const sd = Math.sqrt(1 + state.d ** 2 - mean ** 2)
    const pz = ZS.map((z) => Math.exp(logp(z)))
    const negEntropy = pz.reduce((a, v, i) => a + (v > 0 ? v * logp(ZS[i]) : 0), 0) * DZ
    // KL(p ‖ q) for Gaussian q = E_p[log p] + ½ log(2π s²) + E_p[(z − m)²]/(2 s²).
    const forwardKl = (m: number, s: number) =>
      negEntropy + 0.5 * Math.log(2 * Math.PI * s * s) + (1 + state.d ** 2 - 2 * m * mean + m * m) / (2 * s * s)
    return {
      pz,
      fwdCurve: toFlat(normal(mean, sd).prob(ZS_T)),
      revCurve: toFlat(normal(best.m, best.s).prob(ZS_T)),
      rev: best,
      fwd: { m: mean, s: sd },
      revOfFwd: reverseKl(mean, sd),
      fwdOfFwd: forwardKl(mean, sd),
      fwdOfRev: forwardKl(best.m, best.s),
    }
  }, [state.d, state.w])

  const yRange = useHeldRange(zeroRange([...fit.pz, ...fit.fwdCurve, ...fit.revCurve]))

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'target p', x: ZS, y: fit.pz, colour: t.tab0, area: true },
            { name: '$q$ minimising $\\mathrm{KL}(p \\,\\|\\, q)$', x: ZS, y: fit.fwdCurve, colour: t.tab1, width: 2 },
            {
              name: '$q$ minimising $\\mathrm{KL}(q \\,\\|\\, p)$',
              x: ZS,
              y: fit.revCurve,
              colour: t.tab2,
              width: 2,
              dash: 'dashed',
            },
          ]),
        ],
        { figure: fig, x: { label: 'z', limits: [-8, 8] }, y: { label: 'density', limits: yRange } },
      ),
    [fit, yRange, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Fitting a Gaussian to two modes, in each direction of the KL divergence"
      caption="The target (blue, shaded) is a mixture of two unit-variance Gaussians at $\pm d$, with weight $w$ on the right one. Minimising $\KL(p \,\|\, q)$ (orange) matches the mean and variance of $p$: $q$ covers both modes and puts mass in the gap between them. Minimising $\KL(q \,\|\, p)$ (green dashed), the direction variational inference uses, locks onto one mode and ignores the other. Bring the modes together (small $d$) and the two fits agree; separate them and the reverse fit jumps to a single mode, the heavier one."
      controls={
        <>
          <NumberField
            label="half-separation d"
            value={state.d}
            onChange={(v) => set({ d: v })}
            min={0}
            max={4}
            step={0.05}
          />
          <NumberField
            label="weight of the right mode w"
            value={state.w}
            onChange={(v) => set({ w: v })}
            min={0.1}
            max={0.9}
            step={0.01}
          />
        </>
      }
      readouts={[
        { label: 'reverse fit mean, sd', value: `${formatNumber(fit.rev.m)}, ${formatNumber(fit.rev.s)}` },
        { label: 'KL(q ‖ p) at reverse fit', value: formatNumber(fit.rev.kl) },
        { label: 'KL(p ‖ q) at reverse fit', value: formatNumber(fit.fwdOfRev) },
        { label: 'forward fit mean, sd', value: `${formatNumber(fit.fwd.m)}, ${formatNumber(fit.fwd.s)}` },
        { label: 'KL(p ‖ q) at forward fit', value: formatNumber(fit.fwdOfFwd) },
        { label: 'KL(q ‖ p) at forward fit', value: formatNumber(fit.revOfFwd) },
      ]}
    >
      <ResponsiveChart aspect={720 / 300} build={build} />
    </FigureFrame>
  )
}
