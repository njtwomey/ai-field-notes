import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { grid, logNormalCdf, normalLogPdf, normalPdf, probitTilted, stepTilted, toNat, vFn, wFn } from '../_shared/ep'

const XS = grid(-6, 8, 351)
const TS = grid(-4, 4, 161)
const X_RANGE: [number, number] = [-6, 8]
const T_RANGE: [number, number] = [-4, 4]
const Y_FACTOR: [number, number] = [0, 1.6]
/** v(t) grows like −t for negative t, to about 4.2 at t = −4. */
const Y_VW: [number, number] = [0, 4.5]
/** A dragged threshold snapped to the field's 0.05 step. */
const snap = (v: number) => Number((Math.round(v / 0.05) * 0.05).toFixed(2))
const V_CURVE = TS.map(vFn)
const W_CURVE = TS.map(wFn)

/**
 * A Gaussian cavity times a step (or probit) factor: the tilted distribution, its moment-matched Gaussian and the site
 * that EP stores, with the v and w functions that give the moments in closed form.
 */
export function TruncatedMoments() {
  const { values: state, set } = useParams({ mu: -1, sd: 1, eps: 0, noise: 0 })
  const tk = useTokens()

  const r = useMemo(() => {
    const variance = state.sd ** 2
    const s2 = state.noise ** 2
    // A hard step is the probit factor with no noise; the two share one formula with σ² + s² in the denominator.
    const t = s2 > 0 ? probitTilted(state.mu, variance, 1, state.eps, s2) : stepTilted(state.mu, variance, state.eps)
    const z = (state.mu - state.eps) / Math.sqrt(variance + s2)
    const factor = XS.map((x) =>
      s2 > 0 ? Math.exp(logNormalCdf((x - state.eps) / Math.sqrt(s2))) : x > state.eps ? 1 : 0,
    )
    const cavity = XS.map((x) => normalPdf(x, state.mu, variance))
    const Z = Math.exp(t.logZ)
    const tilted = XS.map((_, i) => (cavity[i] * factor[i]) / Z)
    const q = XS.map((x) => normalPdf(x, t.mean, t.variance))
    // The site is Z q / cavity: it matches the factor where the cavity has mass and ignores it elsewhere.
    const site = XS.map((x) =>
      Math.min(5, Math.exp(t.logZ + normalLogPdf(x, t.mean, t.variance) - normalLogPdf(x, state.mu, variance))),
    )
    const nat = toNat(t)
    const siteTau = nat.tau - 1 / variance
    const siteNu = nat.nu - state.mu / variance
    // Headroom above the highest density, so the threshold handle at the top sits clear of the tilted peak.
    const densityRange: [number, number] = [0, 1.3 * Math.max(...cavity, ...tilted, ...q)]
    return { t, z, factor, cavity, tilted, q, site, siteTau, siteNu, Z, densityRange }
  }, [state.mu, state.sd, state.noise, state.eps])

  const buildDensities = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'cavity', x: XS, y: r.cavity, colour: tk.muted },
            { name: 'tilted (exact)', x: XS, y: r.tilted, colour: tk.fg },
            { name: 'projection $q$', x: XS, y: r.q, colour: tk.tab0 },
          ]),
        ],
        { figure: fig, x: { label: '$x$', limits: X_RANGE }, y: { label: 'density', limits: r.densityRange } },
      ),
    [r, tk],
  )
  const buildFactors = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'factor', x: XS, y: r.factor, colour: tk.fg },
            { name: 'site', x: XS, y: r.site, colour: tk.tab4, dash: 'dashed' },
            { name: 'cavity (scaled)', x: XS, y: r.cavity.map((c) => c * state.sd * 2.5), colour: tk.muted },
          ]),
        ],
        { figure: fig, x: { label: '$x$', limits: X_RANGE }, y: { label: 'factor value', limits: Y_FACTOR } },
      ),
    [r, state.sd, tk],
  )
  const buildVw = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: '$v(t)$', x: TS, y: V_CURVE, colour: tk.tab0 },
            { name: '$w(t)$', x: TS, y: W_CURVE, colour: tk.tab1 },
          ]),
          points([{ name: 'current $t$', x: [r.z, r.z], y: [vFn(r.z), wFn(r.z)], colour: tk.fg }]),
        ],
        {
          figure: fig,
          x: { label: '$t = (\\mu - \\epsilon)/\\sqrt{\\sigma^2 + s^2}$', limits: T_RANGE },
          y: { limits: Y_VW },
        },
      ),
    [r.z, tk],
  )
  const epsHandle = (
    <DraggableLine
      colour={tk.tab2}
      axis="x"
      value={state.eps}
      onChange={(v) => set({ eps: snap(v) })}
      min={-3}
      max={4}
      step={0.05}
      label="threshold ε"
    />
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Moments of a Gaussian times a step"
      controls={
        <>
          <NumberField
            label="cavity mean $\mu$"
            value={state.mu}
            onChange={(v) => set({ mu: v })}
            min={-4}
            max={5}
            step={0.05}
          />
          <NumberField
            label="cavity sd $\sigma$"
            value={state.sd}
            onChange={(v) => set({ sd: v })}
            min={0.3}
            max={3}
            step={0.05}
          />
          <NumberField
            label="threshold $\epsilon$"
            value={state.eps}
            onChange={(v) => set({ eps: v })}
            min={-3}
            max={4}
            step={0.05}
          />
          <NumberField
            label="noise $s$ (0 = hard step)"
            value={state.noise}
            onChange={(v) => set({ noise: v })}
            min={0}
            max={2}
            step={0.05}
          />
        </>
      }
      caption="The cavity $\Gauss(\mu, \sigma^2)$ (grey) is multiplied by the factor $\mathbb{I}(x > \epsilon)$, or by $\Phi((x - \epsilon)/s)$ when the noise $s$ is above zero. Left: the exact tilted density (ink) and the Gaussian $q$ with its mean and variance (blue). Right: the factor (ink) and the Gaussian site $Zq/\text{cavity}$ that EP stores in its place (pink, dashed). Bottom: the functions $v(t)$ (blue) and $w(t)$ (orange) that give the moments, with the current $t = (\mu - \epsilon)/\sqrt{\sigma^2 + s^2}$ marked by ink points. Drag the threshold $\epsilon$ on the left or right chart. Move $\mu$ below $\epsilon$ and the site narrows: it copies the factor only where the cavity has mass."
      readouts={[
        { label: 't', value: formatNumber(r.z) },
        { label: '$Z = \\Phi(t)$', value: formatNumber(r.Z) },
        { label: '$v(t)$, $w(t)$', value: `${formatNumber(vFn(r.z))}, ${formatNumber(wFn(r.z))}` },
        { label: 'q mean, variance', value: `${formatNumber(r.t.mean)}, ${formatNumber(r.t.variance)}` },
        {
          label: 'site mean, variance',
          value: `${formatNumber(r.siteNu / r.siteTau)}, ${formatNumber(1 / r.siteTau)}`,
        },
      ]}
    >
      <div className="flex flex-col gap-4">
        <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
          <ResponsiveChart aspect={360 / 280} build={buildDensities} overlay={epsHandle} />
          <ResponsiveChart aspect={360 / 280} build={buildFactors} overlay={epsHandle} />
        </div>
        <ResponsiveChart aspect={720 / 220} build={buildVw} />
      </div>
    </FigureFrame>
  )
}
