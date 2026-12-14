import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Choice } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { normal } from 'omai-engine/dists'
import { relativeEntropy } from 'omai-engine/information'
import { normalPdf } from 'omai-engine/numerics/special'
import { item, linspace, toFlat } from 'omai-engine/tensor'

type View = 'fit' | 'pair'

const XS = toFlat(linspace(-14, 14, 1121))
const DX = XS[1] - XS[0]
/** Densities below this count as zero inside logarithms, so the numerical integrals stay finite. */
const FLOOR = 1e-300

const gauss = (m: number, s: number) => toFlat(normal(m, s).prob(XS))

/** ∫ a log(a / b) dx on the grid: the relative entropy of the grid densities, weighted by the spacing. */
const kl = (a: number[], b: number[]): number =>
  item(
    relativeEntropy(
      a,
      b.map((v) => Math.max(v, FLOOR)),
      { normalise: false },
    ),
  ) * DX

/** KL(N(m1, s1²) ‖ N(m2, s2²)) in closed form. */
const klGauss = (m1: number, s1: number, m2: number, s2: number) =>
  Math.log(s2 / s1) + (s1 * s1 + (m1 - m2) ** 2) / (2 * s2 * s2) - 0.5

/**
 * Reverse-KL fit of a Gaussian to p by grid search, then a finer search around the best point. The target is
 * symmetric, so only means m ≥ 0 are searched; the mirror image is an equally good fit. KL(q ‖ p) is computed as
 * −H(q) − E_q[log p], with the Gaussian entropy in closed form.
 */
function reverseFit(p: number[], separation: number): { m: number; s: number } {
  const logP = p.map((v) => Math.log(Math.max(v, FLOOR)))
  const reverseKl = (m: number, s: number) => {
    let cross = 0
    gauss(m, s).forEach((q, i) => (cross += q * logP[i]))
    return -0.5 * Math.log(2 * Math.PI * Math.E * s * s) - cross * DX
  }
  let best = { m: 0, s: 1, value: Infinity }
  const search = (ms: number[], ss: number[]) => {
    for (const m of ms)
      for (const s of ss) {
        const value = reverseKl(m, s)
        if (value < best.value) best = { m, s, value }
      }
  }
  search(toFlat(linspace(0, separation + 1, 25)), toFlat(linspace(0.3, 2 + separation, 25)))
  const { m, s } = best
  search(toFlat(linspace(Math.max(0, m - 0.2), m + 0.2, 21)), toFlat(linspace(Math.max(0.2, s - 0.2), s + 0.2, 21)))
  return best
}

const VIEWS: { value: View; label: string }[] = [
  { value: 'fit', label: 'fit a Gaussian' },
  { value: 'pair', label: 'two Gaussians' },
]

/**
 * Two views of KL's asymmetry. "fit": the best Gaussian for a two-component mixture under forward and reverse KL.
 * "pair": two Gaussians with the divergence computed in both directions.
 */
export function KlAsymmetry() {
  const { values, set } = useParams({ view: 'fit' as View, separation: 2.5, mu2: 1, sigma2: 0.6 })
  const tokens = useTokens()
  const { view, separation, mu2, sigma2 } = values

  const fit = useMemo(() => {
    const left = toFlat(normalPdf(XS.map((x) => x + separation)))
    const p = toFlat(normalPdf(XS.map((x) => x - separation))).map((v, i) => 0.5 * v + 0.5 * left[i])
    // Forward KL over Gaussians is minimised by matching the mean and variance of p.
    const forward = { m: 0, s: Math.sqrt(1 + separation * separation) }
    const reverse = reverseFit(p, separation)
    const qf = gauss(forward.m, forward.s)
    const qr = gauss(reverse.m, reverse.s)
    return {
      p,
      qf,
      qr,
      forward,
      reverse,
      table: { ff: kl(p, qf), fr: kl(qf, p), rf: kl(p, qr), rr: kl(qr, p) },
    }
  }, [separation])

  const pair = useMemo(() => {
    return { p: gauss(0, 1), q: gauss(mu2, sigma2), pq: klGauss(0, 1, mu2, sigma2), qp: klGauss(mu2, sigma2, 0, 1) }
  }, [mu2, sigma2])

  const shown = view === 'fit' ? [fit.p, fit.qf, fit.qr] : [pair.p, pair.q]
  // The density axis only grows.
  const top = useHeldTop(Math.max(...shown.map((d) => Math.max(...d))))

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(
            view === 'fit'
              ? [
                  { name: 'target p (mixture)', x: XS, y: fit.p, area: true, colour: tokens.tab0 },
                  { name: 'q minimising KL(p ‖ q)', x: XS, y: fit.qf, colour: tokens.tab1 },
                  { name: 'q minimising KL(q ‖ p)', x: XS, y: fit.qr, colour: tokens.tab2, dash: 'dashed' },
                ]
              : [
                  { name: 'p = N(0, 1)', x: XS, y: pair.p, area: true, colour: tokens.tab0 },
                  { name: 'q', x: XS, y: pair.q, colour: tokens.tab1 },
                ],
          ),
        ],
        { figure: fig, x: { label: 'x', limits: [-7, 7] }, y: { label: 'density', limits: [0, top * 1.05] } },
      ),
    [view, fit, pair, top, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Forward and reverse KL"
      caption={
        view === 'fit'
          ? 'The target $p$ (shaded) is an equal mixture of two unit Gaussians. The best single Gaussian under forward $\\mathrm{KL}(p \\,\\|\\, q)$ (orange) matches the mean and variance of $p$ and covers both modes. Under reverse $\\mathrm{KL}(q \\,\\|\\, p)$ the best Gaussian (dashed green) sits on one mode, because $q$ is penalised for mass where $p$ is small but not for missing a mode. Separate the modes to see the two fits diverge.'
          : '$p$ is a standard Gaussian (shaded) and $q$ is another Gaussian. The two directions of KL differ. A $q$ narrower than $p$ makes $\\mathrm{KL}(p \\,\\|\\, q)$ grow quickly, because $p$ puts mass where $q$ is tiny.'
      }
      controls={
        <>
          <Choice label="view" value={view} options={VIEWS} onChange={(v) => set({ view: v })} />
          {view === 'fit' ? (
            <NumberField
              label="mode separation d (modes at ±d)"
              value={separation}
              onChange={(v) => set({ separation: v })}
              min={0}
              max={4}
              step={0.1}
            />
          ) : (
            <>
              <NumberField
                label="mean of q"
                value={mu2}
                onChange={(v) => set({ mu2: v })}
                min={-3}
                max={3}
                step={0.1}
              />
              <NumberField
                label="standard deviation of q"
                value={sigma2}
                onChange={(v) => set({ sigma2: v })}
                min={0.2}
                max={3}
                step={0.05}
              />
            </>
          )}
        </>
      }
      readouts={
        view === 'fit'
          ? [
              {
                label: 'forward fit',
                value: `N(0, ${formatNumber(fit.forward.s)}²): KL(p‖q) ${formatNumber(fit.table.ff)}, KL(q‖p) ${formatNumber(fit.table.fr)}`,
              },
              {
                label: 'reverse fit',
                value: `N(${formatNumber(fit.reverse.m)}, ${formatNumber(fit.reverse.s)}²): KL(p‖q) ${formatNumber(fit.table.rf)}, KL(q‖p) ${formatNumber(fit.table.rr)}`,
              },
            ]
          : [
              { label: 'KL(p ‖ q)', value: formatNumber(pair.pq) },
              { label: 'KL(q ‖ p)', value: formatNumber(pair.qp) },
            ]
      }
    >
      <ResponsiveChart aspect={2.4} narrowAspect={1.5} build={build} />
    </FigureFrame>
  )
}

/** The largest value seen so far: an axis limit that only grows. */
function useHeldTop(peak: number): number {
  const [held, setHeld] = useState(peak)
  if (peak > held) setHeld(peak)
  return Math.max(held, peak)
}
