import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  alongAxis,
  chain,
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  Player,
  ResponsiveChart,
  useParams,
  usePlayback,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Button } from '@/components/ui/button'
import { grid } from '../_shared/ep'
import { gpcEp, gpcEpPredict, gpcLaplace, seKernel } from '../_shared/gpc'

const XS = grid(-6, 6, 121)
const X_RANGE: [number, number] = [-6, 6]
const F_RANGE: [number, number] = [-6, 6]
const P_RANGE: [number, number] = [-0.05, 1.05]
const INITIAL = [-4, -3.2, -2.5, -1.8, -0.6, 0.3, 1.1, 2, 2.9, 3.6]
const LABELS = [-1, -1, -1, 1, 1, 1, 1, -1, -1, -1]
const SWEEPS = 8
const POINT_LABELS = INITIAL.map((_, i) => `x${i + 1}`)
/** Each labelled point slides sideways at its class's height, 0 or 1. */
const dragAt = (i: number) => chain(alongAxis('x', LABELS[i] > 0 ? 1 : 0), inBox([-5.8, 5.8], [0, 1]))

/**
 * EP for 1-D GP classification, sweep by sweep, against the Laplace approximation. The sites' pseudo-observations
 * ν̃/τ̃ show EP as GP regression on made-up targets with noise variance 1/τ̃.
 */
export function GpcEp() {
  const [xs, setXs] = useState(INITIAL)
  const { values: state, set } = useParams({ ell: 1, sf: 2 })
  const t = useTokens()
  // EP sweeps made: the walk-through position. It counts sweeps, so it keeps its meaning when the inputs change.
  const walk = usePlayback(SWEEPS + 1, { fps: 60 })
  const sweep = walk.frame

  const r = useMemo(() => {
    const k = seKernel(state.ell, state.sf)
    const states = gpcEp(xs, LABELS, k, SWEEPS)
    return {
      states,
      preds: states.map((s) => gpcEpPredict(xs, k, s.tau, s.nu, XS)),
      laplace: gpcLaplace(xs, LABELS, k, XS),
    }
  }, [xs, state.ell, state.sf])

  const site = r.states[sweep]
  const ep = r.preds[sweep]
  const la = r.laplace.predict
  const band = (m: number[], v: number[], sign: 1 | -1) => m.map((mi, i) => mi + sign * 2 * Math.sqrt(v[i]))
  const pseudo = site.tau
    .map((t, i) => ({ x: xs[i], y: t > 0 ? site.nu[i] / t : NaN }))
    .filter((p) => Number.isFinite(p.y))

  const buildLatent = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'EP mean', x: XS, y: ep.mean, colour: t.tab0 },
            { name: 'EP $\\pm$ 2 sd', x: XS, y: band(ep.mean, ep.variance, 1), colour: t.tab0, dash: 'dashed' },
            { name: 'EP $\\pm$ 2 sd', x: XS, y: band(ep.mean, ep.variance, -1), colour: t.tab0, dash: 'dashed' },
            { name: 'Laplace mean', x: XS, y: la.mean, colour: t.tab1 },
            { name: 'Laplace $\\pm$ 2 sd', x: XS, y: band(la.mean, la.variance, 1), colour: t.tab1, dash: 'dashed' },
            { name: 'Laplace $\\pm$ 2 sd', x: XS, y: band(la.mean, la.variance, -1), colour: t.tab1, dash: 'dashed' },
          ]),
          ...(pseudo.length
            ? [
                points([
                  {
                    name: 'site means $\\tilde{\\nu}/\\tilde{\\tau}$',
                    x: pseudo.map((p) => p.x),
                    y: pseudo.map((p) => p.y),
                    colour: t.tab2,
                  },
                ]),
              ]
            : []),
        ],
        { figure: fig, x: { label: '$x$', limits: X_RANGE }, y: { label: 'latent $f$', limits: F_RANGE } },
      ),
    [ep, la, pseudo, t],
  )
  const buildProbability = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'EP', x: XS, y: ep.prob, colour: t.tab0 },
            { name: 'Laplace', x: XS, y: la.prob, colour: t.tab1 },
          ]),
        ],
        { figure: fig, x: { label: '$x$', limits: X_RANGE }, y: { label: '$p(y = +1)$', limits: P_RANGE } },
      ),
    [ep, la, t],
  )
  const at0 = XS.indexOf(0)
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="EP for Gaussian process classification, sweep by sweep"
      caption="Top: the latent function $f$ with dashed $\pm 2$ sd bands under EP after the chosen number of sweeps (blue), and under the Laplace approximation (orange). Press play to run the sweeps; at sweep 0 EP is still the prior. The green dots are the sites' means $\tilde{\nu}/\tilde{\tau}$: EP's posterior is exactly GP regression on these pseudo-targets with noise variances $1/\tilde{\tau}$. Bottom: the predictive probability of class +1. The labelled points (ink) sit at height 0 or 1 by class; drag them sideways. EP's latent function is larger in magnitude than Laplace's, and its probabilities more confident."
      controls={
        <>
          <NumberField
            label="length-scale $\ell$"
            value={state.ell}
            onChange={(v) => set({ ell: v })}
            min={0.3}
            max={3}
            step={0.05}
          />
          <NumberField
            label="signal sd $\sigma_f$"
            value={state.sf}
            onChange={(v) => set({ sf: v })}
            min={0.5}
            max={5}
            step={0.1}
          />
          <div className="w-full">
            <Player controller={walk} stamp={(k) => `${k} of ${SWEEPS} EP sweeps`} />
          </div>
          <Button variant="outline" size="sm" onClick={() => setXs(INITIAL)}>
            Reset points
          </Button>
        </>
      }
      readouts={[
        {
          label: '$f(0)$: EP mean, sd',
          value: `${formatNumber(ep.mean[at0])}, ${formatNumber(Math.sqrt(ep.variance[at0]))}`,
        },
        {
          label: 'Laplace mean, sd',
          value: `${formatNumber(la.mean[at0])}, ${formatNumber(Math.sqrt(la.variance[at0]))}`,
        },
        {
          label: '$p(y = +1 \\mid x = 0)$: EP, Laplace',
          value: `${formatNumber(ep.prob[at0])}, ${formatNumber(la.prob[at0])}`,
        },
      ]}
    >
      <div className="flex flex-col gap-2">
        <ResponsiveChart aspect={720 / 300} build={buildLatent} />
        <ResponsiveChart
          aspect={720 / 240}
          build={buildProbability}
          overlay={
            <DraggablePoints
              points={xs.map((x, i): [number, number] => [x, LABELS[i] > 0 ? 1 : 0])}
              constrainEach={dragAt}
              labels={POINT_LABELS}
              colour={t.tab3}
              onChange={(pts) => setXs(pts.map((p) => Math.round(p[0] * 20) / 20))}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
