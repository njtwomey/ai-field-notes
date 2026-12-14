import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  alongAxis,
  chain,
  DraggablePoints,
  FigureFrame,
  inBox,
  Player,
  ResponsiveChart,
  usePlayback,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { hessian } from 'omai-engine/autodiff'
import { bfgs } from 'omai-engine/optim'
import { add, log, log1p, mul, neg, sigmoid, sub, sum, tensor, toFlat, type Value } from 'omai-engine/tensor'
import { Button } from '@/components/ui/button'
import { grid, normalLogPdf, normalPdf, normaliseOnGrid } from '../_shared/ep'
import { betaLogPdf, mixtureEp, type BetaParams } from '../_shared/mixture'

const INITIAL = [-0.5, 0.3, 1, 2.4, 0.1]
const XS = grid(-4, 6, 201)
const X_RANGE: [number, number] = [-4, 6]
const WS = grid(0.0025, 0.9975, 399)
const W_RANGE: [number, number] = [0, 1]
const Y_LIMITS = { kind: 'auto', includeZero: true } as const
/** Fixed so that a Beta with a < 1 or b < 1, which is infinite at an end, does not flatten the rest. */
const W_Y_RANGE: [number, number] = [0, 4.5]
const SWEEPS = 5
const UPDATES = INITIAL.length * SWEEPS
/** Player frames per site update; the Beta parameters are interpolated in between. */
const PER = 8
const P1 = XS.map((x) => normalPdf(x, 0, 1))
const P2 = XS.map((x) => normalPdf(x, 2, 1))
const LABELS = INITIAL.map((_, i) => `x${i + 1}`)
const DRAG = chain(alongAxis('x', 0), inBox([-3.8, 5.8], [0, 0]))

const betaCurve = (q: BetaParams) => WS.map((w) => Math.exp(betaLogPdf(w, q)))
const summary = (q: BetaParams) => {
  const s = q.a + q.b
  return `Beta(${formatNumber(q.a)}, ${formatNumber(q.b)}), mean ${formatNumber(q.a / s)}`
}

/** Laplace on the logit scale u = log(w/(1 − w)), where the uniform prior on w becomes the density w(1 − w). */
function laplaceLogit(p1: number[], p2: number[]) {
  const a = tensor(p1)
  const b = tensor(p2)
  // −log p(u | data): the mixture likelihood in w = σ(u) plus the log Jacobian log w + log(1 − w).
  const negLogDensity = (u: Value): Value => {
    const w = sigmoid(u)
    return neg(add(sum(log(add(mul(w, a), mul(sub(1, w), b)))), add(sum(log(w)), sum(log1p(neg(w))))))
  }
  const fit = bfgs((x) => negLogDensity(x as Value), [0], { gradTol: 1e-10 })
  const u = toFlat(fit.x as Value)[0]
  const curvature = toFlat(hessian(negLogDensity)(tensor([u])))[0]
  return { u, v: 1 / curvature }
}

/**
 * EP for the weight w of a two-component mixture with known components, with Beta sites. Compares the KL projection
 * (matching E log w and E log(1 − w)) with mean-and-variance matching, the exact posterior and a Laplace approximation
 * on the logit scale.
 */
export function MixtureWeightEp() {
  const [points, setPoints] = useState(INITIAL)
  // The updates are the same for every data set, so dragging a point keeps the frame.
  const playback = usePlayback(UPDATES * PER + 1, { fps: 60 })
  const u = playback.frame / PER
  const step = Math.round(u)
  const t = useTokens()

  const r = useMemo(() => {
    const p1 = points.map((x) => normalPdf(x, 0, 1))
    const p2 = points.map((x) => normalPdf(x, 2, 1))
    const exact = normaliseOnGrid(
      WS,
      WS.map((w) => p1.reduce((s, a, i) => s + Math.log(w * a + (1 - w) * p2[i]), 0)),
    )
    const lap = laplaceLogit(p1, p2)
    const laplace = WS.map((w) => Math.exp(normalLogPdf(Math.log(w / (1 - w)), lap.u, lap.v)) / (w * (1 - w)))
    return {
      exact,
      laplace,
      kl: mixtureEp(p1, p2, SWEEPS, 'kl'),
      moments: mixtureEp(p1, p2, SWEEPS, 'moments'),
    }
  }, [points])

  const prior: BetaParams = { a: 1, b: 1 }
  const at = (steps: typeof r.kl): BetaParams => {
    const k = Math.floor(u)
    const a = k === 0 ? prior : steps[k - 1].q
    const b = k >= UPDATES ? a : steps[k].q
    return { a: a.a + (u - k) * (b.a - a.a), b: a.b + (u - k) * (b.b - a.b) }
  }
  const qKl = at(r.kl)
  const qMom = at(r.moments)
  const buildData = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: '$p_1 = \\Gauss(0, 1)$', x: XS, y: P1, colour: t.tab3 },
            { name: '$p_2 = \\Gauss(2, 1)$', x: XS, y: P2, colour: t.tab4 },
          ]),
        ],
        { figure: fig, x: { label: '$x$', limits: X_RANGE }, y: { label: 'density', limits: Y_LIMITS } },
      ),
    [t],
  )
  const buildPosterior = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'exact', x: WS, y: r.exact.density, colour: t.fg },
            { name: 'EP, KL projection', x: WS, y: betaCurve(qKl), colour: t.tab0 },
            { name: 'EP, mean and variance', x: WS, y: betaCurve(qMom), colour: t.tab1, dash: 'dashed' },
            { name: 'Laplace (logit scale)', x: WS, y: r.laplace, colour: t.tab2, dash: 'dashed' },
          ]),
        ],
        { figure: fig, x: { label: '$w$', limits: W_RANGE }, y: { label: 'density', limits: W_Y_RANGE } },
      ),
    [r, qKl, qMom, t],
  )
  const s = step === 0 ? null : r.kl[step - 1]
  const where = s ? `sweep ${s.sweep + 1}, site ${s.site + 1}` : 'prior'

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="EP for a mixture weight, with a Beta approximation"
      playback={playback}
      caption="Top: the two known components, $p_1$ (amber) and $p_2$ (pink), and the data (dark green); drag the points. A point near 0 favours $p_1$ and raises $w$; a point near 2 lowers it; a point at 1 is equally likely under both and carries no information. Bottom: the posterior of the weight $w$ of $p_1$ as the site updates play, projected onto the Beta family either by the KL projection (blue; matching $\expect \log w$ and $\expect \log(1 - w)$) or by matching the mean and variance (orange, dashed), against the exact posterior (ink) and a Laplace approximation on the logit scale (green, dashed)."
      controls={
        <>
          <Button variant="outline" size="sm" onClick={() => setPoints(INITIAL)}>
            Reset points
          </Button>
          <div className="w-full">
            <Player controller={playback} stamp={(f) => `update ${Math.round(f / PER)} of ${UPDATES}`} />
          </div>
        </>
      }
      readouts={[
        { label: 'position', value: where },
        { label: 'KL projection', value: summary(qKl) },
        { label: 'mean and variance', value: summary(qMom) },
        { label: 'exact mean', value: formatNumber(r.exact.mean) },
      ]}
    >
      <div className="flex flex-col gap-2">
        <ResponsiveChart
          aspect={720 / 200}
          build={buildData}
          overlay={
            <DraggablePoints
              points={points.map((x): [number, number] => [x, 0])}
              constrain={DRAG}
              labels={LABELS}
              colour={t.tab5}
              onChange={(pts) => setPoints(pts.map((p) => Math.round(p[0] * 20) / 20))}
            />
          }
        />
        <ResponsiveChart aspect={720 / 280} build={buildPosterior} />
      </div>
    </FigureFrame>
  )
}
