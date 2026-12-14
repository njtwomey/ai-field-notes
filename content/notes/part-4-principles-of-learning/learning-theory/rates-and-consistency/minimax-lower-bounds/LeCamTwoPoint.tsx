import { useCallback, useMemo } from 'react'
import { binomial } from 'omai-engine/dists'
import { totalVariation } from 'omai-engine/information'
import { klBernoulli } from 'omai-engine/learn'
import { hoeffdingBound } from 'omai-engine/stats'
import { arange, item, toFlat } from 'omai-engine/tensor'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'

const M_MAX = 2000
/** Sample sizes for the right panel: about 60, spread evenly on a log scale. */
const SIZES = Array.from(
  new Set(Array.from({ length: 61 }, (_, i) => Math.max(1, Math.round(Math.exp((i / 60) * Math.log(M_MAX)))))),
)
const fmt = (v: number) => (Number.isFinite(v) ? formatNumber(Number(v.toPrecision(3))) : '—')

/** The two count distributions of m flips of a coin with bias ½ − δ or ½ + δ, and their total variation distance. */
function counts(m: number, delta: number) {
  const k = arange(0, m + 1)
  const p0 = toFlat(binomial(m, 0.5 - delta).prob(k))
  const p1 = toFlat(binomial(m, 0.5 + delta).prob(k))
  return { k: toFlat(k), p0, p1, tv: item(totalVariation(p0, p1)) }
}

/**
 * Le Cam's two-point method on a coin: no estimator of the bias can tell ½ − δ from ½ + δ with error below
 * (1 − TV)/2, where TV is the total variation distance between the two distributions of the sample. The figure draws
 * the two count distributions, whose overlap is 1 − TV, and the lower bound against m beside Hoeffding's upper bound
 * for the sample mean.
 */
export function LeCamTwoPoint() {
  const t = useTokens()
  const { values, set } = useParams({ delta: 0.05, m: 100 })
  const { delta, m } = values

  const curve = useMemo(() => {
    const lower = SIZES.map((n) => (1 - counts(n, delta).tv) / 2)
    const upper = SIZES.map((n) => hoeffdingBound(n, delta))
    return { lower, upper }
  }, [delta])
  const now = useMemo(() => {
    const c = counts(m, delta)
    const overlap = Array.from(c.p0, (v, i) => Math.min(v, c.p1[i]))
    return { ...c, overlap }
  }, [m, delta])
  const kl = m * klBernoulli(0.5 - delta, 0.5 + delta)
  const lowerNow = (1 - now.tv) / 2
  const upperNow = hoeffdingBound(m, delta)

  const buildSamples = useCallback(
    (fig: Figure) => {
      const top = Math.max(...now.p0, ...now.p1)
      return cartesian(
        [
          lines([{ name: 'overlap 1 − TV', x: now.k, y: now.overlap, colour: t.muted, width: 1, area: true }]),
          lines([
            { name: 'p = ½ − δ', x: now.k, y: now.p0, colour: t.tab0, width: 2, markers: m <= 60 },
            { name: 'p = ½ + δ', x: now.k, y: now.p1, colour: t.tab1, width: 2, markers: m <= 60 },
          ]),
        ],
        {
          figure: fig,
          title: 'the two samples',
          x: { label: 'number of heads K', limits: [0, m] },
          y: { label: 'probability', limits: [0, top * 1.05] },
        },
      )
    },
    [now, m, t],
  )
  const buildError = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'lower bound (1 − TV)/2', x: SIZES, y: curve.lower, colour: t.fg, width: 2 },
            { name: 'sample mean (Hoeffding)', x: SIZES, y: curve.upper, colour: t.tab2, width: 2 },
          ]),
        ],
        {
          figure: fig,
          title: 'error against m',
          x: { label: 'flips m', limits: [1, M_MAX], scale: 'log', format: (v) => String(Math.round(v)) },
          y: { label: 'probability of missing p by δ or more', limits: [0, 1] },
        },
      ),
    [curve, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Two coins that m flips cannot tell apart"
      purpose="Le Cam's two-point method: if the samples from two hypotheses overlap, every estimator errs on one of them, with probability at least (1 − TV)/2."
      controls={
        <>
          <NumberField
            label="half-gap δ"
            value={delta}
            onChange={(v) => set({ delta: v })}
            min={0.01}
            max={0.2}
            step={0.01}
          />
          <NumberField
            label="flips m"
            value={m}
            onChange={(v) => set({ m: v })}
            min={1}
            max={M_MAX}
            integer
            ladder={[10, 50, 100, 400]}
          />
        </>
      }
      readouts={[
        { label: 'total variation TV', value: fmt(now.tv) },
        { label: 'KL = m · kl(½ − δ ‖ ½ + δ)', value: fmt(kl) },
        { label: 'lower bound (1 − TV)/2', value: fmt(lowerNow) },
        { label: 'sample mean, Hoeffding bound', value: fmt(Math.min(1, upperNow)) },
      ]}
      caption="A coin has bias $p = \tfrac{1}{2} - \delta$ or $p = \tfrac{1}{2} + \delta$, and an estimator sees $m$ flips. Left: the distributions of the number of heads under the two hypotheses ($p = \tfrac{1}{2} - \delta$ blue, $p = \tfrac{1}{2} + \delta$ orange); the grey shaded overlap has total mass $1 - \mathrm{TV}$. Right: the ink curve is Le Cam's lower bound $(1 - \mathrm{TV})/2$ on the probability that the best estimator misses $p$ by $\delta$ or more, on whichever hypothesis is worse for it; the green curve is Hoeffding's bound $2\exp(-2m\delta^2)$ on that probability for the sample mean, an upper bound on what is achievable. Drag the vertical line to change $m$. At $\delta = 0.05$ the lower bound falls to 0.05 only at m = 269 flips, while Hoeffding's guarantee for the sample mean needs 738; the true minimax sample size lies between."
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={720 / 280} narrowAspect={350 / 280} build={buildSamples} />
        <ResponsiveChart
          className="min-w-0"
          aspect={720 / 280}
          narrowAspect={350 / 280}
          build={buildError}
          overlay={
            <DraggableLine
              colour={t.tab3}
              axis="x"
              value={m}
              onChange={(v) => set({ m: Math.max(1, Math.min(M_MAX, Math.round(v))) })}
              label="m"
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
