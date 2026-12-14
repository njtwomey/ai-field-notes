import { useCallback, useMemo, useState } from 'react'
import { band, cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { ndtr } from 'omai-engine/numerics/special'
import { item, linspace, toFlat } from 'omai-engine/tensor'

/** The largest value seen so far (an axis top that only grows, so dragging does not rescale the chart). */
function useHeldTop(peak: number): number {
  const [held, setHeld] = useState(peak)
  if (peak > held) setHeld(peak)
  return Math.max(held, peak)
}

const snapD = (v: number) => Math.min(0.5, Math.max(0.01, Number((Math.round(v / 0.005) * 0.005).toFixed(3))))

const X = toFlat(linspace(-3, 5, 241))
const D_GRID = toFlat(linspace(0.005, 0.5, 100))
const logit = (p: number) => Math.log(p / (1 - p))

/**
 * Chow's reject option on a binormal problem: x is N(0, 1) for negatives and N(sep, 1) for positives, equal priors, so
 * the posterior is p(x) = σ(sep·x − sep²/2). A case is rejected when max(p, 1 − p) < 1 − d. The left chart shows the
 * posterior with the reject band; the right chart is the error-reject curve traced by varying d.
 */
export function RejectBand() {
  const { values: state, set } = useParams({ d: 0.2, sep: 2 })

  // Scores where the posterior equals d and 1 − d.
  const rejectBand = (dd: number, s: number) => {
    const lo = (logit(dd) + (s * s) / 2) / s
    const hi = (logit(1 - dd) + (s * s) / 2) / s
    return { lo, hi }
  }
  const rates = (dd: number, s: number) => {
    const { lo, hi } = rejectBand(dd, s)
    const error = 0.5 * (1 - item(ndtr(hi))) + 0.5 * item(ndtr(lo - s))
    const reject = 0.5 * (item(ndtr(hi)) - item(ndtr(lo))) + 0.5 * (item(ndtr(hi - s)) - item(ndtr(lo - s)))
    return { error, reject, lo, hi }
  }

  const post = useMemo(
    () => X.map((x) => 1 / (1 + Math.exp(-(state.sep * x - (state.sep * state.sep) / 2)))),
    [state.sep],
  )
  const curve = useMemo(() => {
    const pts = D_GRID.map((dd) => rates(dd, state.sep))
    return { reject: pts.map((q) => q.reject), error: pts.map((q) => q.error) }
  }, [state.sep])
  const at = rates(state.d, state.sep)

  const errorTop = useHeldTop(Math.max(...curve.error))
  // The band is clipped to the plotted range of x.
  const bandLo = Math.max(-3, Math.min(5, at.lo))
  const bandHi = Math.max(-3, Math.min(5, at.hi))

  const t = useTokens()
  const buildPosterior = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'posterior', x: X, y: post, colour: t.tab0, width: 2 }]),
          band([{ name: 'reject band', x: [bandLo, bandHi], lower: [0, 0], upper: [1, 1], colour: t.tab2 }]),
          lines([
            { name: '$d$', x: [-3, 5], y: [state.d, state.d], colour: t.muted, width: 1, opacity: 0.7, dash: 'dashed' },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'score $x$', limits: [-3, 5] },
          y: { label: '$P(y = 1 \\mid x)$', limits: [0, 1] },
        },
      ),
    [post, bandLo, bandHi, state.d, t],
  )
  const buildCurve = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'error-reject curve', x: curve.reject, y: curve.error, colour: t.tab1, width: 2 }]),
          points([{ name: 'current d', x: [at.reject], y: [at.error], colour: t.fg }]),
        ],
        {
          figure: fig,
          x: { label: 'reject rate', limits: [0, 1] },
          y: { label: 'error rate', limits: [0, errorTop * 1.05] },
        },
      ),
    [curve, at.reject, at.error, errorTop, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Rejecting the least certain cases"
      caption="Left: the posterior $P(y = 1 \mid x)$ for two unit-variance Gaussian classes with equal priors. Cases whose larger class probability is below $1 - d$ fall in the shaded band and are rejected. Drag the horizontal line at $1 - d$, or set the rejection cost $d$ in its field. Right: the error rate against the reject rate as $d$ varies from 0.5 (no rejection) towards 0. The ink point is the current $d$; the curve's slope there equals $-d$."
      controls={
        <>
          <NumberField
            label="rejection cost $d$"
            value={state.d}
            onChange={(v) => set({ d: v })}
            min={0.01}
            max={0.5}
            step={0.005}
          />
          <NumberField
            label="class separation"
            value={state.sep}
            onChange={(v) => set({ sep: v })}
            min={0.5}
            max={4}
            step={0.1}
          />
        </>
      }
      readouts={[
        { label: 'reject band on x', value: `[${formatNumber(at.lo)}, ${formatNumber(at.hi)}]` },
        { label: 'error rate', value: formatNumber(at.error) },
        { label: 'reject rate', value: formatNumber(at.reject) },
        { label: 'expected loss', value: formatNumber(at.error + state.d * at.reject) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          aspect={720 / 280}
          narrowAspect={350 / 280}
          build={buildPosterior}
          overlay={
            <DraggableLine
              colour={t.tab3}
              axis="y"
              value={1 - state.d}
              onChange={(y) => set({ d: snapD(1 - y) })}
              min={0.5}
              max={0.99}
              label="accept above $1 - d$"
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={720 / 280} narrowAspect={350 / 280} build={buildCurve} />
      </div>
    </FigureFrame>
  )
}
