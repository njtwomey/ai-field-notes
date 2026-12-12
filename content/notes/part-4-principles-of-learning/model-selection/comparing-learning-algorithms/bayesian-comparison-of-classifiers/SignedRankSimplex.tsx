import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines, points, referenceLines } from 'omai-render/charts'
import { extentOf, padRange, type Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { normal } from 'omai-engine/dists'
import { keyFromPath, normal as normalDraws } from 'omai-engine/random'
import { wilcoxon } from 'omai-engine/stats/tests'
import { item, toFlat } from 'omai-engine/tensor'
import { signedRank, signedRankWeights } from '../_shared/signedRank'

const fmt = (v: number) => (Number.isFinite(v) ? formatNumber(Number(v.toPrecision(3))) : '—')
/** Posterior draws of the Dirichlet weights, and how many of them are drawn on the triangle. */
const SAMPLES = 10000
const SHOWN = 3000
const MAX_ROPE = 0.05
const H = Math.sqrt(3) / 2
/**
 * A point (θ_left, θ_rope, θ_right) of the simplex drawn in the plane: B practically better at the bottom left, A at
 * the bottom right, practical equivalence at the top.
 */
const place = (_left: number, rope: number, right: number): [number, number] => [right + rope / 2, H * rope]
const CENTRE = place(1 / 3, 1 / 3, 1 / 3)
const EDGES = [place(1, 0, 0), place(0, 0, 1), place(0, 1, 0), place(1, 0, 0)]
/** The borders between the three regions, where two of the θs are equal and largest. */
const BORDERS = [place(0.5, 0, 0.5), place(0.5, 0.5, 0), place(0, 0.5, 0.5)]
const CORNERS = [
  { at: place(1, 0, 0), text: 'B better', position: 'bottom' as const },
  { at: place(0, 0, 1), text: 'A better', position: 'bottom' as const },
  { at: place(0, 1, 0), text: 'equivalent', position: 'top' as const },
]

/** A range that only grows while `key` stays the same, and starts again from `fit` when it changes. */
function useHeldRange(fit: readonly [number, number], key: string): [number, number] {
  const [held, setHeld] = useState({ key, range: [fit[0], fit[1]] as [number, number] })
  const next: [number, number] =
    held.key === key ? [Math.min(held.range[0], fit[0]), Math.max(held.range[1], fit[1])] : [fit[0], fit[1]]
  if (held.key !== key || next[0] !== held.range[0] || next[1] !== held.range[1]) setHeld({ key, range: next })
  return next
}

/**
 * The Bayesian signed-rank test on accuracy differences over q data sets: the differences with a draggable rope, and
 * the posterior draws of (θ_left, θ_rope, θ_right) on the simplex beside the true point.
 */
export function SignedRankSimplex() {
  const tk = useTokens()
  const [q, setQ] = useState(30)
  const [delta, setDelta] = useState(0.005)
  const [tau, setTau] = useState(0.01)
  const [rope, setRope] = useState(0.01)
  const [seed, setSeed] = useState(1)
  const z = useMemo(
    () => toFlat(normalDraws(keyFromPath(0, `comparing/signed-rank/${seed}`), [q], { loc: delta, scale: tau })),
    [q, delta, tau, seed],
  )
  // The Dirichlet weights: s on z₀ = 0, 1 on each difference; drawn once per data set, not per rope.
  const W = useMemo(
    () => signedRankWeights(q, keyFromPath(0, `comparing/signed-rank/${seed}`, 'posterior'), SAMPLES),
    [q, seed],
  )
  const r = useMemo(() => {
    const test = signedRank(z, W, rope)
    const shown = Array.from({ length: SHOWN }, (_, k) =>
      place(test.draws[3 * k], test.draws[3 * k + 1], test.draws[3 * k + 2]),
    )
    return { ...test, x: shown.map((p) => p[0]), y: shown.map((p) => p[1]) }
  }, [z, W, rope])
  const frequentist = useMemo(() => wilcoxon(z).pValue, [z])
  // The truth: θ for the distribution the differences are drawn from. The mean of two independent draws from
  // N(δ, τ²) is N(δ, τ²/2).
  const truth = useMemo(() => {
    const pairMean = normal(delta, tau / Math.SQRT2)
    const left = item(pairMean.cdf(-rope))
    const right = 1 - item(pairMean.cdf(rope))
    return { left, rope: 1 - left - right, right }
  }, [delta, tau, rope])
  const truePoint = place(truth.left, truth.rope, truth.right)
  const zRange = useHeldRange(padRange(extentOf([...z, -rope, rope]) ?? [-0.05, 0.05], 0.05), `${q}/${seed}`)
  const buildDifferences = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([{ name: 'difference z_i', x: z, y: z.map((_, i) => i + 1), colour: tk.tab0, size: 5 }]),
          referenceLines({ x: [-rope] }, { colour: tk.muted, dash: 'dashed' }),
          referenceLines({ x: [0] }, { colour: tk.muted, dash: 'solid' }),
        ],
        {
          figure: fig,
          title: 'differences over data sets',
          x: { label: 'accuracy difference z_i, A minus B', limits: zRange },
          y: { label: 'data set i', limits: [0, q + 1], format: (v) => (Number.isInteger(v) ? String(v) : '') },
        },
      ),
    [z, rope, q, zRange, tk],
  )
  const buildSimplex = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([{ name: 'posterior draw', x: r.x, y: r.y, colour: tk.tab0, size: 2, opacity: 0.35, outline: false }]),
          lines([
            { name: 'simplex', x: EDGES.map((p) => p[0]), y: EDGES.map((p) => p[1]), colour: tk.muted, width: 1.5 },
            {
              name: 'region borders',
              x: BORDERS.flatMap((p) => [CENTRE[0], p[0], NaN]),
              y: BORDERS.flatMap((p) => [CENTRE[1], p[1], NaN]),
              colour: tk.muted,
              width: 1,
              dash: 'dashed',
            },
          ]),
          points([{ name: 'true θ', x: [truePoint[0]], y: [truePoint[1]], colour: tk.fg, size: 9 }]),
          points(
            CORNERS.map((c) => ({
              x: [c.at[0]],
              y: [c.at[1]],
              labels: [c.text],
              labelPosition: c.position,
              labelColour: tk.fg,
              symbol: 'none',
            })),
          ),
        ],
        {
          figure: fig,
          title: 'posterior on the simplex',
          aspect: 'equal',
          x: { limits: [-0.05, 1.25], show: false },
          y: { limits: [-0.1, H + 0.1], show: false },
        },
      ),
    [r, truePoint, tk],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The Bayesian signed-rank test on the simplex"
      caption={`Left: the difference in accuracy between learners A and B on each of q data sets, drawn from a normal distribution with mean δ and standard deviation τ, with the rope [−r, r] between the dashed lines; drag the right line to resize the rope. Right: ${SHOWN} of ${SAMPLES} posterior draws of (θ_left, θ_rope, θ_right) on the triangle, where θ_left is the probability that the mean of two differences falls below −r, θ_rope that it falls inside the rope and θ_right that it falls above r. A corner is certainty about one outcome; the three lines from the centre split the triangle by which θ is largest, and the posterior probability of each outcome is the share of draws in its region. The large point is the true θ of the normal distribution the differences come from. The defaults are a small consistent advantage for A: the frequentist signed-rank test rejects equality, while the Bayesian test finds the two practically equivalent.`}
      controls={
        <>
          <NumberField
            label="data sets q"
            value={q}
            onChange={setQ}
            min={5}
            max={100}
            integer
            ladder={[10, 30, 54]}
            slider={false}
          />
          <NumberField
            label="mean difference δ, A minus B"
            value={delta}
            onChange={setDelta}
            min={-0.03}
            max={0.03}
            step={0.001}
            slider={false}
          />
          <NumberField
            label="spread τ over data sets"
            value={tau}
            onChange={setTau}
            min={0.002}
            max={0.05}
            step={0.001}
            slider={false}
          />
          <NumberField
            label="rope half-width r"
            value={rope}
            onChange={setRope}
            min={0}
            max={MAX_ROPE}
            ladder={[0, 0.01, 0.02]}
            slider={false}
          />
          <NumberField label="draw" value={seed} onChange={setSeed} min={1} max={999} integer slider={false} />
        </>
      }
      readouts={[
        { label: 'posterior: B practically better', value: fmt(r.pLeft) },
        { label: 'posterior: practically equivalent', value: fmt(r.pRope) },
        { label: 'posterior: A practically better', value: fmt(r.pRight) },
        {
          label: 'true θ (left, rope, right) from N(δ, τ²)',
          value: `${fmt(truth.left)}, ${fmt(truth.rope)}, ${fmt(truth.right)}`,
        },
        { label: 'frequentist signed-rank test: p', value: fmt(frequentist) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          aspect={1}
          build={buildDifferences}
          overlay={
            <DraggableLine
              axis="x"
              value={rope}
              onChange={(v) => setRope(Math.min(MAX_ROPE, Math.max(0, v)))}
              min={0}
              max={MAX_ROPE}
              label="rope"
            />
          }
        />
        <ResponsiveChart className="min-w-0" square build={buildSimplex} />
      </div>
    </FigureFrame>
  )
}
