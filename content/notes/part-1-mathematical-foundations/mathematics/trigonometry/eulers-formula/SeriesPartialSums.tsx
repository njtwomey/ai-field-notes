import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  NumberField,
  onCircle,
  ResponsiveChart,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { type Arrow, arrows, circle, slotColour, tags, toDegrees } from '../_shared/geometry'

const VIEW: [number, number] = [-4.5, 4.5]
const UNIT = circle(1)
const fmtC = (re: number, im: number) => `${formatNumber(re)} ${im < 0 ? '−' : '+'} ${formatNumber(Math.abs(im))}i`
// iᵏ cycles 1, i, −1, −i.
const DIRECTIONS: [number, number][] = [
  [1, 0],
  [0, 1],
  [-1, 0],
  [0, -1],
]

/**
 * The exponential series of iθ, one term at a time. Term k is (iθ)ᵏ/k!: its direction cycles through 1, i, −1, −i,
 * so the partial sums turn round a square spiral that closes in on cos θ + i sin θ on the unit circle.
 */
export function SeriesPartialSums() {
  const { values, set } = useParams({ theta: 2, n: 5 })
  const { theta, n } = values
  const tokens = useTokens()

  const s = useMemo(() => {
    const steps: { from: [number, number]; to: [number, number]; k: number }[] = []
    const px: number[] = [0]
    const py: number[] = [0]
    let re = 0
    let im = 0
    let term = 1 // θᵏ / k!; the factor iᵏ is the direction cycle
    for (let k = 0; k < n; k++) {
      if (k > 0) term *= theta / k
      const dir = DIRECTIONS[k % 4] ?? [1, 0]
      const next: [number, number] = [re + term * dir[0], im + term * dir[1]]
      steps.push({ from: [re, im], to: next, k })
      re = next[0]
      im = next[1]
      px.push(re)
      py.push(im)
    }
    const err = Math.hypot(re - Math.cos(theta), im - Math.sin(theta))
    return { steps, px, py, re, im, err }
  }, [theta, n])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'unit circle', x: UNIT.x, y: UNIT.y, colour: tokens.muted }]),
          ...arrows(s.steps.map((a): Arrow => ({ from: a.from, to: a.to, colour: slotColour(tokens, a.k % 4) }))),
          points([{ name: 'partial sums', x: s.px, y: s.py, colour: tokens.muted, size: 5 }]),
          tags([[Math.cos(theta), Math.sin(theta)]], ['exp(iθ)'], tokens.fg),
        ],
        {
          figure: fig,
          aspect: 'equal',
          legend: false,
          x: { label: 'real part', limits: VIEW },
          y: { label: 'imaginary part', limits: VIEW },
        },
      ),
    [s, theta, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Summing the exponential series of $i\theta$"
      caption="Each arrow is one term $(i\theta)^k/k!$ of the exponential series, placed tip to tail from 0. Powers of $i$ turn each term a quarter turn from the last: real terms (blue, $k = 0, 4, 8, \dots$), imaginary terms (orange), negative real (green) and negative imaginary (amber). The real terms add up to the series of $\cos\theta$ and the imaginary terms to the series of $\sin\theta$. Increase the number of terms $n$ and the end of the chain closes in on the pink point $\cos\theta + i\sin\theta$ on the unit circle; drag that point to change $\theta$. Larger $|\theta|$ needs more terms, because the terms grow until $k$ passes $|\theta|$ and only then shrink."
      controls={
        <>
          <NumberField
            label="θ (rad)"
            value={theta}
            onChange={(v) => set({ theta: v })}
            min={-Math.PI}
            max={Math.PI}
            step={0.01}
          />
          <NumberField label="terms n" value={n} onChange={(v) => set({ n: v })} min={1} max={20} step={1} integer />
        </>
      }
      readouts={[
        { label: 'θ', value: `${formatNumber(theta)} rad = ${formatNumber(toDegrees(theta))}°` },
        { label: 'partial sum of n terms', value: fmtC(s.re, s.im) },
        { label: 'exp(iθ) = cos θ + i sin θ', value: fmtC(Math.cos(theta), Math.sin(theta)) },
        { label: 'distance between them', value: formatNumber(s.err) },
      ]}
    >
      <div className="mx-auto w-full max-w-lg">
        <ResponsiveChart
          square
          build={build}
          overlay={
            <DraggablePoints
              points={[[Math.cos(theta), Math.sin(theta)]]}
              labels={['exp(iθ)']}
              colour={tokens.tab4}
              constrain={onCircle([0, 0], 1)}
              onChange={(pts) => {
                const p = pts[0]
                if (p !== undefined) set({ theta: Math.round(Math.atan2(p[1], p[0]) * 100) / 100 })
              }}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
