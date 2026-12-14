import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  useParams,
  usePlayback,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'

const GAMMA_MIN = 0.05
const GAMMA_MAX = 0.5

/** Vertical or horizontal segments as one curve, broken by NaN between them. */
const segments = (segs: readonly { from: readonly [number, number]; to: readonly [number, number] }[]) => ({
  x: segs.flatMap((sg) => [sg.from[0], sg.to[0], NaN]),
  y: segs.flatMap((sg) => [sg.from[1], sg.to[1], NaN]),
})

/**
 * The witness construction that shows non-decreasing functions from [0, 1] to [0, 1] γ-shatter ⌊1/(2γ)⌋ points:
 * witnesses r_i = (2i − 1)γ, and for each pattern the function sits at r_i + γ or r_i − γ, which never decreases.
 */
export function FatShatteringMonotone() {
  const t = useTokens()
  const { values: knobs, set } = useParams({ gamma: 0.1 })
  const gamma = knobs.gamma
  const d = Math.floor(1 / (2 * gamma) + 1e-9)
  const patterns = 2 ** d
  const walk = usePlayback(patterns, { fps: 60 })
  const pattern = Math.min(walk.frame, patterns - 1)
  const bits = Array.from({ length: d }, (_, i) => (pattern >> i) & 1)

  // The construction from the note: point i (1-based) at x = i/(d + 1), witness (2i − 1)γ, value r ± γ by the pattern.
  const xs = bits.map((_, i) => (i + 1) / (d + 1))
  const witnesses = bits.map((_, i) => (2 * i + 1) * gamma)
  const values = bits.map((b, i) => witnesses[i] + (b ? gamma : -gamma))
  const stepX = [0, ...xs.flatMap((x, i) => [x, i + 1 < d ? xs[i + 1] : 1])]
  const stepY = [values[0], ...values.flatMap((v) => [v, v])]
  const bands = xs.map((x, i) => ({ from: [x, witnesses[i] - gamma] as const, to: [x, witnesses[i] + gamma] as const }))
  const ticks = xs.map((x, i) => ({ from: [x - 0.02, witnesses[i]] as const, to: [x + 0.02, witnesses[i]] as const }))
  const above = bits.flatMap((b, i) => (b ? [i] : []))
  const below = bits.flatMap((b, i) => (b ? [] : [i]))

  // Rebuilt every render: the step function follows the playing pattern frame by frame.
  const build = (fig: Figure) =>
    cartesian(
      [
        lines([
          { name: 'witness bands', ...segments(bands), colour: t.muted, width: 6, opacity: 0.7 },
          { name: 'witnesses', ...segments(ticks), colour: t.muted, width: 2, opacity: 0.7 },
          { name: 'f', x: stepX, y: stepY, colour: t.fg, width: 2 },
        ]),
        ...(above.length > 0
          ? [
              points([
                {
                  name: 'above rᵢ + γ',
                  x: above.map((i) => xs[i]),
                  y: above.map((i) => values[i]),
                  colour: t.tab1,
                  size: 12,
                },
              ]),
            ]
          : []),
        ...(below.length > 0
          ? [
              points([
                {
                  name: 'below rᵢ − γ',
                  x: below.map((i) => xs[i]),
                  y: below.map((i) => values[i]),
                  colour: t.tab0,
                  size: 12,
                },
              ]),
            ]
          : []),
      ],
      { figure: fig, x: { label: 'x', limits: [0, 1] }, y: { label: 'f(x)', limits: [0, 1] } },
    )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Non-decreasing functions fat-shatter $\lfloor 1/(2\gamma) \rfloor$ points"
      playback={walk}
      controls={
        <>
          <NumberField
            label="margin γ"
            value={gamma}
            onChange={(v) => set({ gamma: v })}
            min={GAMMA_MIN}
            max={GAMMA_MAX}
            step={0.01}
          />
          <div className="w-full">
            <Player
              controller={walk}
              stamp={(p) => `pattern b = ${Array.from({ length: d }, (_, i) => (p >> i) & 1).join('')}`}
            />
          </div>
        </>
      }
      readouts={[
        { label: 'points shattered ⌊1/(2γ)⌋', value: formatNumber(d) },
        { label: 'patterns 2ᵈ', value: formatNumber(patterns) },
        { label: 'pattern b', value: bits.join('') },
      ]}
      caption="Each grey bar is a witness band from $r_i - \gamma$ to $r_i + \gamma$ around the witness $r_i = (2i - 1)\gamma$ (short tick). For pattern $b$ the non-decreasing step function (ink) sits on the top of band $i$ where $b_i = 1$ (orange point) and on the bottom where $b_i = 0$ (blue point). Consecutive bands touch, so every pattern is non-decreasing, and the bands fill $[0, 1]$ exactly when $d = \lfloor 1/(2\gamma) \rfloor$: one more point would need a band beyond 1. Play through the patterns, and drag the top of the first band (the $\gamma$ handle) to change the margin."
    >
      <ResponsiveChart
        aspect={720 / 320}
        narrowAspect={1.2}
        build={build}
        overlay={
          <DraggableLine
            colour={t.tab2}
            axis="y"
            value={2 * gamma}
            onChange={(y) => set({ gamma: Math.round(Math.max(GAMMA_MIN, Math.min(GAMMA_MAX, y / 2)) * 100) / 100 })}
            min={2 * GAMMA_MIN}
            max={2 * GAMMA_MAX}
            label="γ"
          />
        }
      />
    </FigureFrame>
  )
}
