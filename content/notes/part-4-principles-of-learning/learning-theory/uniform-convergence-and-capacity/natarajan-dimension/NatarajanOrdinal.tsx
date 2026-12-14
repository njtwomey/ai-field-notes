import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, Player, ResponsiveChart, useParams, usePlayback, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'

/**
 * The N-shattering of k − 1 points by non-decreasing step functions into k labels: candidate labels i and i + 1 at
 * point i, and for each pattern the step function that picks i + bᵢ, which never decreases.
 */
export function NatarajanOrdinal() {
  const t = useTokens()
  const { values, set } = useParams({ k: 5 })
  const k = values.k
  const d = k - 1
  const patterns = 2 ** d
  const walk = usePlayback(patterns, { fps: 60 })
  const pattern = Math.min(walk.frame, patterns - 1)
  const bits = Array.from({ length: d }, (_, i) => (pattern >> i) & 1)

  // Point i (1-based) at x = i/(d + 1); f₀ gives it label i, f₁ label i + 1, and the pattern picks one.
  const xs = bits.map((_, i) => (i + 1) / (d + 1))
  const f0 = bits.map((_, i) => i + 1)
  const f1 = bits.map((_, i) => i + 2)
  const chosen = bits.map((b, i) => i + 1 + b)
  const stepX = [0, ...xs.flatMap((x, i) => [x, x, i + 1 < d ? xs[i + 1] : 1])]
  const stepY = [1, ...chosen.flatMap((v, i) => [i === 0 ? 1 : chosen[i - 1], v, v])]
  // Rebuilt every render: the chart follows the playing pattern frame by frame.
  const build = (fig: Figure) =>
    cartesian(
      [
        points([
          { name: 'f₀: label i', x: xs, y: f0, colour: t.tab0, size: 10, opacity: 0.75 },
          { name: 'f₁: label i + 1', x: xs, y: f1, colour: t.tab1, size: 10, opacity: 0.75 },
        ]),
        lines([{ name: 'h', x: stepX, y: stepY, colour: t.fg, width: 2 }]),
        points([{ name: 'h(xᵢ)', x: xs, y: chosen, colour: t.fg, size: 12, symbol: 'diamond' }]),
      ],
      { figure: fig, x: { label: 'x', limits: [0, 1] }, y: { label: 'label h(x)', limits: [0.5, k + 0.5] } },
    )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Ordinal thresholds N-shatter $k - 1$ points"
      playback={walk}
      controls={
        <>
          <NumberField
            label="labels k"
            value={k}
            onChange={(v) => set({ k: v })}
            min={3}
            max={10}
            integer
            ladder={[3, 5, 8, 10]}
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
        { label: 'Natarajan dimension k − 1', value: formatNumber(d) },
        { label: 'patterns 2ᵏ⁻¹', value: formatNumber(patterns) },
        { label: 'labels chosen', value: chosen.join(' ') },
      ]}
      caption="Point $i$ has two candidate labels, $f_0(x_i) = i$ (lower marker, blue) and $f_1(x_i) = i + 1$ (upper marker, orange). For each pattern $b$ the step function (ink, with ink diamonds at the points) takes label $i + b_i$ at point $i$. The chosen labels never decrease, so a non-decreasing step function into $\{1, \dots, k\}$ realises every pattern. A $k$-th point would need a chain of $k + 1$ distinct labels. Play through the patterns or change $k$."
    >
      <ResponsiveChart aspect={720 / 300} narrowAspect={1.2} build={build} />
    </FigureFrame>
  )
}
