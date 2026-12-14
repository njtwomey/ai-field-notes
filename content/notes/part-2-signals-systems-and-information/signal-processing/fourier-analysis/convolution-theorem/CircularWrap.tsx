import { useCallback, useMemo } from 'react'
import { cartesian, points, columns } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { convolve } from 'omai-engine/numerics/convolution'
import { toFlat } from 'omai-engine/tensor'

const X = [1, 1, 1, 1, 1, 1]
const H = [1, 0.75, 0.5, 0.25]
const LINEAR = toFlat(convolve(X, H))
const LINEAR_N = LINEAR.map((_, i) => i)
/** Circular convolution of length N: indices wrap modulo N, so the tail of the linear result folds onto the start. */
const circular = (n: number) => {
  const out = new Array(n).fill(0)
  X.forEach((xv, i) => H.forEach((hv, j) => (out[(i + j) % n] += xv * hv)))
  return out
}

/**
 * Multiplying N-point DFTs convolves circularly. With N ≥ |x| + |h| − 1 = 9 the result equals linear convolution;
 * shorter N wraps the tail around.
 */
export function CircularWrap() {
  const tk = useTokens()
  const { values, set } = useParams({ n: 6 })
  const circ = useMemo(() => circular(values.n), [values.n])
  const error = LINEAR.reduce((s, v, i) => s + Math.abs(v - (i < values.n ? circ[i] : 0)), 0)

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          columns([
            { x: LINEAR_N, height: LINEAR, width: 0.8, name: 'linear convolution', colour: tk.tab0, opacity: 1 },
          ]),
          points([{ name: `circular, N = ${values.n}`, x: circ.map((_, i) => i), y: circ, colour: tk.fg, size: 9 }]),
        ],
        { figure: fig, x: { label: 'n', limits: [-0.5, 11.5] }, y: { label: 'value', limits: [0, 5] } },
      ),
    [circ, values.n, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Circular convolution wraps around"
      caption="A length-6 sequence convolved with a length-4 response. Linear convolution has $6 + 4 - 1 = 9$ samples (bars). Multiplying $N$-point DFTs gives circular convolution (ink points): when $N < 9$ the samples past $N$ fold back onto the start and add to them. From $N = 9$ the two agree."
      controls={
        <NumberField
          label="DFT length N"
          value={values.n}
          onChange={(v) => set({ n: v })}
          min={4}
          max={12}
          step={1}
          integer
          format={(v) => String(v)}
        />
      }
      readouts={[
        { label: 'needed N ≥', value: LINEAR.length },
        { label: 'wrapped samples', value: Math.max(0, LINEAR.length - values.n) },
        { label: 'total error vs linear', value: formatNumber(error) },
      ]}
    >
      <ResponsiveChart aspect={720 / 260} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
