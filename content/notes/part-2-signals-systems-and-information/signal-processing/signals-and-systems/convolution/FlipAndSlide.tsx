import { useCallback, useMemo, useState } from 'react'
import { cartesian, histogram, points } from 'omai-render/charts'
import { extentOf, type Figure, niceRange, padRange, type Range, unionRange } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { convolve } from 'omai-engine/numerics/convolution'
import { tensor, toFlat } from 'omai-engine/tensor'

// A short input and a decaying impulse response, both starting at index 0.
const X = [1, 2, 1.5, 0.5, -1, -0.5, 0.25]
const H = [1, 0.6, 0.36, 0.216]
const Y = toFlat(convolve(tensor(X), tensor(H)))
const K = Array.from({ length: 16 }, (_, i) => i - 4)
const at = (a: number[], i: number) => (i >= 0 && i < a.length ? a[i] : 0)
const X_AT_K = K.map((k) => at(X, k))
const OUT_INDEX = Y.map((_, i) => i)

/** Bars at integer positions: one bin of width 0.8 around each position (empty bins between). */
const barsAt = (xs: readonly number[], ys: readonly number[], name: string, colour: string) =>
  histogram(xs, { bins: xs.flatMap((k) => [k - 0.4, k + 0.4]), weights: [...ys], name, colour, opacity: 0.85 })

/** An axis range that grows to cover each new fit of the data and never shrinks, so the axis holds still. */
function useHeldRange(fit: Range): Range {
  const [held, setHeld] = useState<Range>(fit)
  const next = unionRange([held, fit]) ?? fit
  if (next[0] !== held[0] || next[1] !== held[1]) setHeld(next)
  return next
}

const fitOf = (vs: readonly number[]): Range => niceRange(padRange(extentOf([0, ...vs]) ?? [0, 1], 0.04))

/**
 * Convolution drawn as flip and slide: h is reversed and shifted to n, multiplied pointwise with x, and the products
 * summed to give y[n]. Step n to build the output one sample at a time.
 */
export function FlipAndSlide() {
  const tk = useTokens()
  const { values, set } = useParams({ n: 3 })
  const { n } = values

  const r = useMemo(() => {
    const flipped = K.map((k) => at(H, n - k))
    const products = K.map((k, i) => at(X, k) * flipped[i])
    return { flipped, products, sum: products.reduce((s, v) => s + v, 0) }
  }, [n])
  const partial = useMemo(() => Y.map((v, i) => (i <= n ? v : 0)), [n])

  const topRange = useHeldRange(fitOf([...X_AT_K, ...r.flipped, ...r.products]))
  const bottomRange = useHeldRange(fitOf([...partial, Y[n]]))

  const buildTop = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          barsAt(K, X_AT_K, 'x[k]', tk.tab0),
          points([{ name: 'h[n − k]', x: K, y: r.flipped, colour: tk.tab1 }]),
          points([{ name: 'product x[k] h[n − k]', x: K, y: r.products, colour: tk.fg }]),
        ],
        { figure: fig, x: { label: 'k', limits: [-4.5, 11.5] }, y: { label: 'value', limits: topRange } },
      ),
    [r, topRange, tk],
  )
  const buildBottom = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          barsAt(OUT_INDEX, partial, 'y[m], m ≤ n', tk.tab0),
          points([{ name: 'y[n]', x: [n], y: [Y[n]], colour: tk.fg }]),
        ],
        { figure: fig, x: { label: 'n', limits: [-4.5, 11.5] }, y: { label: 'y[n]', limits: bottomRange } },
      ),
    [n, partial, bottomRange, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Flip and slide"
      caption="To compute y[n], reverse the impulse response and slide it so its origin sits at n. Multiply it sample by sample with x and add up the products. Step n forward: the reversed response slides right, and each sum gives the next output sample. Drag the line labelled n in the lower chart, or step n with its field."
      controls={
        <NumberField
          label="output index n"
          value={n}
          onChange={(v) => set({ n: v })}
          min={0}
          max={Y.length - 1}
          step={1}
          integer
        />
      }
      readouts={[
        { label: 'n', value: n },
        { label: 'Σ x[k] h[n − k]', value: formatNumber(r.sum) },
        { label: 'output length', value: `${X.length} + ${H.length} − 1 = ${Y.length}` },
      ]}
    >
      <div className="space-y-4">
        <ResponsiveChart aspect={3} narrowAspect={1.6} build={buildTop} />
        <ResponsiveChart
          aspect={3.6}
          narrowAspect={1.9}
          build={buildBottom}
          overlay={
            <DraggableLine
              axis="x"
              value={n}
              onChange={(v) => set({ n: v })}
              min={0}
              max={Y.length - 1}
              step={1}
              label="n"
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
