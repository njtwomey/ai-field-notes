import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import { extentOf, unionRange, type Range } from 'omai-render/figure'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import type { Tokens } from 'omai-render/theme'
import { linspace, toFlat } from 'omai-engine/tensor'

// Minimal sample sizes: a line, a homography, the seven- and eight-point fundamental matrix.
const MODELS = [
  { s: 2, name: '$s = 2$ (line)' },
  { s: 4, name: '$s = 4$ (homography)' },
  { s: 7, name: '$s = 7$ (fundamental, 7-point)' },
  { s: 8, name: '$s = 8$ (fundamental, 8-point)' },
]

const iterations = (p: number, w: number, s: number) => Math.log(1 - p) / Math.log(1 - w ** s)
const W = toFlat(linspace(0.1, 0.95, 120))

const slotColour = (t: Tokens, k: number): string =>
  [t.tab0, t.tab1, t.tab2, t.tab3, t.tab4, t.tab5, t.tab6, t.tab7][k] ?? t.fg

/** Whole decades around the positive values, grown and never shrunk as p changes. */
function useHeldDecades(values: readonly number[]): Range {
  const [lo, hi] = extentOf(values.filter((v) => v > 0)) ?? [1, 10]
  const fit: Range = [10 ** Math.floor(Math.log10(lo)), 10 ** Math.ceil(Math.log10(hi))]
  const [held, setHeld] = useState<Range>(fit)
  const next = unionRange([held, fit]) ?? fit
  if (next[0] !== held[0] || next[1] !== held[1]) setHeld(next)
  return next
}

/** RANSAC iterations needed to draw one all-inlier sample with probability p, against the inlier ratio w. */
export function RansacIterations() {
  const tk = useTokens()
  const { values, set } = useParams({ w: 0.5, p: 0.99 })

  const curves = useMemo(() => MODELS.map((m) => W.map((wi) => Math.max(1, iterations(values.p, wi, m.s)))), [values.p])
  const yRange = useHeldDecades(curves.flat())
  const build = useCallback(
    (fig: Figure) =>
      cartesian([lines(MODELS.map((m, i) => ({ name: m.name, x: W, y: curves[i], colour: slotColour(tk, i) })))], {
        figure: fig,
        x: { label: 'inlier ratio $w$', limits: [0.1, 0.95] },
        y: { label: 'samples $N$', scale: 'log', limits: yRange },
      }),
    [curves, yRange, tk],
  )
  const snap = (v: number) => Number((Math.round(v / 0.01) * 0.01).toFixed(2))

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="How many RANSAC samples are enough"
      caption="The number of random minimal samples $N = \log(1 - p) / \log(1 - w^s)$ needed to draw at least one sample of $s$ inliers with probability $p$, when a fraction $w$ of the correspondences are inliers. Drag the red vertical line to set $w$. The cost explodes as $w$ falls, and faster for larger $s$: at $w = 0.3$ and $p = 0.99$ a homography needs about 566 samples and an 8-point fundamental matrix about 70,000."
      controls={
        <>
          <NumberField
            label="inlier ratio $w$"
            value={values.w}
            onChange={(v) => set({ w: v })}
            min={0.1}
            max={0.95}
            step={0.01}
            format={(v) => v.toFixed(2)}
          />
          <NumberField
            label="success probability $p$"
            value={values.p}
            onChange={(v) => set({ p: v })}
            min={0.9}
            max={0.999}
            step={0.001}
            format={(v) => v.toFixed(3)}
          />
        </>
      }
      readouts={MODELS.map((m) => ({
        label: `$N$ for $s = ${m.s}$`,
        value: Math.ceil(iterations(values.p, values.w, m.s)).toLocaleString('en-GB'),
      }))}
    >
      <ResponsiveChart
        aspect={720 / 280}
        narrowAspect={1.4}
        label="RANSAC iterations against inlier ratio"
        build={build}
        overlay={
          <DraggableLine
            colour={tk.tab7}
            axis="x"
            value={values.w}
            onChange={(v) => set({ w: snap(v) })}
            min={0.1}
            max={0.95}
            step={0.01}
            label="$w$"
          />
        }
      />
    </FigureFrame>
  )
}
