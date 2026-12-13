import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import { extentOf, type Figure, niceRange, padRange, type Range, unionRange } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { dft } from 'omai-engine/numerics/fourier'
import { dtft } from 'omai-engine/signal'
import { absComplex, linspace, toFlat } from 'omai-engine/tensor'

// A short sequence: a decaying oscillation, 8 samples.
const X = Array.from({ length: 8 }, (_, n) => 0.8 ** n * Math.cos(0.9 * n))
const OMEGA = toFlat(linspace(0, 2 * Math.PI, 721))
// |X(e^{iω})| on the grid: with fs = 2π the DTFT's frequencies are the angular frequencies ω.
const CURVE = toFlat(absComplex(dtft(X, OMEGA, 2 * Math.PI)))
const OMEGA_PI = OMEGA.map((w) => w / Math.PI)

/** An axis range that grows with the data and never shrinks (restarting when `key` changes). */
function useHeld(values: readonly number[], key = ''): Range {
  const fit = niceRange(padRange(extentOf(values) ?? [0, 1], 0.04))
  const [held, setHeld] = useState({ key, range: fit })
  const next = held.key === key ? (unionRange([held.range, fit]) ?? fit) : fit
  if (held.key !== key || next[0] !== held.range[0] || next[1] !== held.range[1]) setHeld({ key, range: next })
  return next
}

/** The N-point DFT of an 8-sample sequence lands exactly on its DTFT at the frequencies 2πk/N. */
export function DftSamplesDtft() {
  const tk = useTokens()
  const { values, set } = useParams({ n: 8 })

  const r = useMemo(() => {
    const padded = [...X, ...Array(values.n - X.length).fill(0)]
    return toFlat(absComplex(dft(padded))).map((m, k) => ({ w: (2 * Math.PI * k) / values.n, m }))
  }, [values.n])

  const yRange = useHeld([0, ...CURVE, ...r.map((p) => p.m)])
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'DTFT $|X(e^{i\\omega})|$', x: OMEGA_PI, y: CURVE, colour: tk.tab0 }]),
          points([
            {
              name: `${values.n}-point DFT $|X[k]|$`,
              x: r.map((p) => p.w / Math.PI),
              y: r.map((p) => p.m),
              colour: tk.fg,
            },
          ]),
        ],
        { figure: fig, x: { label: '$\\omega / \\pi$', limits: [0, 2] }, y: { label: 'magnitude', limits: yRange } },
      ),
    [r, values.n, yRange, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The DFT samples the DTFT"
      caption="An 8-sample sequence has a continuous, $2\pi$-periodic DTFT (line). Its $N$-point DFT, computed after padding to $N$ samples with zeros, gives exactly $N$ equally spaced samples of that curve, at $\omega = 2\pi k/N$ (points). A larger $N$ samples the same curve more densely; it does not change the curve."
      controls={
        <NumberField
          label="DFT length $N$"
          value={values.n}
          onChange={(v) => set({ n: v })}
          min={8}
          max={64}
          step={1}
          integer
          ladder={[8, 16, 32, 64]}
        />
      }
      readouts={[
        { label: 'sequence length', value: X.length },
        { label: 'bin spacing $2\\pi/N$', value: `${(2 / values.n).toFixed(3)}π` },
      ]}
    >
      <ResponsiveChart aspect={720 / 260} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
