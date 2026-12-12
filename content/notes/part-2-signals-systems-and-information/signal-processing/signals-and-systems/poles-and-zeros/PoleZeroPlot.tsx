import { useCallback, useMemo, useState } from 'react'
import { cartesian, histogram, lines, points } from 'omai-render/charts'
import { extentOf, type Figure, niceRange, padRange, type Range, unionRange } from 'omai-render/figure'
import { DraggablePoints, FigureFrame, inBox, ResponsiveChart, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { lfilter } from 'omai-engine/signal'
import { freqz } from 'omai-engine/systems'
import { absComplex, linspace, toFlat } from 'omai-engine/tensor'

type Point = [number, number]
const CIRCLE = toFlat(linspace(0, 2 * Math.PI, 181))
const CIRCLE_X = CIRCLE.map(Math.cos)
const CIRCLE_Y = CIRCLE.map(Math.sin)
const IMPULSE = Array.from({ length: 48 }, (_, n) => (n === 0 ? 1 : 0))
const TAPS = IMPULSE.map((_, n) => n)
const LIMIT = 1.35
/** Decibels, floored at −80 dB. */
const db = (m: number) => Math.max(-80, 20 * Math.log10(Math.max(m, 1e-300)))
// Keep the dragged member of each pair in the upper half-plane; its conjugate mirrors it below.
const KEEP = inBox([-LIMIT, LIMIT], [0, LIMIT])
/** Second-order polynomial with roots c and its conjugate, in powers of z⁻¹: 1 − 2 Re(c) z⁻¹ + |c|² z⁻². */
const pair = ([x, y]: Point) => [1, -2 * x, x * x + y * y]

/** An axis range that grows to cover each new fit of the data and never shrinks, so the axis holds still. */
function useHeldRange(fit: Range): Range {
  const [held, setHeld] = useState<Range>(fit)
  const next = unionRange([held, fit]) ?? fit
  if (next[0] !== held[0] || next[1] !== held[1]) setHeld(next)
  return next
}

/**
 * A second-order system with one conjugate pair of poles and one of zeros. Drag the poles and zeros in the z-plane;
 * the magnitude response and impulse response follow.
 */
export function PoleZeroPlot() {
  const tk = useTokens()
  const [pole, setPole] = useState<Point>([0.9 * Math.cos(Math.PI / 4), 0.9 * Math.sin(Math.PI / 4)])
  const [zero, setZero] = useState<Point>([-1, 0])

  const r = useMemo(() => {
    const b = pair(zero)
    const a = pair(pole)
    // 512 frequencies ω in [0, π] (radians per sample), Nyquist included.
    const response = freqz(b, a, 512, { includeNyquist: true })
    const omega = toFlat(response.w)
    const mag = toFlat(absComplex(response.h))
    const peak = Math.max(...mag)
    const impulse = toFlat(lfilter(b, a, IMPULSE)).map((v) => Math.max(-50, Math.min(50, v)))
    return { omega: omega.map((w) => w / Math.PI), dbs: mag.map((m) => db(m / peak)), impulse }
  }, [pole, zero])

  const radius = Math.hypot(...pole)
  const angle = Math.atan2(pole[1], pole[0])
  const stable = radius < 1

  const buildPlane = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'unit circle', x: CIRCLE_X, y: CIRCLE_Y, colour: tk.muted }]),
          points([{ name: 'poles', x: [pole[0], pole[0]], y: [pole[1], -pole[1]], colour: tk.tab1 }]),
          points([{ name: 'zeros', x: [zero[0], zero[0]], y: [zero[1], -zero[1]], colour: tk.tab0 }]),
          points([
            {
              x: [pole[0], zero[0]],
              y: [pole[1], zero[1]],
              labels: ['pole', 'zero'],
              symbol: 'none',
              labelOffset: [6, -12],
              labelColour: tk.fg,
            },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'Re z', limits: [-1.4, 1.4] },
          y: { label: 'Im z', limits: [-1.4, 1.4] },
        },
      ),
    [pole, zero, tk],
  )
  const buildResponse = useCallback(
    (fig: Figure) =>
      cartesian([lines([{ name: '|H(e^{iω})| (dB, peak = 0)', x: r.omega, y: r.dbs, colour: tk.tab0 }])], {
        figure: fig,
        x: { label: 'ω / π', limits: [0, 1] },
        y: { label: 'dB', limits: [-80, 5] },
      }),
    [r, tk],
  )
  const impulseRange = useHeldRange(niceRange(padRange(extentOf([0, ...r.impulse]) ?? [0, 1], 0.04)))
  const buildImpulse = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          histogram(TAPS, {
            bins: TAPS.flatMap((n) => [n - 0.4, n + 0.4]),
            weights: r.impulse,
            name: 'h[n]',
            colour: tk.tab0,
            opacity: 0.85,
          }),
        ],
        {
          figure: fig,
          x: { label: 'n', limits: [-0.5, TAPS.length - 0.5] },
          y: { label: 'h[n]', limits: impulseRange },
        },
      ),
    [r, impulseRange, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Poles and zeros in the z-plane"
      caption="Drag the pole (and its mirrored conjugate) or the zero. The magnitude response at frequency ω is the product of distances from e^{iω} on the unit circle to the zeros, divided by the product of distances to the poles: a pole near the circle raises a sharp peak near its angle, a zero on the circle forces a null. Pull the pole outside the unit circle and the impulse response grows without bound."
      readouts={[
        { label: 'pole radius r', value: formatNumber(radius) },
        { label: 'pole angle θ/π', value: formatNumber(angle / Math.PI) },
        { label: 'zero radius', value: formatNumber(Math.hypot(...zero)) },
        { label: '3 dB bandwidth ≈ 2(1 − r)', value: stable ? `${formatNumber(2 * (1 - radius))} rad` : '—' },
        { label: 'causal system', value: stable ? 'stable' : 'unstable' },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <div className="mx-auto w-full max-w-sm">
          <ResponsiveChart
            square
            build={buildPlane}
            overlay={
              <>
                <DraggablePoints
                  points={[pole]}
                  labels={['pole']}
                  colour={tk.tab1}
                  constrain={KEEP}
                  onChange={(pts) => {
                    const p = pts[0]
                    if (p) setPole([p[0], p[1]])
                  }}
                />
                <DraggablePoints
                  points={[zero]}
                  labels={['zero']}
                  colour={tk.tab0}
                  constrain={KEEP}
                  onChange={(pts) => {
                    const p = pts[0]
                    if (p) setZero([p[0], p[1]])
                  }}
                />
              </>
            }
          />
        </div>
        <div className="space-y-4">
          <ResponsiveChart aspect={1.75} build={buildResponse} />
          <ResponsiveChart aspect={1.95} build={buildImpulse} />
        </div>
      </div>
    </FigureFrame>
  )
}
