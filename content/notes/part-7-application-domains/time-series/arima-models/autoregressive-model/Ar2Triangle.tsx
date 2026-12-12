import { useCallback, useMemo, useState } from 'react'
import { cartesian, histogram, lines, points } from 'omai-render/charts'
import { extentOf, type Figure, niceRange, padRange, type Range, unionRange } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { isStationary } from 'omai-engine/timeseries'
import { quadraticRoots, simulateArma, theoreticalAcf } from '../_shared/arma'

const H = 20
const LAGS = Array.from({ length: H }, (_, i) => i + 1)
const LAG_BINS = LAGS.flatMap((k) => [k - 0.4, k + 0.4])
const N = 150
const TIMES = Array.from({ length: N }, (_, t) => t + 1)
const X_RANGE: [number, number] = [-2.2, 2.2]
const Y_RANGE: [number, number] = [-1.2, 1.2]
const PARABOLA_X = Array.from({ length: 81 }, (_, i) => -2 + (4 * i) / 80)
const PARABOLA_Y = PARABOLA_X.map((a) => -(a * a) / 4)
const KEEP_IN_PLANE = inBox(X_RANGE, Y_RANGE)
const snap = (v: number) => Number((Math.round(v / 0.01) * 0.01).toFixed(2))

/** An axis range that only grows. */
function useHeldRange(fit: Range): Range {
  const [held, setHeld] = useState<Range>(fit)
  const next = unionRange([held, fit]) ?? fit
  if (next[0] !== held[0] || next[1] !== held[1]) setHeld(next)
  return next
}

/** Drag (φ₁, φ₂) around the AR(2) parameter plane and watch the autocorrelation function and a sample path change. */
export function Ar2Triangle() {
  const t = useTokens()
  const { values, set } = useParams({ phi1: 1, phi2: -0.5, seed: 3 })
  const { phi1: p1, phi2: p2, seed } = values

  const roots = quadraticRoots(-p1, -p2)
  const moduli = roots.map(([re, im]) => Math.hypot(re, im))
  const stationary = isStationary([p1, p2])
  const complex = roots.some(([, im]) => im !== 0)
  // Complex roots r·e^{±iω} give a damped cosine in the ACF with period 2π/ω.
  const period = complex ? (2 * Math.PI) / Math.abs(Math.atan2(roots[0][1], roots[0][0])) : null

  const r = useMemo(() => {
    const phi = [p1, p2]
    const x = simulateArma(phi, [], N, seed)
    const acf = stationary ? theoreticalAcf(phi, [], H).slice(1) : null
    return { x, acf }
  }, [p1, p2, seed, stationary])

  const rootText = roots
    .map(([re, im]) => (im === 0 ? formatNumber(re) : `${formatNumber(re)} ± ${formatNumber(Math.abs(im))}i`))
    .filter((s, i, all) => all.indexOf(s) === i)
    .join(', ')

  const pathY = useHeldRange(niceRange(padRange(extentOf(r.x) ?? [-1, 1], 0.04)))

  const buildPlane = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'stationarity triangle', x: [-2, 0, 2, -2], y: [-1, 1, -1, -1], colour: t.tab0 },
            {
              name: 'φ₁² + 4φ₂ = 0 (complex roots below)',
              x: PARABOLA_X,
              y: PARABOLA_Y,
              colour: t.tab1,
              dash: 'dashed',
            },
          ]),
          points([
            {
              name: '(φ₁, φ₂)',
              x: [p1],
              y: [p2],
              colour: t.fg,
              symbol: 'diamond',
              size: 12,
              labels: ['(φ₁, φ₂)'],
              labelOffset: [8, -10],
              labelColour: t.fg,
            },
          ]),
        ],
        { figure: fig, x: { label: 'φ₁', limits: X_RANGE }, y: { label: 'φ₂', limits: Y_RANGE } },
      ),
    [p1, p2, t],
  )
  const buildAcf = useCallback(
    (fig: Figure) =>
      cartesian(
        r.acf ? [histogram(LAGS, { bins: LAG_BINS, weights: r.acf, name: 'ρ(h)', colour: t.tab0, opacity: 1 })] : [],
        {
          figure: fig,
          x: { label: 'lag h', limits: [0.5, H + 0.5] },
          y: { label: 'ρ(h)', limits: [-1, 1] },
        },
      ),
    [r, t],
  )
  const buildPath = useCallback(
    (fig: Figure) =>
      cartesian([lines([{ name: 'x_t', x: TIMES, y: r.x, colour: t.tab0 }])], {
        figure: fig,
        x: { label: 't', limits: [1, N] },
        y: { label: 'x_t', limits: pathY },
      }),
    [r, t, pathY],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The AR(2) parameter plane"
      controls={
        <>
          <NumberField
            label="φ₁"
            value={p1}
            onChange={(v) => set({ phi1: v })}
            min={X_RANGE[0]}
            max={X_RANGE[1]}
            step={0.01}
          />
          <NumberField
            label="φ₂"
            value={p2}
            onChange={(v) => set({ phi2: v })}
            min={Y_RANGE[0]}
            max={Y_RANGE[1]}
            step={0.01}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={30} step={1} integer />
        </>
      }
      readouts={[
        { label: 'roots of 1 − φ₁z − φ₂z²', value: rootText || 'none' },
        { label: 'smallest root modulus', value: moduli.length ? formatNumber(Math.min(...moduli)) : '∞' },
        { label: 'stationary', value: stationary ? 'yes' : 'no' },
        { label: 'ACF period 2π/ω', value: period && stationary ? formatNumber(period) : '—' },
      ]}
      caption="Drag the point, or use the sliders, to set φ₁ and φ₂ in x_t = φ₁x_{t−1} + φ₂x_{t−2} + ε_t. Inside the triangle both roots of 1 − φ₁z − φ₂z² lie outside the unit circle and the process is stationary. Above the dashed parabola the roots are real and the ACF decays as a mix of two exponentials. Below it the roots are complex and the ACF is a damped cosine, so the path shows pseudo-cycles. Outside the triangle the path explodes and no ACF exists."
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          aspect={350 / 300}
          build={buildPlane}
          overlay={
            <DraggablePoints
              points={[[p1, p2]]}
              labels={['(φ₁, φ₂)']}
              colour={t.fg}
              constrain={KEEP_IN_PLANE}
              onChange={(pts) => {
                const p = pts[0]
                if (p) set({ phi1: snap(p[0]), phi2: snap(p[1]) })
              }}
            />
          }
        />
        <div className="min-w-0 space-y-4">
          <ResponsiveChart aspect={350 / 140} build={buildAcf} />
          <ResponsiveChart aspect={350 / 140} build={buildPath} />
        </div>
      </div>
    </FigureFrame>
  )
}
