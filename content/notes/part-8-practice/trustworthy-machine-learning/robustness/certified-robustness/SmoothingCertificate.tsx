import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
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
import { certifiedRadius } from 'omai-engine/nn'
import { tests } from 'omai-engine/stats'
import { Generator } from 'omai-engine/random'
import { linspace, toFlat } from 'omai-engine/tensor'

const R = 3
const N = 2000
const SHOWN = 400
const ALPHA = 0.001
// The base classifier: class A inside a three-lobed blob, except for a small pocket of class B inside it.
const HOLE = { x: 0.7, y: 0.25, r: 0.2 }
const blobRadius = (t: number) => 1.7 + 0.35 * Math.cos(3 * t)
const inA = (x: number, y: number) =>
  Math.hypot(x, y) < blobRadius(Math.atan2(y, x)) && Math.hypot(x - HOLE.x, y - HOLE.y) > HOLE.r

const ANGLES = toFlat(linspace(0, 2 * Math.PI, 361))
const BLOB = { x: ANGLES.map((t) => blobRadius(t) * Math.cos(t)), y: ANGLES.map((t) => blobRadius(t) * Math.sin(t)) }
const HOLE_LINE = {
  x: ANGLES.map((t) => HOLE.x + HOLE.r * Math.cos(t)),
  y: ANGLES.map((t) => HOLE.y + HOLE.r * Math.sin(t)),
}

// Fixed standard normal draws: the same noise for every input, so the estimate moves smoothly under a drag.
const NOISE = (() => {
  const z = toFlat(new Generator(7).normal([N, 2]))
  return Array.from({ length: N }, (_, i) => [z[2 * i], z[2 * i + 1]] as const)
})()

/** One-sided Clopper–Pearson lower bound at confidence 1 − α: the α quantile of Beta(k, n − k + 1). */
function lowerBound(k: number, n: number, alpha: number) {
  return (
    tests.proportionConfint(k, n, { method: 'clopper-pearson', alternative: 'greater', level: 1 - alpha })
      .interval?.[0] ?? 0
  )
}
const snap = (v: number) => Number((Math.round(Math.min(R, Math.max(-R, v)) / 0.01) * 0.01).toFixed(2))

/** Distance from (x, y) to the nearest point of the base classifier's decision boundary. */
function boundaryDistance(x: number, y: number) {
  let d = Math.abs(Math.hypot(x - HOLE.x, y - HOLE.y) - HOLE.r)
  for (let i = 0; i < BLOB.x.length; i++) d = Math.min(d, Math.hypot(x - BLOB.x[i], y - BLOB.y[i]))
  return d
}

export function SmoothingCertificate() {
  const tk = useTokens()
  const { values, set } = useParams({ sigma: 0.5, px: 0.35, py: 0.1 })
  const { sigma, px, py } = values

  const est = useMemo(() => {
    const s = sigma
    const zx: number[] = []
    const zy: number[] = []
    const cls: number[] = []
    let countA = 0
    NOISE.forEach(([a, b], i) => {
      const x = px + s * a
      const y = py + s * b
      const isA = inA(x, y)
      if (isA) countA++
      if (i < SHOWN) {
        zx.push(x)
        zy.push(y)
        cls.push(isA ? 0 : 1)
      }
    })
    const topIsA = countA >= N - countA
    const k = topIsA ? countA : N - countA
    const pLower = lowerBound(k, N, ALPHA)
    const radius = certifiedRadius(pLower, s)
    return { zx, zy, cls, topIsA, pHat: k / N, pLower, radius }
  }, [sigma, px, py])

  const build = useCallback(
    (fig: Figure) => {
      const copies = (c: number) => ({
        x: est.zx.filter((_, i) => est.cls[i] === c),
        y: est.zy.filter((_, i) => est.cls[i] === c),
      })
      return cartesian(
        [
          points([
            { name: '$f$ = A', ...copies(0), colour: tk.tab0, size: 5 },
            { name: '$f$ = B', ...copies(1), colour: tk.tab1, size: 5 },
          ]),
          lines([
            { name: 'base boundary', x: BLOB.x, y: BLOB.y, colour: tk.fg },
            { name: 'pocket of class B', x: HOLE_LINE.x, y: HOLE_LINE.y, colour: tk.fg },
            {
              name: 'certified radius',
              x: ANGLES.map((t) => px + est.radius * Math.cos(t)),
              y: ANGLES.map((t) => py + est.radius * Math.sin(t)),
              colour: tk.tab2,
            },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: '$x_1$', limits: [-R, R] },
          y: { label: '$x_2$', limits: [-R, R] },
        },
      )
    },
    [est, px, py, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Randomised smoothing certificate"
      purpose="Drag the input and change the noise σ to see the certified radius that randomised smoothing gives at that point."
      caption={`The base classifier $f$ says A inside the three-lobed curve, except in the small circular pocket, and B elsewhere. Drag the input. The smoothed classifier $g$ votes over ${N} copies of the input with Gaussian noise of standard deviation $\\sigma$ (${SHOWN} shown, coloured by $f$'s label: blue A, orange B). The green circle is the certified $\\ell_2$ radius $\\sigma \\Phi^{-1}(p_A)$, with $p_A$ the one-sided Clopper–Pearson lower bound at $\\alpha$ = ${ALPHA}. Near the pocket $f$ can be flipped by a tiny perturbation, but $g$ cannot: its certificate covers the pocket when $\\sigma$ is large enough. Larger $\\sigma$ certifies larger radii far from the boundary and loses accuracy near it.`}
      controls={
        <NumberField
          label="noise $\sigma$"
          value={sigma}
          onChange={(v) => set({ sigma: v })}
          min={0.1}
          max={1.2}
          step={0.01}
        />
      }
      readouts={[
        { label: 'smoothed prediction', value: est.pLower > 0.5 ? (est.topIsA ? 'A' : 'B') : 'abstain' },
        { label: 'vote share of top class', value: formatNumber(est.pHat) },
        { label: 'lower bound $p_A$', value: formatNumber(est.pLower) },
        { label: 'certified radius', value: formatNumber(est.radius) },
        { label: "distance to $f$'s boundary", value: formatNumber(boundaryDistance(px, py)) },
      ]}
    >
      <div className="mx-auto w-full max-w-md">
        <ResponsiveChart
          square
          build={build}
          overlay={
            <DraggablePoints
              points={[[px, py]]}
              constrain={inBox([-R, R], [-R, R])}
              onChange={(pts) => {
                const p = pts[0]
                if (p) set({ px: snap(p[0]), py: snap(p[1]) })
              }}
              colour={tk.tab3}
              labels={['input']}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
