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
import { spectralNorm } from 'omai-engine/nn'
import { svd } from 'omai-engine/numerics/linalg'
import { item, toFlat, type Value } from 'omai-engine/tensor'

type Pt = [number, number]
const BOX = 4
const MAX_ITER = 12
const CIRCLE = Array.from({ length: 121 }, (_, i) => (2 * Math.PI * i) / 120)
const snap = (v: number) => Math.round(Math.min(BOX - 0.2, Math.max(-BOX + 0.2, v)) * 10) / 10

/** The image of the unit circle under the 2 × 2 matrix with columns a and b, scaled by s. */
const ellipse = (a: Pt, b: Pt, s: number) => ({
  x: CIRCLE.map((t) => s * (a[0] * Math.cos(t) + b[0] * Math.sin(t))),
  y: CIRCLE.map((t) => s * (a[1] * Math.cos(t) + b[1] * Math.sin(t))),
})

/** Spectral normalisation of a 2 × 2 matrix by power iteration, against its exact largest singular value. */
export function SpectralNormaliser() {
  const t = useTokens()
  const { values, set } = useParams({ a: [3, 1] as Pt, b: [1, 2] as Pt, iterations: 1, angle: 0 })
  const { a, b, iterations, angle } = values
  const W = useMemo(
    () => [
      [a[0], b[0]],
      [a[1], b[1]],
    ],
    [a, b],
  )

  // The engine's spectralNorm with one iteration per call, the starting vector u₀ at the chosen angle.
  const trace = useMemo(() => {
    const sigmas: number[] = []
    let u: Value | number[] = [Math.cos((angle * Math.PI) / 180), Math.sin((angle * Math.PI) / 180)]
    let v: Value | number[] = [1, 0]
    for (let k = 0; k < MAX_ITER; k++) {
      const r = spectralNorm(W, u, v, { nPowerIterations: 1 })
      u = r.u
      v = r.v
      sigmas.push(item(r.sigma))
    }
    return sigmas
  }, [W, angle])
  const exact = useMemo(() => Number(toFlat(svd(W).s)[0]), [W])
  const estimate = trace[iterations - 1] ?? exact
  const scale = estimate > 1e-12 ? 1 / estimate : 1

  const buildMap = useCallback(
    (fig: Figure) => {
      const circle = ellipse([1, 0], [0, 1], 1)
      const image = ellipse(a, b, 1)
      const normalised = ellipse(a, b, scale)
      return cartesian(
        [
          lines([
            { name: 'unit circle', ...circle, colour: t.muted, dash: 'dashed' },
            { name: 'image under $W$', ...image, colour: t.tab0 },
            {
              name: `image under $W / \\hat\\sigma$ (${iterations} iteration${iterations === 1 ? '' : 's'})`,
              ...normalised,
              colour: t.tab1,
            },
            { name: 'first column', x: [0, a[0]], y: [0, a[1]], colour: t.tab0, width: 1 },
            { name: 'second column', x: [0, b[0]], y: [0, b[1]], colour: t.tab0, width: 1 },
          ]),
          points([
            {
              x: [a[0], b[0]],
              y: [a[1], b[1]],
              symbol: 'none',
              labels: ['$We_1$', '$We_2$'],
              labelOffset: [8, -8],
              labelColour: t.fg,
            },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: '$x_1$', limits: [-BOX, BOX] },
          y: { label: '$x_2$', limits: [-BOX, BOX] },
        },
      )
    },
    [a, b, scale, iterations, t],
  )

  const buildTrace = useCallback(
    (fig: Figure) => {
      const ks = trace.map((_, k) => k + 1)
      return cartesian(
        [
          lines([
            { name: 'exact $\\sigma_1$', x: [0.5, MAX_ITER + 0.5], y: [exact, exact], colour: t.muted, dash: 'dashed' },
            { name: 'power-iteration estimate $\\hat\\sigma_k$', x: ks, y: trace, colour: t.tab1 },
          ]),
          points([{ name: 'shown', x: [iterations], y: [estimate], colour: t.fg, symbol: 'diamond', size: 10 }]),
        ],
        {
          figure: fig,
          x: { label: 'iterations $k$', limits: [0.5, MAX_ITER + 0.5] },
          y: { label: 'estimate of $\\sigma_1$', limits: [0, Math.ceil(Math.max(exact, ...trace) + 0.5)] },
        },
      )
    },
    [trace, exact, iterations, estimate, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Spectral normalisation of a $2 \times 2$ matrix"
      caption="Left: the unit circle (dashed), its image under $W$ (blue), an ellipse whose longest semi-axis is the largest singular value $\sigma_1$, and its image under the normalised matrix $W/\hat\sigma$ (orange). Drag the two handles, the images $We_1$ and $We_2$ of the unit vectors, which are the columns of $W$. Right: the power-iteration estimate $\hat\sigma_k = u_k^\top W v_k$ (orange) after $k$ iterations against the exact $\sigma_1$ from the singular value decomposition (dashed), with the diamond at the $k$ shown. When $\hat\sigma$ equals $\sigma_1$ the orange ellipse touches the unit circle from inside: no input is stretched. A start vector $u_0$ nearly orthogonal to the top left singular vector, such as 122° for the default $W$, starts the estimate at the smaller singular value $\sigma_2$ and needs about five iterations."
      controls={
        <>
          <NumberField
            label="iterations $k$"
            value={iterations}
            onChange={(v) => set({ iterations: v })}
            min={1}
            max={MAX_ITER}
            integer
            ladder={[1, 2, 3, 5, 10]}
          />
          <NumberField
            label="angle of $u_0$ (degrees)"
            value={angle}
            onChange={(v) => set({ angle: v })}
            min={-180}
            max={180}
            step={1}
            ladder={[-90, -45, 0, 45, 90]}
          />
        </>
      }
      readouts={[
        { label: 'exact $\\sigma_1$', value: formatNumber(exact) },
        { label: 'estimate $\\hat\\sigma$', value: formatNumber(estimate) },
        { label: 'largest stretch of $W/\\hat\\sigma$', value: formatNumber(exact * scale) },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          square
          build={buildMap}
          overlay={
            <DraggablePoints
              points={[a, b]}
              labels={['first column of W', 'second column of W']}
              colour={t.tab2}
              constrain={inBox([-BOX + 0.2, BOX - 0.2], [-BOX + 0.2, BOX - 0.2])}
              onChange={(pts) => {
                const p = pts[0]
                const q = pts[1]
                if (p && q) set({ a: [snap(p[0]), snap(p[1])], b: [snap(q[0]), snap(q[1])] })
              }}
            />
          }
        />
        <ResponsiveChart className="min-w-0" square build={buildTrace} />
      </div>
    </FigureFrame>
  )
}
