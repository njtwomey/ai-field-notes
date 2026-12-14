import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { dirichlet, key } from 'omai-engine/random'
import { toArray } from 'omai-engine/tensor'

const N = 600
const H = Math.sqrt(3) / 2
// Vertices of the probability simplex drawn as an equilateral triangle: θ = (1,0,0), (0,1,0), (0,0,1).
const VERTICES: [number, number][] = [
  [0, 0],
  [1, 0],
  [0.5, H],
]
/** The triangle's outline as one closed line. */
const OUTLINE = { x: [...VERTICES.map((v) => v[0]), 0], y: [...VERTICES.map((v) => v[1]), 0] }
const X_RANGE: [number, number] = [-0.05, 1.05]
const Y_RANGE: [number, number] = [-0.05, H + 0.05]

const toPlane = (t: number[]): [number, number] => [
  t[0] * VERTICES[0][0] + t[1] * VERTICES[1][0] + t[2] * VERTICES[2][0],
  t[0] * VERTICES[0][1] + t[1] * VERTICES[1][1] + t[2] * VERTICES[2][1],
]

/** Samples from a three-category Dirichlet, drawn on the triangle of probability vectors. */
export function SimplexSamples() {
  const tk = useTokens()
  const { values: state, set } = useParams({ a1: 2, a2: 2, a3: 2 })

  const cloud = useMemo(() => {
    const alpha = [state.a1, state.a2, state.a3]
    const draws = toArray(dirichlet(key(11), alpha, N)) as number[][]
    const pts = draws.map(toPlane)
    const total = state.a1 + state.a2 + state.a3
    const mean = toPlane(alpha.map((a) => a / total))
    return { x: pts.map((p) => p[0]), y: pts.map((p) => p[1]), mean }
  }, [state.a1, state.a2, state.a3])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ ...OUTLINE, colour: tk.muted, width: 1 }]),
          points([
            { name: 'samples', x: cloud.x, y: cloud.y, colour: tk.tab0, size: 5 },
            { name: 'mean', x: [cloud.mean[0]], y: [cloud.mean[1]], colour: tk.fg },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { limits: X_RANGE, show: false, splitLine: false },
          y: { limits: Y_RANGE, show: false, splitLine: false },
        },
      ),
    [cloud, tk],
  )

  const a0 = state.a1 + state.a2 + state.a3
  const alphaField = (label: string, value: number, onChange: (v: number) => void) => (
    <NumberField label={label} value={value} onChange={onChange} min={0.1} max={20} step={0.1} />
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Dirichlet samples on the simplex"
      caption="Each point is a probability vector $\theta = (\theta_1, \theta_2, \theta_3)$. The bottom-left corner is $\theta = (1, 0, 0)$, the bottom-right $(0, 1, 0)$ and the top $(0, 0, 1)$; the ink point is the mean $\alpha/\alpha_0$. Equal $\alpha$ below 1 pushes samples to the corners and edges (sparse vectors); $\alpha = 1$ is uniform on the triangle; large $\alpha$ concentrates them around the mean."
      controls={
        <>
          {alphaField('α₁', state.a1, (a1) => set({ a1 }))}
          {alphaField('α₂', state.a2, (a2) => set({ a2 }))}
          {alphaField('α₃', state.a3, (a3) => set({ a3 }))}
        </>
      }
      readouts={[
        { label: 'concentration α₀', value: formatNumber(a0) },
        { label: 'mean θ', value: `(${[state.a1, state.a2, state.a3].map((a) => formatNumber(a / a0)).join(', ')})` },
      ]}
    >
      {/* Equal aspect sets the height from the width, so cap the width: the whole simplex and the sliders fit on screen. */}
      <div className="mx-auto w-full max-w-md">
        <ResponsiveChart square build={build} />
      </div>
    </FigureFrame>
  )
}
