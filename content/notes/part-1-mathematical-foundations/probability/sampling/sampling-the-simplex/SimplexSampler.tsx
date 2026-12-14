import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'
import { key, uniform } from 'omai-engine/random'
import { toArray } from 'omai-engine/tensor'

type Method = 'uniforms' | 'exponentials' | 'spacings'

const METHODS: { value: Method; label: string }[] = [
  { value: 'uniforms', label: 'normalised uniforms (wrong)' },
  { value: 'exponentials', label: 'normalised exponentials' },
  { value: 'spacings', label: 'sorted-uniform spacings' },
]

type Draw = [number, number, number]

/** One point on the simplex from three uniform numbers in [0, 1) (the spacings method uses the first two). */
function draw(method: Method, units: number[]): Draw {
  const [u1, u2, u3] = units.map((v) => Math.max(v, 1e-12))
  if (method === 'spacings') {
    const [a, b] = [u1, u2].sort((p, q) => p - q)
    return [a, b - a, 1 - b]
  }
  const w = method === 'uniforms' ? [u1, u2, u3] : [-Math.log(u1), -Math.log(u2), -Math.log(u3)]
  const s = w[0] + w[1] + w[2]
  return [w[0] / s, w[1] / s, w[2] / s]
}

/** The triangle with corners e₁ = (0, 0), e₂ = (1, 0), e₃ = (1/2, √3/2): barycentric weights to the plane. */
const toPlane = ([, p2, p3]: Draw): [number, number] => [p2 + p3 / 2, (p3 * Math.sqrt(3)) / 2]

const outline = (corners: Draw[], name: string) => {
  const pts = [...corners, corners[0]].map(toPlane)
  return { name, x: pts.map((p) => p[0]), y: pts.map((p) => p[1]) }
}
const GUIDES = [
  outline(
    [
      [1, 0, 0],
      [0, 1, 0],
      [0, 0, 1],
    ],
    'simplex',
  ),
  outline(
    [
      [0.5, 0.5, 0],
      [0, 0.5, 0.5],
      [0.5, 0, 0.5],
    ],
    'every pᵢ ≤ 1/2',
  ),
]

/**
 * Points on the 2-simplex {p ≥ 0, p₁ + p₂ + p₃ = 1}, drawn in barycentric coordinates. The inner triangle, where every
 * weight is at most 1/2, has a quarter of the area.
 */
export function SimplexSampler() {
  const tk = useTokens()
  const { values: state, set } = useParams({ method: 'uniforms' as Method, n: 2000 })

  const { cloud, middle } = useMemo(() => {
    // One row of three uniforms per point, the same rows for every method.
    const units = toArray(uniform(key(9), [state.n, 3])) as number[][]
    const draws = units.map((row) => draw(state.method, row))
    const plane = draws.map(toPlane)
    return {
      cloud: { x: plane.map((p) => p[0]), y: plane.map((p) => p[1]) },
      middle: draws.filter((p) => Math.max(...p) <= 0.5).length / state.n,
    }
  }, [state.method, state.n])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([{ name: 'samples', ...cloud, colour: tk.tab0, size: 4 }]),
          lines(GUIDES.map((g) => ({ ...g, colour: tk.muted, width: 1 }))),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { limits: [-0.05, 1.05], show: false, splitLine: false },
          y: { limits: [-0.05, 0.92], show: false, splitLine: false },
        },
      ),
    [cloud, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Three ways to split one into three"
      caption="Each point is a probability vector $(p_1, p_2, p_3)$, drawn in the triangle whose corners are the three one-hot vectors. The inner triangle, where no weight exceeds 1/2, covers a quarter of the area, so a uniform sampler puts 25% of its points there. Normalising uniform numbers crowds the centre. Normalising exponential numbers, or cutting the unit interval at sorted uniform points, is exactly uniform."
      controls={
        <>
          <Select
            width="auto"
            label="method"
            value={state.method}
            onChange={(method) => set({ method })}
            options={METHODS}
          />
          <NumberField
            label="points"
            value={state.n}
            onChange={(n) => set({ n })}
            min={200}
            max={4000}
            step={100}
            integer
            ladder={[500, 1000, 2000, 4000]}
          />
        </>
      }
      readouts={[
        { label: 'inside the inner triangle', value: `${(100 * middle).toFixed(1)}%` },
        { label: 'uniform target', value: '25%' },
      ]}
    >
      <div className="mx-auto w-full max-w-xl">
        <ResponsiveChart square build={build} />
      </div>
    </FigureFrame>
  )
}
