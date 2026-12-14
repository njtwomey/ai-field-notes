import { useMemo } from 'react'
import { eigh } from 'omai-engine/numerics/linalg'
import { toArray, toFlat } from 'omai-engine/tensor'
import { NumberField, useParams } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { ConstrainedExplorer, type ConstrainedProblem } from './ConstrainedExplorer'

const DEG = Math.PI / 180

/**
 * The eigenpairs of the symmetric 2 × 2 matrix [[p, q], [q, r]], the larger eigenvalue first. omai's `eigh` returns
 * them ascending with the eigenvectors as columns.
 */
function eigenpairs(p: number, q: number, r: number) {
  const { eigenvalues, eigenvectors } = eigh([
    [p, q],
    [q, r],
  ])
  const [small, large] = toFlat(eigenvalues)
  const v = toArray(eigenvectors) as number[][]
  return {
    values: [large, small],
    vectors: [
      [v[0][1], v[1][1]],
      [v[0][0], v[1][0]],
    ] as [number, number][],
  }
}

/** Maximise xᵀAx for A = [[p, q], [q, r]] on the unit circle xᵀx = 1. */
function problem(p: number, q: number, r: number): ConstrainedProblem {
  return {
    f: (x, y) => p * x * x + 2 * q * x * y + r * y * y,
    gradF: (x, y) => [2 * (p * x + q * y), 2 * (q * x + r * y)],
    gradG: (x, y) => [2 * x, 2 * y],
    curve: (deg) => [Math.cos(deg * DEG), Math.sin(deg * DEG)],
    tRange: [0, 360],
    closed: true,
    xRange: [-2, 2],
    yRange: [-2, 2],
    goal: 'max',
  }
}

const angleOf = ([x, y]: [number, number]) => ((Math.atan2(y, x) / DEG + 360) % 180).toFixed(1)

const ENTRY = { min: -2, max: 2, step: 0.05 }

export function RayleighQuotient() {
  const { values: state, set } = useParams({ t: 100, p: 2, q: 0.7, r: 1 })
  const prob = useMemo(() => problem(state.p, state.q, state.r), [state.p, state.q, state.r])
  const eig = eigenpairs(state.p, state.q, state.r)
  return (
    <ConstrainedExplorer
      t={state.t}
      onT={(t) => set({ t })}
      tStep={0.5}
      controls={
        <>
          <NumberField label="A₁₁" value={state.p} onChange={(p) => set({ p })} {...ENTRY} />
          <NumberField label="A₁₂ = A₂₁" value={state.q} onChange={(q) => set({ q })} {...ENTRY} />
          <NumberField label="A₂₂" value={state.r} onChange={(r) => set({ r })} {...ENTRY} />
        </>
      }
      problem={prob}
      title="The Rayleigh quotient: stationary points are eigenvectors"
      caption="Left: contours of $x^\top A x$ (grey; ellipses when $A$ is definite, hyperbolas when it is indefinite), the unit circle, and the arrow of $\nabla f = 2Ax$ against the circle's normal $x$. Drag the point around the circle, and set the entries of the symmetric matrix $A$ with the sliders. Right: $x^\top A x$ along the circle. The stationary points are $\pm$ the two eigenvectors; the values there are the eigenvalues."
      xLabel="x₁"
      yLabel="x₂"
      tLabel="angle θ (degrees)"
      tSymbol="θ"
      fLabel="xᵀAx"
      formatT={(v) => `${formatNumber(v)}°`}
      readout={() => [
        { label: 'eigenvalues of A', value: `${formatNumber(eig.values[0])}, ${formatNumber(eig.values[1])}` },
        { label: 'eigenvector angles', value: `${angleOf(eig.vectors[0])}°, ${angleOf(eig.vectors[1])}° (mod 180°)` },
      ]}
    />
  )
}
