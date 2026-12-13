import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, Toggle, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { eigh } from 'omai-engine/numerics/linalg'
import { gradientDescentAlgorithm } from 'omai-engine/optim'
import { iterate } from 'omai-engine/trace'
import { item, linspace, matmul, mul, sub, sum, tensor, toArray, toFlat, type Value } from 'omai-engine/tensor'

const START: [number, number] = [-1, 1.5]
const MAX_STEPS = 5000
const TOL = 1e-6
const ANGLES = toFlat(linspace(0, 2 * Math.PI, 97))

/**
 * The eigenpairs of the symmetric 2 × 2 matrix [[p, q], [q, r]], the larger eigenvalue first. omai's `eigh` returns
 * them ascending with the eigenvectors as columns.
 */
function eigh2(p: number, q: number, r: number) {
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
    ],
  }
}

/**
 * Gradient descent on the least-squares loss of two features with correlation ρ, the second measured in units s times
 * larger than the first. Standardising turns the Hessian [[1, ρs], [ρs, s²]] into [[1, ρ], [ρ, 1]].
 */
function descend(scale: number, rho: number, standardise: boolean) {
  const s = standardise ? 1 : scale
  const [p, q, r] = [1, rho * s, s * s]
  const eig = eigh2(p, q, r)
  const eta = 1 / eig.values[0]
  const opt: [number, number] = [1, 1 / s]
  // The loss ½dᵀHd with d = w − w*, minimised by fixed-step gradient descent from START.
  const H = tensor([
    [p, q],
    [q, r],
  ])
  const target = tensor(opt)
  const loss = (w: Value) => {
    const d = sub(w, target)
    return mul(0.5, sum(mul(d, matmul(H, d))))
  }
  const start = item(loss(tensor(START)))
  const path: [number, number][] = []
  const descent = gradientDescentAlgorithm(loss, START, { step: 'fixed', learningRate: eta, gradTol: 0 })
  for (const { state } of iterate(descent, { maxSteps: MAX_STEPS })) {
    path.push([state.x[0] ?? NaN, state.x[1] ?? NaN])
    if (state.value <= TOL * start) break
  }
  // Level sets ½dᵀHd = c are ellipses with semi-axes √(2c/λₖ) along the eigenvectors.
  const cx: number[] = []
  const cy: number[] = []
  for (const c of [1, 0.3, 0.1, 0.03, 0.01].map((f) => f * start)) {
    ANGLES.forEach((t) => {
      const a = Math.sqrt((2 * c) / eig.values[0]) * Math.cos(t)
      const b = Math.sqrt((2 * c) / eig.values[1]) * Math.sin(t)
      cx.push(opt[0] + a * eig.vectors[0][0] + b * eig.vectors[1][0])
      cy.push(opt[1] + a * eig.vectors[0][1] + b * eig.vectors[1][1])
    })
    cx.push(NaN)
    cy.push(NaN)
  }
  return { path, cx, cy, opt, kappa: eig.values[0] / eig.values[1], steps: path.length - 1 }
}

/** How the units of one feature change the shape of the loss and the speed of gradient descent. */
export function ScalingDescent() {
  const { values, set } = useParams({ scale: 5, rho: 0, standardise: false as boolean })
  const run = useMemo(
    () => descend(values.scale, values.rho, values.standardise),
    [values.scale, values.rho, values.standardise],
  )
  const converged = run.steps < MAX_STEPS
  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'loss contours', x: run.cx, y: run.cy, colour: t.muted, width: 1, opacity: 0.7 },
            { name: 'gradient descent', x: run.path.map((w) => w[0]), y: run.path.map((w) => w[1]), colour: t.tab0 },
          ]),
          points([{ name: 'minimum', x: [run.opt[0]], y: [run.opt[1]], colour: t.fg }]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: '$w_1$', limits: [-1.5, 2] },
          y: { label: '$w_2$', limits: [-1, 2] },
        },
      ),
    [run, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Gradient descent before and after standardising"
      purpose="Change the scale ratio and correlation of two features and compare gradient descent paths with and without standardisation."
      caption="Least squares with two features. The second feature is measured in units $s$ times larger than the first, and the two have correlation $\rho$. Gradient descent uses the learning rate $1/\lambda_{\max}$, where $\lambda_{\max}$ is the largest eigenvalue of the Hessian. Unscaled, the contours are long thin ellipses and descent crawls along the valley. Standardised, with $\rho = 0$ they are circles and descent reaches the minimum in one step; correlation alone still stretches them."
      controls={
        <>
          <NumberField
            label="scale ratio $s$"
            value={values.scale}
            onChange={(v) => set({ scale: v })}
            min={1}
            max={10}
            step={0.5}
          />
          <NumberField
            label="correlation $\rho$"
            value={values.rho}
            onChange={(v) => set({ rho: v })}
            min={0}
            max={0.9}
            step={0.05}
          />
          <Toggle label="standardise features" value={values.standardise} onChange={(v) => set({ standardise: v })} />
        </>
      }
      readouts={[
        { label: 'condition number $\\kappa$', value: formatNumber(run.kappa) },
        { label: 'steps to reduce the loss by $10^6$', value: converged ? String(run.steps) : `> ${MAX_STEPS}` },
      ]}
    >
      <div
        className="mx-auto w-full max-w-md"
        role="img"
        aria-label="Loss contours and the gradient descent path in the plane of the two coefficients"
      >
        <ResponsiveChart aspect={7 / 6} narrowAspect={7 / 6} build={build} />
      </div>
    </FigureFrame>
  )
}
