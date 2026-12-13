import { useCallback, useMemo } from 'react'
import { cg, cgAlgorithm, type CsrMatrix, poisson2d, spmv, stationaryAlgorithm } from 'omai-engine/numerics/sparse'
import { Generator } from 'omai-engine/random'
import { item, toFlat } from 'omai-engine/tensor'
import { type Algorithm, iterate } from 'omai-engine/trace'
import { cartesian, type Curve, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'

const ITERS = 300
const FLOOR = 1e-12
const STEPS = Array.from({ length: ITERS + 1 }, (_, k) => k)
/** A tolerance no run reaches, so every solver takes all ITERS steps, as in a plain loop. */
const NEVER = 1e-30

const dot = (a: ArrayLike<number>, b: ArrayLike<number>) => {
  let s = 0
  for (let i = 0; i < a.length; i++) s += a[i] * b[i]
  return s
}

/** The relative energy-norm error of each iterate of a solver, from x₀ = 0 through ITERS steps. */
function errorsOf<S extends { readonly x: ArrayLike<number> }>(
  algorithm: Algorithm<S>,
  rel: (x: ArrayLike<number>) => number,
): number[] {
  const out: number[] = []
  for (const s of iterate(algorithm, { maxSteps: ITERS })) {
    // A residual of exactly zero makes the next CG step 0/0; stop at the first non-finite iterate.
    if (!Array.from(s.state.x).every(Number.isFinite)) break
    out.push(rel(s.state.x))
  }
  // A run that stopped early (CG at an exact zero residual) holds its last iterate, as the solution it found.
  while (out.length > 0 && out.length < ITERS + 1) out.push(out[out.length - 1])
  return out
}

/** Error of Jacobi, Gauss–Seidel and conjugate gradient on the 2-D Poisson problem, in the energy norm. */
export function SolverRace() {
  const tk = useTokens()
  const { values: state, set } = useParams({ m: 20 })

  const result = useMemo(() => {
    const M = state.m
    const n = M * M
    // The 5-point Laplacian on an M × M grid with zero boundary values (diagonal 4, neighbours −1).
    const A: CsrMatrix = poisson2d(M)
    const g = new Generator(3)
    const b = Float64Array.from({ length: n }, () => item(g.normal([])))
    // Reference solution: CG run far past convergence (it terminates in at most n steps in exact arithmetic).
    const xStar = toFlat(cg(A, b, { rtol: 1e-14, maxIterations: 4 * M + 400 }).x)
    const energy = (x: ArrayLike<number>) => {
      const e = Array.from(x, (v, i) => v - xStar[i])
      return Math.sqrt(Math.max(dot(e, toFlat(spmv(A, e))), 0))
    }
    const e0 = energy(new Float64Array(n))
    const rel = (x: ArrayLike<number>) => Math.max(FLOOR, energy(x) / e0)

    const options = { rtol: NEVER }
    const cgErrors = errorsOf(cgAlgorithm(A, b, options), rel)
    const jac = errorsOf(stationaryAlgorithm(A, b, { ...options, method: 'jacobi' }), rel)
    const gs = errorsOf(stationaryAlgorithm(A, b, { ...options, method: 'gauss-seidel' }), rel)

    // Extreme eigenvalues of the 5-point Laplacian give κ and the CG bound 2((√κ − 1)/(√κ + 1))^k.
    const s = Math.sin(Math.PI / (2 * (M + 1))) ** 2
    const kappa = (1 - s) / s
    const q = (Math.sqrt(kappa) - 1) / (Math.sqrt(kappa) + 1)
    const bound = STEPS.map((k) => Math.max(FLOOR, Math.min(1, 2 * q ** k)))
    const cgIters = cgErrors.findIndex((v) => v < 1e-6)
    return { jac, gs, cg: cgErrors, bound, kappa, n, cgIters }
  }, [state.m])

  const build = useCallback(
    (fig: Figure) => {
      const curves: Curve[] = [
        { name: 'Jacobi', x: STEPS.slice(0, result.jac.length), y: result.jac, colour: tk.tab0 },
        { name: 'Gauss–Seidel', x: STEPS.slice(0, result.gs.length), y: result.gs, colour: tk.tab1 },
        { name: 'conjugate gradient', x: STEPS.slice(0, result.cg.length), y: result.cg, colour: tk.tab2 },
        {
          name: 'CG bound $2((\\sqrt{\\kappa} - 1)/(\\sqrt{\\kappa} + 1))^k$',
          x: STEPS,
          y: result.bound,
          colour: tk.tab2,
          dash: 'dashed',
        },
      ]
      return cartesian([lines(curves)], {
        figure: fig,
        x: { label: 'iteration $k$', limits: [0, ITERS] },
        y: { label: '$\\|x - x_k\\|_A / \\|x\\|_A$', scale: 'log', limits: [FLOOR, 2] },
      })
    },
    [result, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Stationary iterations against conjugate gradient"
      controls={
        <NumberField
          label="grid side $m$"
          value={state.m}
          onChange={(m) => set({ m })}
          min={6}
          max={40}
          step={2}
          integer
        />
      }
      caption="The 2-D Poisson equation on an $m \times m$ grid ($n = m^2$ unknowns), solved from $x = 0$. The curves show the relative error in the energy norm. Jacobi and Gauss–Seidel shrink the error by a factor near $1 - c/\kappa$ per step and stall as the grid grows; conjugate gradient shrinks it at the $\sqrt{\kappa}$ rate of its bound, and faster in practice."
      readouts={[
        { label: 'unknowns $n$', value: formatNumber(result.n) },
        { label: '$\\kappa(A)$', value: formatNumber(result.kappa) },
        { label: 'CG steps to $10^{-6}$', value: result.cgIters < 0 ? `> ${ITERS}` : String(result.cgIters) },
      ]}
    >
      <ResponsiveChart aspect={2.2} narrowAspect={1.3} build={build} />
    </FigureFrame>
  )
}
