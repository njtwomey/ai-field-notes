import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { decades, useHeldRange } from '../_shared/heldAxes'
import { MATRIX_OPTIMISERS, matrixProblem, runMatrix, type MatrixOptimiserId } from '../_shared/matrix-optimisers'

const SIZE = 8
const FLOOR = 1e-12

/** SGD with momentum, Adam, Shampoo and Muon on an ill-conditioned matrix least-squares problem. */
export function MatrixOptimisers() {
  const t = useTokens()
  const { values, set } = useParams({
    kappa: 1e4,
    steps: 200,
    momentum: 2,
    adam: 0.3,
    shampoo: 1,
    muon: 0.3,
    nsSteps: 5,
    seed: 1,
  })
  const { kappa, steps, nsSteps, seed } = values
  const problem = useMemo(() => matrixProblem(SIZE, kappa, seed), [kappa, seed])
  const runs = useMemo(
    () =>
      MATRIX_OPTIMISERS.map((o) => ({
        ...o,
        run: runMatrix(problem, o.id, values[o.id as MatrixOptimiserId], steps, nsSteps),
      })),
    [problem, steps, nsSteps, values],
  )
  const curves = useMemo(() => runs.map((r) => r.run.losses.map((l) => Math.max(l, FLOOR))), [runs])
  const stepRange = useHeldRange([0, Math.max(1, steps)])
  const lossRange = useHeldRange(decades(curves.flat()))

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(
            runs.map((r, i) => ({
              name: r.label,
              x: curves[i].map((_, k) => k),
              y: curves[i],
              colour: [t.tab0, t.tab1, t.tab2, t.tab3][i],
            })),
          ),
        ],
        {
          figure: fig,
          x: { label: 'step', limits: stepRange },
          y: { label: 'loss ½‖A(W − W*)B‖²', scale: 'log', limits: lossRange },
        },
      ),
    [runs, curves, stepRange, lossRange, t],
  )

  const rateField = (id: MatrixOptimiserId, label: string, ladder: number[]) => (
    <NumberField
      label={label}
      value={values[id]}
      onChange={(v) => set({ [id]: v } as Partial<typeof values>)}
      min={1e-4}
      max={10}
      log
      ladder={ladder}
    />
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Matrix optimisers on an ill-conditioned problem"
      caption={`The loss ½‖A(W − W*)B‖²_F for an ${SIZE} × ${SIZE} parameter W started at zero, on a log scale. A and B have random singular vectors and singular values falling geometrically from 1 to κ^(−1/4), so the Hessian is the Kronecker product BBᵀ ⊗ AᵀA with condition number κ. Every step size decays to zero on a cosine schedule. SGD with momentum (β = 0.9) and Adam treat W as 64 separate numbers; Shampoo (momentum 0.9) preconditions the gradient from both sides with its accumulated row and column statistics; Muon (momentum 0.95, Nesterov) steps along the orthogonalised momentum, every singular direction by the same amount. The default step sizes are roughly the best of a coarse search at κ = 10⁴.`}
      controls={
        <>
          <NumberField
            label="condition number κ"
            value={kappa}
            onChange={(v) => set({ kappa: v })}
            min={1}
            max={1e8}
            log
            ladder={[10, 100, 1e4, 1e6]}
          />
          <NumberField
            label="steps"
            value={steps}
            onChange={(v) => set({ steps: v })}
            min={10}
            max={1000}
            integer
            ladder={[50, 100, 200, 500]}
          />
          {rateField('momentum', 'momentum η', [0.5, 1, 2, 3.5])}
          {rateField('adam', 'Adam α', [0.03, 0.1, 0.3, 1])}
          {rateField('shampoo', 'Shampoo α', [0.1, 0.3, 1, 3])}
          {rateField('muon', 'Muon η', [0.03, 0.1, 0.3, 1])}
          <NumberField
            label="Newton–Schulz iterations"
            value={nsSteps}
            onChange={(v) => set({ nsSteps: v })}
            min={0}
            max={12}
            integer
            ladder={[1, 3, 5, 8]}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={0} max={999} integer />
        </>
      }
      readouts={runs.map((r) => ({
        label: `${r.label} final loss`,
        value: r.run.diverged ? 'diverged' : formatNumber(r.run.losses[r.run.losses.length - 1]),
      }))}
    >
      <ResponsiveChart aspect={720 / 280} build={build} />
    </FigureFrame>
  )
}
