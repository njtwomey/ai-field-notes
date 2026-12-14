import { useCallback, useMemo } from 'react'
import { cartesian, histogram, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { beliefPropagation, enumerate, factorValues, isingModel, logPartition } from 'omai-engine/pgm'

const SIDE = 3
const MAX_ITERS = 500
const TOL = 1e-9
/** omai's grid spins s_<row>_<col>, numbered row by row as nodes 1 to 9. */
const NAMES = Array.from({ length: SIDE * SIDE }, (_, i) => `s_${Math.floor(i / SIDE)}_${i % SIDE}`)
const NODES = NAMES.map((_, i) => i + 1)
const BINS = NODES.flatMap((k) => [k - 0.4, k + 0.4])

/** The 3 × 3 Ising grid with p(x) ∝ exp(J Σ xᵢxⱼ + h Σ xᵢ): exact marginals P(xᵢ = +1) and log Z by enumeration. */
function exact(J: number, h: number) {
  const model = isingModel({ rows: SIDE, cols: SIDE, coupling: J, field: h })
  return {
    marginals: NAMES.map((v) => factorValues(enumerate(model, [v]))[1]),
    logZ: logPartition(model),
  }
}

/** Parallel (flooding) sum-product on the grid with damping, and the Bethe approximation to log Z. */
function loopy(J: number, h: number, damping: number) {
  const model = isingModel({ rows: SIDE, cols: SIDE, coupling: J, field: h })
  const r = beliefPropagation(model, { schedule: 'flooding', damping, tol: TOL, maxIter: MAX_ITERS })
  return {
    marginals: NAMES.map((v) => factorValues(r.marginals[v])[1]),
    iterations: r.iterations,
    converged: r.converged,
    logZ: r.logPartition,
  }
}

export function LoopyIsing() {
  const { values: state, set } = useParams({ J: 0.5, h: 0.1, damping: 0 })
  const t = useTokens()

  const truth = useMemo(() => exact(state.J, state.h), [state.J, state.h])
  const bp = useMemo(() => loopy(state.J, state.h, state.damping), [state.J, state.h, state.damping])

  const maxError = Math.max(...truth.marginals.map((p, i) => Math.abs(p - bp.marginals[i])))

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          histogram(NODES, {
            bins: BINS,
            weights: truth.marginals,
            name: 'exact $P(x_i = +1)$',
            colour: t.tab0,
            opacity: 1,
          }),
          points([{ x: NODES, y: bp.marginals, name: 'loopy BP belief', colour: t.tab1 }]),
        ],
        {
          figure: fig,
          x: { label: 'node', limits: [0.5, SIDE * SIDE + 0.5], ticks: { interval: 1 } },
          y: { label: '$P(x_i = +1)$', limits: [0, 1] },
        },
      ),
    [truth, bp, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Loopy belief propagation on a $3 \times 3$ Ising grid"
      controls={
        <>
          <NumberField
            label="coupling $J$"
            value={state.J}
            onChange={(v) => set({ J: v })}
            min={-1.5}
            max={1.5}
            step={0.05}
          />
          <NumberField
            label="field $h$"
            value={state.h}
            onChange={(v) => set({ h: v })}
            min={-0.5}
            max={0.5}
            step={0.01}
          />
          <NumberField
            label="damping"
            value={state.damping}
            onChange={(v) => set({ damping: v })}
            min={0}
            max={0.9}
            step={0.05}
          />
        </>
      }
      caption="Spins $x_i \in \{-1, +1\}$ on a $3 \times 3$ grid (nodes numbered row by row; node 5 is the centre), with coupling $J$ between neighbours and field $h$ on every node. Blue bars are the exact marginals from all 512 configurations; orange points are loopy BP beliefs after parallel updates. For weak coupling the two agree closely. Strong positive coupling makes loopy BP overconfident, because evidence circulates around the grid's cycles and is counted repeatedly. Strong negative coupling (antiferromagnetic) makes the undamped messages oscillate; damping restores convergence but not accuracy."
      readouts={[
        { label: 'iterations', value: bp.converged ? bp.iterations : `no convergence in ${MAX_ITERS}` },
        { label: 'largest marginal error', value: formatNumber(maxError) },
        { label: 'log Z, exact', value: formatNumber(truth.logZ) },
        { label: 'log Z, Bethe', value: formatNumber(bp.logZ) },
      ]}
    >
      <ResponsiveChart aspect={720 / 280} build={build} />
    </FigureFrame>
  )
}
