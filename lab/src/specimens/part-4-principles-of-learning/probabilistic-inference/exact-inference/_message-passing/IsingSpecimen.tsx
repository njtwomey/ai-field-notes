/**
 * Loopy belief propagation on a 5 × 5 Ising grid (omai-engine/pgm `isingModel`, `beliefPropagation`) against the
 * marginals estimated by Gibbs sampling (`gibbsSample`), and their difference.
 */
import { useCallback, useEffect, useMemo, useState } from 'react'
import { beliefPropagation, factorValues, gibbsSample, isingModel } from 'omai-engine/pgm'
import { keyFromPath } from 'omai-engine/random'
import { cartesian, heatmap } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { ControlPanel, FigureFrame, NumberField, ResponsiveChart, useParams } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'

const SIDE = 5
const AXIS = Array.from({ length: SIDE }, (_, i) => i + 1)
/** Spin i of the grid, row-major: omai names the vertex of row r and column c `s_r_c`. */
const NAMES = Array.from({ length: SIDE * SIDE }, (_, i) => `s_${Math.floor(i / SIDE)}_${i % SIDE}`)
/** A field that is positive on the left half and negative on the right, so the marginals vary across the grid. */
const field = (h: number) =>
  Object.fromEntries(NAMES.map((name, i) => [name, (i % SIDE < SIDE / 2 - 0.5 ? h : -h) * (1 - 0.15 * (i % SIDE))]))

const rows = (xs: ArrayLike<number>) =>
  Array.from({ length: SIDE }, (_, r) => Array.from({ length: SIDE }, (_, c) => xs[r * SIDE + c]))

/** A value that follows its input once the input has rested for `ms` (the heavy Gibbs run waits for a release). */
function useSettled<T>(value: T, ms = 200): T {
  const [settled, setSettled] = useState(value)
  useEffect(() => {
    const id = setTimeout(() => setSettled(value), ms)
    return () => clearTimeout(id)
  }, [value, ms])
  return settled
}

/** One square panel of the grid. */
function GridPanel({
  title,
  z,
  range,
  label,
  diverging = false,
  opacity = 1,
}: {
  title: string
  z: number[][]
  range: [number, number]
  label: string
  diverging?: boolean
  opacity?: number
}) {
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          heatmap(z, {
            x: AXIS,
            y: AXIS,
            smooth: 'cells',
            ramp: diverging ? 'rdbu' : 'blues',
            range,
            ...(diverging ? { centre: 0 } : {}),
            label,
            opacity,
            cellText: (v, r, c) => `row ${r + 1}, column ${c + 1}: ${formatNumber(v)}`,
          }),
        ],
        { figure: fig, title, aspect: 'equal', x: { label: 'column' }, y: { label: 'row' } },
      ),
    [z, range, label, diverging, opacity, title],
  )
  return <ResponsiveChart className="min-w-0" square build={build} />
}

/** Loopy BP's beliefs on a 5 × 5 Ising grid against the marginals estimated by Gibbs sampling. */
export function IsingSpecimen() {
  const { values, set } = useParams({ J: 0.4, h: 0.3, damping: 0, sweeps: 2000 })
  const { J, h, damping, sweeps } = values
  const graph = useMemo(() => isingModel({ rows: SIDE, cols: SIDE, coupling: J, field: field(h) }), [J, h])
  const bp = useMemo(() => beliefPropagation(graph, { damping, maxIter: 500 }), [graph, damping])
  // Thousands of Gibbs sweeps: rerun once the controls rest.
  const latest = useMemo(() => ({ graph, sweeps }), [graph, sweeps])
  const settled = useSettled(latest)
  const stale = settled !== latest
  const gibbs = useMemo(() => {
    const samples = gibbsSample(settled.graph, keyFromPath(0, 'lab/ising'), settled.sweeps)
    return NAMES.map((name) => samples.reduce((a, s) => a + (s[name] ?? 0), 0) / Math.max(1, samples.length))
  }, [settled])
  const view = useMemo(() => {
    // State 1 is spin +1 (states '-1', '+1').
    const pb = NAMES.map((name) => {
      const m = bp.marginals[name]
      return m ? (factorValues(m)[1] ?? 0) : 0.5
    })
    const diff = pb.map((p, i) => p - (gibbs[i] ?? 0))
    return { pb: rows(pb), pg: rows(gibbs), diff: rows(diff), worst: Math.max(...diff.map(Math.abs)) }
  }, [bp, gibbs])
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Loopy BP against Gibbs on a 5 × 5 Ising grid"
      purpose="With loops, BP's fixed point only approximates the marginals: strong coupling makes it overconfident near the field's boundary, where Gibbs sampling, unbiased, disagrees."
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · model" columns={2}>
            <NumberField label="coupling J" value={J} onChange={(v) => set({ J: v })} min={-1} max={1.2} step={0.05} />
            <NumberField
              label="field strength h"
              value={h}
              onChange={(v) => set({ h: v })}
              min={0}
              max={1}
              step={0.05}
            />
          </ControlPanel>
          <ControlPanel title="2 · inference" columns={2}>
            <NumberField
              label="BP damping"
              value={damping}
              onChange={(v) => set({ damping: v })}
              min={0}
              max={0.9}
              step={0.05}
            />
            <NumberField
              label="Gibbs sweeps"
              value={sweeps}
              onChange={(v) => set({ sweeps: v })}
              min={200}
              max={10000}
              step={100}
              integer
            />
          </ControlPanel>
        </div>
      }
      readouts={[
        { label: 'BP sweeps', value: bp.converged ? bp.iterations : `no convergence in ${bp.iterations}` },
        { label: 'largest |BP − Gibbs|', value: formatNumber(view.worst) },
        { label: 'Bethe log Z', value: formatNumber(bp.logPartition) },
      ]}
      caption="Spins xᵢ ∈ {−1, +1} with coupling J between neighbours and a field pushing the left half up and the right half down. Left: loopy BP's p(xᵢ = +1) after flooding updates. Middle: the fraction of Gibbs sweeps each spin spent at +1 (after 100 burn-in sweeps; recomputed when the controls rest). Right: their difference (diverging, ±0.2). For weak coupling the two agree to within the Gibbs noise; strong coupling (J near 1) makes BP overconfident near the boundary, because evidence goes round the grid's loops and is counted again. Strong negative coupling can stop undamped BP converging; damping restores convergence."
    >
      <div className="grid w-full grid-cols-1 gap-3 md:grid-cols-3">
        <GridPanel title="loopy BP p(x = +1)" z={view.pb} range={[0, 1]} label="p(x = +1)" />
        <GridPanel title="Gibbs p(x = +1)" z={view.pg} range={[0, 1]} label="p(x = +1)" opacity={stale ? 0.5 : 1} />
        <GridPanel
          title="BP − Gibbs"
          z={view.diff}
          range={[-0.2, 0.2]}
          label="difference"
          diverging
          opacity={stale ? 0.5 : 1}
        />
      </div>
    </FigureFrame>
  )
}
