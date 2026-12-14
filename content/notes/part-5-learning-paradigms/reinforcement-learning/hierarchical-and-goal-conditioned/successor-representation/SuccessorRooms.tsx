import { useCallback, useMemo, useState } from 'react'
import palette from '@design/palette.json'
import { cartesian } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { cellNear, gridAxes, gridLayers, onFreeCell } from '../_shared/grid-draw'
import { N_STATES, randomWalkMatrix, ROOMS, successorMatrix, successorTd } from '../_shared/successor'

type Source = 'exact' | 'td'
const SOURCES: { value: Source; label: string }[] = [
  { value: 'exact', label: 'exact $(I - \\gamma P)^{-1}$' },
  { value: 'td', label: 'TD estimate' },
]
const P = randomWalkMatrix()

/** The largest value other than at one excluded cell (the self-visit dwarfs the rest). */
function topExcept(values: readonly number[], excluded: number): number {
  let m = 0
  values.forEach((v, i) => {
    if (i !== excluded) m = Math.max(m, v)
  })
  return Math.max(m, 1e-6)
}

/**
 * The successor matrix of the random walk on four rooms (`../_shared/successor`): one row as a map of where the walk
 * goes from a draggable start, and one column, the value of a reward 1 at a draggable goal, from every start.
 */
export function SuccessorRooms() {
  const t = useTokens()
  const { values, set } = useParams({
    gamma: 0.95,
    source: 'exact' as Source,
    steps: 50000,
    alpha: 0.05,
    seed: 1,
  })
  const { gamma, source, steps, alpha, seed } = values
  const [start, setStart] = useState(ROOMS.cellAt(9, 2))
  const [goal, setGoal] = useState(ROOMS.cellAt(3, 9))
  const exact = useMemo(() => successorMatrix(P, N_STATES, gamma), [gamma])
  const td = useMemo(
    () => (source === 'td' ? successorTd(P, N_STATES, gamma, steps, alpha, seed) : undefined),
    [source, gamma, steps, alpha, seed],
  )
  const M = td ?? exact
  const row = M[start] ?? []
  const column = M.map((r) => r[goal] ?? 0)
  const tdError = useMemo(() => {
    if (!td) return undefined
    let num = 0
    let den = 0
    td.forEach((r, i) =>
      r.forEach((v, j) => {
        num += Math.abs(v - (exact[i]?.[j] ?? 0))
        den += Math.abs(exact[i]?.[j] ?? 0)
      }),
    )
    return num / Math.max(den, 1e-12)
  }, [td, exact])

  const buildRow = useCallback(
    (fig: Figure) =>
      cartesian(
        gridLayers(t, ROOMS, {
          values: row,
          range: [0, topExcept(row, start)],
          ramp: palette.sequential,
          label: "$M(s, s')$",
          marks: [{ cell: start, text: 's' }],
        }),
        { figure: fig, ...gridAxes(ROOMS) },
      ),
    [row, start, t],
  )
  const buildColumn = useCallback(
    (fig: Figure) =>
      cartesian(
        gridLayers(t, ROOMS, {
          values: column,
          range: [0, topExcept(column, goal)],
          ramp: palette.sequential,
          label: '$v(s) = M(s, g)$',
          marks: [{ cell: goal, text: 'g' }],
        }),
        { figure: fig, ...gridAxes(ROOMS) },
      ),
    [column, goal, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Successor representation of a random walk in four rooms"
      caption={`The policy is the uniform random walk over the four moves, and nothing ends the walk. Left: row $s$ of the successor matrix $M = (I - \\gamma P)^{-1}$, the expected discounted number of visits to each cell $s'$ from the start $s$ (drag the blue handle on $s$). The row sums to $1/(1 - \\gamma)$; the colour scale stops at the largest entry other than $s$ itself. Right: column $g$ of $M$, which is the value $v = Mr$ of the reward vector $r$ that pays 1 in cell $g$ and 0 elsewhere (drag the blue handle on $g$). Moving $g$ reads a new column of the same matrix, so the values for a new reward cost no new learning. With the TD estimate, $M$ is learnt along one random walk by moving row $M(s, \\cdot)$ towards $e_s + \\gamma M(s', \\cdot)$ after each step.`}
      controls={
        <>
          <NumberField
            label="discount $\gamma$"
            value={gamma}
            onChange={(v) => set({ gamma: v })}
            min={0.5}
            max={0.99}
            step={0.01}
            ladder={[0.8, 0.9, 0.95, 0.99]}
          />
          <Choice label="matrix" value={source} options={SOURCES} onChange={(v) => set({ source: v })} />
          {source === 'td' ? (
            <>
              <NumberField
                label="walk length"
                value={steps}
                onChange={(v) => set({ steps: v })}
                min={1000}
                max={500000}
                step={1000}
                integer
                ladder={[10000, 50000, 200000]}
              />
              <NumberField
                label="step size $\alpha$"
                value={alpha}
                onChange={(v) => set({ alpha: v })}
                min={0.005}
                max={1}
                step={0.005}
                ladder={[0.01, 0.05, 0.1]}
              />
              <NumberField
                label="seed"
                value={seed}
                onChange={(v) => set({ seed: v })}
                min={1}
                max={99}
                step={1}
                integer
              />
            </>
          ) : null}
        </>
      }
      readouts={[
        {
          label: 'sum of row $s$ ($1/(1 - \\gamma)$)',
          value: `${formatNumber(row.reduce((a, b) => a + b, 0))} (${formatNumber(1 / (1 - gamma))})`,
        },
        { label: '$M(s, s)$: discounted returns to $s$', value: formatNumber(row[start] ?? 0) },
        { label: '$v(s) = M(s, g)$', value: formatNumber(row[goal] ?? 0) },
        ...(tdError === undefined
          ? []
          : [{ label: 'TD error, relative to the exact $M$', value: formatNumber(tdError) }]),
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <div className="min-w-0" role="img" aria-label="Successor row of the start cell">
          <ResponsiveChart
            square
            build={buildRow}
            overlay={
              <DraggablePoints
                points={[ROOMS.xy(start)]}
                labels={['start s']}
                colour={() => t.tab0}
                constrain={onFreeCell(ROOMS, start)}
                onChange={(pts) => {
                  const p = pts[0]
                  if (!p) return
                  const cell = cellNear(ROOMS, p)
                  if (cell >= 0 && cell !== start) setStart(cell)
                }}
              />
            }
          />
        </div>
        <div className="min-w-0" role="img" aria-label="Values of a reward at the goal cell">
          <ResponsiveChart
            square
            build={buildColumn}
            overlay={
              <DraggablePoints
                points={[ROOMS.xy(goal)]}
                labels={['goal g']}
                colour={() => t.tab0}
                constrain={onFreeCell(ROOMS, goal)}
                onChange={(pts) => {
                  const p = pts[0]
                  if (!p) return
                  const cell = cellNear(ROOMS, p)
                  if (cell >= 0 && cell !== goal) setGoal(cell)
                }}
              />
            }
          />
        </div>
      </div>
    </FigureFrame>
  )
}
