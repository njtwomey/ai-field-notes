import { useCallback, useEffect, useMemo, type ReactNode } from 'react'
import {
  conicBarrierAlgorithm,
  hungarianAlgorithm,
  knapsack,
  linprog,
  linprogInteriorPoint,
  lpInteriorPointAlgorithm,
  milpAlgorithm,
  qpActiveSet,
  qpActiveSetAlgorithm,
  qpArrays,
  qpInteriorPoint,
  qpInteriorPointAlgorithm,
  quadprog,
  simplexAlgorithm,
  standardForm,
  type BranchNode,
  type LinearProgram,
  type LinprogResult,
  type QuadprogResult,
  type SimplexState,
} from 'omai-engine/optim'
import { keyFromPath, randint } from 'omai-engine/random'
import { needlemanWunsch, smithWaterman, formatAlignment, type Alignment } from 'omai-engine/text'
import { toFlat } from 'omai-engine/tensor'
import { iterate, runAlgorithm } from 'omai-engine/trace'
import { structure, type StructureEdge, type StructureNode } from 'omai-engine/scene'
import { cartesian, heatmap, lines, points, vectorField, type Layer } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { tidyTree } from 'omai-render/layout'
import {
  Choice,
  ControlPanel,
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  onCircle,
  Player,
  Readouts,
  ResponsiveChart,
  Select,
  StructureView,
  Toggle,
  useParams,
  usePlayback,
  useTokens,
  type PlaybackController,
  type ReadoutItem,
} from 'omai-render/react'
import type { Tokens } from 'omai-render/theme'
import { formatValue } from '@lab/views/format'
import { centroid, clipLine, closedPath, lattice, polygonOf, type Pt, type Segment } from './geometry'

// ---------------------------------------------------------------------------------------------------------------------
// Shared pieces.

/** Readouts in titled groups, drawn under the chart. */
function ReadoutGroups(props: { groups: readonly { title: string; items: readonly ReadoutItem[] }[] }) {
  return (
    <div className="mt-3 flex flex-col gap-3">
      {props.groups.map((g) => (
        <div key={g.title}>
          <div className="mb-1 text-xs font-semibold tracking-wide text-muted-foreground uppercase">{g.title}</div>
          <Readouts items={g.items} />
        </div>
      ))}
    </div>
  )
}

/** A walk-through player over n positions, opening at 0 and sent back to 0 whenever `reset` changes. */
function useWalk(n: number, reset: unknown): PlaybackController {
  const playback = usePlayback(Math.max(1, n), { fps: 60 })
  const { seek } = playback
  useEffect(() => seek(0), [reset, seek])
  return playback
}

function PlayerRow({ playback, stamp }: { playback: PlaybackController; stamp?: (k: number) => string }) {
  return (
    <div className="w-full">
      <Player controller={playback} {...(stamp === undefined ? {} : { stamp })} />
    </div>
  )
}

/** Segments as one NaN-separated line. */
const segmentLine = (segments: readonly Segment[]) => ({
  x: segments.flatMap((s) => [s.from[0], s.to[0], NaN]),
  y: segments.flatMap((s) => [s.from[1], s.to[1], NaN]),
})

const pathOf = (pts: readonly (readonly number[])[]) => ({
  x: pts.map((p) => p[0] ?? NaN),
  y: pts.map((p) => p[1] ?? NaN),
})

/** The layers of a 2-D constraint set: constraint lines (muted) and the feasible polygon (slot 0). */
function regionLayers(t: Tokens, region: readonly Pt[], segments: readonly Segment[]): Layer[] {
  const ring = closedPath(region)
  const cut = segmentLine(segments)
  return [
    ...(cut.x.length > 0 ? [lines([{ x: cut.x, y: cut.y, colour: t.muted, width: 1 }])] : []),
    lines([{ name: 'feasible region', x: ring.x, y: ring.y, colour: t.tab0 }]),
  ]
}

/** A square chart of a region on [lo, hi]² with equal units. */
function RegionChart({
  box,
  layers,
  labels = ['x₁', 'x₂'],
  overlay,
}: {
  box: [number, number]
  layers: (t: Tokens) => Layer[]
  labels?: [string, string]
  overlay?: ReactNode
}) {
  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(layers(t), {
        figure: fig,
        aspect: 'equal',
        x: { label: labels[0], limits: box },
        y: { label: labels[1], limits: box },
      }),
    [layers, t, box, labels],
  )
  return (
    <div className="mx-auto w-full max-w-lg">
      <ResponsiveChart square build={build} overlay={overlay} />
    </div>
  )
}

// ---------------------------------------------------------------------------------------------------------------------
// A 2-D linear program shared by the simplex and interior-point figures: maximise u·x over a hexagon.

const LP_A = [
  [1, 1],
  [-1, 2],
  [2, 1],
  [1, 0],
]
const LP_B = [6, 8, 10, 4.5]
const BOX: [number, number] = [-0.5, 6.5]
const NON_NEGATIVE = [
  [-1, 0],
  [0, -1],
]
/** Length of the objective arrow. */
const ARROW = 1.4

/** Constraint lines as segments across the view box. */
function constraintSegments(A: readonly (readonly number[])[], b: readonly number[], box = BOX): Segment[] {
  return A.flatMap((a, i) => {
    const s = clipLine(a, b[i] ?? 0, box)
    return s ? [s] : []
  })
}

/** The objective arrow u from the region's centre, as layers, and its tip as a handle on a circle that sets the angle. */
function directionLayers(t: Tokens, theta: number, centre: Pt): Layer[] {
  const tip: Pt = [centre[0] + ARROW * Math.cos(theta), centre[1] + ARROW * Math.sin(theta)]
  return [
    vectorField([{ from: centre, to: tip, magnitude: 1 }], { colour: t.tab3, width: 2, head: 10 }),
    points([{ x: [tip[0]], y: [tip[1]], symbol: 'none', labels: ['u'], labelOffset: [8, -8], labelColour: t.fg }]),
  ]
}

function DirectionHandle({ theta, centre, onDegrees }: { theta: number; centre: Pt; onDegrees: (d: number) => void }) {
  const t = useTokens()
  return (
    <DraggablePoints
      points={[[centre[0] + ARROW * Math.cos(theta), centre[1] + ARROW * Math.sin(theta)]]}
      labels={['objective direction']}
      colour={t.tab3}
      constrain={onCircle(centre, ARROW)}
      onChange={(pts) => {
        const p = pts[0]
        if (p === undefined) return
        const a = Math.atan2(p[1] - centre[1], p[0] - centre[0])
        onDegrees(Math.round((((a * 180) / Math.PI + 360) % 360) * 10) / 10)
      }}
    />
  )
}

type PivotRule = 'bland' | 'dantzig'
const PIVOT_RULES: { value: PivotRule; label: string }[] = [
  { value: 'bland', label: "Bland's rule" },
  { value: 'dantzig', label: "Dantzig's rule" },
]

/** Column labels of a simplex tableau: the variables, the slacks, then the artificial variables of phase 1. */
function tableauLabels(form: ReturnType<typeof standardForm>, cols: number): string[] {
  const named = form.columns.map((c) => (c.kind === 'slack' ? `s${c.index + 1}` : `x${c.index + 1}`))
  return Array.from({ length: cols }, (_, k) => named[k] ?? `a${k - named.length + 1}`)
}

/** The tableau as a table: the pivot's column and row of the step just made are highlighted. */
function TableauTable({ state, labels }: { state: SimplexState; labels: readonly string[] }) {
  const width = state.cols + 1
  const entering = state.pivot?.entering ?? -1
  const leaving = state.pivot ? state.basis.indexOf(entering) : -1
  const rows = Array.from({ length: state.rows + 1 }, (_, r) =>
    Array.from({ length: width }, (_, k) => state.tableau[r * width + k] ?? NaN),
  )
  return (
    <table className="font-mono text-xs tabular-nums">
      <thead>
        <tr>
          <th className="px-2 text-left text-muted-foreground">basis</th>
          {labels.map((l, k) => (
            <th key={k} className={`px-2 text-right ${k === entering ? 'bg-muted' : ''}`}>
              {l}
            </th>
          ))}
          <th className="px-2 text-right">rhs</th>
        </tr>
      </thead>
      <tbody>
        {rows.map((row, r) => (
          <tr key={r} className={`border-t border-border ${r === leaving ? 'bg-muted' : ''}`}>
            <td className="px-2 text-muted-foreground">
              {r < state.rows ? (labels[state.basis[r] ?? -1] ?? '') : state.phase === 1 ? 'w' : 'z'}
            </td>
            {row.map((v, k) => (
              <td
                key={k}
                className={`px-2 text-right ${r === leaving && k === entering ? 'font-bold text-foreground' : ''}`}
              >
                {formatValue(Number((Math.abs(v) < 1e-12 ? 0 : v).toPrecision(4)))}
              </td>
            ))}
          </tr>
        ))}
      </tbody>
    </table>
  )
}

export function SimplexSpecimen() {
  const { values, set } = useParams({ degrees: 55, rule: 'bland' as PivotRule, phase1: false as boolean })
  const { degrees, rule, phase1 } = values
  const theta = (degrees * Math.PI) / 180
  const { A, b } = useMemo(
    () => ({ A: phase1 ? [...LP_A, [-1, -1]] : LP_A, b: phase1 ? [...LP_B, -2] : LP_B }),
    [phase1],
  )
  const region = useMemo(() => polygonOf([...A, ...NON_NEGATIVE], [...b, 0, 0]), [A, b])
  // The two-phase simplex on the standard form, one state per pivot (or phase switch).
  const run = useMemo(() => {
    const form = standardForm({ c: [-Math.cos(theta), -Math.sin(theta)], aUb: A, bUb: b })
    const states = Array.from(iterate(simplexAlgorithm(form, { pivotRule: rule }), { maxSteps: 100 }), (s) => s.state)
    return { form, states }
  }, [theta, A, b, rule])
  const playback = useWalk(run.states.length, `${rule}${phase1}`)
  const position = Math.min(playback.frame, run.states.length - 1)
  const state = run.states[position]
  const vertices = useMemo(() => run.states.map((s) => s.path.at(-1)?.x ?? [NaN, NaN]), [run])
  const centre = useMemo(() => centroid(region), [region])
  const segments = useMemo(() => constraintSegments(A, b), [A, b])
  const walked = useMemo(() => pathOf(vertices.slice(0, position + 1)), [vertices, position])
  const here = vertices[position] ?? [NaN, NaN]
  const layers = useCallback(
    (t: Tokens) => [
      ...regionLayers(t, region, segments),
      lines([{ name: 'vertices visited', x: walked.x, y: walked.y, colour: t.tab1, markers: true }]),
      points([{ name: 'current basic solution', x: [here[0] ?? NaN], y: [here[1] ?? NaN], colour: t.fg, size: 9 }]),
      ...directionLayers(t, theta, centre),
    ],
    [region, segments, walked, here, theta, centre],
  )
  const labels = useMemo(() => (state ? tableauLabels(run.form, state.cols) : []), [run, state])
  const pivot = state?.pivot
  const event = !state
    ? '—'
    : state.finished
      ? state.solution.status
      : pivot
        ? 'pivot'
        : position === 0
          ? 'start'
          : 'phase 1 → phase 2'
  const objective = state?.path.at(-1)?.objective ?? NaN
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Simplex pivots on a 2-D linear program"
      purpose="Each pivot moves from one vertex of the feasible polygon to a neighbour along an edge that improves u·x; when the origin is infeasible, phase 1 first finds a vertex by minimising the artificial variables."
      playback={playback}
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel columns={3}>
            <NumberField
              label="objective direction u (degrees)"
              value={degrees}
              onChange={(v) => set({ degrees: v })}
              min={0}
              max={360}
              step={1}
            />
            <Select label="pivot rule" value={rule} options={PIVOT_RULES} onChange={(v) => set({ rule: v })} />
            <Toggle label="add x + y ≥ 2 (needs phase 1)" value={phase1} onChange={(v) => set({ phase1: v })} />
          </ControlPanel>
          <PlayerRow playback={playback} stamp={(k) => `step ${k}`} />
        </div>
      }
      caption="Drag the arrow's tip to turn the objective. Step through the pivots with the player; the tableau highlights the column that entered and the row it entered in at the step just made. Switch on x + y ≥ 2: the origin leaves the region and phase 1 runs first."
    >
      <RegionChart
        box={BOX}
        layers={layers}
        overlay={<DirectionHandle theta={theta} centre={centre} onDegrees={(d) => set({ degrees: d })} />}
      />
      {state && (
        <ReadoutGroups
          groups={[
            {
              title: 'pivot',
              items: [
                { label: 'phase', value: String(state.phase) },
                { label: 'event', value: event },
                { label: 'entered', value: pivot ? (labels[pivot.entering] ?? '—') : '—' },
                { label: 'left', value: pivot ? (labels[pivot.leaving] ?? '—') : '—' },
                {
                  label: state.phase === 1 ? 'objective (phase 1)' : 'u·x',
                  value: formatValue(state.phase === 1 ? objective : -objective),
                },
                { label: 'pivots', value: String(state.iterations) },
                { label: 'status', value: state.finished ? state.solution.status : 'running' },
              ],
            },
          ]}
        />
      )}
      {state && (
        <div className="mt-3 overflow-x-auto">
          <TableauTable state={state} labels={labels} />
        </div>
      )}
    </FigureFrame>
  )
}

/** The central path is drawn from t = 1/μ = 10^-1.5 to 10^5.5, 60 points a geometric step apart. */
const T0 = 10 ** -1.5
const T_STEP = 10 ** (7 / 59)
const T_END = 10 ** 5.5

export function InteriorPointSpecimen() {
  const { values, set } = useParams({ degrees: 55 })
  const theta = (values.degrees * Math.PI) / 180
  const c = useMemo(() => [-Math.cos(theta), -Math.sin(theta)], [theta])
  const region = useMemo(() => polygonOf([...LP_A, ...NON_NEGATIVE], [...LP_B, 0, 0]), [])
  // Mehrotra's predictor-corrector on the homogeneous self-dual embedding, one state per iteration.
  const states = useMemo(
    () =>
      Array.from(
        iterate(lpInteriorPointAlgorithm(standardForm({ c, aUb: LP_A, bUb: LP_B })), { maxSteps: 60 }),
        (s) => s.state,
      ),
    [c],
  )
  // The central path x(μ): the barrier method centred at t = 1/μ for each t on a geometric grid (phase 2 states).
  const central = useMemo(() => {
    const algorithm = conicBarrierAlgorithm(
      { c, G: [...LP_A, ...NON_NEGATIVE], h: [...LP_B, 0, 0] },
      { t0: T0, mu: T_STEP, tol: 1e-12 },
    )
    const pts: number[][] = []
    for (const { state } of iterate(algorithm, { maxSteps: 200 })) {
      if (state.phase === 2 && state.t <= T_END) pts.push(Array.from(state.x))
      if (state.t > T_END) break
    }
    return pathOf(pts)
  }, [c])
  const playback = useWalk(states.length, null)
  const position = Math.min(playback.frame, states.length - 1)
  const state = states[position]
  const iterates = useMemo(() => states.map((s) => s.path.at(-1)?.x ?? [NaN, NaN]), [states])
  const centre = useMemo(() => centroid(region), [region])
  const segments = useMemo(() => constraintSegments(LP_A, LP_B), [])
  const walked = useMemo(() => pathOf(iterates.slice(0, position + 1)), [iterates, position])
  const here = iterates[position] ?? [NaN, NaN]
  const layers = useCallback(
    (t: Tokens) => [
      ...regionLayers(t, region, segments),
      lines([{ name: 'central path x(μ)', x: central.x, y: central.y, colour: t.tab2, dash: 'dashed' }]),
      lines([{ name: 'Mehrotra iterates', x: walked.x, y: walked.y, colour: t.tab1, markers: true }]),
      points([{ name: 'current iterate', x: [here[0] ?? NaN], y: [here[1] ?? NaN], colour: t.fg, size: 9 }]),
      ...directionLayers(t, theta, centre),
    ],
    [region, segments, central, walked, here, theta, centre],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Interior-point method and the central path"
      purpose="The central path x(μ) minimises −u·x − μ Σ log(slacks) and runs from the analytic centre (large μ) to the optimal vertex (μ → 0); Mehrotra's predictor–corrector follows it, cutting μ by orders of magnitude per step."
      playback={playback}
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel columns={1}>
            <NumberField
              label="objective direction u (degrees)"
              value={values.degrees}
              onChange={(v) => set({ degrees: v })}
              min={0}
              max={360}
              step={1}
            />
          </ControlPanel>
          <PlayerRow playback={playback} stamp={(k) => `iteration ${k}`} />
        </div>
      }
      caption="Drag the arrow's tip to turn the objective: the central path (dashed, from the barrier method centred at μ = 10^1.5 down to 10^−5.5) bends to its new optimal vertex. Step through the iterations from the start to see the residuals fall; the method works on the homogeneous self-dual embedding, so τ and κ show whether it is heading to an optimum (κ → 0) or a certificate of infeasibility (τ → 0)."
    >
      <RegionChart
        box={BOX}
        layers={layers}
        overlay={<DirectionHandle theta={theta} centre={centre} onDegrees={(d) => set({ degrees: d })} />}
      />
      {state && (
        <ReadoutGroups
          groups={[
            {
              title: 'barrier',
              items: [
                { label: 'complementarity ρμ', value: formatValue(state.rhoMu) },
                { label: 'τ', value: formatValue(state.tau) },
                { label: 'κ', value: formatValue(state.kappa) },
              ],
            },
            {
              title: 'convergence',
              items: [
                { label: 'primal residual', value: formatValue(state.rhoP) },
                { label: 'dual residual', value: formatValue(state.rhoD) },
                { label: 'relative gap', value: formatValue(state.rhoA) },
                { label: 'u·x', value: formatValue(-(state.path.at(-1)?.objective ?? NaN)) },
              ],
            },
          ]}
        />
      )}
    </FigureFrame>
  )
}

// ---------------------------------------------------------------------------------------------------------------------
// Integer programming: branch and bound, and Gomory cuts, on max 5x + 8y s.t. x + y ≤ 6, 5x + 9y ≤ 45.

const IP_A = [
  [1, 1],
  [5, 9],
]
const IP_B = [6, 45]
const IP_C = [-5, -8]
const IP_BOX: [number, number] = [-0.5, 7]
const GRID = lattice(0, 7)

/** Palette slot by how a node ended: integral leaves and pruned leaves differ; branched nodes stay ink. */
const OUTCOME_SLOT: Partial<Record<BranchNode['outcome'], 'tab2' | 'tab3'>> = {
  integral: 'tab2',
  infeasible: 'tab3',
  pruned: 'tab3',
  unbounded: 'tab3',
}
const OUTCOME_NOTE: Record<BranchNode['outcome'], string> = {
  branched: '',
  integral: 'integral',
  infeasible: 'infeasible',
  pruned: 'pruned: bound',
  unbounded: 'unbounded',
}

const branchLabel = (n: BranchNode) =>
  n.branch ? `x${n.branch.variable + 1} ${n.branch.side === 'down' ? '≤' : '≥'} ${n.branch.bound}` : 'root'

/** A node's bounds, read from the branchings on its path from the root. */
function boundsOf(tree: readonly BranchNode[], node: BranchNode): { lower: number[]; upper: number[] } {
  const lower = [0, 0]
  const upper = [Infinity, Infinity]
  const byId = new Map(tree.map((n) => [n.id, n]))
  for (let n: BranchNode | undefined = node; n; n = byId.get(n.parent)) {
    const b = n.branch
    if (!b) continue
    if (b.side === 'down') upper[b.variable] = Math.min(upper[b.variable] ?? Infinity, b.bound)
    else lower[b.variable] = Math.max(lower[b.variable] ?? 0, b.bound)
  }
  return { lower, upper }
}

type Strategy = 'depth-first' | 'best-first'
const STRATEGIES: { value: Strategy; label: string }[] = [
  { value: 'depth-first', label: 'depth-first' },
  { value: 'best-first', label: 'best-first' },
]

export function BranchAndBoundSpecimen() {
  const tk = useTokens()
  const { values, set } = useParams({ strategy: 'depth-first' as Strategy })
  const strategy = values.strategy
  // omai-engine's branch and bound: one node processed per step; the tree records every processed node.
  const states = useMemo(
    () =>
      Array.from(
        iterate(milpAlgorithm({ c: IP_C, aUb: IP_A, bUb: IP_B }, { strategy }), { maxSteps: 200 }),
        (s) => s.state,
      ),
    [strategy],
  )
  // Opens on the finished search: the tree's size is the point; play from the start to watch it grow.
  const playback = usePlayback(states.length, { fps: 60 })
  const { seek } = playback
  useEffect(() => seek(states.length - 1), [states, seek])
  const position = Math.min(playback.frame, states.length - 1)
  const state = states[position]
  const finalTree = useMemo(() => states[states.length - 1]?.tree ?? [], [states])
  const tree = state?.tree ?? []
  const node = tree[tree.length - 1]
  // The node's LP optimum, from the relaxation within its bounds.
  const relaxation = useMemo(() => {
    if (!node) return null
    const { lower, upper } = boundsOf(finalTree, node)
    const bounds = lower.map((l, j): [number, number | null] => [
      l,
      Number.isFinite(upper[j] ?? Infinity) ? (upper[j] ?? null) : null,
    ])
    const r = linprog({ c: IP_C, aUb: IP_A, bUb: IP_B, bounds })
    return { lower, upper, x: r.status === 'optimal' ? toFlat(r.x) : null }
  }, [node, finalTree])
  const region = useMemo(() => polygonOf([...IP_A, ...NON_NEGATIVE], [...IP_B, 0, 0]), [])
  const layout = useMemo(
    () =>
      tidyTree(
        {
          nodes: finalTree.map((n) => ({ id: `n${n.id}`, width: 56, height: 26 })),
          edges: finalTree.flatMap((n) => (n.parent < 0 ? [] : [{ from: `n${n.parent}`, to: `n${n.id}` }])),
        },
        { levelSep: 48, siblingSep: 16, margin: 0 },
      ),
    [finalTree],
  )
  const diagram = useMemo(() => {
    const shown: StructureNode[] = tree.map((n) => {
      const slot = OUTCOME_SLOT[n.outcome]
      const box = layout.nodes[`n${n.id}`]
      const note = OUTCOME_NOTE[n.outcome]
      return {
        id: `n${n.id}`,
        label: n.outcome === 'infeasible' ? '∅' : String(+(-n.value).toFixed(2)),
        role: 'other',
        ...(note ? { note } : {}),
        ...(box === undefined ? {} : { position: [box.x, box.y] as const }),
        look: {
          shape: 'round',
          fill: slot ?? 'bg',
          fillOpacity: slot === undefined ? 1 : 0.3,
          stroke: slot ?? 'fg',
          strokeWidth: n.id === node?.id ? 3 : 1.2,
        },
      }
    })
    const edges: StructureEdge[] = tree.flatMap((n) =>
      n.parent < 0
        ? []
        : [
            {
              from: `n${n.parent}`,
              to: `n${n.id}`,
              directed: true,
              label: branchLabel(n),
              look: { stroke: n.id === node?.id ? 'accent' : 'muted' },
            },
          ],
    )
    return structure('tree', shown, edges, { direction: 'down' })
  }, [tree, layout, node])
  const build = useCallback(
    (fig: Figure) => {
      const ring = closedPath(region)
      const lo = relaxation?.lower ?? [0, 0]
      const hi = relaxation?.upper ?? [Infinity, Infinity]
      const [lx, ly] = lo.map((v) => Math.max(v, IP_BOX[0]))
      const [ux, uy] = hi.map((v) => Math.min(v, IP_BOX[1]))
      return cartesian(
        [
          lines([{ name: 'feasible region', x: ring.x, y: ring.y, colour: tk.tab0 }]),
          points([{ name: 'integer points', x: GRID.x, y: GRID.y, colour: tk.muted, size: 4 }]),
          lines([
            {
              name: "node's bounds",
              x: [lx ?? 0, ux ?? 0, ux ?? 0, lx ?? 0, lx ?? 0],
              y: [ly ?? 0, ly ?? 0, uy ?? 0, uy ?? 0, ly ?? 0],
              colour: tk.tab1,
              dash: 'dashed',
            },
          ]),
          ...(relaxation?.x
            ? [
                points([
                  {
                    name: "node's LP optimum",
                    x: [relaxation.x[0] ?? NaN],
                    y: [relaxation.x[1] ?? NaN],
                    colour: tk.fg,
                    size: 9,
                  },
                ]),
              ]
            : []),
          ...(state?.incumbent
            ? [
                points([
                  {
                    name: 'incumbent',
                    x: [state.incumbent.x[0] ?? NaN],
                    y: [state.incumbent.x[1] ?? NaN],
                    colour: tk.tab2,
                    size: 9,
                  },
                ]),
              ]
            : []),
        ],
        { figure: fig, aspect: 'equal', x: { label: 'x', limits: IP_BOX }, y: { label: 'y', limits: IP_BOX } },
      )
    },
    [region, relaxation, state, tk],
  )
  const best = state ? Math.min(...state.open.map((o) => o.bound), state.incumbent?.value ?? Infinity) : NaN
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Branch and bound"
      purpose="Each node solves the LP relaxation within its bounds, then branches on a fractional variable or is pruned (infeasible, or its bound cannot beat the incumbent); the order nodes are taken in decides how many are needed."
      playback={playback}
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel columns={1}>
            <Choice
              label="node selection"
              value={strategy}
              options={STRATEGIES}
              onChange={(v) => set({ strategy: v })}
            />
          </ControlPanel>
          <PlayerRow playback={playback} stamp={(k) => `nodes processed: ${k}`} />
        </div>
      }
      caption="Maximise 5x + 8y subject to x + y ≤ 6 and 5x + 9y ≤ 45 over the integers. Values are shown for the maximisation (the solver minimises −5x − 8y). The figure opens on the finished search: the tree's size is the point. Each tree node shows its relaxation's value, a bound on what its subtree can reach; edges show the branching constraint. Integral leaves and pruned ones (∅: infeasible) take different colours; the heavy-ringed node is the one just processed. Play from the start with each node selection and compare how many nodes they need."
    >
      <div className="grid gap-4 md:grid-cols-2">
        <div role="img" aria-label="Branch-and-bound search tree" className="w-full">
          <StructureView structure={diagram} layout="manual" frame={false} zoomControls={false} />
        </div>
        <ResponsiveChart square build={build} />
      </div>
      {state && (
        <ReadoutGroups
          groups={[
            {
              title: 'node',
              items: [
                { label: 'node', value: node ? `${node.id} (${branchLabel(node)})` : '—' },
                { label: 'outcome', value: node?.outcome ?? '—' },
                { label: 'node bound', value: node ? formatValue(-node.value) : '—' },
              ],
            },
            {
              title: 'search',
              items: [
                { label: 'incumbent', value: state.incumbent ? formatValue(-state.incumbent.value) : 'none' },
                { label: 'best bound', value: Number.isFinite(best) ? formatValue(-best) : '—' },
                { label: 'open nodes', value: String(state.open.length) },
              ],
            },
          ]}
        />
      )}
    </FigureFrame>
  )
}

/**
 * Fractional Gomory cuts written as Chvátal–Gomory cuts in x: from the optimal tableau (omai-engine's simplex) take the
 * row of the most fractional basic variable, its slack coefficients u (row i of B⁻¹), multipliers λ = frac(u), and add
 * ⌊λᵀA⌋ x ≤ ⌊λᵀb⌋; then solve again. Integer A and b keep every slack integral, so each cut is a fractional cut.
 */
function gomoryRun(A0: readonly number[][], b0: readonly number[], c: readonly number[], maxCuts: number) {
  const A = A0.map((r) => [...r])
  const b = [...b0]
  const steps: {
    x: number[]
    objective: number
    cuts: { a: number[]; b: number }[]
    pivots: number
    status: string
  }[] = []
  const frac = (v: number) => v - Math.floor(v + 1e-9)
  for (let k = 0; k <= maxCuts; k++) {
    const form = standardForm({ c: [...c], aUb: A, bUb: b })
    const { state } = runAlgorithm(simplexAlgorithm(form), { maxSteps: 500 })
    const x = state.path.at(-1)?.x ?? []
    const cuts = A.slice(A0.length).map((a, i) => ({ a, b: b[A0.length + i] ?? 0 }))
    const fractional = x.some((v) => frac(v) > 1e-7 && frac(v) < 1 - 1e-7)
    steps.push({
      x: [...x],
      objective: state.path.at(-1)?.objective ?? NaN,
      cuts,
      pivots: state.iterations,
      status: state.solution.status === 'optimal' ? (fractional ? 'fractional' : 'integral') : state.solution.status,
    })
    if (!fractional || state.solution.status !== 'optimal') break
    const width = state.cols + 1
    let row = -1
    let most = 0
    for (let r = 0; r < state.rows; r++) {
      if (form.columns[state.basis[r] ?? -1]?.kind !== 'shift') continue
      const f = frac(state.tableau[r * width + state.cols] ?? 0)
      const d = Math.min(f, 1 - f)
      if (d > 1e-7 && d > most) {
        most = d
        row = r
      }
    }
    if (row < 0) break
    const lambda = A.map((_, i) => {
      const s = form.slackOf[i] ?? -1
      const f = frac(s >= 0 ? (state.tableau[row * width + s] ?? 0) : 0)
      return f < 1e-9 || f > 1 - 1e-9 ? 0 : f
    })
    A.push(c.map((_, j) => Math.floor(A.reduce((s, r, i) => s + (lambda[i] ?? 0) * (r[j] ?? 0), 0) + 1e-9)))
    b.push(Math.floor(b.reduce((s, v, i) => s + (lambda[i] ?? 0) * v, 0) + 1e-9))
  }
  return steps
}

export function GomorySpecimen() {
  const steps = useMemo(() => gomoryRun(IP_A, IP_B, IP_C, 30), [])
  const playback = useWalk(steps.length, null)
  const position = Math.min(playback.frame, steps.length - 1)
  const state = steps[position]
  const cuts = useMemo(() => state?.cuts ?? [], [state])
  const region = useMemo(
    () => polygonOf([...IP_A, ...NON_NEGATIVE, ...cuts.map((c) => c.a)], [...IP_B, 0, 0, ...cuts.map((c) => c.b)]),
    [cuts],
  )
  const optima = useMemo(() => pathOf(steps.slice(0, position + 1).map((s) => s.x)), [steps, position])
  const segments = useMemo(
    () =>
      cuts.flatMap((c) => {
        const s = clipLine(c.a, c.b, IP_BOX)
        return s ? [s] : []
      }),
    [cuts],
  )
  const last = cuts[cuts.length - 1]
  const cutText = last ? `${last.a.map((v, j) => `${v}·x${j + 1}`).join(' + ')} ≤ ${last.b}` : '—'
  const layers = useCallback(
    (t: Tokens) => [
      ...regionLayers(t, region, segments),
      points([{ name: 'integer points', x: GRID.x, y: GRID.y, colour: t.muted, size: 4 }]),
      lines([{ name: 'LP optimum after each cut', x: optima.x, y: optima.y, colour: t.tab1, markers: true }]),
      points([{ name: 'current LP optimum', x: [state?.x[0] ?? NaN], y: [state?.x[1] ?? NaN], colour: t.fg, size: 9 }]),
    ],
    [region, segments, optima, state],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Gomory fractional cuts"
      purpose="Each Gomory cut, read from a tableau row whose basic variable is fractional, removes the current LP vertex and no integer point; after enough cuts the LP optimum is integral."
      playback={playback}
      controls={<PlayerRow playback={playback} stamp={(k) => `cuts: ${k}`} />}
      readouts={[
        { label: 'cuts', value: String(cuts.length) },
        { label: 'latest cut', value: cutText },
        { label: 'simplex pivots (re-solve)', value: String(state?.pivots ?? '—') },
        { label: '5x + 8y', value: formatValue(-(state?.objective ?? NaN)) },
        { label: 'status', value: state?.status ?? '—' },
      ]}
      caption="The integer program of the branch-and-bound figure, solved by cutting planes. Each cut is the fractional cut of the most fractional tableau row, written in x as a Chvátal–Gomory cut ⌊λᵀA⌋x ≤ ⌊λᵀb⌋ with λ the fractional parts of that row's slack coefficients; omai-engine's simplex then solves the tightened relaxation again. Step through the cuts: the cut lines (thin) shave the relaxation (the polygon) towards the integer hull, and the LP optimum (ink) moves until it lands on an integer point."
    >
      <RegionChart box={IP_BOX} layers={layers} labels={['x', 'y']} />
    </FigureFrame>
  )
}

// ---------------------------------------------------------------------------------------------------------------------
// Dynamic programming tables.

/** A table (rows × columns) drawn as cells with row 0 at the top: cell (i, j) sits at (j, −i). */
function TableChart({
  table,
  labels,
  valueLabel,
  diverging,
  range,
  overlay,
}: {
  table: readonly (readonly number[])[]
  labels: [string, string]
  valueLabel: string
  diverging?: boolean
  range?: [number, number]
  overlay?: (t: Tokens) => Layer[]
}) {
  const t = useTokens()
  const m = table.length
  const n = table[0]?.length ?? 0
  const surface = useMemo(() => {
    const z = Array.from({ length: m }, (_, i) => [...(table[m - 1 - i] ?? [])])
    const top = Math.max(1, ...table.flat().map((v) => Math.abs(v)))
    return heatmap(z, {
      x: [0, Math.max(1, n - 1)],
      y: [-(m - 1), 0],
      smooth: 'cells',
      ramp: diverging ? 'rdbu' : 'blues',
      ...(diverging ? { centre: 0, range: [-top, top] as [number, number] } : range ? { range } : {}),
      label: valueLabel,
      cellText: (v) => (Number.isFinite(v) ? String(Math.round(v * 100) / 100) : ''),
    })
  }, [table, m, n, diverging, range, valueLabel])
  // The values printed in their cells.
  const numbers = useCallback(
    (tk: Tokens): Layer[] => {
      const cells = table.flatMap((row, i) =>
        row.flatMap((v, j) => (Number.isFinite(v) ? [{ x: j, y: -i, text: String(Math.round(v * 100) / 100) }] : [])),
      )
      if (cells.length === 0) return []
      return [
        points([
          {
            x: cells.map((c) => c.x),
            y: cells.map((c) => c.y),
            symbol: 'none',
            labels: cells.map((c) => c.text),
            labelPosition: 'inside',
            labelColour: tk.fg,
            labelSize: 11,
          },
        ]),
      ]
    },
    [table],
  )
  const build = useCallback(
    (fig: Figure) =>
      cartesian([surface, ...numbers(t), ...(overlay ? overlay(t) : [])], {
        figure: fig,
        aspect: 'equal',
        x: { label: labels[0], limits: [-0.5, n - 0.5] },
        y: { label: labels[1], limits: [-(m - 0.5), 0.5], format: (v: number) => String(Math.round(-v)) },
      }),
    [surface, numbers, overlay, t, labels, m, n],
  )
  return <ResponsiveChart aspect={Math.max(1, (n + 2) / (m + 1))} build={build} />
}

const VALUES = [6, 10, 12, 7, 3, 9]
const WEIGHTS = [1, 2, 3, 2, 1, 4]

export function KnapsackSpecimen() {
  const { values, set } = useParams({ capacity: 8 })
  const capacity = values.capacity
  // Cell (i, c): omai-engine's knapsack on the first i items with capacity c; row 0 has no items.
  const table = useMemo(
    () =>
      Array.from({ length: VALUES.length + 1 }, (_, i) =>
        Array.from({ length: capacity + 1 }, (_, c) =>
          i === 0 ? 0 : knapsack(VALUES.slice(0, i), WEIGHTS.slice(0, i), c).value,
        ),
      ),
    [capacity],
  )
  const result = useMemo(() => knapsack(VALUES, WEIGHTS, capacity), [capacity])
  const playback = useWalk(VALUES.length + 1, capacity)
  const position = Math.min(playback.frame, VALUES.length)
  const filled = position === VALUES.length
  const shown = useMemo(() => table.map((r, i) => (i <= position ? r : r.map(() => NaN))), [table, position])
  // The traceback: from (n, C) up the rows; taking item i moves left by its weight.
  const traceback = useMemo(() => {
    const x: number[] = []
    const y: number[] = []
    let c = capacity
    for (let i = VALUES.length; i >= 0; i--) {
      x.push(c)
      y.push(-i)
      if (i > 0 && result.items.includes(i - 1)) c -= WEIGHTS[i - 1] ?? 0
    }
    return { x, y }
  }, [capacity, result])
  const overlay = useCallback(
    (t: Tokens) =>
      filled ? [lines([{ name: 'traceback', x: traceback.x, y: traceback.y, colour: t.tab1, markers: true }])] : [],
    [filled, traceback],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="0/1 knapsack table"
      purpose="Cell (i, c) is the best value from the first i items within capacity c, T[i][c] = max(T[i−1][c], T[i−1][c − wᵢ] + vᵢ), so the table fills row by row and the traceback reads the chosen items back."
      playback={playback}
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel columns={1}>
            <NumberField
              label="capacity C"
              value={capacity}
              onChange={(v) => set({ capacity: v })}
              min={1}
              max={13}
              integer
            />
          </ControlPanel>
          <PlayerRow playback={playback} stamp={(k) => `rows filled: ${k}`} />
        </div>
      }
      caption="Each cell is omai-engine's knapsack on the first i items at capacity c. Play to fill the rows; once the table is full the traceback path marks the items taken (a step up and left takes item i). The colour scale is held at the final best value."
    >
      <TableChart
        table={shown}
        labels={['capacity c', 'items i']}
        valueLabel="best value"
        range={[0, Math.max(1, result.value)]}
        overlay={overlay}
      />
      <ReadoutGroups
        groups={[
          {
            title: 'items',
            items: [
              { label: 'values', value: VALUES.join(', ') },
              { label: 'weights', value: WEIGHTS.join(', ') },
            ],
          },
          {
            title: 'answer',
            items: [
              { label: 'best value', value: filled ? String(result.value) : '…' },
              { label: 'chosen', value: filled ? result.items.map((i) => `item ${i + 1}`).join(', ') : '…' },
              { label: 'weight used', value: filled ? String(result.weight) : '…' },
            ],
          },
        ]}
      />
    </FigureFrame>
  )
}

const PAIRS = {
  'GATTACA / GCATGCU': ['GATTACA', 'GCATGCU'],
  'TGTTACGG / GGTTGACTA': ['TGTTACGG', 'GGTTGACTA'],
  'kitten / sitting': ['kitten', 'sitting'],
  'PAWHEAE / HEAGAWGHEE': ['PAWHEAE', 'HEAGAWGHEE'],
} as const
type PairName = keyof typeof PAIRS
const PAIR_OPTIONS = (Object.keys(PAIRS) as PairName[]).map((k) => ({ value: k, label: k }))
type Mode = 'global' | 'local'
const MODES: { value: Mode; label: string }[] = [
  { value: 'global', label: 'global' },
  { value: 'local', label: 'local' },
]

/** The cells an alignment passes through, from its start to its end, in table coordinates (column j, −row i). */
function alignmentPath(r: Alignment) {
  let i = r.startA
  let j = r.startB
  const x = [j]
  const y = [-i]
  for (const [p, q] of r.pairs) {
    if (p >= 0) i++
    if (q >= 0) j++
    x.push(j)
    y.push(-i)
  }
  return { x, y }
}

export function AlignmentSpecimen() {
  const { values, set } = useParams({
    pair: 'TGTTACGG / GGTTGACTA' as PairName,
    mode: 'local' as Mode,
    match: 3,
    mismatch: -3,
    gap: -2,
  })
  const { mode, match, mismatch, gap } = values
  const [a, b] = PAIRS[values.pair]
  const scoring = useMemo(() => ({ match, mismatch, gap }), [match, mismatch, gap])
  const result = useMemo(
    () => (mode === 'global' ? needlemanWunsch(a, b, scoring) : smithWaterman(a, b, scoring)),
    [a, b, mode, scoring],
  )
  // The DP table from omai-engine's aligners: F[i][j] is the global score of the prefixes a[:i], b[:j]; a local cell is
  // the best global score of a[s:i] against b[t:j] over every start (s, t), or 0.
  const table = useMemo(
    () =>
      Array.from({ length: a.length + 1 }, (_, i) =>
        Array.from({ length: b.length + 1 }, (_, j) => {
          if (mode === 'global') return needlemanWunsch(a.slice(0, i), b.slice(0, j), scoring).score
          let best = 0
          for (let s = 0; s <= i; s++)
            for (let t = 0; t <= j; t++)
              best = Math.max(best, needlemanWunsch(a.slice(s, i), b.slice(t, j), scoring).score)
          return best
        }),
      ),
    [a, b, mode, scoring],
  )
  const path = useMemo(() => alignmentPath(result), [result])
  const [rowA, rowB] = formatAlignment(a, b, result)
  const overlay = useCallback(
    (t: Tokens) => [lines([{ name: 'traceback', x: path.x, y: path.y, colour: t.tab1, markers: true }])],
    [path],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Sequence alignment"
      purpose="F[i][j] = max(F[i−1][j−1] + s(aᵢ, bⱼ), F[i−1][j] + gap, F[i][j−1] + gap) scores the best alignment of two prefixes; local alignment adds 0 as an option, so it can restart anywhere and keeps the best substring match."
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel columns={2}>
            <Select label="sequences" value={values.pair} options={PAIR_OPTIONS} onChange={(v) => set({ pair: v })} />
            <Choice label="alignment" value={mode} options={MODES} onChange={(v) => set({ mode: v })} />
          </ControlPanel>
          <ControlPanel columns={3}>
            <NumberField label="match" value={match} onChange={(v) => set({ match: v })} min={0} max={5} integer />
            <NumberField
              label="mismatch"
              value={mismatch}
              onChange={(v) => set({ mismatch: v })}
              min={-5}
              max={0}
              integer
            />
            <NumberField label="gap" value={gap} onChange={(v) => set({ gap: v })} min={-5} max={0} integer />
          </ControlPanel>
        </div>
      }
      readouts={[
        { label: 'score', value: String(result.score) },
        { label: 'a', value: <span className="font-mono whitespace-pre">{rowA}</span> },
        { label: 'b', value: <span className="font-mono whitespace-pre">{rowB}</span> },
      ]}
      caption={`Columns are positions in b (${b}), rows positions in a (${a}); row and column 0 are the empty prefixes. The traceback runs from the best cell (local) or the corner (global) back to its start. Switch to global: the whole of both sequences must be aligned and negative scores appear.`}
    >
      <TableChart table={table} labels={['j (b)', 'i (a)']} valueLabel="score" diverging overlay={overlay} />
    </FigureFrame>
  )
}

// ---------------------------------------------------------------------------------------------------------------------
// Assignment.

/** A 5 × 5 cost matrix of integers 1 to 9 from a seed. */
function costMatrix(seed: number, n: number): number[][] {
  const v = toFlat(randint(keyFromPath(seed, 'hungarian'), [n, n], 1, 10))
  return Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => v[i * n + j] ?? 1))
}

export function HungarianSpecimen() {
  const { values, set } = useParams({ seed: 1 })
  const cost = useMemo(() => costMatrix(values.seed, 5), [values.seed])
  // omai-engine's Hungarian algorithm (shortest augmenting paths with potentials): one row added per step.
  const states = useMemo(() => Array.from(iterate(hungarianAlgorithm(cost), { maxSteps: 50 }), (s) => s.state), [cost])
  const playback = useWalk(states.length, cost)
  const position = Math.min(playback.frame, states.length - 1)
  const state = states[position]
  const reduced = useMemo(
    () => (state ? cost.map((r, i) => r.map((c, j) => c - (state.u[i + 1] ?? 0) - (state.v[j + 1] ?? 0))) : cost),
    [state, cost],
  )
  // Matched pairs: column j is matched to row p[j] (1-based; 0 for none).
  const matched = useMemo(
    () => (state ? Array.from(state.p).flatMap((r, j) => (j > 0 && r > 0 ? [[r - 1, j - 1] as const] : [])) : []),
    [state],
  )
  const total = matched.reduce((s, [i, j]) => s + (cost[i]?.[j] ?? 0), 0)
  const dual = state
    ? Array.from(state.u).reduce((s, v) => s + v, 0) +
      Array.from(state.v)
        .slice(1)
        .reduce((s, v) => s + v, 0)
    : 0
  const overlay = useCallback(
    (t: Tokens) =>
      matched.length > 0
        ? [
            points([
              {
                name: 'assigned pairs',
                x: matched.map(([, j]) => j),
                y: matched.map(([i]) => -i),
                colour: t.tab1,
                symbol: 'emptyCircle',
                size: 18,
              },
            ]),
          ]
        : [],
    [matched],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Hungarian algorithm"
      purpose="Potentials u and v with u_i + v_j ≤ c_ij keep the optimal assignment and make the reduced costs c − u − v non-negative; each step adds one row along the cheapest augmenting path, raising the potentials, until every row is matched on zero reduced cost."
      playback={playback}
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel columns={1}>
            <NumberField label="seed" value={values.seed} onChange={(v) => set({ seed: v })} min={1} max={30} integer />
          </ControlPanel>
          <PlayerRow playback={playback} stamp={(k) => `rows added: ${k}`} />
        </div>
      }
      caption="The Hungarian algorithm in its shortest-augmenting-path form on a 5 × 5 cost matrix of integers 1 to 9: the cells are the reduced costs c − u − v, ringed cells the current assignment. Every assigned pair sits on a zero reduced cost, and the dual objective Σu + Σv is a lower bound that meets the assignment's cost when the last row is added."
    >
      <TableChart table={reduced} labels={['column', 'row']} valueLabel="reduced cost" overlay={overlay} />
      <ReadoutGroups
        groups={[
          {
            title: 'step',
            items: [
              { label: 'rows added', value: String(state?.row ?? 0) },
              { label: 'dual objective Σu + Σv', value: formatValue(dual) },
              { label: 'cost of the assignment', value: String(total) },
            ],
          },
        ]}
      />
    </FigureFrame>
  )
}

// ---------------------------------------------------------------------------------------------------------------------
// Quadratic programming and the result view.

const QP_A = [
  [-1, 2],
  [1, 2],
  [1, -2],
  [-1, 0],
  [0, -1],
]
const QP_B = [2, 6, 2, 0, 0]
const QP_BOX: [number, number] = [-0.5, 4.5]

type QpMethod = 'active set' | 'interior point'
const QP_METHODS: { value: QpMethod; label: string }[] = [
  { value: 'active set', label: 'active set' },
  { value: 'interior point', label: 'interior point' },
]
const RING = Array.from({ length: 73 }, (_, k) => (k * 2 * Math.PI) / 72)
const snap = (v: number) => Number((Math.round(v / 0.05) * 0.05).toFixed(2))

export function ActiveSetSpecimen() {
  const tk = useTokens()
  const { values, set } = useParams({ method: 'active set' as QpMethod, tx: 1, ty: 2.5 })
  const { method, tx, ty } = values
  const iterates = useMemo(() => {
    const qp = qpArrays({
      P: [
        [2, 0],
        [0, 2],
      ],
      q: [-2 * tx, -2 * ty],
      G: QP_A,
      h: QP_B,
    })
    if (method === 'active set')
      return Array.from(iterate(qpActiveSetAlgorithm(qp, { x0: [2, 0] }), { maxSteps: 50 }), ({ state: s }) => ({
        x: Array.from(s.x),
        status: s.finished ? s.solution.status : 'running',
        text: `${s.last ? (s.last.added >= 0 ? `added constraint ${s.last.added + 1}` : s.last.removed >= 0 ? `dropped constraint ${s.last.removed + 1}` : `step ${formatValue(s.last.step)}`) : 'start'}; working set {${s.working.map((i) => i + 1).join(', ')}}`,
      }))
    return Array.from(iterate(qpInteriorPointAlgorithm(qp), { maxSteps: 50 }), ({ state: s }) => ({
      x: Array.from(s.x),
      status: s.finished ? s.solution.status : 'running',
      text: `μ = ${formatValue(s.mu)}`,
    }))
  }, [method, tx, ty])
  const playback = useWalk(iterates.length, method)
  const position = Math.min(playback.frame, iterates.length - 1)
  const current = iterates[position]
  const region = useMemo(() => polygonOf(QP_A, QP_B), [])
  const segments = useMemo(() => constraintSegments(QP_A, QP_B, QP_BOX), [])
  const level = useMemo(() => {
    const cx = current?.x[0] ?? tx
    const cy = current?.x[1] ?? ty
    const r = Math.hypot(cx - tx, cy - ty)
    return { x: RING.map((a) => tx + r * Math.cos(a)), y: RING.map((a) => ty + r * Math.sin(a)) }
  }, [current, tx, ty])
  const walked = useMemo(() => pathOf(iterates.slice(0, position + 1).map((i) => i.x)), [iterates, position])
  const layers = useCallback(
    (t: Tokens) => [
      ...regionLayers(t, region, segments),
      lines([{ name: 'level set through x', x: level.x, y: level.y, colour: t.tab2, dash: 'dashed' }]),
      lines([{ name: 'iterates', x: walked.x, y: walked.y, colour: t.tab1, markers: true }]),
      points([{ name: 'current', x: [current?.x[0] ?? NaN], y: [current?.x[1] ?? NaN], colour: t.fg, size: 9 }]),
      points([{ x: [tx], y: [ty], symbol: 'none', labels: ['t'], labelOffset: [8, -10], labelColour: t.fg }]),
    ],
    [region, segments, level, walked, current, tx, ty],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Quadratic programming: active set and interior point"
      purpose="The active-set method moves along faces of the polygon, adding blocking constraints and dropping those with negative multipliers; the interior-point method approaches the same minimiser through the interior."
      playback={playback}
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel columns={1}>
            <Choice label="method" value={method} options={QP_METHODS} onChange={(v) => set({ method: v })} />
          </ControlPanel>
          <PlayerRow playback={playback} stamp={(k) => `step ${k}`} />
        </div>
      }
      readouts={[
        { label: 't', value: `(${tx}, ${ty})` },
        { label: 'x', value: `(${formatValue(current?.x[0] ?? NaN)}, ${formatValue(current?.x[1] ?? NaN)})` },
        { label: 'step', value: current?.text ?? '—' },
        { label: 'status', value: current?.status ?? '—' },
      ]}
      caption="Minimise ‖x − t‖² over a polygon (Nocedal and Wright, Example 16.3). Drag t, the unconstrained minimiser: inside the polygon the answer is t itself, outside it is the nearest point of the polygon. The dashed circle is the level set through the current iterate; at the solution it touches the polygon."
    >
      <RegionChart
        box={QP_BOX}
        layers={layers}
        overlay={
          <DraggablePoints
            points={[[tx, ty]]}
            labels={['unconstrained minimiser t']}
            colour={tk.fg}
            constrain={inBox(QP_BOX, QP_BOX)}
            onChange={(pts) => {
              const p = pts[0]
              if (p !== undefined) set({ tx: snap(p[0]), ty: snap(p[1]) })
            }}
          />
        }
      />
    </FigureFrame>
  )
}

const WYNDOR: LinearProgram = {
  c: [-3, -5],
  aUb: [
    [1, 0],
    [0, 2],
    [3, 2],
  ],
  bUb: [4, 12, 18],
}
const QP_PROBLEM = {
  P: [
    [2, 0],
    [0, 2],
  ],
  q: [-2, -5],
  G: QP_A,
  h: QP_B,
}

type Outcome = { kind: 'lp'; result: LinprogResult } | { kind: 'qp'; result: QuadprogResult }

const CASES = {
  'LP, simplex': (): Outcome => ({ kind: 'lp', result: linprog(WYNDOR) }),
  'LP, interior point': (): Outcome => ({ kind: 'lp', result: linprog(WYNDOR, { method: linprogInteriorPoint }) }),
  'LP with free and bounded variables': (): Outcome => ({
    kind: 'lp',
    result: linprog({
      c: [1, 2, -1],
      aEq: [[1, 1, 1]],
      bEq: [3],
      aUb: [[1, -1, 0]],
      bUb: [-1],
      bounds: [
        [null, null],
        [0, 4],
        [-2, 2],
      ],
    }),
  }),
  'infeasible LP': (): Outcome => ({ kind: 'lp', result: linprog({ c: [1], aUb: [[1], [-1]], bUb: [1, -2] }) }),
  'unbounded LP': (): Outcome => ({ kind: 'lp', result: linprog({ c: [-1, 0], aUb: [[1, -1]], bUb: [1] }) }),
  'QP, active set': (): Outcome => ({ kind: 'qp', result: quadprog(QP_PROBLEM, { method: qpActiveSet }) }),
  // P = diag(2, −2) curves down along x₂: the active set meets negative curvature and does not settle.
  'nonconvex QP, active set': (): Outcome => ({
    kind: 'qp',
    result: quadprog(
      {
        ...QP_PROBLEM,
        P: [
          [2, 0],
          [0, -2],
        ],
      },
      { method: qpActiveSet },
    ),
  }),
  'QP, interior point': (): Outcome => ({ kind: 'qp', result: quadprog(QP_PROBLEM, { method: qpInteriorPoint }) }),
} as const
type CaseName = keyof typeof CASES
const CASE_OPTIONS = (Object.keys(CASES) as CaseName[]).map((k) => ({ value: k, label: k }))

const vec = (v: ArrayLike<number>) =>
  Array.from(v, (x) => formatValue(Number((Math.abs(x) < 1e-10 ? 0 : x).toPrecision(6)))).join(', ')

/** One result of omai-engine's linprog or quadprog: status, variables, objective, multipliers, slacks and checks. */
function ProgramResult({ outcome }: { outcome: Outcome }) {
  const rows: [string, string][] =
    outcome.kind === 'lp'
      ? [
          ['status', `${outcome.result.status}: ${outcome.result.message}`],
          ['x', vec(toFlat(outcome.result.x))],
          ['objective', formatValue(outcome.result.fun)],
          ['duals of A_ub x ≤ b_ub', vec(toFlat(outcome.result.marginals.ineqlin))],
          ['duals of A_eq x = b_eq', vec(toFlat(outcome.result.marginals.eqlin))],
          [
            'duals of the bounds (lower, upper)',
            `${vec(toFlat(outcome.result.marginals.lower))}; ${vec(toFlat(outcome.result.marginals.upper))}`,
          ],
          ['slacks b_ub − A_ub x', vec(toFlat(outcome.result.slack))],
          [
            'active inequalities',
            toFlat(outcome.result.slack)
              .flatMap((s, i) => (Math.abs(s) < 1e-8 ? [String(i + 1)] : []))
              .join(', ') || 'none',
          ],
          ['iterations', String(outcome.result.iterations)],
        ]
      : [
          ['status', outcome.result.status],
          ['x', vec(toFlat(outcome.result.x))],
          ['objective', formatValue(outcome.result.fun)],
          ['multipliers of G x ≤ h', vec(toFlat(outcome.result.z))],
          ['active inequalities', outcome.result.active.map((i) => i + 1).join(', ') || 'none'],
          [
            'KKT: stationarity, primal, complementarity',
            vec(Object.values(outcome.result.kkt).filter((v): v is number => typeof v === 'number')),
          ],
          ['iterations', String(outcome.result.iterations)],
        ]
  return (
    <table className="w-full text-sm">
      <tbody>
        {rows.map(([k, v]) => (
          <tr key={k} className="border-b border-border last:border-0">
            <td className="py-1 pr-4 text-muted-foreground">{k}</td>
            <td className="py-1 font-mono tabular-nums">{v}</td>
          </tr>
        ))}
      </tbody>
    </table>
  )
}

export function ProgramViewSpecimen() {
  const { values, set } = useParams({ name: 'LP, simplex' as CaseName })
  const outcome = useMemo(() => CASES[values.name](), [values.name])
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="LP and QP results"
      purpose="One result view for every LP and QP solver: variables, objective, duals (scipy's convention), slacks, active constraints and the optimality checks, including infeasible and unbounded outcomes."
      controls={
        <Select label="problem" value={values.name} options={CASE_OPTIONS} onChange={(v) => set({ name: v })} />
      }
      exportFormats={[]}
      caption="The Wyndor Glass problem by simplex and by interior point gives the same optimum and duals; the infeasible and unbounded cases report their status instead of a solution, and the active set does not settle (it reaches its iteration limit) when P has negative curvature."
    >
      <ProgramResult outcome={outcome} />
    </FigureFrame>
  )
}
