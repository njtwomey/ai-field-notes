/**
 * Sum-product and max-product on a tree of five binary variables (omai-engine/pgm `beliefPropagationAlgorithm` with
 * the tree schedule, one message per step), drawn as a factor graph (omai-render `StructureView`) beside the exact
 * (max-)marginals of variable elimination.
 */
import { useCallback, useEffect, useMemo } from 'react'
import {
  beliefPropagationAlgorithm,
  factor,
  factorGraph,
  factorMarginal,
  factorProductAll,
  factorValues,
  variableEliminationAlgorithm,
  type BeliefPropagationState,
  type Factor,
  type FactorGraph,
} from 'omai-engine/pgm'
import { structure, type StructureEdge, type StructureNode } from 'omai-engine/scene'
import { iterate } from 'omai-engine/trace'
import { cartesian, histogram, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  Choice,
  FigureFrame,
  Player,
  ResponsiveChart,
  StructureView,
  useParams,
  usePlayback,
  useTokens,
} from 'omai-render/react'
import { slot } from '@lab/kit/plot/data'

const NAMES = ['a', 'b', 'c', 'd', 'e']
const agree = (s: number) => [s, 1, 1, s]

/** The factors of the tree a – b, b – c, b – d, d – e, with evidence-like unary factors on a and e (row-major tables). */
const FACTORS: { scope: string[]; values: number[]; label: string; text: string; at: [number, number] }[] = [
  { scope: ['a'], values: [1, 3], label: '\\phi_a', text: 'φ_a', at: [-1.6, 0] },
  { scope: ['a', 'b'], values: agree(3), label: '\\psi_{ab}', text: 'ψ_ab', at: [1.5, 0] },
  { scope: ['b', 'c'], values: agree(2), label: '\\psi_{bc}', text: 'ψ_bc', at: [4.5, -0.8] },
  { scope: ['b', 'd'], values: [1, 2, 4, 1], label: '\\psi_{bd}', text: 'ψ_bd', at: [4.5, 0.8] },
  { scope: ['d', 'e'], values: agree(4), label: '\\psi_{de}', text: 'ψ_de', at: [7.5, 1.6] },
  { scope: ['e'], values: [4, 1], label: '\\phi_e', text: 'φ_e', at: [10.6, 1.6] },
]
const TREE: FactorGraph = factorGraph(
  NAMES.map((name) => ({ name, states: ['0', '1'] })),
  FACTORS.map((f) =>
    factor(
      f.scope,
      f.scope.map(() => 2),
      f.values,
    ),
  ),
)
/** Variable centres (grid units, y down). */
const AT: Record<string, [number, number]> = { a: [0, 0], b: [3, 0], c: [6, -1.6], d: [6, 1.6], e: [9, 1.6] }
const SCALE = 56
const px = ([x, y]: [number, number]): [number, number] => [x * SCALE, y * SCALE]
const factorLabel = (id: string) => FACTORS[Number(id.slice(1))]?.text ?? id

type Sent = { from: string; to: string; toVariable: boolean; mu: number }
type Frame = { beliefs: Record<string, number>; sent: Sent | null }

/** p(x = 1) of a belief vector (max-marginals rescaled to sum to one). */
const p1 = (b: readonly number[]) => (b[1] ?? 0) / ((b[0] ?? 0) + (b[1] ?? 0) || 1)

/** Every step of the tree schedule, one message each: the beliefs after it and the message it sent. */
function run(mode: 'sum' | 'max'): Frame[] {
  const alg = beliefPropagationAlgorithm(TREE, { mode, schedule: 'tree', granularity: 'message' })
  const frames: Frame[] = []
  for (const { state, t } of iterate(alg, { maxSteps: 200 })) {
    const o = alg.observe?.(state, t)
    const frame = (o?.frame ?? {}) as { beliefs?: Record<string, number[]>; sent?: { from: string; to: string }[] }
    const beliefs = Object.fromEntries(NAMES.map((v) => [v, p1(frame.beliefs?.[v] ?? [1, 1])]))
    frames.push({ beliefs, sent: sentOf(state, frame.sent?.[0]) })
  }
  return frames
}

function sentOf(state: BeliefPropagationState, names: { from: string; to: string } | undefined): Sent | null {
  const u = state.sent[0]
  if (!u || !names) return null
  const m = (u.kind === 'v2f' ? state.v2f : state.f2v)[u.edge]
  const mu = m ? Math.exp(m[1] ?? Number.NEGATIVE_INFINITY) : Number.NaN
  return { from: names.from, to: names.to, toVariable: u.kind === 'f2v', mu }
}

/**
 * Exact p(x = 1) of each variable (max-marginals rescaled to sum to one) by variable elimination in the sum or max
 * semiring: the factors left over the query variable, multiplied and (max-)marginalised onto it.
 */
const exactOf = (mode: 'sum' | 'max') =>
  NAMES.map((v) => {
    let left: readonly Factor[] = []
    for (const { state } of iterate(variableEliminationAlgorithm(TREE, [v], { semiring: mode }), { maxSteps: 100 }))
      left = state.factors
    return p1(factorValues(factorMarginal(factorProductAll(left), [v], mode)))
  })

const fmtP = (x: number) => (Math.abs(x) >= 0.995 || x === 0 ? x.toFixed(1) : x.toFixed(2))

/** The factor graph at one frame: variables shaded and noted by their belief, the message just sent drawn on its edge. */
function graphAt(frame: Frame) {
  const nodes: StructureNode[] = [
    ...NAMES.map((v): StructureNode => ({
      id: v,
      label: v,
      role: 'latent',
      position: px(AT[v]),
      note: { text: `p = ${fmtP(frame.beliefs[v] ?? 0.5)}`, position: 'above' },
      look: { shape: 'circle', fill: 'tab0', fillOpacity: 0.1 + 0.8 * (frame.beliefs[v] ?? 0.5), stroke: 'fg' },
    })),
    ...FACTORS.map((f, j): StructureNode => ({
      id: `f${j}`,
      label: `$${f.label}$`,
      role: 'factor',
      position: px(f.at),
    })),
  ]
  const s = frame.sent
  const edges: StructureEdge[] = FACTORS.flatMap((f, j) =>
    f.scope.map((v): StructureEdge => {
      const on = s !== null && ((s.from === v && s.to === `f${j}`) || (s.from === `f${j}` && s.to === v))
      if (!on || s === null) return { from: `f${j}`, to: v, directed: false }
      return {
        from: s.from,
        to: s.to,
        directed: true,
        kind: 'message',
        label: `μ(1) = ${fmtP(s.mu)}`,
        look: { stroke: 'accent', strokeWidth: 2.5, labelColour: 'accent' },
      }
    }),
  )
  return structure('factor-graph', nodes, edges)
}

type Mode = 'sum' | 'max'
const MODES: { value: Mode; label: string }[] = [
  { value: 'sum', label: 'sum-product (marginals)' },
  { value: 'max', label: 'max-product (MAP)' },
]
const VAR_AXIS = {
  label: 'variable',
  limits: [-0.5, NAMES.length - 0.5] as [number, number],
  ticks: { interval: 1 },
  format: (v: number) => (Number.isInteger(v) ? (NAMES[v] ?? '') : ''),
}
const IDX = NAMES.map((_, i) => i)

/** Sum-product and max-product on a tree, one message per step, against the exact (max-)marginals. */
export function TreeBpSpecimen() {
  const t = useTokens()
  const { values, set } = useParams({ mode: 'sum' as Mode })
  const mode = values.mode
  const frames = useMemo(() => run(mode), [mode])
  const exact = useMemo(() => exactOf(mode), [mode])
  const pb = usePlayback(frames.length, { fps: 60 })
  const { pause, seek } = pb
  useEffect(() => {
    pause()
    seek(0)
  }, [frames, pause, seek])
  const step = Math.min(pb.frame, frames.length - 1)
  const frame = frames[step]
  const done = step >= frames.length - 1
  const graph = useMemo(() => graphAt(frame), [frame])
  const beliefs = NAMES.map((v) => frame.beliefs[v] ?? 0.5)
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          histogram(IDX, {
            bins: IDX.flatMap((k) => [k - 0.35, k + 0.35]),
            weights: exact,
            name: mode === 'sum' ? 'exact p(x = 1)' : 'exact max-marginal',
            colour: slot(t, 0),
            opacity: 0.6,
          }),
          points([{ name: 'belief', x: IDX, y: beliefs, colour: slot(t, 1), size: 10 }]),
        ],
        { figure: fig, x: VAR_AXIS, y: { label: 'p(x = 1)', limits: [0, 1] } },
      ),
    [exact, beliefs, mode, t],
  )
  const s = frame.sent
  const describe =
    s === null
      ? 'all messages uniform'
      : `${s.toVariable ? factorLabel(s.from) : s.from} → ${s.toVariable ? s.to : factorLabel(s.to)}`
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Messages on a tree, one at a time"
      purpose="The tree schedule passes messages from the leaves to a root and back; after one pass every belief is exact."
      playback={pb}
      exportFormats={[]}
      controls={
        <div className="flex w-full flex-col gap-3">
          <Choice label="1 · semiring" value={mode} options={MODES} onChange={(v) => set({ mode: v })} />
          <div className="w-full">
            <Player controller={pb} stamp={(f) => `2 · message ${f} of ${frames.length - 1}`} />
          </div>
        </div>
      }
      readouts={[
        { label: 'this step', value: describe },
        { label: 'messages sent', value: `${step} of ${frames.length - 1}` },
        ...(mode === 'max' && done
          ? [{ label: 'MAP (a b c d e)', value: beliefs.map((b) => (b > 0.5 ? 1 : 0)).join(' ') }]
          : []),
      ]}
      caption="Play from all messages uniform. The highlighted arrow is the message just sent, labelled μ(x = 1), pointing the way it travels; a variable's shade and note are its current belief p(x = 1). Leaves send first. A belief is exact once every message into it has arrived: on the chart the points reach the bars when the pass back from the root is done. Max-product replaces the sums by maxima; its beliefs are max-marginals (rescaled here to sum to one), and their argmax is the MAP assignment."
    >
      <div className="grid w-full grid-cols-1 gap-4 md:grid-cols-[3fr_2fr]">
        <div className="flex min-w-0 flex-col gap-2">
          <div className="text-sm font-medium">factor graph: the message just sent, and beliefs</div>
          <StructureView structure={graph} layout="manual" frame={false} details={false} zoomControls={false} />
        </div>
        <div className="flex min-w-0 flex-col gap-2">
          <div className="text-sm font-medium">
            {mode === 'sum' ? 'beliefs against exact marginals' : 'beliefs against exact max-marginals'}
          </div>
          <ResponsiveChart aspect={1.2} build={build} />
        </div>
      </div>
    </FigureFrame>
  )
}
