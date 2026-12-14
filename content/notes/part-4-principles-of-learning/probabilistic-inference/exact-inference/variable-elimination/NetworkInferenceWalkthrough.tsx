import { useEffect, useMemo } from 'react'
import { Choice, FigureFrame, NumberField, Player, Select, usePlayback, useParams, useTokens } from 'omai-render/react'
import { MathText } from '@/components/content/MathText'
import { link, variable } from '@/components/diagram/components'
import { Diagram } from '@/components/diagram/Diagram'
import type { DiagramEdge, DiagramNode, DiagramSpec } from '@/components/diagram/types'
import {
  NODES,
  PARENTS,
  alarmNetwork,
  beliefPropagationTrace,
  eliminationTrace,
  evidenceTex,
  exactMarginals,
  type BpMessage,
  type BpStep,
  type Evidence,
  type FactorTable,
  type NodeName,
  type OrderRule,
  type VeStep,
} from './networkInference'

type Mode = 'bp' | 've'
type Obs = 'free' | '1' | '0'

const MODES: { value: Mode; label: string }[] = [
  { value: 'bp', label: 'belief propagation' },
  { value: 've', label: 'variable elimination' },
]
const ORDERS: { value: OrderRule; label: string }[] = [
  { value: 'minFill', label: 'min-fill' },
  { value: 'parentsFirst', label: 'parents first' },
  { value: 'childrenFirst', label: 'children first' },
]

/** p(J = 1 | A) and p(M = 1 | A) for A = 0, 1: fixed, stated in the caption. */
const P_J = [0.05, 0.9] as const
const P_M = [0.01, 0.7] as const

/** Node centres in grid units: the causes on top, the alarm in the middle, the two callers below. */
const POS: Record<NodeName, [number, number]> = { B: [0, 0], E: [4, 0], A: [2, 2], J: [0, 4], M: [4, 4] }
/** Where a message that stays at a node is written: beside the node, away from its edges. */
const ASIDE: Record<NodeName, [number, number]> = { B: [-2.2, 0], E: [6.2, 0], A: [4.5, 2], J: [-2.2, 4], M: [6.2, 4] }
const BAR = 1.2

/** Frames each message is held for at 60 frames a second (half a second), and the frames the bars take to move. */
const HOLD_BP = 30
const EASE = 12
/** Frames each elimination step is held for (one and a half seconds: the tables need reading). */
const HOLD_VE = 90

const CYCLE: Record<Obs, Obs> = { free: '1', '1': '0', '0': 'free' }

/** A probability in three significant figures, in exponent form below 10^-4. */
function fmt(v: number): string {
  if (v === 0) return '0'
  if (Math.abs(v) < 1e-4) return v.toExponential(2)
  return v.toPrecision(3)
}

const pair = (m: BpMessage) => `(${fmt(m.values[0])}, ${fmt(m.values[1])})`

function meaning(m: BpMessage): string {
  if (m.edge)
    return m.kind === 'lambda'
      ? `evidence from $${m.from}$ about $${m.to}$`
      : `prediction from $${m.from}$ for $${m.to}$`
  if (m.kind === 'pi')
    return PARENTS[m.variable].length ? `prediction for $${m.variable}$ from its parents` : `prior of $${m.variable}$`
  return `evidence for $${m.variable}$ from its children`
}

/** A node with its bar and value: p(node = 1) as a number above a bar of that length. */
function nodeParts(v: NodeName, p: number, extra: Partial<DiagramNode>, barTone: number): DiagramNode[] {
  const [x, y] = POS[v]
  const w = Math.max(0.03, BAR * Math.min(1, Math.max(0, p)))
  return [
    variable(v, x, y, `$${v}$`, extra),
    { id: `${v}-p`, x, y: y + 0.85, shape: 'text', w: 1.4, h: 0.4, small: true, label: fmt(p) },
    { id: `${v}-track`, x, y: y + 1.2, shape: 'box', w: BAR, h: 0.16, tone: 'neutral' },
    { id: `${v}-bar`, x: x - BAR / 2 + w / 2, y: y + 1.2, shape: 'box', w, h: 0.16, tone: barTone, shade: 1 },
  ]
}

const STRUCTURE: DiagramEdge[] = (Object.entries(PARENTS) as [NodeName, readonly NodeName[]][]).flatMap(([c, pa]) =>
  pa.map((p) => link(p, c)),
)

/** One table of a factor: its name, a column per variable and the values. */
function FactorView({ f, colour }: { f: FactorTable; colour?: string }) {
  return (
    <div className="flex flex-col items-center gap-0.5">
      <div className="text-xs" style={colour ? { color: colour } : undefined}>
        <MathText text={`$${f.name}$`} />
      </div>
      <table className="text-right text-xs tabular-nums">
        <thead>
          <tr className="border-b text-muted-foreground">
            {f.variables.map((v) => (
              <th key={v} className="px-1 font-medium">
                <MathText text={`$${v}$`} />
              </th>
            ))}
            <th className="px-1 font-medium">value</th>
          </tr>
        </thead>
        <tbody>
          {f.rows.map((r, i) => (
            <tr key={i}>
              {r.states.map((s, k) => (
                <td key={k} className="px-1 text-muted-foreground">
                  {s}
                </td>
              ))}
              <td className="px-1">{fmt(r.value)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

const Op = ({ tex }: { tex: string }) => (
  <div className="self-center px-0.5 text-sm text-muted-foreground">
    <MathText text={tex} />
  </div>
)

/** The tables of one elimination step: inputs multiplied, their product, and the factor left after summing out. */
function StepTables({ step, colour }: { step: VeStep; colour: string }) {
  if (step.kind === 'reduce')
    return (
      <div className="flex flex-col gap-2">
        <div className="text-sm">The CPTs with the evidence fixed in them.</div>
        <div className="flex flex-wrap items-start gap-3">
          {step.factors.map((f, i) => (
            <FactorView key={i} f={f} />
          ))}
        </div>
      </div>
    )
  const inputs = step.multiplied.flatMap((f, i) => [
    ...(i > 0 ? [<Op key={`x${i}`} tex="$\times$" />] : []),
    <FactorView key={`f${i}`} f={f} />,
  ])
  if (step.kind === 'normalise')
    return (
      <div className="flex flex-col gap-2">
        <div className="text-sm">
          <MathText text="Multiply the factors that are left, then divide by their total." />
        </div>
        <div className="flex flex-wrap items-start gap-1">
          {inputs}
          <Op tex="$=$" />
          <FactorView f={step.product} />
          <Op tex="$\to$" />
          <FactorView f={step.answer} colour={colour} />
        </div>
      </div>
    )
  const v = step.variable
  return (
    <div className="flex flex-col gap-2">
      <div className="text-sm">
        <MathText
          text={
            step.product
              ? `Eliminate $${v}$: multiply the ${step.multiplied.length} factors that contain $${v}$, then sum $${v}$ out. The new factor has ${step.result?.rows.length ?? 0} entries.`
              : `Eliminate $${v}$: no factor contains it.`
          }
        />
      </div>
      {step.product && step.result && (
        <div className="flex flex-wrap items-start gap-1">
          {inputs}
          <Op tex="$=$" />
          <FactorView f={step.product} />
          <Op tex={`$\\xrightarrow{\\sum_{${v}}}$`} />
          <FactorView f={step.result} colour={colour} />
        </div>
      )}
      <div className="text-xs text-muted-foreground">
        <MathText text={`Factors now: ${step.factors.map((f) => `$${f.name}$`).join(', ')}`} />
      </div>
    </div>
  )
}

/**
 * The alarm network with two callers: set evidence by clicking nodes, then step through belief propagation (one message
 * at a time, drawn on the edge it travels) or variable elimination (one variable at a time, with its factor tables).
 */
export function NetworkInferenceWalkthrough() {
  const t = useTokens()
  const { values: s, set } = useParams({
    mode: 'bp' as Mode,
    query: 'B' as NodeName,
    order: 'minFill' as OrderRule,
    pB: 0.001,
    pE: 0.002,
    a11: 0.95,
    a10: 0.94,
    a01: 0.29,
    a00: 0.001,
    B: 'free' as Obs,
    E: 'free' as Obs,
    A: 'free' as Obs,
    J: '1' as Obs,
    M: '1' as Obs,
  })
  const evidence = useMemo<Evidence>(() => {
    const obs: Record<NodeName, Obs> = { B: s.B, E: s.E, A: s.A, J: s.J, M: s.M }
    return Object.fromEntries(NODES.filter((v) => obs[v] !== 'free').map((v) => [v, obs[v] === '1' ? 1 : 0]))
  }, [s.B, s.E, s.A, s.J, s.M])
  const bn = useMemo(
    () => alarmNetwork({ pB: s.pB, pE: s.pE, pA: [s.a00, s.a01, s.a10, s.a11], pJ: P_J, pM: P_M }),
    [s.pB, s.pE, s.a00, s.a01, s.a10, s.a11],
  )
  const free = NODES.filter((v) => evidence[v] === undefined)
  const query = free.includes(s.query) ? s.query : free[0]
  const exact = useMemo(() => exactMarginals(bn, evidence), [bn, evidence])
  const bp = useMemo(() => (s.mode === 'bp' ? beliefPropagationTrace(bn, evidence) : null), [s.mode, bn, evidence])
  const ve = useMemo(
    () => (s.mode === 've' && query ? eliminationTrace(bn, query, evidence, s.order) : null),
    [s.mode, bn, evidence, query, s.order],
  )

  const hold = s.mode === 'bp' ? HOLD_BP : HOLD_VE
  const last = Math.max(0, (bp?.length ?? ve?.steps.length ?? 1) - 1)
  const walk = usePlayback(last * hold + 1, { fps: 60 })
  // A new trace (evidence, mode, order, query or numbers changed) starts again, paused, at step 0.
  const { pause, seek } = walk
  useEffect(() => {
    pause()
    seek(0)
  }, [bp, ve, pause, seek])
  const k = Math.min(last, Math.floor(walk.frame / hold))

  const lambdaTone = 0
  const piTone = 1
  const barTone = 2
  const elimTone = 3

  // Belief propagation: the beliefs ease from the previous step's to this step's over the first frames of the hold.
  const bpStep: BpStep | undefined = bp?.[k]
  const shown: Record<NodeName, number> = (() => {
    if (!bp || !bpStep) return exact
    const prev = bp[Math.max(0, k - 1)]?.beliefs ?? bpStep.beliefs
    const r = k === 0 ? 1 : Math.min(1, (walk.frame - k * hold) / EASE)
    return Object.fromEntries(NODES.map((v) => [v, prev[v] + r * (bpStep.beliefs[v] - prev[v])])) as Record<
      NodeName,
      number
    >
  })()
  const message = bpStep?.message ?? null

  // Variable elimination: the variable of the current step, and those already eliminated.
  const veStep: VeStep | undefined = ve?.steps[k]
  const current = veStep?.kind === 'eliminate' ? veStep.variable : null
  const eliminated = new Set(
    ve?.steps.slice(1, k + 1).flatMap((st) => (st.kind === 'eliminate' ? [st.variable] : [])) ?? [],
  )

  const spec: DiagramSpec = (() => {
    const nodes = NODES.flatMap((v) => {
      const observed = evidence[v] !== undefined
      const extra: Partial<DiagramNode> =
        s.mode === 've'
          ? {
              filled: observed,
              highlight: v === query,
              ...(v === current && { state: 'active' as const, tone: elimTone }),
              ...(eliminated.has(v) && v !== current && { dashed: true, tone: 'neutral' as const }),
            }
          : { filled: observed, selected: message !== null && message.edge === null && message.variable === v }
      return nodeParts(v, shown[v], extra, barTone)
    })
    const edges = [...STRUCTURE]
    if (message) {
      const tone = message.kind === 'lambda' ? lambdaTone : piTone
      const label = `$${message.tex} = ${pair(message)}$`
      if (message.edge)
        edges.push({ from: message.from, to: message.to, route: 'curve', bend: 0.7, arrow: 'end', tone, label })
      else {
        const [x, y] = ASIDE[message.variable]
        nodes.push({ id: 'aside', x, y, shape: 'text', tone, small: true, label })
      }
    }
    return { unit: 52, nodes, edges }
  })()

  const onNodeClick = (id: string) => {
    const v = id.split('-')[0] as NodeName
    if (NODES.includes(v)) set({ [v]: CYCLE[s[v]] })
  }

  const queryTex = query ? `p(${query} = 1${evidenceTex(evidence)})` : ''
  const gap = bpStep ? Math.max(...NODES.map((v) => Math.abs(bpStep.beliefs[v] - exact[v]))) : 0
  const readouts =
    s.mode === 'bp'
      ? [
          {
            label: 'message',
            ...(message && { colour: message.kind === 'lambda' ? t.tab0 : t.tab1 }),
            value: message ? (
              <MathText text={`$${message.tex} = ${pair(message)}$, ${meaning(message)}`} />
            ) : (
              'none yet: every message is uniform'
            ),
          },
          { label: 'largest gap to enumeration', value: fmt(gap) },
        ]
      : ve
        ? [
            { label: 'order', value: <MathText text={ve.order.map((v) => `$${v}$`).join(', ') || 'none'} /> },
            {
              label: `$${queryTex}$`,
              value: k === last ? fmt(ve.answer) : 'after the last step',
            },
            { label: 'by enumeration', value: fmt(ve.enumeration) },
            { label: 'largest product', value: `${ve.largest} entries` },
            { label: '$p(\\text{evidence})$', value: fmt(ve.evidence) },
          ]
        : [{ label: 'query', value: 'every variable is observed' }]

  const probability = (key: 'pB' | 'pE' | 'a11' | 'a10' | 'a01' | 'a00', label: string) => (
    <NumberField
      label={label}
      value={s[key]}
      onChange={(v) => set({ [key]: v })}
      min={0.001}
      max={0.999}
      log
      ladder={[0.001, 0.01, 0.1, 0.3, 0.5, 0.9, 0.99]}
    />
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      exportFormats={[]}
      title="Inference in the alarm network, step by step"
      playback={walk}
      controls={
        <>
          <Choice label="method" value={s.mode} options={MODES} onChange={(v) => set({ mode: v })} />
          {s.mode === 've' && (
            <>
              <Select
                label="query"
                value={query ?? 'B'}
                options={free.map((v) => ({ value: v, label: `$${v}$` }))}
                onChange={(v) => set({ query: v })}
              />
              <Choice label="order" value={s.order} options={ORDERS} onChange={(v) => set({ order: v })} />
            </>
          )}
          {probability('pB', '$p(B = 1)$')}
          {probability('pE', '$p(E = 1)$')}
          {probability('a11', '$p(A = 1 \\mid B = 1, E = 1)$')}
          {probability('a10', '$p(A = 1 \\mid B = 1, E = 0)$')}
          {probability('a01', '$p(A = 1 \\mid B = 0, E = 1)$')}
          {probability('a00', '$p(A = 1 \\mid B = 0, E = 0)$')}
          <div className="w-full">
            <Player
              controller={walk}
              stamp={(f) => {
                const i = Math.min(last, Math.floor(f / hold))
                return s.mode === 'bp' ? `message ${i} of ${last}` : `step ${i} of ${last}`
              }}
            />
          </div>
        </>
      }
      readouts={readouts}
      caption="Click a node to cycle it through unobserved, observed at 1 and observed at 0; shaded nodes are observed. The figure opens with both neighbours calling, $J = 1$ and $M = 1$, with $p(J = 1 \mid A) = 0.90, 0.05$ and $p(M = 1 \mid A) = 0.70, 0.01$ for $A = 1, 0$. The number and green bar under each node are its current $p(\text{node} = 1)$. Belief propagation: press play to send one message every half second. Blue messages $\lambda$ carry evidence up an edge from child to parent; orange messages $\pi$ carry predictions down from parent to child; a message written beside a ringed node combines what the node has received. Every message starts uniform, so the bars start at 0.5 and match the enumerated posteriors once every message into the node has arrived; messages are scaled to sum to 1. Variable elimination: the outlined node is the query, the amber node is being eliminated and dashed nodes are gone; the tables show the factors multiplied, their product $\phi$ and, in amber, the new factor $\tau$; the last step multiplies what is left and normalises. The answer matches the sum over the full joint."
    >
      <div className={s.mode === 've' ? 'flex flex-col gap-4 md:flex-row md:items-start' : 'flex justify-center'}>
        <div className={s.mode === 've' ? 'w-full md:w-2/5 md:shrink-0' : 'w-full max-w-xl'}>
          <Diagram
            spec={spec}
            onNodeClick={onNodeClick}
            ariaLabel="Burglary and earthquake point into alarm, which points into John calls and Mary calls; click a node to set its evidence"
          />
        </div>
        {s.mode === 've' && veStep && (
          <div className="min-w-0 flex-1">
            <StepTables step={veStep} colour={t.tab3} />
          </div>
        )}
      </div>
    </FigureFrame>
  )
}
