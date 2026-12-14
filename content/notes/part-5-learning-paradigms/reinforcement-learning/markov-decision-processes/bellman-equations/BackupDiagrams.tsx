import { useMemo } from 'react'
import { FigureFrame, Toggle, useParams, Choice } from 'omai-render/react'
import { Diagram } from '@/components/diagram/Diagram'
import type { DiagramEdge, DiagramNode, DiagramSpec } from '@/components/diagram/types'
import { machineValues } from '../_shared/machine'

type Kind = 'v' | 'q'
const KINDS: { value: Kind; label: string }[] = [
  { value: 'v', label: 'state values' },
  { value: 'q', label: 'action values' },
]
const GOOD = 0
const WORN = 1
const RUN = 0
const REPAIR = 1
const STATE = 1.3
const DOT = 0.3
const GAP = 7.4
/** The machine MDP's expected rewards, `[state][action]`. */
const REWARD = [
  [2, -1],
  [1, -1],
]

const f2 = (x: number) => x.toFixed(2)

/** The values a tree shows: one policy's (the expectation tree) or the optimal ones (the optimality tree). */
type Values = { v: readonly number[]; q: readonly (readonly number[])[] }

/**
 * One backup tree, shifted right by `dx`: for a state value, the root state, its two actions and their successors;
 * for an action value, the root action (run in the good state), its two successors and their actions. `optimal`
 * marks the maximising branch and puts "max" under each choice; otherwise the branches carry the policy's weights.
 * With `values`, nodes carry the machine MDP's numbers; without, the symbols of the equation.
 */
function tree(kind: Kind, optimal: boolean, values: Values | null, dx: number, id: string) {
  const nodes: DiagramNode[] = []
  const edges: DiagramEdge[] = []
  const state = (key: string, x: number, y: number, s: number, symbol: string) =>
    nodes.push({
      id: key,
      x: x + dx,
      y,
      shape: 'circle',
      w: STATE,
      h: STATE,
      small: true,
      label: values ? `${s === GOOD ? 'good' : 'worn'}\n${f2(values.v[s])}` : symbol,
    })
  const action = (
    key: string,
    x: number,
    y: number,
    s: number,
    a: number,
    symbol: string,
    side: 'w' | 'e' | 's',
    leaf = false,
  ) =>
    nodes.push({
      id: key,
      x: x + dx,
      y,
      shape: 'dot',
      w: DOT,
      h: DOT,
      small: true,
      labelSide: side,
      label: values
        ? `${key.endsWith('-sa') ? 'good, ' : ''}${a === RUN ? 'run' : 'repair'}${leaf ? '' : `, r = ${REWARD[s][a]}`}\nq = ${f2(values.q[s][a])}`
        : symbol,
    })
  const best = (s: number) => (values ? (values.q[s][RUN] >= values.q[s][REPAIR] ? RUN : REPAIR) : RUN)
  const choice = (from: string, to: string, s: number, a: number, symbol: string, labelSide: 'left' | 'right') =>
    edges.push({
      from,
      to,
      route: 'straight',
      ...(optimal
        ? { highlight: values !== null && best(s) === a }
        : { label: values ? `$\\pi = ${a === RUN ? 1 : 0}$` : symbol, labelSide }),
    })
  const move = (from: string, to: string, p: string, labelSide: 'left' | 'right') =>
    edges.push({ from, to, route: 'straight', label: p, labelSide })
  const max = (key: string, x: number, y: number) => {
    if (optimal) nodes.push({ id: key, x: x + dx, y, shape: 'text', w: 0.9, small: true, label: '$\\max$' })
  }

  if (kind === 'v') {
    state(`${id}-s`, 0, 0, GOOD, '$s$')
    max(`${id}-max`, 0, 1.35)
    action(`${id}-run`, -1.4, 2.4, GOOD, RUN, '$a$', 'w')
    action(`${id}-rep`, 1.4, 2.4, GOOD, REPAIR, "$a'$", 'e')
    choice(`${id}-s`, `${id}-run`, GOOD, RUN, '$\\pi(a \\mid s)$', 'right')
    choice(`${id}-s`, `${id}-rep`, GOOD, REPAIR, "$\\pi(a' \\mid s)$", 'left')
    state(`${id}-g1`, -2.3, 4.6, GOOD, "$s'$")
    state(`${id}-w1`, -0.5, 4.6, WORN, "$s''$")
    state(`${id}-g2`, 1.4, 4.6, GOOD, "$s'$")
    move(`${id}-run`, `${id}-g1`, values ? '0.8' : "$p(s' \\mid s, a)$", 'right')
    move(`${id}-run`, `${id}-w1`, values ? '0.2' : '', 'left')
    move(`${id}-rep`, `${id}-g2`, values ? '1' : '', 'left')
  } else {
    action(`${id}-sa`, 0, 0, GOOD, RUN, '$s, a$', 'e')
    state(`${id}-g`, -1.8, 2.2, GOOD, "$s'$")
    state(`${id}-w`, 1.8, 2.2, WORN, "$s''$")
    move(`${id}-sa`, `${id}-g`, values ? '0.8' : "$p(s' \\mid s, a)$", 'right')
    move(`${id}-sa`, `${id}-w`, values ? '0.2' : '', 'left')
    max(`${id}-maxg`, -1.8, 3.45)
    max(`${id}-maxw`, 1.8, 3.45)
    action(`${id}-gr`, -2.7, 4.5, GOOD, RUN, "$a'$", 's', true)
    action(`${id}-gp`, -0.9, 4.5, GOOD, REPAIR, "$a''$", 's', true)
    action(`${id}-wr`, 0.9, 4.5, WORN, RUN, "$a'$", 's', true)
    action(`${id}-wp`, 2.7, 4.5, WORN, REPAIR, "$a''$", 's', true)
    choice(`${id}-g`, `${id}-gr`, GOOD, RUN, "$\\pi(a' \\mid s')$", 'right')
    choice(`${id}-g`, `${id}-gp`, GOOD, REPAIR, '', 'left')
    choice(`${id}-w`, `${id}-wr`, WORN, RUN, '', 'right')
    choice(`${id}-w`, `${id}-wp`, WORN, REPAIR, '', 'left')
  }
  return { nodes, edges: edges.map((e) => (e.label === '' ? { ...e, label: undefined } : e)) }
}

/** The two backup trees of a kind side by side: expectation (left) and optimality (right). */
function spec(kind: Kind, numbers: boolean): DiagramSpec {
  const values = numbers ? machineValues() : null
  const left = tree(kind, false, values ? { v: values.vRun, q: values.qRun } : null, 0, 'e')
  const right = tree(kind, true, values ? { v: values.vStar, q: values.qStar } : null, GAP, 'o')
  const sym = kind === 'v' ? 'v' : 'q'
  return {
    unit: 40,
    nodes: [...left.nodes, ...right.nodes],
    edges: [...left.edges, ...right.edges],
    groups: [
      {
        id: 'expectation',
        around: left.nodes.map((n) => n.id),
        pad: 0.5,
        label: numbers ? `expectation: $${sym}_\\pi$ of "always run"` : `expectation: $${sym}_\\pi$`,
        tone: 0,
      },
      {
        id: 'optimality',
        around: right.nodes.map((n) => n.id),
        pad: 0.5,
        label: `optimality: $${sym}_*$`,
        tone: 1,
      },
    ],
  }
}

/** Backup diagrams of the four Bellman equations, with symbols or with the machine MDP's numbers. */
export function BackupDiagrams() {
  const { values, set } = useParams({ kind: 'v' as Kind, numbers: false as boolean })
  const diagram = useMemo(() => spec(values.kind, values.numbers), [values.kind, values.numbers])
  return (
    <FigureFrame
      width="fill"
      height="auto"
      exportFormats={[]}
      title="Backup diagrams"
      caption={
        'Open circles are states and dots are actions; time runs downwards. A backup sends values up the tree: the value at the root is computed from the values at the leaves. In the expectation equations (left) each choice of action is averaged with the policy’s probabilities $\\pi$. In the optimality equations (right) each choice takes the maximum, and the maximising branch is drawn heavier. Every move from an action to a next state is averaged with the transition probabilities $p$. With the machine MDP’s numbers ($\\gamma = 0.9$), the left tree shows the policy "always run" and the right tree the optimal values: repairing a worn machine beats running it, so the maxima differ from the policy’s choices in the worn state.'
      }
      controls={
        <>
          <Choice label="tree" value={values.kind} options={KINDS} onChange={(v) => set({ kind: v })} width="auto" />
          <Toggle label="machine MDP numbers" value={values.numbers} onChange={(v) => set({ numbers: v })} />
        </>
      }
    >
      <Diagram
        spec={diagram}
        ariaLabel={
          values.kind === 'v'
            ? 'Two backup trees for state values: a state branches into actions and each action into next states; the left tree averages over actions with the policy, the right tree takes the maximum'
            : 'Two backup trees for action values: a state-action pair branches into next states and each next state into actions; the left tree averages over the next actions with the policy, the right tree takes the maximum'
        }
      />
    </FigureFrame>
  )
}
