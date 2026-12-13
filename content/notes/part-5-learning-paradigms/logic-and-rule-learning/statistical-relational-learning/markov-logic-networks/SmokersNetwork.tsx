import { useCallback, useMemo } from 'react'
import { bars, cartesian } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Choice, Select } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import type { World } from 'omai-engine/logic'
import { Diagram } from '@/components/diagram/Diagram'
import type { DiagramEdge, DiagramNode, DiagramSpec } from '@/components/diagram/types'
import { friendPairs, PEOPLE, smokersMarginals, type Friendship } from '../_shared/smokers'

type Evidence = 'first-smokes' | 'first-abstains' | 'last-cancer' | 'none'

const FRIENDSHIPS: { value: Friendship; label: string }[] = [
  { value: 'chain', label: 'a chain' },
  { value: 'star', label: 'a star around anna' },
  { value: 'everyone', label: 'everyone' },
  { value: 'nobody', label: 'nobody' },
]
const EVIDENCE: { value: Evidence; label: string }[] = [
  { value: 'first-smokes', label: 'anna smokes' },
  { value: 'first-abstains', label: 'anna does not smoke' },
  { value: 'last-cancer', label: 'the last person has cancer' },
  { value: 'none', label: 'no evidence' },
]
const fmt = (v: number) => formatNumber(v, { digits: 3 })

function evidenceOf(kind: Evidence, people: readonly string[]): World {
  if (kind === 'first-smokes') return { 'smokes(anna)': true }
  if (kind === 'first-abstains') return { 'smokes(anna)': false }
  if (kind === 'last-cancer') return { [`cancer(${people[people.length - 1]})`]: true }
  return {}
}

/**
 * The smokers-and-friends Markov logic network grounded over two to five people with the friendship relation observed:
 * the ground network (each atom shaded by its marginal) and the exact marginals by enumeration, as the two weights move.
 */
export function SmokersNetwork() {
  const t = useTokens()
  const { values, set } = useParams({
    people: 4,
    friendship: 'chain' as Friendship,
    evidence: 'first-smokes' as Evidence,
    wCancer: 1.5,
    wFriends: 1.1,
  })
  const { people: n, friendship, evidence, wCancer, wFriends } = values
  const pairs = useMemo(() => friendPairs(friendship, n), [friendship, n])
  const result = useMemo(() => {
    const names = PEOPLE.slice(0, n)
    const ev = evidenceOf(evidence, names)
    return { ev, m: smokersMarginals(n, [wCancer, wFriends], pairs, ev) }
  }, [n, pairs, evidence, wCancer, wFriends])
  const { m, ev } = result

  const spec: DiagramSpec = useMemo(() => {
    const nodes: DiagramNode[] = []
    const edges: DiagramEdge[] = []
    m.people.forEach((p, i) => {
      const angle = -Math.PI / 2 + (2 * Math.PI * i) / m.people.length
      const place = (r: number) => ({ x: r * Math.cos(angle), y: r * Math.sin(angle) })
      const s = `smokes(${p})`
      const c = `cancer(${p})`
      const sObs = ev[s] !== undefined
      const cObs = ev[c] !== undefined
      nodes.push({
        id: s,
        ...place(2.8),
        shape: 'box',
        w: 2.7,
        h: 1.1,
        small: true,
        label: `${s}\n${sObs ? 'observed' : fmt(m.smokes[i] ?? 0)}`,
        tone: 0,
        ...(sObs ? { filled: true } : { shade: m.smokes[i] ?? 0 }),
      })
      nodes.push({
        id: c,
        ...place(5.2),
        shape: 'box',
        w: 2.7,
        h: 1.1,
        small: true,
        label: `${c}\n${cObs ? 'observed' : fmt(m.cancer[i] ?? 0)}`,
        tone: 1,
        ...(cObs ? { filled: true } : { shade: m.cancer[i] ?? 0 }),
      })
      edges.push({ from: s, to: c, route: 'straight', arrow: 'none', tone: 1 })
    })
    for (const [i, j] of pairs)
      edges.push({
        from: `smokes(${m.people[i]})`,
        to: `smokes(${m.people[j]})`,
        route: 'straight',
        arrow: 'none',
        tone: 0,
      })
    return { nodes, edges, unit: 34 }
  }, [m, pairs, ev])

  const buildBars = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          bars(
            [...m.people],
            [
              { name: 'P(smokes)', values: m.smokes, colour: t.tab0 },
              { name: 'P(cancer)', values: m.cancer, colour: t.tab1 },
            ],
          ),
        ],
        { figure: fig, y: { label: 'marginal probability', limits: [0, 1] } },
      ),
    [m, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Smokers and friends, grounded and solved exactly"
      caption="Two weighted formulas, smoking causes cancer and friends smoke alike, grounded over the chosen people. The friendship relation is observed (lines between the smokes atoms join friends), so the ground network has one smokes and one cancer atom per person and every world of those atoms is enumerated. Each box is a ground atom, shaded by its marginal probability given the evidence; observed atoms are filled. The bars give the same marginals. Raising the friends weight spreads anna's smoking along the friendships; a weight of 0 removes the formula; a negative weight makes friends tend to differ."
      controls={
        <>
          <NumberField label="people" value={n} onChange={(v) => set({ people: v })} min={2} max={5} step={1} integer />
          <Select
            label="friendships"
            value={friendship}
            onChange={(v) => set({ friendship: v as Friendship })}
            options={FRIENDSHIPS}
          />
          <Choice
            label="evidence"
            value={evidence}
            options={EVIDENCE}
            onChange={(v) => set({ evidence: v as Evidence })}
            width="auto"
          />
          <NumberField
            label="weight: smoking causes cancer"
            value={wCancer}
            onChange={(v) => set({ wCancer: v })}
            min={-4}
            max={6}
            step={0.1}
          />
          <NumberField
            label="weight: friends smoke alike"
            value={wFriends}
            onChange={(v) => set({ wFriends: v })}
            min={-4}
            max={6}
            step={0.1}
          />
        </>
      }
      readouts={[
        { label: 'ground atoms (with friends)', value: m.atoms },
        { label: 'ground formulas', value: m.groundFormulas },
        { label: 'worlds enumerated', value: m.worlds },
        { label: 'log Z over those worlds', value: fmt(m.logPartition) },
      ]}
    >
      <Diagram
        spec={spec}
        ariaLabel="The ground Markov network: one smokes and one cancer atom per person, shaded by marginal probability"
      />
      <ResponsiveChart aspect={720 / 240} narrowAspect={1.4} build={buildBars} />
    </FigureFrame>
  )
}
