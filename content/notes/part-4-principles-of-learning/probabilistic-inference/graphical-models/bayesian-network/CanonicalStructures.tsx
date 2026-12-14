import { FigureFrame, Toggle, useParams } from 'omai-render/react'
import { link, variable } from '@/components/diagram/components'
import { Diagram } from '@/components/diagram/Diagram'
import type { DiagramEdge, DiagramSpec } from '@/components/diagram/types'

type Structure = { name: string; edges: DiagramEdge[]; blockedWhenObserved: boolean }

const STRUCTURES: Structure[] = [
  {
    name: 'Chain  a → c → b',
    edges: [link('a', 'c'), link('c', 'b')],
    blockedWhenObserved: true,
  },
  {
    name: 'Fork  a ← c → b',
    edges: [link('c', 'a'), link('c', 'b')],
    blockedWhenObserved: true,
  },
  {
    name: 'Collider  a → c ← b',
    edges: [link('a', 'c'), link('b', 'c')],
    blockedWhenObserved: false,
  },
]

/** The three canonical structures, with c observed or not, and whether a path between a and b is open. */
export function CanonicalStructures() {
  const { values: state, set } = useParams({ observed: false as boolean })
  const spec = (s: Structure, open: boolean): DiagramSpec => {
    // Chains read left to right; forks and colliders put c between a and b, above or below them.
    const collider = !s.blockedWhenObserved
    const chain = s.name.startsWith('Chain')
    const ends = chain ? 0 : collider ? 0 : 1.3
    const size = { w: 0.75, h: 0.75 }
    return {
      unit: 56,
      nodes: [
        variable('a', 0, ends, '$a$', { ...size, highlight: open }),
        variable('c', 1.5, chain ? 0 : collider ? 1.3 : 0, '$c$', { ...size, filled: state.observed }),
        variable('b', 3, ends, '$b$', { ...size, highlight: open }),
      ],
      edges: s.edges,
    }
  }
  return (
    <FigureFrame
      width="fill"
      height="auto"
      exportFormats={[]}
      title="Chain, fork and collider"
      controls={<Toggle label="observe $c$" value={state.observed} onChange={(v) => set({ observed: v })} />}
      caption="Each structure links $a$ and $b$ through $c$. A shaded node is observed; $a$ and $b$ are outlined while they are dependent. Observing $c$ blocks the chain and the fork, so $a$ and $b$ become independent given $c$; observing $c$ opens the collider, so $a$ and $b$, independent a priori, become dependent given $c$."
      readouts={STRUCTURES.map((s) => {
        const open = state.observed ? !s.blockedWhenObserved : s.blockedWhenObserved
        return { label: s.name.split(' ')[0], value: open ? 'a and b dependent' : 'a ⫫ b' }
      })}
    >
      <div className="grid grid-cols-1 gap-2 sm:grid-cols-3">
        {STRUCTURES.map((s) => {
          const open = state.observed ? !s.blockedWhenObserved : s.blockedWhenObserved
          return (
            <div key={s.name} className="flex flex-col gap-1 text-center">
              <div className="flex flex-1 items-center">
                <Diagram spec={spec(s, open)} ariaLabel={s.name} />
              </div>
              <p className="text-xs text-muted-foreground">{s.name}</p>
            </div>
          )
        })}
      </div>
    </FigureFrame>
  )
}
