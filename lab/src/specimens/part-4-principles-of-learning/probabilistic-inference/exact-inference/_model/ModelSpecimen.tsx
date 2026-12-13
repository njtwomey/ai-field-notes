/**
 * One model description, two drawings: plate notation (omai-engine/probprog `toStructure`) and the factor graph of a
 * small expansion (`toFactorGraph`, drawn by message-passing `graphStructure`) with one variable's Markov blanket,
 * read from the expansion's directed structure with pgm `dag`, `children` and `markovBlanket`.
 */
import { useMemo, useState } from 'react'
import { graphStructure } from 'omai-engine/message-passing'
import { children, dag, markovBlanket } from 'omai-engine/pgm'
import { toFactorGraph, toStructure } from 'omai-engine/probprog/model'
import type { Structure } from 'omai-engine/scene'
import { FigureFrame, StructureView, type ReadoutItem, Choice, Select } from 'omai-render/react'
import { MODELS } from './models'

type Key = keyof typeof MODELS
const OPTIONS = Object.entries(MODELS).map(([value, m]) => ({ value: value as Key, label: m.label }))

/** The factor graph of a bound model's expansion, the directed model behind it, and its latent variables. */
function expansion(key: Key) {
  const entry = MODELS[key] ?? MODELS['lda']
  const bound = entry.model.bind(entry.data)
  const fg = toFactorGraph(bound)
  const graph = fg.graph
  if (graph === undefined) throw new Error(`ModelSpecimen: ${key} has no factor graph`)
  const isAux = (v: string) => v.includes('#')
  // Each factor is the conditional of the variable it is named after, given the factor's other arguments.
  const direct = new Map<string, string[]>()
  for (const f of graph.factors) {
    const child = f.id?.startsWith('factor:') ? f.id.slice('factor:'.length) : undefined
    if (child === undefined) continue
    direct.set(
      child,
      f.args.filter((a): a is string => typeof a === 'string' && a !== child),
    )
  }
  // Deterministic auxiliaries (the mixture's selected means x#n) are looked through to the variables behind them.
  const parentsOf = (v: string): string[] => (direct.get(v) ?? []).flatMap((p) => (isAux(p) ? parentsOf(p) : [p]))
  const names = graph.variables.map((v) => v.name).filter((v) => !isAux(v))
  const model = dag(
    names.flatMap((c) => parentsOf(c).map((p): [string, string] => [p, c])),
    names,
  )
  const observed = new Set(graph.variables.filter((v) => v.observed !== undefined).map((v) => v.name))
  const latent = names.filter((v) => !observed.has(v))
  return { entry, bound, fg, graph, model, latent, direct, isAux }
}

/** The plate diagram, placed by hand where the entry gives positions for every node. */
function plates(key: Key): { structure: Structure; manual: boolean } {
  const entry = MODELS[key] ?? MODELS['lda']
  const s = toStructure(entry.model.bind(entry.data))
  const at = entry.positions
  const manual = at !== undefined && s.nodes.every((n) => at[n.id] !== undefined)
  return {
    structure: manual ? { ...s, nodes: s.nodes.map((n) => ({ ...n, position: at[n.id] ?? [0, 0] })) } : s,
    manual,
  }
}

export function ModelSpecimen() {
  const [which, setWhich] = useState<Key>('lda')
  const plate = useMemo(() => plates(which), [which])
  const ex = useMemo(() => expansion(which), [which])
  const drawn = useMemo(() => graphStructure(ex.graph), [ex])
  const [picked, setPicked] = useState<{ which: Key; variable: string } | null>(null)
  const current =
    picked && picked.which === which && ex.latent.includes(picked.variable) ? picked.variable : ex.entry.focus
  const blanket = useMemo(() => {
    const parents = ex.model.nodes.find((n) => n.name === current)?.parents ?? []
    const kids = children(ex.model, current)
    const all = markovBlanket(ex.model, current)
    return {
      parents: [...parents],
      children: kids,
      coParents: all.filter((v) => !parents.includes(v) && !kids.includes(v)),
    }
  }, [ex, current])
  // Drawn: the variable, its blanket, the factors of the variable and of its children, and the auxiliaries between.
  const overlay = useMemo(() => {
    const keep = new Set([current, ...blanket.parents, ...blanket.children, ...blanket.coParents])
    const factors = [current, ...blanket.children].map((v) => `factor:${v}`)
    const auxiliaries = [current, ...blanket.children].flatMap((v) => (ex.direct.get(v) ?? []).filter(ex.isAux))
    const active = [...keep, ...factors, ...auxiliaries, ...auxiliaries.map((a) => `factor:${a}`)]
    const on = new Set(active)
    return {
      active,
      edges: drawn.edges.filter((e) => on.has(e.from) && on.has(e.to)).map((e) => ({ from: e.from, to: e.to })),
    }
  }, [current, blanket, ex, drawn])
  const list = (xs: readonly string[]) => (xs.length ? xs.join(', ') : '—')
  const readouts: ReadoutItem[] = [
    { label: 'variable', value: current },
    { label: 'parents', value: list(blanket.parents) },
    { label: 'children', value: list(blanket.children) },
    { label: 'co-parents', value: list(blanket.coParents) },
  ]
  const choose = <Choice label="model" value={which} onChange={(v: Key) => setWhich(v)} options={OPTIONS} />
  return (
    <>
      <FigureFrame
        width="fill"
        height="auto"
        title="A model in plate notation"
        purpose="One model description drawn in plate notation: each plate is a group labelled with its size, so a repeated structure is drawn once; observed nodes are shaded."
        controls={choose}
        caption="toStructure draws the model written with omai-engine's defineModel: circles are latent variables, shaded circles observed ones, the hyperparameters are constants, and arrows run from each node's parents. LDA's plates nest: words inside documents, topics on their own."
      >
        <StructureView
          structure={plate.structure}
          layout={plate.manual ? 'manual' : 'layered'}
          frame={false}
          zoomControls={false}
        />
      </FigureFrame>
      <FigureFrame
        width="fill"
        height="auto"
        title="The expanded factor graph and a Markov blanket"
        purpose="Unrolling the plates against small data gives a factor graph with one factor per stochastic instance; a variable's Markov blanket (parents, children, co-parents) is all its Gibbs conditional needs."
        controls={
          <div className="flex flex-wrap items-end gap-3">
            {choose}
            <Select
              label="variable"
              value={current}
              onChange={(variable: string) => setPicked({ which, variable })}
              options={ex.latent.map((v) => ({ value: v, label: v }))}
            />
          </div>
        }
        readouts={readouts}
        caption="toFactorGraph expands the plates against the small data (one factor per stochastic instance, named after the variable it generates) and graphStructure draws it. Click a latent variable (or pick one): it and its Markov blanket, the factors of it and of its children, stay drawn; everything else dims. Its Gibbs conditional needs only these. The blanket is read from the expansion as a directed model (pgm dag, children, markovBlanket), looking through the mixture's deterministic selections x#n. In LDA the word w[d,n] depends on every topic φ[k] through z[d,n], so all topics are co-parents of z[d,n]."
      >
        <StructureView
          structure={drawn}
          overlay={overlay}
          frame={false}
          zoomControls={false}
          onNodeClick={(node) => ex.latent.includes(node.id) && setPicked({ which, variable: node.id })}
        />
      </FigureFrame>
    </>
  )
}
