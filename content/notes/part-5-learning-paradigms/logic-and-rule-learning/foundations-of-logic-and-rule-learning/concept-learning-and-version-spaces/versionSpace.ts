import {
  candidateEliminationAlgorithm,
  classifyByVersionSpace,
  coversInstance,
  moreGeneral,
  versionSpaceMembers,
  type Hypothesis,
  type VersionSpaceState,
} from 'omai-engine/logic/ilp'
import { iterate } from 'omai-engine/trace'

/** Attributes and their values; an instance gives each attribute the index of its value. */
export type AttributeSpace = { names: readonly string[]; values: readonly (readonly string[])[] }
export type AttributeInstance = readonly number[]
export type LabelledInstance = { x: AttributeInstance; positive: boolean }
export type { Hypothesis }

/** What one step of candidate elimination did, read off the boundaries before and after it. */
export type CandidateEliminationEvent =
  | { kind: 'start' }
  | {
      kind: 'positive'
      example: number
      droppedFromG: Hypothesis[]
      generalised: { from: Hypothesis; to: Hypothesis[] }[]
    }
  | {
      kind: 'negative'
      example: number
      droppedFromS: Hypothesis[]
      specialised: { from: Hypothesis; to: Hypothesis[] }[]
    }

export type CandidateEliminationStep = {
  S: readonly Hypothesis[]
  G: readonly Hypothesis[]
  seen: number
  collapsed: boolean
  event: CandidateEliminationEvent
}

const valuesOf = (space: AttributeSpace, x: AttributeInstance) => x.map((v, i) => space.values[i][v])
const isEmpty = (h: Hypothesis) => h.every((v) => v === null)
const same = (a: Hypothesis, b: Hypothesis) => a.every((v, i) => v === b[i])
const has = (set: readonly Hypothesis[], h: Hypothesis) => set.some((g) => same(g, h))

/** A hypothesis as text: ⟨sunny, ?, ?, weak⟩, and ⟨∅⟩ for the empty hypothesis, which covers nothing. */
export function conjunctionText(h: Hypothesis): string {
  return isEmpty(h) ? '⟨∅⟩' : `⟨${h.map((v) => v ?? '∅').join(', ')}⟩`
}

/** An instance as text: ⟨sunny, warm, high, weak⟩. */
export function instanceText(x: AttributeInstance, space: AttributeSpace): string {
  return `⟨${valuesOf(space, x).join(', ')}⟩`
}

/** Every instance of the space, the first attribute varying slowest. */
export function allInstances(space: AttributeSpace): AttributeInstance[] {
  return space.values.reduce<AttributeInstance[]>((acc, vs) => acc.flatMap((x) => vs.map((_, v) => [...x, v])), [[]])
}

/**
 * The minimal specialisations of g that exclude the instance x: one more attribute fixed to a value x does not have,
 * attributes in order and values in domain order.
 */
function minimalSpecialisations(space: AttributeSpace, g: Hypothesis, x: readonly string[]): Hypothesis[] {
  return g.flatMap((v, i) =>
    v === '?' ? space.values[i].filter((u) => u !== x[i]).map((u) => g.map((w, j) => (j === i ? u : w))) : [],
  )
}

/**
 * Candidate elimination (omai-engine), one example per step, from S = {∅} and G = {⟨?, …, ?⟩} until the examples are
 * used up or a boundary empties. Each step's event names the boundary members it dropped, generalised or specialised.
 */
export function candidateEliminationTrace(
  space: AttributeSpace,
  examples: readonly LabelledInstance[],
): CandidateEliminationStep[] {
  const algorithm = candidateEliminationAlgorithm(
    examples.map((e) => ({ values: valuesOf(space, e.x), positive: e.positive })),
    space.values,
  )
  const states: VersionSpaceState[] = Array.from(iterate(algorithm, { maxSteps: examples.length }), (r) => r.state)
  return states.map((s, t): CandidateEliminationStep => {
    const step = { S: s.specific, G: s.general, seen: s.seen, collapsed: s.collapsed }
    if (t === 0) return { ...step, event: { kind: 'start' } }
    const before = states[t - 1]
    const e = examples[t - 1]
    const x = valuesOf(space, e.x)
    if (e.positive) {
      return {
        ...step,
        event: {
          kind: 'positive',
          example: t - 1,
          droppedFromG: before.general.filter((g) => !coversInstance(g, x)),
          generalised: before.specific
            .filter((h) => !coversInstance(h, x))
            .map((from) => ({
              from,
              to: s.specific.filter((h) => !has(before.specific, h) && moreGeneral(h, from)),
            })),
        },
      }
    }
    return {
      ...step,
      event: {
        kind: 'negative',
        example: t - 1,
        droppedFromS: before.specific.filter((h) => coversInstance(h, x)),
        specialised: before.general
          .filter((g) => coversInstance(g, x))
          .map((from) => ({
            from,
            to: minimalSpecialisations(space, from, x).filter((h) => s.specific.some((m) => moreGeneral(h, m))),
          })),
      },
    }
  })
}

/** Order of the language: fewer tests first, then later attributes first, then values in domain order. */
function byGenerality(space: AttributeSpace) {
  const tested = (h: Hypothesis) => h.flatMap((v, i) => (v === '?' ? [] : [i]))
  return (a: Hypothesis, b: Hypothesis): number => {
    const ta = tested(a)
    const tb = tested(b)
    if (ta.length !== tb.length) return ta.length - tb.length
    for (let k = 0; k < ta.length; k++) if (ta[k] !== tb[k]) return tb[k] - ta[k]
    for (const i of ta) {
      const d = space.values[i].indexOf(a[i] ?? '') - space.values[i].indexOf(b[i] ?? '')
      if (d !== 0) return d
    }
    return 0
  }
}

/**
 * The members of the version space between the boundaries of a step, most general first, and the empty hypothesis while S = {∅} (omai's
 * enumeration leaves it out) last, after the others from the most general.
 */
export function members(space: AttributeSpace, s: CandidateEliminationStep): Hypothesis[] {
  const inner = versionSpaceMembers({ specific: s.S, general: s.G, domains: space.values, collapsed: s.collapsed })
  const empty = s.S.filter(isEmpty).slice(0, 1)
  return [...[...inner].sort(byGenerality(space)), ...empty]
}

/** How the version space labels an instance: every member says positive, every one says negative, or they disagree. */
export function vote(
  space: AttributeSpace,
  s: CandidateEliminationStep,
  size: number,
  x: AttributeInstance,
): 'positive' | 'negative' | 'disagree' | 'empty' {
  if (size === 0) return 'empty'
  const v = classifyByVersionSpace(
    { specific: s.S, general: s.G, domains: space.values, collapsed: s.collapsed },
    valuesOf(space, x),
  )
  const negative = v.negative + (s.S.some(isEmpty) ? 1 : 0)
  return v.positive === size ? 'positive' : negative === size ? 'negative' : 'disagree'
}
