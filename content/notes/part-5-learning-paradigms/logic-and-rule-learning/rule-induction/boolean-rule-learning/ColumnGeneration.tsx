import { type ReactNode, useCallback, useEffect, useMemo, useState } from 'react'
import { cartesian, histogram, lines, points } from 'omai-render/charts'
import { extentOf, type Figure, niceRange, padRange, type Range, unionRange } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  Player,
  Readouts,
  type ReadoutItem,
  ResponsiveChart,
  Select,
  useParams,
  usePlayback,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Generator, keyFromPath } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'
import { aggregateBinary, booleanRuleColumnGeneration, type DnfClause } from '../_shared/boolean-rules'
import { titanicRows } from '../_shared/rule-figures'

type DataKind = 'titanic' | 'planted'
const DATA = [
  { value: 'titanic', label: 'Titanic: survived' },
  { value: 'planted', label: 'planted (x1 ∧ x2) ∨ (x3 ∧ ¬x4)' },
] as const

const TITANIC_FEATURES = [
  'class = 1st',
  'class = 2nd',
  'class = 3rd',
  'class = crew',
  'class ≠ 1st',
  'class ≠ 2nd',
  'class ≠ 3rd',
  'class ≠ crew',
  'sex = male',
  'sex = female',
  'age = child',
  'age = adult',
]
const TITANIC_GROUP = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 2, 2]
const PLANTED_FEATURES = [1, 2, 3, 4, 5, 6].map((j) => `x${j}`).concat([1, 2, 3, 4, 5, 6].map((j) => `¬x${j}`))

/** The binarised data: Titanic one-hot levels and their negations, or six fair coins with a planted DNF and noise. */
function binaryData(kind: DataKind, noise: number, seed: number) {
  if (kind === 'titanic') {
    const t = titanicRows()
    const rows = t.rows.map(([c, s, a]) =>
      [0, 1, 2, 3]
        .map((v) => (c === v ? 1 : 0))
        .concat(
          [0, 1, 2, 3].map((v) => (c !== v ? 1 : 0)),
          [s === 0 ? 1 : 0, s === 1 ? 1 : 0, a === 0 ? 1 : 0, a === 1 ? 1 : 0],
        ),
    )
    // Two levels of one attribute never hold together, and a level beside a negation is contradictory or redundant.
    const compatible = (a: number, b: number) =>
      TITANIC_GROUP[a] !== TITANIC_GROUP[b] || (a >= 4 && a < 8 && b >= 4 && b < 8)
    return { rows, y: t.y, names: TITANIC_FEATURES, compatible }
  }
  const n = 400
  const u = toFlat(new Generator(keyFromPath(0, 'brcg-planted', seed)).uniform([n, 7]))
  const rows: number[][] = []
  const y: number[] = []
  for (let i = 0; i < n; i++) {
    const x = Array.from({ length: 6 }, (_, j) => (u[7 * i + j] < 0.5 ? 1 : 0))
    let label = (x[0] && x[1]) || (x[2] && !x[3]) ? 1 : 0
    if (u[7 * i + 6] < noise) label = 1 - label
    rows.push([...x, ...x.map((v) => 1 - v)])
    y.push(label)
  }
  return { rows, y, names: PLANTED_FEATURES, compatible: (a: number, b: number) => a % 6 !== b % 6 }
}

/** Readouts in titled groups, drawn under the charts. */
function ReadoutGroups({ groups }: { groups: readonly { title: ReactNode; items: readonly ReadoutItem[] }[] }) {
  return (
    <div className="flex w-full flex-col gap-3">
      {groups.map((g, k) => (
        <div key={k} className="flex flex-col gap-1">
          <div className="text-xs text-muted-foreground">{g.title}</div>
          <Readouts items={g.items} />
        </div>
      ))}
    </div>
  )
}

/** A y range that only grows (aifn's `hold: 'union'`). */
function useHeldRange(fit: Range): Range {
  const [held, setHeld] = useState<Range>(fit)
  const next = unionRange([held, fit]) ?? fit
  if (next[0] !== held[0] || next[1] !== held[1]) setHeld(next)
  return next
}

/** Column generation for a DNF rule set: the restricted master LP, the clause priced in at each iteration, the bound. */
export function ColumnGeneration() {
  const tokens = useTokens()
  const { values, set } = useParams({ data: 'titanic' as DataKind, budget: 6, maxDegree: 3, noise: 0.1, seed: 7 })
  const { data: kind, budget, maxDegree, noise, seed } = values

  const binary = useMemo(() => binaryData(kind, noise, seed), [kind, noise, seed])
  const agg = useMemo(() => aggregateBinary(binary.rows, binary.y), [binary])
  const result = useMemo(
    () => booleanRuleColumnGeneration(agg, { budget, maxDegree, compatible: binary.compatible }),
    [agg, budget, maxDegree, binary],
  )

  const settings = `${kind}/${budget}/${maxDegree}/${noise}/${seed}`
  const steps = result.trace
  const playback = usePlayback(Math.max(1, steps.length), { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [settings, pause, seek])
  const at = Math.min(playback.frame, steps.length - 1)
  const s = steps[at]
  const last = at === steps.length - 1

  const text = (c: DnfClause) => c.map((j) => binary.names[j]).join(' ∧ ')
  const positives = binary.y.reduce((a, v) => a + v, 0)
  const upTo = useMemo(() => steps.slice(0, at + 1), [steps, at])
  const lossRange = useHeldRange(
    niceRange(
      padRange(
        extentOf([
          ...upTo.map((u) => u.lpObjective),
          ...upTo.map((u) => u.lowerBound).filter((v) => v > 0),
          result.hammingLoss,
        ]) ?? [0, 1],
        0.04,
      ),
    ),
  )
  const weights = s ? s.weights : []

  const buildLoss = useCallback(
    (fig: Figure) => {
      const ks = upTo.map((_, k) => k)
      const boundAt = ks.filter((k) => upTo[k].lowerBound > 0)
      const xMax = Math.max(1, steps.length - 1)
      return cartesian(
        [
          lines([
            {
              name: 'restricted LP objective',
              x: ks,
              y: upTo.map((u) => u.lpObjective),
              colour: tokens.tab0,
              markers: true,
            },
            {
              name: 'selected rule set',
              x: [0, xMax],
              y: [result.hammingLoss, result.hammingLoss],
              colour: tokens.fg,
              dash: 'dashed',
            },
          ]),
          ...(boundAt.length > 0
            ? [
                points([
                  {
                    name: 'lower bound',
                    x: boundAt,
                    y: boundAt.map((k) => upTo[k].lowerBound),
                    colour: tokens.tab1,
                  },
                ]),
              ]
            : []),
        ],
        {
          figure: fig,
          x: { label: 'iteration', limits: [0, xMax] },
          y: { label: 'Hamming loss (rows)', limits: lossRange },
        },
      )
    },
    [upTo, steps.length, result, lossRange, tokens],
  )
  const buildWeights = useCallback(
    (fig: Figure) => {
      const ks = weights.map((_, k) => k + 1)
      const finalShown = last ? result.selected.filter((k) => k < weights.length) : []
      return cartesian(
        [
          ...(weights.length > 0
            ? [
                histogram(ks, {
                  bins: ks.flatMap((k) => [k - 0.3, k + 0.3]),
                  weights: weights.map((w) => Math.min(1, w)),
                  name: 'LP weight',
                  colour: tokens.tab0,
                  opacity: 1,
                }),
              ]
            : []),
          ...(finalShown.length > 0
            ? [
                points([
                  {
                    name: 'in the final rule set',
                    x: finalShown.map((k) => k + 1),
                    y: finalShown.map(() => 1.02),
                    colour: tokens.fg,
                    symbol: 'rect',
                  },
                ]),
              ]
            : []),
        ],
        {
          figure: fig,
          x: {
            label: 'clause, in order generated',
            limits: [0.4, Math.max(2, result.clauses.length) + 0.6],
            ticks: { interval: 1 },
          },
          y: { label: 'LP weight w', limits: [0, 1.05] },
        },
      )
    },
    [weights, last, result, tokens],
  )

  if (!s) return null
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Boolean rules by column generation"
      caption={`A rule set in disjunctive normal form predicts positive when any clause (a conjunction of binary features) holds. The integer program minimises the Hamming loss, the positives no clause covers plus, for each negative, the number of clauses covering it, under a budget C on the complexity Σ(1 + clause length). Column generation solves its linear relaxation with only the clauses generated so far: the duals of the LP price every clause of at most ${maxDegree} features, and the clause of most negative reduced cost joins. Left: the objective of the restricted LP at each iteration, the lower bound ⌈LP + (C/2) × least reduced cost⌉ on the best rule set, and the Hamming loss of the rule set the restricted integer program finally selects (dashed). When no clause has negative reduced cost the LP is solved; if the integer solution meets the bound it is certified optimal. Right: the LP weight of each clause generated so far; the clauses of the final rule set are in ink once the last iteration is reached. Step through the iterations with the player.`}
      playback={playback}
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap gap-3">
            <Select label="data" value={kind} options={DATA} onChange={(v) => set({ data: v })} />
            <NumberField
              label="complexity budget C"
              value={budget}
              onChange={(v) => set({ budget: v })}
              min={2}
              max={16}
              integer
              ladder={[4, 6, 10]}
            />
            <NumberField
              label="features per clause at most"
              value={maxDegree}
              onChange={(v) => set({ maxDegree: v })}
              min={1}
              max={3}
              integer
            />
            <NumberField
              label="label noise (planted)"
              value={noise}
              onChange={(v) => set({ noise: v })}
              min={0}
              max={0.3}
              step={0.01}
              ladder={[0, 0.1, 0.2]}
            />
            <NumberField
              label="seed (planted)"
              value={seed}
              onChange={(v) => set({ seed: v })}
              min={1}
              max={999}
              integer
            />
          </div>
          <Player controller={playback} stamp={(k) => `iteration ${k} of ${steps.length - 1}`} />
        </div>
      }
    >
      <div className="flex w-full flex-col gap-3">
        <div className="grid gap-4 md:grid-cols-[55fr_45fr]">
          <ResponsiveChart className="min-w-0" aspect={396 / 280} build={buildLoss} />
          <ResponsiveChart
            className="min-w-0"
            aspect={324 / 280}
            narrowAspect={1.4}
            narrowBelow={200}
            build={buildWeights}
          />
        </div>
        <ReadoutGroups
          groups={[
            {
              title: `iteration ${at}`,
              items: [
                { label: 'restricted LP objective', value: formatNumber(s.lpObjective) },
                { label: 'budget dual λ', value: formatNumber(s.lambda) },
                { label: 'clause priced', value: s.clause.length > 0 ? text(s.clause) : '—' },
                {
                  label: 'its reduced cost',
                  value: `${formatNumber(s.reducedCost)} ${s.added ? '(joins)' : '(none negative: LP solved)'}`,
                },
                { label: 'lower bound on the best rule set', value: s.lowerBound },
              ],
            },
            {
              title: 'final rule set',
              items: [
                ...result.selected.map((k) => ({ label: `clause ${k + 1}`, value: text(result.clauses[k]) })),
                {
                  label: 'Hamming loss, 0–1 errors',
                  value: `${result.hammingLoss}, ${result.errors} of ${binary.y.length} (${positives} positive)`,
                },
                {
                  label: 'certified',
                  value:
                    result.lpOptimal && result.hammingLoss === result.lowerBound
                      ? 'yes: loss equals the bound'
                      : `gap ${result.hammingLoss - result.lowerBound} rows`,
                },
              ],
            },
          ]}
        />
      </div>
    </FigureFrame>
  )
}
