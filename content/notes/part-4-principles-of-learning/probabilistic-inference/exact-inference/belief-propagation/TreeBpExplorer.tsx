import { useCallback, useMemo, useState } from 'react'
import { cartesian, histogram, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, Player, ResponsiveChart, usePlayback, useTokens, Select } from 'omai-render/react'
import {
  beliefPropagationAlgorithm,
  factor,
  factorGraph,
  factorMarginal,
  factorProductAll,
  factorValues,
  normaliseFactor,
  variableEliminationAlgorithm,
} from 'omai-engine/pgm'
import { iterate, runAlgorithm } from 'omai-engine/trace'

const NAMES = ['a', 'b', 'c', 'd', 'e']
const VARIABLES = NAMES.map((name) => ({ name, states: ['0', '1'] }))
/** A pairwise table that is s when the two binary variables agree and 1 otherwise (row-major, the second fastest). */
const agree = (s: number) => [s, 1, 1, s]

/** A tree of five binary variables: a – b, b – c, b – d, d – e, with evidence-like unary factors on a and e. */
const FACTORS = [
  { name: 'factor on a', table: factor(['a'], [2], [1, 3]) },
  { name: 'factor on a, b', table: factor(['a', 'b'], [2, 2], agree(3)) },
  { name: 'factor on b, c', table: factor(['b', 'c'], [2, 2], agree(2)) },
  { name: 'factor on b, d', table: factor(['b', 'd'], [2, 2], [1, 2, 4, 1]) },
  { name: 'factor on d, e', table: factor(['d', 'e'], [2, 2], agree(4)) },
  { name: 'factor on e', table: factor(['e'], [2], [4, 1]) },
]
const TREE = factorGraph(
  VARIABLES,
  FACTORS.map((f) => f.table),
)

/** What omai's belief propagation observes at each step: every variable's belief and the message just sent. */
interface BpFrame {
  readonly beliefs: Readonly<Record<string, readonly number[]>>
  readonly sent: readonly { readonly kind: string; readonly from: string; readonly to: string }[]
}

/** A factor's display name (plain words: readout values are not typeset) from omai's `f<index>` id. */
const factorName = (id: string) => FACTORS[Number(id.slice(1))]?.name ?? id

function describe(s: BpFrame): string {
  if (!s.sent.length) return 'all messages uniform'
  const u = s.sent[0]
  return u.kind === 'factorToVariable' ? `${factorName(u.from)} → ${u.to}` : `${u.from} → ${factorName(u.to)}`
}

/** b(x = 1) of a belief over {0, 1}, normalised to sum to 1 (omai scales max-product beliefs to a maximum of 1). */
const beliefOne = (b: readonly number[]) => b[1] / (b[0] + b[1])

type Mode = 'sum' | 'max'
const MODES: { value: Mode; label: string }[] = [
  { value: 'sum', label: 'sum-product (marginal probabilities)' },
  { value: 'max', label: 'max-product (MAP configuration)' },
]
const X = NAMES.map((_, i) => i)
const BINS = X.flatMap((k) => [k - 0.4, k + 0.4])

export function TreeBpExplorer() {
  const [mode, setMode] = useState<Mode>('sum')
  const t = useTokens()
  // One step per directed message of the leaves-to-root-to-leaves schedule, with the frame omai observes at each.
  const run = useMemo(() => {
    const algorithm = beliefPropagationAlgorithm(TREE, { mode, schedule: 'tree', granularity: 'message' })
    const steps = Array.from(
      iterate(algorithm, { maxSteps: 100 }),
      ({ state, t }) => algorithm.observe?.(state, t)?.frame as unknown as BpFrame,
    )
    return { steps }
  }, [mode])
  const walk = usePlayback(run.steps.length, { fps: 60 })
  const step = walk.frame

  const s = run.steps[Math.min(step, run.steps.length - 1)]
  // The exact marginal (sum) or max-marginal (max) of each variable, by variable elimination in that semiring.
  const exact = useMemo(
    () =>
      NAMES.map((v) => {
        const { factors } = runAlgorithm(variableEliminationAlgorithm(TREE, [v], { semiring: mode }), {
          maxSteps: NAMES.length,
        }).state
        return factorValues(normaliseFactor(factorMarginal(factorProductAll(factors), [v], mode)))[1]
      }),
    [mode],
  )
  const beliefs = NAMES.map((v) => beliefOne(s.beliefs[v]))
  const done = step >= run.steps.length - 1

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          histogram(X, {
            bins: BINS,
            weights: exact,
            name: mode === 'sum' ? 'exact $p(x = 1)$' : 'exact max-marginal',
            colour: t.tab0,
            opacity: 1,
          }),
          points([{ x: X, y: beliefs, name: 'current belief $b(x = 1)$', colour: t.tab1 }]),
        ],
        {
          figure: fig,
          x: {
            label: 'variable',
            limits: [-0.5, NAMES.length - 0.5],
            ticks: { interval: 1 },
            format: (v) => (Number.isInteger(v) ? (NAMES[v] ?? '') : ''),
          },
          y: { label: mode === 'sum' ? '$p(x = 1)$' : 'max-marginal $(x = 1)$', limits: [0, 1] },
        },
      ),
    [exact, beliefs, mode, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Exact belief propagation messages on a tree"
      purpose="The tree schedule passes messages from leaves to a chosen root and back. After one two-sweep pass every variable belief matches the exact marginal (sum-product) or max-marginal (max-product)."
      controls={
        <>
          <Select label="Semiring" options={MODES} value={mode} onChange={setMode} />
          <NumberField
            label="Message step"
            value={step}
            onChange={(st) => walk.seek(Math.max(0, Math.min(run.steps.length - 1, Math.round(st))))}
            min={0}
            max={run.steps.length - 1}
            step={1}
            integer
            ladder={[0, 4, 8, run.steps.length - 1]}
          />
          <div className="w-full">
            <Player controller={walk} stamp={(k) => `message ${k} of ${run.steps.length - 1}`} />
          </div>
        </>
      }
      readouts={[
        { label: 'Active message', value: describe(s) },
        { label: 'Progress', value: `${Math.min(step, run.steps.length - 1)} of ${run.steps.length - 1} messages` },
        ...(mode === 'max' && done
          ? [{ label: 'MAP (a b c d e)', value: NAMES.map((v) => (beliefOne(s.beliefs[v]) > 0.5 ? 1 : 0)).join(' ') }]
          : []),
      ]}
      caption="Blue bars show the exact marginals computed by variable elimination; orange points track the evolving local beliefs $b(x = 1)$ at each step of message passing. Press play or set the message step; at step 0 every message is uniform. Once incoming messages from all neighbouring factors arrive, the belief reaches the exact bar. In max-product, the beliefs converge to max-marginals whose argmax decodes the global MAP state."
    >
      <ResponsiveChart aspect={720 / 280} build={build} />
    </FigureFrame>
  )
}
