import { useCallback, useMemo } from 'react'
import palette from '@design/palette.json'
import { cartesian, heatmap, histogram, points, type PointSet } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  Select,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { fitRange, plotAspect, useHeldRange } from '../../_shared/figure'
import {
  balancedHashTable,
  columnSums,
  expertChoice,
  hashRouting,
  randomHashTable,
  rowSums,
  sentenceLogits,
  softMixture,
  tokenChoice,
  type PlainRouting,
} from '../_shared/moe-routing'

const WORDS = ['the', 'cat', 'sat', 'on', 'mat', 'and', 'dog', 'rug', 'by', 'door']
// "the cat sat on the mat and the dog sat on the rug by the door"
const IDS = [0, 1, 2, 3, 0, 4, 5, 0, 6, 2, 3, 0, 7, 8, 0, 9]
const T = IDS.length
const E = 4
const V = WORDS.length
const COUNTS = WORDS.map((_, id) => IDS.filter((i) => i === id).length)
const TOKENS = Array.from({ length: T }, (_, t) => t)
const EXPERT_IDS = Array.from({ length: E }, (_, e) => e + 1)

type Mode = 'top1' | 'top2' | 'expert' | 'soft' | 'hash-random' | 'hash-balanced'
const MODES: { value: Mode; label: string }[] = [
  { value: 'top1', label: 'token choice, top-1' },
  { value: 'top2', label: 'token choice, top-2' },
  { value: 'expert', label: 'expert choice' },
  { value: 'soft', label: 'soft mixture' },
  { value: 'hash-random', label: 'hash, random table' },
  { value: 'hash-balanced', label: 'hash, balanced table' },
]

/** Requests per token that the capacity factor is measured against: k for token choice, 1 otherwise. */
const perToken = (mode: Mode) => (mode === 'top2' ? 2 : 1)

interface Result {
  routing: PlainRouting | null
  /** Heat map values [E][T], row 0 = expert 1. */
  z: number[][]
  demand: number[]
  processed: number[]
  noExpert: number
  several: number
  evaluations: number
  mixed: number
}

function route(mode: Mode, capacity: number, skew: number, seed: number): Result {
  const logits = sentenceLogits(IDS, V, E, skew, seed)
  if (mode === 'soft') {
    const { dispatch } = softMixture(logits)
    const z = EXPERT_IDS.map((_, e) => TOKENS.map((t) => dispatch[t * E + e] ?? 0))
    // Effective number of tokens mixed into each slot: 1 / sum of squared dispatch weights.
    const mixed = z.reduce((a, row) => a + 1 / row.reduce((s, w) => s + w * w, 0), 0) / E
    return {
      routing: null,
      z,
      demand: new Array<number>(E).fill(1),
      processed: new Array<number>(E).fill(1),
      noExpert: 0,
      several: T,
      evaluations: E,
      mixed,
    }
  }
  const routing =
    mode === 'top1' || mode === 'top2'
      ? tokenChoice(logits, perToken(mode), capacity)
      : mode === 'expert'
        ? expertChoice(logits, capacity)
        : hashRouting(
            IDS,
            mode === 'hash-random' ? randomHashTable(V, E, seed) : balancedHashTable(COUNTS, E),
            E,
            capacity,
          )
  const perTok = rowSums(routing.kept, E)
  return {
    routing,
    z: EXPERT_IDS.map((_, e) => TOKENS.map((t) => routing.probs[t * E + e] ?? 0)),
    demand: columnSums(routing.wanted, E),
    processed: columnSums(routing.kept, E),
    noExpert: perTok.filter((n) => n === 0).length,
    several: perTok.filter((n) => n >= 2).length,
    evaluations: routing.kept.reduce((a, b) => a + b, 0),
    mixed: 1,
  }
}

/** Token-by-expert assignments of four routing rules on one sentence, with expert loads against a capacity. */
export function RoutingVariants() {
  const tk = useTokens()
  const { values, set } = useParams({ mode: 'top1' as Mode, cf: 1.25, skew: 0.5, seed: 0 })
  const k = perToken(values.mode)
  // Tokens per expert at capacity factor 1: k T / E.
  const unit = (k * T) / E
  const capacity = Math.round(values.cf * unit)
  const r = useMemo(
    () => route(values.mode, capacity, values.skew, values.seed),
    [values.mode, capacity, values.skew, values.seed],
  )
  const soft = values.mode === 'soft'
  const hash = values.mode === 'hash-random' || values.mode === 'hash-balanced'

  const marks = useMemo(() => {
    const kept: [number, number][] = []
    const dropped: [number, number][] = []
    const routing = r.routing
    if (routing)
      routing.wanted.forEach((w, i) => {
        const pair: [number, number] = [Math.floor(i / E), i % E]
        if (routing.kept[i]) kept.push(pair)
        else if (w) dropped.push(pair)
      })
    return { kept, dropped }
  }, [r])

  const matrix = useCallback(
    (fig: Figure) => {
      const sets: PointSet[] = []
      if (marks.kept.length > 0)
        sets.push({
          name: 'processed',
          x: marks.kept.map((p) => p[0]),
          y: marks.kept.map((p) => p[1]),
          colour: tk.fg,
          symbol: 'diamond',
          size: 10,
        })
      if (marks.dropped.length > 0)
        sets.push({
          name: 'dropped (over capacity)',
          x: marks.dropped.map((p) => p[0]),
          y: marks.dropped.map((p) => p[1]),
          colour: tk.tab1,
          symbol: 'cross',
          size: 11,
        })
      const zMax = soft ? Math.max(...r.z.flat()) : 1
      return cartesian(
        [
          heatmap(r.z, {
            x: TOKENS,
            y: [0, 1, 2, 3],
            smooth: 'cells',
            ramp: palette.sequential,
            range: [0, zMax],
            label: soft ? 'dispatch weight' : hash ? 'hash table' : 'router probability',
          }),
          ...(sets.length > 0 ? [points(sets)] : []),
        ],
        {
          figure: fig,
          x: {
            label: 'token',
            limits: [-0.5, T - 0.5],
            ticks: { interval: 1 },
            format: (v: number) => WORDS[IDS[Math.round(v)] ?? -1] ?? '',
          },
          y: {
            label: soft ? 'slot of expert' : 'expert',
            limits: [-0.5, E - 0.5],
            ticks: { interval: 1 },
            format: (v: number) => String(Math.round(v) + 1),
          },
        },
      )
    },
    [r, marks, soft, hash, tk],
  )

  const yRange = useHeldRange(fitRange([...r.demand, soft ? 1 : capacity], [0, undefined]), values.mode)
  const loads = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          histogram(EXPERT_IDS, {
            bins: EXPERT_IDS.flatMap((e) => [e - 0.4, e + 0.4]),
            weights: r.demand,
            name: soft ? 'slots' : 'requested',
            colour: tk.muted,
            opacity: 0.6,
          }),
          histogram(EXPERT_IDS, {
            bins: EXPERT_IDS.flatMap((e) => [e - 0.3, e + 0.3]),
            weights: r.processed,
            name: 'processed',
            colour: tk.tab0,
            opacity: 1,
          }),
        ],
        {
          figure: fig,
          x: { label: 'expert', limits: [0.5, E + 0.5], ticks: { interval: 1 } },
          y: { label: soft ? 'slots processed' : 'tokens', limits: yRange },
        },
      ),
    [r, soft, yRange, tk],
  )

  const reads = values.mode === 'expert' || soft ? 'yes' : 'no'
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Routing one sentence to four experts"
      purpose="Switch the routing rule and move the capacity to see which tokens each expert processes, which requests are dropped and which tokens get no expert at all."
      caption="Sixteen tokens of one sentence, four experts. The top panel shades each token's router probability for each expert (repeated words have similar scores); diamonds mark the pairs an expert processes and crosses the requests dropped because the expert was full. Token choice drops tokens at popular experts and leaves capacity unused at others. Expert choice fills every expert exactly but can give a token none or several experts, and it ranks tokens across the whole sequence. The soft mixture shades the dispatch weights instead: each expert's slot is a weighted average of all sixteen tokens, so nothing is dropped and every token is mixed. A hash table sends every copy of a word to the same expert, so the five copies of 'the' load one expert whatever the table. Drag the capacity line in the lower panel."
      controls={
        <>
          <Select label="routing" value={values.mode} options={MODES} onChange={(v) => set({ mode: v })} />
          <NumberField
            label="capacity factor"
            value={values.cf}
            onChange={(v) => set({ cf: v })}
            min={0.5}
            max={3}
            step={0.25}
            disabled={soft}
          />
          <NumberField
            label="router preference for expert 1"
            value={values.skew}
            onChange={(v) => set({ skew: v })}
            min={0}
            max={3}
            step={0.1}
          />
          <NumberField
            label="seed"
            value={values.seed}
            onChange={(v) => set({ seed: v })}
            min={0}
            max={999}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'capacity per expert', value: soft ? '1 slot' : `${capacity} tokens` },
        { label: 'tokens with no expert', value: String(r.noExpert) },
        { label: 'tokens with two or more experts', value: String(r.several) },
        { label: 'expert evaluations', value: String(r.evaluations) },
        ...(soft ? [{ label: 'tokens mixed per slot (effective)', value: formatNumber(r.mixed) }] : []),
        { label: 'routing reads later tokens', value: reads },
      ]}
    >
      <div className="flex flex-col gap-4">
        <ResponsiveChart aspect={plotAspect(220)} narrowAspect={1.2} build={matrix} />
        <ResponsiveChart
          aspect={plotAspect(200)}
          narrowAspect={1.6}
          build={loads}
          overlay={
            soft ? undefined : (
              <DraggableLine
                axis="y"
                value={capacity}
                onChange={(v) => set({ cf: Math.min(3, Math.max(0.5, Math.round((4 * v) / unit) / 4)) })}
                min={0.5 * unit}
                max={3 * unit}
                step={unit / 4}
                label="capacity"
                colour={tk.tab1}
              />
            )
          }
        />
      </div>
    </FigureFrame>
  )
}
