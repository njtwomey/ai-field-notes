import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, Select, useJob, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { segmentCurve, type Segment } from '../../../_shared/axis-helpers'
import { useLastResult } from '../_shared/hooks'
import type { SearchOptions, SearchResult } from '../_shared/reasoning-search'

const SAMPLES = [1, 2, 4, 8, 16, 32, 64, 128]
const PROBLEMS = 400
const N_MAX = 128
const BUDGETS = SAMPLES.map((n) => ({ value: n, label: String(n) }))

/**
 * Step-level beam search guided by a process reward model with blind spots, against best-of-N and the majority vote
 * over whole traces at the same number of generated steps. Left: accuracy against compute. Right: the search tree of
 * one problem at the chosen budget, each candidate step at its process-reward score.
 */
export function SearchCompute() {
  const t = useTokens()
  const { values, set } = useParams({
    depth: 5,
    branching: 4,
    stepAccuracy: 0.7,
    separation: 2,
    blindSpot: 0.1,
    wrongAnswers: 4,
    seed: 1,
    budget: 8,
  })
  const depth = Math.max(2, Math.min(8, Math.round(values.depth)))
  const branching = Math.max(2, Math.min(8, Math.round(values.branching)))
  const wrongAnswers = Math.max(1, Math.round(values.wrongAnswers))
  const seed = Math.max(0, Math.round(values.seed))
  const { stepAccuracy, separation, blindSpot, budget } = values

  const job = useJob<SearchResult>({
    inputs: [depth, branching, stepAccuracy, separation, blindSpot, wrongAnswers, seed],
    stages: [
      contentStage<undefined, SearchResult>({
        name: 'searching',
        module: 'reasoning-and-test-time-compute/_shared/reasoning-search',
        fn: 'search',
        input: (): SearchOptions => ({
          depth,
          branching,
          stepAccuracy,
          separation,
          blindSpot,
          wrongAnswers,
          problems: PROBLEMS,
          samples: SAMPLES,
          seed,
        }),
      }),
    ],
  })
  const result = useLastResult(job.phase === 'done' ? job.result : undefined)
  const k = Math.max(0, SAMPLES.indexOf(budget))
  const steps = result?.steps ?? []

  const buildAccuracy = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'beam search with the PRM', x: steps, y: result?.beam ?? [], colour: t.tab0, width: 2 },
            { name: 'best-of-N with the PRM', x: steps, y: result?.bestOfN ?? [], colour: t.tab1, width: 2 },
            { name: 'majority vote', x: steps, y: result?.vote ?? [], colour: t.tab2, width: 2 },
            {
              name: 'coverage of N whole traces',
              x: steps,
              y: result?.coverage ?? [],
              colour: t.muted,
              width: 1.5,
              dash: 'dotted',
            },
          ]),
          points([
            {
              name: `budget N = ${budget}`,
              x: result ? [steps[k] ?? 1] : [],
              y: result ? [result.beam[k] ?? 0] : [],
              colour: t.fg,
              symbol: 'diamond',
              size: 10,
            },
          ]),
        ],
        {
          figure: fig,
          title: `accuracy over ${PROBLEMS} problems`,
          x: {
            label: 'steps generated per problem (log scale)',
            scale: 'log',
            limits: [depth, N_MAX * depth],
          },
          y: { label: 'P(final answer correct)', limits: [0, 1.02] },
        },
      ),
    [result, steps, k, budget, depth, t],
  )

  const tree = result?.trees[k] ?? []
  const layout = useMemo(() => {
    const perDepth = new Map<number, number>()
    const xs = tree.map((node) => {
      const i = perDepth.get(node.depth) ?? 0
      perDepth.set(node.depth, i + 1)
      return node.depth + 0.3 * (((i * 0.618034) % 1) - 0.5)
    })
    const edges = (keep: boolean): Segment[] =>
      tree.flatMap((node, i) => {
        const parent = node.parent >= 0 ? tree[node.parent] : undefined
        if ((parent === undefined ? true : parent.kept) !== true || node.kept !== keep) return []
        const from: [number, number] = parent ? [xs[node.parent] ?? 0, parent.score] : [0, 0]
        return [{ from, to: [xs[i] ?? 0, node.score] }]
      })
    const pick = (test: (i: number) => boolean) => {
      const idx = tree.map((_, i) => i).filter(test)
      return { x: idx.map((i) => xs[i] ?? 0), y: idx.map((i) => tree[i]?.score ?? 0) }
    }
    return {
      kept: segmentCurve(edges(true)),
      pruned: segmentCurve(edges(false)),
      prunedNodes: pick((i) => !tree[i]?.kept),
      keptCorrect: pick((i) => !!tree[i]?.kept && !!tree[i]?.correct),
      keptWrong: pick((i) => !!tree[i]?.kept && !tree[i]?.correct && !tree[i]?.hidden),
      keptHidden: pick((i) => !!tree[i]?.kept && !!tree[i]?.hidden),
    }
  }, [tree])

  const buildTree = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'pruned', x: layout.pruned.x, y: layout.pruned.y, colour: t.muted, width: 0.6, opacity: 0.35 },
            { name: 'kept', x: layout.kept.x, y: layout.kept.y, colour: t.fg, width: 1.2, opacity: 0.7 },
          ]),
          points(
            [
              { name: 'pruned step', ...layout.prunedNodes, colour: t.muted, size: 4, opacity: 0.5 },
              { name: 'kept, correct', ...layout.keptCorrect, colour: t.tab2, size: 7 },
              { name: 'kept, wrong', ...layout.keptWrong, colour: t.tab3, size: 7 },
              {
                name: 'kept, wrong but missed by the PRM',
                ...layout.keptHidden,
                colour: t.fg,
                size: 9,
                symbol: 'diamond',
              },
            ].filter((s) => s.x.length > 0),
          ),
        ],
        {
          figure: fig,
          title: `one problem, N = ${budget}: ${result?.treeCorrect[k] ? 'beam ends correct' : 'beam ends wrong'}`,
          x: { label: 'step', limits: [-0.3, depth + 0.4] },
          y: { label: 'process-reward score', limits: { kind: 'auto' } },
        },
      ),
    [layout, budget, result, k, depth, t],
  )

  const status =
    job.phase === 'running'
      ? `searching… ${Math.round(100 * job.progress)}%`
      : job.phase === 'error'
        ? 'failed'
        : 'done'
  const at = (series: readonly number[] | undefined) => (result ? formatNumber(series?.[k] ?? 0, { digits: 2 }) : '…')
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Beam search over steps against whole-trace selection"
      caption="Each problem is solved in a fixed number of steps; from a correct prefix the generator writes a correct step with the problem's step accuracy (spread ±0.15 around the setting), and one wrong step makes the final answer wrong. A process reward model scores a prefix with Gaussian noise around the separation when it looks correct and around 0 when it does not; with the blind-spot probability it misses a new error and scores the wrong prefix as correct from then on. Beam search writes N first steps, keeps the N / branching best and gives each kept prefix branching children per step. Best-of-N and the vote draw N whole traces, so every method writes N × steps steps. Right: the tree of one problem at budget N, each candidate at its score; ink diamonds are wrong prefixes the reward model missed."
      controls={
        <>
          <NumberField
            label="steps per solution"
            value={depth}
            onChange={(v) => set({ depth: v })}
            min={2}
            max={8}
            step={1}
            integer
            slider={false}
          />
          <NumberField
            label="branching"
            value={branching}
            onChange={(v) => set({ branching: v })}
            min={2}
            max={8}
            step={1}
            integer
            slider={false}
          />
          <NumberField
            label="step accuracy q"
            value={stepAccuracy}
            onChange={(v) => set({ stepAccuracy: Math.min(0.98, Math.max(0.3, v)) })}
            min={0.3}
            max={0.98}
            step={0.01}
          />
          <NumberField
            label="PRM separation"
            value={separation}
            onChange={(v) => set({ separation: Math.max(0, v) })}
            min={0}
            max={5}
            step={0.1}
          />
          <NumberField
            label="PRM blind spot"
            value={blindSpot}
            onChange={(v) => set({ blindSpot: Math.min(0.9, Math.max(0, v)) })}
            min={0}
            max={0.9}
            step={0.01}
          />
          <NumberField
            label="distinct wrong answers"
            value={wrongAnswers}
            onChange={(v) => set({ wrongAnswers: v })}
            min={1}
            max={10}
            step={1}
            integer
            slider={false}
          />
          <NumberField
            label="seed"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={0}
            max={999}
            step={1}
            integer
            slider={false}
          />
          <Select label="samples per step N" value={budget} options={BUDGETS} onChange={(v) => set({ budget: v })} />
        </>
      }
      readouts={[
        { label: 'status', value: status },
        { label: 'beam width N / branching', value: String(Math.max(1, Math.floor(budget / branching))) },
        { label: 'beam search', value: at(result?.beam) },
        { label: 'best-of-N', value: at(result?.bestOfN) },
        { label: 'majority vote', value: at(result?.vote) },
        { label: 'coverage', value: at(result?.coverage) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={1.15} build={buildAccuracy} />
        <ResponsiveChart className="min-w-0" aspect={1.15} build={buildTree} />
      </div>
    </FigureFrame>
  )
}
