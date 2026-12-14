import { useCallback, useMemo } from 'react'
import { cartesian, lines, referenceLines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { passAtKExact } from 'omai-engine/metrics'
import { bestOfNCurve, majorityVoteAccuracy } from 'omai-engine/stats'
import { item, toFlat, type Value } from 'omai-engine/tensor'
import { scoreDensities, scoreGrid, type ScoreModel } from '../_shared/test-time-curves'

const N_MAX = 1024
const VOTE_MAX = 256
/** About four sample counts per doubling, from 1 to N_MAX. */
const NS = [...new Set(Array.from({ length: 41 }, (_, i) => Math.round(2 ** (i / 4))))]
const VOTE_NS = NS.filter((n) => n <= VOTE_MAX)
const numbers = (v: Value): number[] => Array.from(toFlat(v), Number)

/** Best-of-N accuracy and the mean score of the pick for each N, as arrays. */
function bestOf(model: ScoreModel, ns: readonly number[]) {
  const curve = bestOfNCurve(model, [...ns])
  return { accuracy: numbers(curve.accuracy), score: numbers(curve.score) }
}

/**
 * Best-of-N under a reward model whose scores on wrong answers have a heavier upper tail than on correct ones, beside
 * the majority vote. Left: accuracy against N. Right: the score densities and the mean score of the pick at N.
 */
export function BestOfNVersusVoting() {
  const t = useTokens()
  const { values, set } = useParams({ p: 0.3, separation: 2, spread: 1.5, m: 4, n: 16 })
  const { p, separation, spread } = values
  const m = Math.max(1, Math.round(values.m))
  const n = Math.max(1, Math.min(N_MAX, Math.round(values.n)))
  const model: ScoreModel = useMemo(() => ({ p, separation, wrongSpread: spread }), [p, separation, spread])

  const best = useMemo(() => bestOf(model, NS), [model])
  const vote = useMemo(() => VOTE_NS.map((k) => majorityVoteAccuracy(k, p, m)), [p, m])
  const cover = useMemo(() => NS.map((k) => item(passAtKExact(p, k))), [p])
  const atN = useMemo(() => bestOf(model, [n]), [model, n])
  const voteAtN = useMemo(() => (n <= VOTE_MAX ? majorityVoteAccuracy(n, p, m) : NaN), [n, p, m])
  const peak = useMemo(() => {
    let k = 0
    best.accuracy.forEach((a, i) => {
      if (a > (best.accuracy[k] ?? 0)) k = i
    })
    return { n: NS[k] ?? 1, accuracy: best.accuracy[k] ?? 0 }
  }, [best])
  const densities = useMemo(() => {
    const xs = scoreGrid(model, 401)
    return { xs, ...scoreDensities(model, xs) }
  }, [model])

  const buildAccuracy = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          // Short names, so the legend fits two rows above the plot instead of running into it.
          lines([
            { name: 'best-of-N', x: NS, y: best.accuracy, colour: t.tab0, width: 2 },
            { name: 'majority vote', x: VOTE_NS, y: vote, colour: t.tab1, width: 2 },
            { name: 'perfect picker', x: NS, y: cover, colour: t.muted, width: 1.5, dash: 'dotted' },
            { name: 'one sample', x: [1, N_MAX], y: [p, p], colour: t.muted, width: 1.5, dash: 'dashed' },
          ]),
        ],
        {
          figure: fig,
          title: 'accuracy against samples',
          x: { label: 'samples N (log scale)', scale: 'log', limits: [1, N_MAX] },
          y: { label: 'P(returned answer is correct)', limits: [0, 1.02] },
        },
      ),
    [best, vote, cover, p, t],
  )

  const pick = atN.score[0] ?? 0
  const buildScores = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'correct answers', x: densities.xs, y: densities.correct, colour: t.tab2, width: 2, area: 0.15 },
            { name: 'wrong answers', x: densities.xs, y: densities.wrong, colour: t.tab3, width: 2, area: 0.15 },
          ]),
          referenceLines({ x: [{ value: pick, label: `pick at $N$ = ${n}` }] }, { colour: t.fg, dash: 'dashed' }),
        ],
        {
          figure: fig,
          title: 'reward-model scores, weighted by share',
          x: { label: 'reward-model score', limits: [Math.min(-4, -3 * spread), separation + 3 * spread] },
          y: { label: 'density', limits: { kind: 'auto', includeZero: true } },
        },
      ),
    [densities, pick, n, spread, separation, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Best-of-N against majority voting"
      caption="One problem. Each sample is correct with probability $p$. The reward model scores a correct answer $\mathcal{N}(d, 1)$ and a wrong one $\mathcal{N}(0, s^2)$; with $s$ above 1 the highest scores are eventually wrong answers, which the model rates too well. Best-of-N returns the top-scored sample: its accuracy rises while correct answers dominate the upper tail of scores and falls once wrong answers do, while the score of the pick (right panel, dashed) keeps rising. The vote ignores the scores; with $m$ wrong answers it tends to 1 whenever $p$ exceeds $(1 - p)/m$. Drag the vertical line on the left to choose $N$."
      controls={
        <>
          <NumberField
            label="one-sample accuracy $p$"
            value={p}
            onChange={(v) => set({ p: Math.min(0.95, Math.max(0.02, v)) })}
            min={0.02}
            max={0.95}
            step={0.01}
          />
          <NumberField
            label="score separation $d$"
            value={separation}
            onChange={(v) => set({ separation: Math.max(0, v) })}
            min={0}
            max={5}
            step={0.1}
          />
          <NumberField
            label="wrong-answer score spread $s$"
            value={spread}
            onChange={(v) => set({ spread: Math.min(3, Math.max(0.5, v)) })}
            min={0.5}
            max={3}
            step={0.05}
          />
          <NumberField
            label="distinct wrong answers $m$"
            value={m}
            onChange={(v) => set({ m: v })}
            min={1}
            max={10}
            step={1}
            integer
          />
          <NumberField
            label="samples $N$"
            value={n}
            onChange={(v) => set({ n: v })}
            min={1}
            max={N_MAX}
            step={1}
            integer
            ladder={[1, 8, 64, 1024]}
          />
        </>
      }
      readouts={[
        { label: `best-of-${n} accuracy`, value: formatNumber(atN.accuracy[0] ?? 0) },
        { label: 'majority vote', value: Number.isNaN(voteAtN) ? `N above ${VOTE_MAX}` : formatNumber(voteAtN) },
        { label: 'best-of-N peak', value: `${formatNumber(peak.accuracy)} at N = ${peak.n}` },
        { label: 'mean score of the pick', value: formatNumber(pick) },
        { label: 'KL bound $\\log N - (N - 1)/N$', value: `${formatNumber(Math.log(n) - (n - 1) / n)} nats` },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          aspect={1.15}
          build={buildAccuracy}
          overlay={
            <DraggableLine
              colour={t.tab4}
              axis="x"
              value={n}
              onChange={(v) => set({ n: v })}
              min={1}
              max={N_MAX}
              step={1}
              label="$N$"
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={1.15} build={buildScores} />
      </div>
    </FigureFrame>
  )
}
