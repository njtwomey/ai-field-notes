import { useCallback, useMemo, useState } from 'react'
import palette from '@design/palette.json'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useColourMode,
  useJob,
  useParams,
  useTokens,
  Choice,
} from 'omai-render/react'
import { formatNumber, type Tokens } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { useLastResult } from '../_shared/figure'
import { gridAxes, gridLayers } from '../_shared/grid-draw'
import { linearReward } from '../_shared/gridworld'
import { GRID, MUD } from '../_shared/irl-study'
import {
  COIN,
  FEATURES,
  GOAL,
  type PreferenceInput,
  type PreferenceStudy,
  SEGMENT,
  type Strategy,
} from '../_shared/preference-study'

const W = GRID.width
const H = GRID.height
const STRATEGIES: { value: Strategy; label: string }[] = [
  { value: 'random', label: 'random pairs' },
  { value: 'informative', label: 'informative pairs' },
]
const MARKS = [
  { cell: GRID.start, text: 'S' },
  { cell: GOAL, text: 'G' },
  { cell: COIN, text: 'C' },
]

/** A grid chart of a reward per cell on a symmetric diverging scale. */
function mapBuilder(t: Tokens, ramp: string[], top: number, values: readonly number[] | undefined, label: string) {
  return (fig: Figure) =>
    cartesian(
      gridLayers(t, {
        width: W,
        height: H,
        ...(values ? { values, range: [-top, top] as [number, number], ramp, label } : {}),
        outlined: MUD,
        marks: MARKS,
      }),
      { figure: fig, ...gridAxes(W, H) },
    )
}

/**
 * Reward learning from simulated pairwise preferences on the 5 x 5 grid (`../_shared/preference-study`, run in the
 * stage worker): the regret of the policy that is optimal for the learnt reward, by number of comparisons, for random
 * and for informative queries, and the learnt reward after k comparisons beside the hidden one.
 */
export function PreferenceQueries() {
  const t = useTokens()
  const mode = useColourMode()
  const ramp = useMemo(
    () => [...palette.diverging.negative, palette.diverging.midpoint[mode], ...palette.diverging.positive],
    [mode],
  )
  const { values, set } = useParams({
    goal: 2,
    mud: -2,
    coin: 1,
    queries: 40,
    repeats: 6,
    seed: 1,
    shown: 'informative' as Strategy,
  })
  const { goal, mud, coin, queries, repeats, seed, shown } = values
  const stages = useMemo(
    () => [
      contentStage<undefined, PreferenceStudy>({
        name: 'asking for comparisons',
        module: 'imitation-and-reward-learning/_shared/preference',
        fn: 'preferenceStudy',
        input: (): PreferenceInput => ({ theta: [goal, mud, coin], queries, repeats, seed }),
      }),
    ],
    [goal, mud, coin, queries, repeats, seed],
  )
  const job = useJob<PreferenceStudy>({ stages, inputs: [stages] })
  const study = useLastResult(job.phase === 'done' ? job.result : undefined)
  const running = job.phase === 'running'
  const n = study?.random[0]?.regret.length ?? queries
  const [picked, setPicked] = useState(10)
  const k = Math.min(Math.max(1, picked), n)

  const trueReward = useMemo(() => linearReward(FEATURES, [goal, mud, coin]), [goal, mud, coin])
  const learnt = study ? study[shown][0]?.theta[k - 1] : undefined
  const learntReward = useMemo(() => (learnt ? linearReward(FEATURES, learnt) : undefined), [learnt])
  const top = Math.max(0.5, ...trueReward.map(Math.abs), ...(learntReward ?? []).map(Math.abs))

  const buildRegret = useCallback(
    (fig: Figure) => {
      if (!study) return cartesian([], { figure: fig, x: { label: 'comparisons' }, y: { label: 'regret' } })
      const xs = Array.from({ length: n }, (_, i) => i + 1)
      const mean = (runs: PreferenceStudy['random']) =>
        xs.map((_, q) => runs.reduce((a, r) => a + r.regret[q], 0) / runs.length)
      const thin = (runs: PreferenceStudy['random'], colour: string) =>
        runs.map((r) => ({ x: xs, y: r.regret, colour, width: 1, opacity: 0.25 }))
      return cartesian(
        [
          lines([...thin(study.random, t.tab1), ...thin(study.informative, t.tab2)]),
          lines([
            { name: 'random pairs (mean)', x: xs, y: mean(study.random), colour: t.tab1, width: 2.5 },
            { name: 'informative pairs (mean)', x: xs, y: mean(study.informative), colour: t.tab2, width: 2.5 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'comparisons answered', limits: [1, Math.max(2, n)] },
          y: { label: 'regret of the learnt reward', limits: [0, Math.max(1, Math.ceil(study.best))] },
        },
      )
    },
    [study, n, t],
  )
  const buildTrue = useMemo(() => mapBuilder(t, ramp, top, trueReward, 'hidden $r$'), [trueReward, top, ramp, t])
  const buildLearnt = useMemo(() => mapBuilder(t, ramp, top, learntReward, 'learnt $r$'), [learntReward, top, ramp, t])

  const meanAt = (runs: PreferenceStudy['random'] | undefined) =>
    runs ? runs.reduce((a, r) => a + r.regret[k - 1], 0) / runs.length : undefined
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Learning a reward from pairwise preferences"
      caption={`A hidden reward on the 5 × 5 grid gives each cell $\\theta_{\\mathrm{goal}}$, $\\theta_{\\mathrm{mud}}$ or $\\theta_{\\mathrm{coin}}$ (G, outlined mud, C) and 0 elsewhere. Each query shows two random-walk segments of ${SEGMENT} cells. A simulated rater prefers the first with probability $\\sigma(\\theta \\cdot (\\Phi_1 - \\Phi_2))$, the Bradley–Terry model on the segments' summed features $\\Phi$. After each answer a logistic regression on the feature differences re-estimates $\\theta$. Random queries pick pairs at random; informative queries pick, among 60 candidate pairs, the one whose answer adds most to the model's Fisher information. Left: the regret of the policy that is optimal for the learnt reward (the true return it loses against the optimal policy), one thin line per repeat and their mean. Right: the hidden reward and the reward learnt after $k$ comparisons in the first repeat. Drag the vertical line to choose $k$.`}
      controls={
        <>
          <NumberField
            label="$\theta_{\mathrm{goal}}$"
            value={goal}
            onChange={(v) => set({ goal: v })}
            min={-3}
            max={3}
            step={0.5}
          />
          <NumberField
            label="$\theta_{\mathrm{mud}}$"
            value={mud}
            onChange={(v) => set({ mud: v })}
            min={-3}
            max={3}
            step={0.5}
          />
          <NumberField
            label="$\theta_{\mathrm{coin}}$"
            value={coin}
            onChange={(v) => set({ coin: v })}
            min={-3}
            max={3}
            step={0.5}
          />
          <NumberField
            label="comparisons"
            value={queries}
            onChange={(v) => set({ queries: v })}
            min={5}
            max={150}
            step={5}
            integer
            ladder={[20, 40, 100]}
          />
          <NumberField
            label="repeats"
            value={repeats}
            onChange={(v) => set({ repeats: v })}
            min={1}
            max={20}
            step={1}
            integer
            ladder={[3, 6, 12]}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={99} step={1} integer />
          <Choice label="map shows" value={shown} options={STRATEGIES} onChange={(v) => set({ shown: v })} />
          <span className="text-xs text-muted-foreground">
            {running ? `asking: ${Math.round(job.progress * 100)}%` : ''}
          </span>
        </>
      }
      readouts={[
        { label: 'comparisons $k$', value: String(k) },
        { label: 'mean regret at $k$, random', value: formatNumber(meanAt(study?.random) ?? Number.NaN) },
        { label: 'mean regret at $k$, informative', value: formatNumber(meanAt(study?.informative) ?? Number.NaN) },
        {
          label: 'learnt $\\theta$ (goal, mud, coin)',
          value: learnt ? learnt.map((v) => formatNumber(v)).join(', ') : '–',
        },
        { label: 'optimal return', value: study ? formatNumber(study.best) : '–' },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-[2fr_1fr_1fr]" style={{ opacity: running ? 0.6 : 1 }}>
        <ResponsiveChart
          className="min-w-0"
          aspect={1.3}
          build={buildRegret}
          overlay={
            <DraggableLine
              colour={t.tab0}
              axis="x"
              value={k}
              onChange={(x) => setPicked(Math.round(x))}
              min={1}
              max={Math.max(2, n)}
              step={1}
              label="$k$"
            />
          }
        />
        <ResponsiveChart className="min-w-0" square build={buildTrue} />
        <ResponsiveChart className="min-w-0" square build={buildLearnt} />
      </div>
    </FigureFrame>
  )
}
