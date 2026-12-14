import { useCallback, useMemo } from 'react'
import palette from '@design/palette.json'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useJob, useParams, useTokens, Choice } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { useLastResult } from '../_shared/figure'
import { gridAxes, gridLayers } from '../_shared/grid-draw'
import {
  distanceTo,
  GAMMA,
  GOAL,
  HEIGHT,
  type Heuristic,
  MAX_STEPS,
  type Shaping,
  type ShapingInput,
  type ShapingStudy,
  START,
  WALL,
  WIDTH,
} from '../_shared/shaping-study'

const HEURISTICS: { value: Heuristic; label: string }[] = [
  { value: 'path', label: 'shortest-path distance' },
  { value: 'manhattan', label: 'Manhattan distance' },
]
const SHOWN: { value: Shaping; label: string }[] = [
  { value: 'none', label: 'no shaping' },
  { value: 'potential', label: 'potential-based' },
  { value: 'bonus', label: 'progress bonus' },
]
/** Looping beside G pays γw / (1 − γ²); entering G pays 1 + w. */
const LOOP_THRESHOLD = 1 / (GAMMA / (1 - GAMMA ** 2) - 1)
const MARKS = [
  { cell: START, text: 'S' },
  { cell: GOAL, text: 'G' },
]

/**
 * Q-learning on a walled grid with and without shaping (`../_shared/shaping-study`, in the stage worker): mean steps
 * to the goal per training episode for each shaping, and the greedy route learnt in the first run over the heuristic d.
 */
export function ShapingRace() {
  const t = useTokens()
  const { values, set } = useParams({
    weight: 0.5,
    heuristic: 'path' as Heuristic,
    episodes: 200,
    repeats: 10,
    seed: 1,
    shown: 'bonus' as Shaping,
  })
  const { weight, heuristic, episodes, repeats, seed, shown } = values
  const stages = useMemo(
    () => [
      contentStage<undefined, ShapingStudy>({
        name: 'training',
        module: 'imitation-and-reward-learning/_shared/shaping',
        fn: 'shapingStudy',
        input: (): ShapingInput => ({ weight, heuristic, episodes, repeats, seed }),
      }),
    ],
    [weight, heuristic, episodes, repeats, seed],
  )
  const job = useJob<ShapingStudy>({ stages, inputs: [stages] })
  const study = useLastResult(job.phase === 'done' ? job.result : undefined)
  const running = job.phase === 'running'
  const d = useMemo(() => distanceTo(heuristic), [heuristic])

  const buildCurves = useCallback(
    (fig: Figure) => {
      const axes = {
        figure: fig,
        x: { label: 'training episode', limits: [1, Math.max(2, episodes)] as [number, number] },
        y: { label: 'steps to the goal', limits: [0, MAX_STEPS] as [number, number] },
      }
      if (!study) return cartesian([], axes)
      const xs = study.none.mean.map((_, i) => i + 1)
      return cartesian(
        [
          lines([
            { name: 'no shaping', x: xs, y: study.none.mean, colour: t.tab0 },
            { name: 'potential-based shaping', x: xs, y: study.potential.mean, colour: t.tab2 },
            { name: 'progress bonus', x: xs, y: study.bonus.mean, colour: t.tab1 },
            { name: 'shortest route (14)', x: [1, xs.length], y: [14, 14], colour: t.muted, dash: 'dashed' },
          ]),
        ],
        axes,
      )
    },
    [study, episodes, t],
  )
  const buildGrid = useCallback(
    (fig: Figure) => {
      const run = study?.[shown].first
      return cartesian(
        gridLayers(t, {
          width: WIDTH,
          height: HEIGHT,
          values: d.map((v, s) => (WALL.includes(s) ? Number.NaN : v)),
          ramp: palette.sequential,
          label: '$d(s)$',
          blocked: WALL,
          marks: MARKS,
          ...(run ? { arrows: run.greedy, paths: [run.path], pathColour: t.tab1 } : {}),
        }),
        { figure: fig, ...gridAxes(WIDTH, HEIGHT) },
      )
    },
    [study, shown, d, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Potential-based shaping against a progress bonus"
      caption={`Q-learning (step size 0.5, $\\varepsilon$-greedy with $\\varepsilon = 0.1$, $\\gamma = ${GAMMA}$) must walk from S round the wall to G, which pays 1 and ends the episode; no other step pays anything. Potential-based shaping adds $\\gamma \\Phi(s') - \\Phi(s)$ with $\\Phi(s) = w \\gamma^{d(s) - 1}$, the optimal value when $d$ is the true distance and $w = 1$. The progress bonus adds $w$ whenever a move lowers $d$; a step back costs nothing, so a two-step loop beside the goal pays $w$ every other step, and for $w$ above ${formatNumber(LOOP_THRESHOLD)} the loop is worth more than the goal. Left: the mean number of steps per training episode over ${repeats} runs (episodes stop at ${MAX_STEPS}). Right: the heuristic $d$, and the greedy moves and route from S after the first run's training under the chosen shaping. The Manhattan distance ignores the wall, so its shaping first pulls the agent into the wall's bottom-left side; potential-based shaping still ends on the shortest route.`}
      controls={
        <>
          <NumberField
            label="shaping weight $w$"
            value={weight}
            onChange={(v) => set({ weight: v })}
            min={0}
            max={2}
            step={0.05}
            ladder={[0.1, 0.25, 0.5, 1]}
          />
          <Choice label="distance $d$" value={heuristic} options={HEURISTICS} onChange={(v) => set({ heuristic: v })} />
          <NumberField
            label="episodes"
            value={episodes}
            onChange={(v) => set({ episodes: v })}
            min={10}
            max={1000}
            step={10}
            integer
            ladder={[50, 200, 500]}
          />
          <NumberField
            label="runs"
            value={repeats}
            onChange={(v) => set({ repeats: v })}
            min={1}
            max={30}
            step={1}
            integer
            ladder={[1, 10, 30]}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={99} step={1} integer />
          <Choice label="route shows" value={shown} options={SHOWN} onChange={(v) => set({ shown: v })} />
          <span className="text-xs text-muted-foreground">
            {running ? `training: ${Math.round(job.progress * 100)}%` : ''}
          </span>
        </>
      }
      readouts={[
        {
          label: 'runs whose greedy route reaches G: none / potential / bonus',
          value: study
            ? [study.none, study.potential, study.bonus].map((r) => `${Math.round(r.reached * 100)}%`).join(' / ')
            : '–',
        },
        { label: 'the loop beside G beats entering G when $w >$', value: formatNumber(LOOP_THRESHOLD) },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-[3fr_2fr]" style={{ opacity: running ? 0.6 : 1 }}>
        <ResponsiveChart className="min-w-0" aspect={1.4} build={buildCurves} />
        <ResponsiveChart className="min-w-0" aspect={WIDTH / HEIGHT} build={buildGrid} />
      </div>
    </FigureFrame>
  )
}
