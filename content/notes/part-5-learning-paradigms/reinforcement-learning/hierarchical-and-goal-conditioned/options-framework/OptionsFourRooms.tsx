import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useJob,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { blockMeans, useLastResult } from '../_shared/figure'
import { cellNear, gridAxes, gridLayers, onFreeCell } from '../_shared/grid-draw'
import {
  DEFAULT_GOAL,
  EPSILON,
  GAMMA,
  hallwayOptionMoves,
  type OptionsInput,
  type OptionsStudy,
  ROOMS,
} from '../_shared/options-study'

const BLOCK = 5

/**
 * Q-learning over primitive actions against SMDP and intra-option Q-learning with the eight hallway options of the
 * four-rooms domain (`../_shared/options-study`, in the stage worker), and the policy of one hallway option. The goal
 * is draggable.
 */
export function OptionsFourRooms() {
  const t = useTokens()
  const { values, set } = useParams({ episodes: 100, runs: 5, alpha: 0.125, seed: 1, shown: 3 })
  const { episodes, runs, alpha, seed, shown } = values
  const [goal, setGoal] = useState(DEFAULT_GOAL)

  const stages = useMemo(
    () => [
      contentStage<undefined, OptionsStudy>({
        name: 'training',
        module: 'hierarchical-and-goal-conditioned/_shared/options',
        fn: 'optionsStudy',
        input: (): OptionsInput => ({ goal, episodes, runs, alpha, seed }),
      }),
    ],
    [goal, episodes, runs, alpha, seed],
  )
  const job = useJob<OptionsStudy>({ stages, inputs: [stages] })
  const study = useLastResult(job.phase === 'done' ? job.result : undefined)
  const running = job.phase === 'running'
  const options = useMemo(() => hallwayOptionMoves(goal), [goal])
  const choices = useMemo(() => options.map((o, i) => ({ value: i, label: o.name })), [options])
  const option = options[Math.min(shown, options.length - 1)]

  const buildCurves = useCallback(
    (fig: Figure) => {
      const axes = {
        figure: fig,
        x: { label: 'training episode', limits: [1, Math.max(2, episodes)] as [number, number] },
        y: { label: 'steps per episode', scale: 'log' as const, limits: [10, 1000] as [number, number] },
      }
      if (!study) return cartesian([], axes)
      const curve = (v: readonly number[]) => {
        const y = blockMeans(v, BLOCK)
        return { x: y.map((_, i) => i * BLOCK + (BLOCK + 1) / 2), y }
      }
      return cartesian(
        [
          lines([
            { name: 'primitive actions (Q-learning)', ...curve(study.steps.flat), colour: t.tab0 },
            { name: 'hallway options, SMDP Q-learning', ...curve(study.steps.smdp), colour: t.tab1 },
            { name: 'hallway options, intra-option Q-learning', ...curve(study.steps.intra), colour: t.tab2 },
          ]),
        ],
        axes,
      )
    },
    [study, episodes, t],
  )

  const buildMap = useCallback(
    (fig: Figure) =>
      cartesian(
        gridLayers(t, ROOMS, {
          ...(option ? { arrows: option.moves, arrowColour: t.tab1 } : {}),
          ...(option && option.target >= 0
            ? { diamonds: { name: 'the option ends here', cells: [option.target] } }
            : {}),
          marks: [{ cell: goal, text: 'G' }],
        }),
        { figure: fig, ...gridAxes(ROOMS) },
      ),
    [option, goal, t],
  )

  const last = (v: readonly number[] | undefined) =>
    v && v.length > 0 ? formatNumber(v.slice(-10).reduce((a, b) => a + b, 0) / Math.min(10, v.length)) : '–'

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Hallway options in the four-rooms domain"
      caption={`Four rooms joined by four hallways; each move succeeds with probability 2/3 and otherwise goes one of the other three ways; every episode starts in a random cell, and reaching G pays 1 and ends it ($\\gamma = ${GAMMA}$, $\\varepsilon$-greedy with $\\varepsilon = ${EPSILON}$). Left: steps per training episode, averaged over ${runs} runs and over blocks of ${BLOCK} episodes, on a log scale. Blue learns over the four moves; orange and green learn over the four moves plus eight hallway options, by SMDP Q-learning (one update when an option ends) and by intra-option Q-learning (every option whose policy agrees with the move learns from every step). Right: one hallway option's policy (arrows) over the cells where it may start, and the hallway where it terminates (diamond). Drag G (the amber handle). With G on a hallway the options reach it in a few choices; with G inside a room the options carry the agent past it, and SMDP Q-learning must learn to stop using them there.`}
      controls={
        <>
          <NumberField
            label="episodes"
            value={episodes}
            onChange={(v) => set({ episodes: v })}
            min={20}
            max={400}
            step={10}
            integer
            ladder={[50, 100, 200]}
          />
          <NumberField
            label="step size $\alpha$"
            value={alpha}
            onChange={(v) => set({ alpha: v })}
            min={0.01}
            max={1}
            step={0.005}
            ladder={[0.05, 0.125, 0.25, 0.5]}
          />
          <NumberField
            label="runs"
            value={runs}
            onChange={(v) => set({ runs: v })}
            min={1}
            max={20}
            step={1}
            integer
            ladder={[1, 5, 10]}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={99} step={1} integer />
          <Select label="option shown" value={shown} options={choices} onChange={(v) => set({ shown: v })} />
          <span className="text-xs text-muted-foreground">
            {running ? `training: ${Math.round(job.progress * 100)}%` : ''}
          </span>
        </>
      }
      readouts={[
        {
          label: 'steps in the last 10 episodes: primitives / SMDP / intra-option',
          value: study ? [study.steps.flat, study.steps.smdp, study.steps.intra].map(last).join(' / ') : '–',
        },
        {
          label: 'steps per choice: SMDP / intra-option',
          value: study
            ? [study.stepsPerChoice.smdp, study.stepsPerChoice.intra].map((x) => formatNumber(x)).join(' / ')
            : '–',
        },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-[3fr_2fr]" style={{ opacity: running ? 0.6 : 1 }}>
        <ResponsiveChart className="min-w-0" aspect={1.4} build={buildCurves} />
        <div className="min-w-0" role="img" aria-label="Four rooms with one hallway option and the goal">
          <ResponsiveChart
            square
            build={buildMap}
            overlay={
              <DraggablePoints
                points={[ROOMS.xy(goal)]}
                labels={['goal']}
                colour={() => t.tab3}
                constrain={onFreeCell(ROOMS, goal)}
                onChange={(pts) => {
                  const p = pts[0]
                  if (!p) return
                  const cell = cellNear(ROOMS, p)
                  if (cell >= 0 && cell !== goal) setGoal(cell)
                }}
              />
            }
          />
        </div>
      </div>
    </FigureFrame>
  )
}
