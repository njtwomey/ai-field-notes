import { useCallback, useEffect, useMemo } from 'react'
import { cartesian, heatmap, lines, points, type Curve } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  Select,
  usePlayback,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber, type Tokens } from 'omai-render/theme'
import { keyFromPath } from 'omai-engine/random'
import { linspace, toFlat } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'
import palette from '@design/palette.json'
import { pbtScore, populationBasedTrainingAlgorithm, type PbtState } from '../_shared/pbt'

const AXIS = toFlat(linspace(0, 1, 61))
const SCORE = AXIS.map((t1) => AXIS.map((t0) => pbtScore([t0, t1])))
const SURFACE = heatmap(SCORE, { x: AXIS, y: AXIS, ramp: palette.sequential, label: 'score Q', colourBar: false })

type Explore = 'perturb' | 'resample'
const EXPLORE: { value: Explore; label: string }[] = [
  { value: 'perturb', label: 'perturb' },
  { value: 'resample', label: 'resample from the prior' },
]
const slotColour = (t: Tokens, k: number): string =>
  [t.tab0, t.tab1, t.tab2, t.tab3, t.tab4, t.tab5, t.tab6, t.tab7][k] ?? t.fg

/**
 * Population-based training on the toy of Jaderberg et al. (2017), Figure 2, against the same members trained apart:
 * the members' paths over the score Q(θ) and their scores over the steps.
 */
export function PbtToy() {
  const t = useTokens()
  const { values, set } = useParams({ population: 2, explore: 'perturb' as Explore, ready: 4, steps: 60, seed: 1 })
  const { population, explore, ready, steps, seed } = values

  const runs = useMemo(() => {
    const go = (exploit: 'truncation' | 'none'): PbtState[] =>
      Array.from(
        iterate(
          populationBasedTrainingAlgorithm({
            population,
            exploit,
            explore: exploit === 'none' ? 'none' : explore,
            readyInterval: ready,
          }),
          { maxSteps: steps, key: keyFromPath(0, `pbt-toy/${seed}`) },
        ),
        (s) => s.state,
      )
    return { pbt: go('truncation'), apart: go('none') }
  }, [population, explore, ready, steps, seed])

  const count = runs.pbt.length
  const pb = usePlayback(count, { fps: 60 })
  const { pause, seek } = pb
  useEffect(() => {
    pause()
    seek(0)
  }, [runs, pause, seek])
  const at = Math.min(pb.frame, count - 1)
  const members = Array.from({ length: population }, (_, k) => k)
  const ts = Array.from({ length: at + 1 }, (_, k) => k)
  const few = population <= 3
  const events = runs.pbt[at].events
  const eventText =
    events.length === 0
      ? 'none'
      : events
          .filter((e) => e.kind === 'exploit')
          .map((e) => `${e.member} copies ${e.source}`)
          .join(', ') || 'explore only'

  const curves = useCallback(
    (
      xOf: (run: PbtState[], step: number, k: number) => number,
      yOf: (run: PbtState[], step: number, k: number) => number,
    ) => {
      const style = (k: number) => (few ? { colour: slotColour(t, k) } : { colour: t.muted, opacity: 0.7 })
      const apart: Curve[] = members.map((k) => ({
        name: 'trained apart',
        x: ts.map((s) => xOf(runs.apart, s, k)),
        y: ts.map((s) => yOf(runs.apart, s, k)),
        ...style(k),
        width: 1,
        dash: 'dashed',
      }))
      const pbt: Curve[] = members.map((k) => ({
        name: few ? `member ${k}` : 'member',
        x: ts.map((s) => xOf(runs.pbt, s, k)),
        y: ts.map((s) => yOf(runs.pbt, s, k)),
        ...style(k),
        width: 2,
      }))
      return [...apart, ...pbt]
    },
    [members, ts, runs, few, t],
  )

  const buildPaths = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          SURFACE,
          lines(
            curves(
              (run, s, k) => run[s].theta[k][0],
              (run, s, k) => run[s].theta[k][1],
            ),
          ),
          points([
            {
              name: 'now',
              x: members.map((k) => runs.pbt[at].theta[k][0]),
              y: members.map((k) => runs.pbt[at].theta[k][1]),
              colour: t.fg,
            },
          ]),
        ],
        { figure: fig, aspect: 'equal', x: { label: 'θ₀', limits: [0, 1] }, y: { label: 'θ₁', limits: [0, 1] } },
      ),
    [curves, members, runs, at, t],
  )
  const buildScores = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            ...curves(
              (_, s) => s,
              (run, s, k) => run[s].scores[k],
            ),
            { name: 'optimum', x: [0, steps], y: [1.2, 1.2], colour: t.muted, width: 1, opacity: 0.7, dash: 'dashed' },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'training step', limits: [0, steps] },
          y: { label: 'score Q', limits: [-0.5, 1.25] },
        },
      ),
    [curves, steps, t],
  )

  const h0 = runs.pbt[at].h[0]
  return (
    <FigureFrame
      width="fill"
      height="auto"
      playback={pb}
      title="Population-based training on a two-coordinate toy"
      caption="The toy of Jaderberg et al.: the score Q(θ) = 1.2 − θ₀² − θ₁² (colour) is maximised at the origin, but a member with hyperparameters h can only move the coordinates where h is non-zero. Two members start at (0.9, 0.9) with h = (1, 0) and h = (0, 1). Left: each member's path up to the current step under population-based training (solid) and trained apart, as in grid search (dashed). Right: each member's score over the steps. Every few steps the weaker member copies the stronger member's θ, keeps its own direction and perturbs it slightly, so the two take turns and reach the optimum; trained apart, each stalls at Q = 0.39. With four or more members, drawn from the prior, some member can move both coordinates and training apart succeeds too."
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap gap-3">
            <NumberField
              label="population P"
              value={population}
              onChange={(v) => set({ population: v })}
              min={2}
              max={10}
              integer
              slider={false}
              ladder={[2, 4, 10]}
            />
            <Select label="explore" value={explore} options={EXPLORE} onChange={(v) => set({ explore: v })} />
            <NumberField
              label="steps between exploits"
              value={ready}
              onChange={(v) => set({ ready: v })}
              min={1}
              max={20}
              integer
              slider={false}
              ladder={[2, 4, 8]}
            />
            <NumberField
              label="training steps"
              value={steps}
              onChange={(v) => set({ steps: v })}
              min={10}
              max={300}
              integer
              slider={false}
              ladder={[40, 60, 120]}
            />
            <NumberField
              label="seed"
              value={seed}
              onChange={(v) => set({ seed: v })}
              min={1}
              max={999}
              integer
              slider={false}
            />
          </div>
          <Player controller={pb} stamp={(f) => `step ${f}`} />
        </div>
      }
      readouts={[
        { label: 'step', value: String(at) },
        { label: 'best Q, population-based training', value: formatNumber(runs.pbt[at].best) },
        { label: 'best Q, trained apart', value: formatNumber(runs.apart[at].best) },
        { label: 'h of member 0', value: `(${formatNumber(h0[0])}, ${formatNumber(h0[1])})` },
        { label: 'exploits this step', value: eventText },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" square build={buildPaths} />
        <ResponsiveChart className="min-w-0" aspect={360 / 340} narrowAspect={1} build={buildScores} />
      </div>
    </FigureFrame>
  )
}
