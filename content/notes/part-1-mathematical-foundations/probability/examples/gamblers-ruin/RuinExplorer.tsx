import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import { extentOf, type Figure, niceRange, type Range, unionRange } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Generator, keyFromPath } from 'omai-engine/random'
import { gamblersRuin } from 'omai-engine/stochastic'
import { item } from 'omai-engine/tensor'

/** P(reach N before 0 | start at i), winning each unit bet with probability p. */
const winProbability = (i: number, N: number, p: number): number => gamblersRuin(i, N, p).winProbability

/** Expected number of bets until the gambler reaches 0 or N. */
const expectedDuration = (i: number, N: number, p: number): number => gamblersRuin(i, N, p).expectedDuration

const MAX_STEPS = 200_000
/** Points drawn per path; longer paths are sampled evenly for drawing only. */
const DRAWN_POINTS = 400

/** One path of the fortune from i until it hits 0 or N, as (bet, fortune) pairs decimated for drawing. */
function fortunePath(i: number, N: number, p: number, seed: number) {
  const draws = new Generator(keyFromPath(0, seed))
  const uniform = () => item(draws.uniform([]))
  let x = i
  const ys = [x]
  while (x > 0 && x < N && ys.length <= MAX_STEPS) {
    x += uniform() < p ? 1 : -1
    ys.push(x)
  }
  const stride = Math.ceil(ys.length / DRAWN_POINTS)
  const xs: number[] = []
  const vs: number[] = []
  for (let t = 0; t < ys.length; t += stride) {
    xs.push(t)
    vs.push(ys[t])
  }
  // Always keep the absorbing step, so each drawn path ends on 0 or N.
  if ((ys.length - 1) % stride !== 0) {
    xs.push(ys.length - 1)
    vs.push(ys[ys.length - 1])
  }
  return { xs, ys: vs }
}

/** An axis range that grows to cover each new fit of the data and never shrinks, so the axis holds still. */
function useHeldRange(fit: Range): Range {
  const [held, setHeld] = useState<Range>(fit)
  const next = unionRange([held, fit]) ?? fit
  if (next[0] !== held[0] || next[1] !== held[1]) setHeld(next)
  return next
}

/** Sample paths of the gambler's fortune, and the exact win probability against the starting fortune. */
export function RuinExplorer() {
  const tk = useTokens()
  const { values: state, set } = useParams({ p: 0.5, start: 10, target: 20, shown: 6, runs: 1000, seed: 1 })
  const i = Math.min(state.start, state.target - 1)

  // The win rate and mean duration come from all the simulated runs; the drawn paths are separate draws, so changing
  // how many are drawn never reruns the simulation.
  const sim = useMemo(() => {
    const draws = new Generator(keyFromPath(0, state.seed))
    const uniform = () => item(draws.uniform([]))
    let wins = 0
    let totalSteps = 0
    for (let r = 0; r < state.runs; r++) {
      let x = i
      let steps = 0
      while (x > 0 && x < state.target && steps < MAX_STEPS) {
        x += uniform() < state.p ? 1 : -1
        steps++
      }
      if (x >= state.target) wins++
      totalSteps += steps
    }
    return { win: wins / state.runs, duration: totalSteps / state.runs }
  }, [state.p, state.target, state.runs, state.seed, i])

  const paths = useMemo(() => {
    // Path k has its own stream, so adding paths leaves the existing ones unchanged.
    return Array.from({ length: state.shown }, (_, k) => fortunePath(i, state.target, state.p, state.seed * 1000 + k))
  }, [state.p, state.target, state.seed, i, state.shown])

  const curve = useMemo(() => {
    const xs = Array.from({ length: state.target + 1 }, (_, k) => k)
    return { x: xs, y: xs.map((k) => winProbability(k, state.target, state.p)) }
  }, [state.target, state.p])

  const lastBet = Math.max(1, ...paths.map((path) => path.xs[path.xs.length - 1] ?? 0))
  const betRange = useHeldRange(niceRange(extentOf([0, lastBet]) ?? [0, 1]))

  const buildPaths = useCallback(
    (fig: Figure) => {
      const many = paths.length > 1
      return cartesian(
        [
          lines(
            paths.map((path) => ({
              name: many ? 'sample paths' : 'sample path',
              x: path.xs,
              y: path.ys,
              colour: tk.tab0,
              ...(many ? { width: 1, opacity: 0.5 } : {}),
            })),
          ),
        ],
        { figure: fig, x: { label: 'bet', limits: betRange }, y: { label: 'fortune', limits: [0, state.target] } },
      )
    },
    [paths, betRange, state.target, tk],
  )

  const buildCurve = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'exact P(win)', ...curve, colour: tk.tab0 },
            { name: 'fair game', x: [0, state.target], y: [0, 1], dash: 'dashed', colour: tk.tab1 },
          ]),
          points([{ name: 'simulated', x: [i], y: [sim.win], colour: tk.fg }]),
        ],
        {
          figure: fig,
          x: { label: 'starting fortune i', limits: [0, state.target] },
          y: { label: 'P(reach N before 0)', limits: [0, 1] },
        },
      ),
    [curve, state.target, i, sim.win, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Ruin or riches"
      caption="Left: sample paths of the gambler's fortune, one bet per step, until it reaches 0 or the target, drawn as light lines; the paths slider sets how many are drawn, not how many are simulated. Right: the exact probability of reaching the target against the starting fortune, with the share of simulated runs that did. Drag the line labelled start to change the starting fortune. A small edge against the gambler, such as p = 18/38 ≈ 0.474 in American roulette, makes a large target almost unreachable."
      controls={
        <>
          <NumberField
            label="P(win a bet) p"
            value={state.p}
            onChange={(p) => set({ p })}
            min={0.4}
            max={0.6}
            step={0.002}
          />
          <NumberField
            label="starting fortune i"
            value={state.start}
            onChange={(start) => set({ start })}
            min={1}
            max={99}
            integer
          />
          <NumberField
            label="target N"
            value={state.target}
            onChange={(target) => set({ target })}
            min={2}
            max={100}
            integer
          />
          <NumberField
            label="paths"
            value={state.shown}
            onChange={(shown) => set({ shown })}
            min={1}
            max={30}
            integer
          />
          <NumberField
            label="simulated runs"
            value={state.runs}
            onChange={(runs) => set({ runs })}
            min={100}
            max={5000}
            step={100}
            integer
          />
          <NumberField label="seed" value={state.seed} onChange={(seed) => set({ seed })} min={0} max={30} integer />
        </>
      }
      readouts={[
        { label: 'P(win), exact', value: formatNumber(winProbability(i, state.target, state.p)) },
        { label: 'P(win), simulated', value: formatNumber(sim.win) },
        { label: 'expected bets, exact', value: formatNumber(expectedDuration(i, state.target, state.p)) },
        { label: 'mean bets, simulated', value: formatNumber(sim.duration) },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart aspect={1.2} build={buildPaths} />
        <ResponsiveChart
          aspect={1.2}
          build={buildCurve}
          overlay={
            <DraggableLine
              axis="x"
              value={i}
              onChange={(x) => set({ start: Math.min(Math.max(Math.round(x), 1), state.target - 1) })}
              min={1}
              max={state.target - 1}
              step={1}
              label="start"
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
