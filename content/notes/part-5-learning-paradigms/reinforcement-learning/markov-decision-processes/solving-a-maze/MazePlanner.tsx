import { useCallback, useEffect, useMemo, useState } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import { extentOf, type Figure, niceRange, padRange, type Range, unionRange } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  Select,
  useParams,
  usePlayback,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { qFromV, valueIterationAlgorithm } from 'omai-engine/rl'
import { iterate } from 'omai-engine/trace'
import { gridAxes, gridLayers } from '../_shared/grid-chart'
import { routeOf } from '../_shared/grid-model'
import { greedyActions, omaiMdp, withTerminalValues } from '../_shared/planning'
import { MAZE_OPTIONS, MAZES, mazeTask, type MazeName } from './mazes'

const MAX_SWEEPS = 300

/** A y range that only grows while `key` stays the same, and starts again when it changes. */
function useHeldRange(fit: Range, key: string): Range {
  const [held, setHeld] = useState<{ key: string; range: Range }>({ key, range: fit })
  const base = held.key === key ? held.range : fit
  const next = unionRange([base, fit]) ?? fit
  if (held.key !== key || next[0] !== held.range[0] || next[1] !== held.range[1]) setHeld({ key, range: next })
  return next
}

/**
 * The same mazes solved by planning: value iteration on the known model (omai `valueIterationAlgorithm` on the maze's
 * omai grid world), one Bellman optimality sweep per position of the player.
 */
export function MazePlanner() {
  const tokens = useTokens()
  const { values, set } = useParams({ maze: 'routes' as MazeName, gamma: 0.95, slip: 0 })
  const { maze, gamma, slip } = values
  const task = useMemo(() => mazeTask(MAZES[maze], { gamma, slip }), [maze, gamma, slip])
  const start = task.start

  // Every sweep from V₀ = 0: values and the largest change. The greedy policy (no arrow where all actions tie) is read
  // off the shown sweep only, below, so a change of maze or setting runs the sweeps alone.
  const { mdp, sweeps } = useMemo(() => {
    const mdp = omaiMdp(task.model)
    const states = Array.from(
      iterate(valueIterationAlgorithm(mdp, { tol: 1e-9 }), { maxSteps: MAX_SWEEPS }),
      (x) => x.state,
    )
    const sweeps = states.map((s, k) => {
      const prev = k > 0 ? states[k - 1].V : null
      const residual = prev ? Math.max(...s.V.map((v, i) => Math.abs(v - prev[i]))) : Number.NaN
      return { raw: s.V, V: withTerminalValues(task.model, s.V), residual }
    })
    return { mdp, sweeps }
  }, [task])
  const total = sweeps.length - 1
  const vStar = sweeps[total].V[start]

  const playback = usePlayback(total + 1, { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [sweeps, pause, seek])
  const k = Math.min(playback.frame, total)
  const go = (v: number) => seek(Math.min(total, Math.max(0, Math.round(v))))
  const { raw, V, residual } = sweeps[k]
  const policy = useMemo(() => greedyActions(task.model, qFromV(mdp, Array.from(raw)), true), [task, mdp, raw])
  const route = useMemo(() => routeOf(task, policy), [task, policy])
  const range = useMemo((): [number, number] => {
    const final = sweeps[total].V
    const lo = Math.min(...final.filter((_, s) => !task.model.terminal[s]))
    return [Math.floor(lo), 10]
  }, [sweeps, total, task])

  const buildGrid = useCallback(
    (fig: Figure) =>
      cartesian(
        gridLayers(tokens, {
          width: task.width,
          height: task.height,
          kinds: task.kinds,
          values: V,
          range,
          label: 'V_k',
          policy,
          route,
        }),
        { figure: fig, ...gridAxes(task.width, task.height) },
      ),
    [task, V, range, policy, route, tokens],
  )

  const curve = useMemo(() => {
    const ks = sweeps.map((_, i) => i)
    return { x: ks, y: ks.map((i) => sweeps[i].V[start]) }
  }, [sweeps, start])
  const xMax = Math.max(10, total)
  const vRange = useHeldRange(
    niceRange(padRange(extentOf([...curve.y, vStar]) ?? [0, 1], 0.04)),
    `${maze}:${gamma}:${slip}`,
  )
  const buildCurve = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'V_k(start)', x: curve.x, y: curve.y, colour: tokens.tab0 },
            { name: 'v*(start)', x: [0, xMax], y: [vStar, vStar], colour: tokens.tab1, dash: 'dashed' },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'sweep k', limits: [0, xMax] },
          y: { label: 'value of the start', limits: vRange },
        },
      ),
    [curve, xMax, vStar, vRange, tokens],
  )

  const gridHeight = Math.round(Math.min(480, Math.max(260, (task.height / task.width) * 560 + 60)))
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Solving a maze by value iteration"
      caption={
        <>
          The model is known, so each position is one sweep of the Bellman optimality backup over every open cell, from
          V₀ = 0. Colour is V<sub>k</sub>, arrows the greedy policy (no arrow while a cell's actions tie), and the line
          of arrows is the route the greedy policy intends from the start. Rewards and slip are as in the figure above.
          Below: V<sub>k</sub>(start) against the sweep, with v*(start) dashed; drag its line or play to choose k.
        </>
      }
      playback={playback}
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap gap-3">
            <Select label="maze" value={maze} options={MAZE_OPTIONS} onChange={(v) => set({ maze: v })} />
            <NumberField
              label="discount γ"
              value={gamma}
              onChange={(v) => set({ gamma: v })}
              min={0.8}
              max={0.99}
              step={0.01}
            />
            <NumberField
              label="slip probability"
              value={slip}
              onChange={(v) => set({ slip: v })}
              min={0}
              max={0.3}
              step={0.01}
            />
          </div>
          <Player controller={playback} stamp={(f) => `sweep ${f}`} />
        </div>
      }
      readouts={[
        { label: 'sweeps to converge', value: String(total) },
        { label: 'largest change at k', value: k === 0 ? '–' : formatNumber(residual) },
        { label: 'V_k(start)', value: formatNumber(V[start]) },
        { label: 'v*(start)', value: formatNumber(vStar) },
      ]}
    >
      <div className="flex w-full flex-col gap-3">
        <div
          className="mx-auto w-full"
          style={{ maxWidth: Math.round((gridHeight * task.width) / task.height) + 80 }}
          role="img"
          aria-label="Maze with the value of each cell after k sweeps, the greedy policy and its route"
        >
          <ResponsiveChart aspect={(task.width + 1.6) / task.height} build={buildGrid} />
        </div>
        <ResponsiveChart
          aspect={720 / 220}
          narrowAspect={1.6}
          build={buildCurve}
          overlay={<DraggableLine axis="x" value={k} onChange={go} min={0} max={total} step={1} label={String(k)} />}
        />
      </div>
    </FigureFrame>
  )
}
