/**
 * The site's grid tasks on omai-engine's worlds: a layout of text rows (top row first: `#` wall, `.` open, `S` start,
 * `G` goal, `T` trap) becomes an omai grid world (`aimaGridWorld`, its `transitionModel`), read back as the tabular
 * model the planners of `./planning` take, in the figures' cell indices s = y · width + x with y = 0 at the bottom row.
 *
 * A move goes ahead with probability 1 − slip and to either side with slip / 2 (omai's slip is the probability of each
 * side); walls and edges block. Entering the goal pays `goalReward` and ends the episode; entering a trap pays
 * `trapReward` and ends the episode (`hazard: 'end'`) or sends the agent back to the start (`hazard: 'start'`); every
 * other move pays `stepReward`. A terminal state may carry a value (`terminalValue`), which the planners discount on
 * arrival.
 */
import { aimaGridWorld, policyPath, transitionModel, type World } from 'omai-engine/worlds'
import type { GridModel } from './planning'

export type CellKind = 'open' | 'wall' | 'start' | 'goal' | 'trap'

export type GridTaskOptions = {
  /** Probability that a move goes sideways, split equally between the two perpendicular directions. */
  readonly slip: number
  readonly gamma: number
  readonly stepReward: number
  readonly goalReward: number
  readonly trapReward: number
  /** What entering a trap does: end the episode or return the agent to the start. */
  readonly hazard: 'end' | 'start'
  /** The value a terminal state holds (default 0), by cell index. */
  readonly terminalValue?: (s: number) => number
}

export type GridTask = {
  readonly model: GridModel
  readonly width: number
  readonly height: number
  /** The kind of each cell, by cell index. */
  readonly kinds: readonly CellKind[]
  /** The start cell. */
  readonly start: number
  /** The omai world, whose cells are numbered row by row from the top. */
  readonly world: World
  /** The omai cell of a figure cell, and back (the same map both ways). */
  readonly omaiCell: (s: number) => number
}

const KIND: Readonly<Record<string, CellKind>> = { '#': 'wall', S: 'start', G: 'goal', T: 'trap' }

/** The rows with an `S` on the first open cell (bottom row first, left to right). */
function withStart(rows: readonly string[]): string[] {
  const out = [...rows]
  for (let i = out.length - 1; i >= 0; i--) {
    const x = out[i].indexOf('.')
    if (x >= 0) {
      out[i] = out[i].slice(0, x) + 'S' + out[i].slice(x + 1)
      return out
    }
  }
  return out
}

/** A grid task from its rows (top row first). */
export function gridTask(rows: readonly string[], options: GridTaskOptions): GridTask {
  const height = rows.length
  const width = rows[0].length
  const omaiCell = (s: number) => (height - 1 - Math.floor(s / width)) * width + (s % width)
  const kinds: CellKind[] = Array.from({ length: width * height }, (_, s) => {
    const c = omaiCell(s)
    return KIND[rows[Math.floor(c / width)][c % width]] ?? 'open'
  })
  // omai's worlds need a start; a layout without one (a terminal dropped on it) gets one on its first open cell,
  // which only a trap that returns to the start would use.
  const map = rows.some((r) => r.includes('S')) ? rows : withStart(rows)
  const task = aimaGridWorld({
    map,
    slip: options.slip / 2,
    stepReward: options.stepReward,
    goalReward: options.goalReward,
    pitReward: options.trapReward,
    hazard: options.hazard,
  })
  const m = transitionModel(task.world, task.rules, task.options)
  const terminal = Uint8Array.from(kinds, (k) =>
    k === 'wall' || k === 'goal' || (k === 'trap' && options.hazard === 'end') ? 1 : 0,
  )
  const terminalValue = Float64Array.from(kinds, (_, s) => (terminal[s] ? (options.terminalValue?.(s) ?? 0) : 0))
  const outcomes: { p: number; next: number; reward: number }[][] = []
  for (let s = 0; s < kinds.length; s++)
    for (let a = 0; a < 4; a++) {
      if (terminal[s]) {
        outcomes.push([])
        continue
      }
      const merged = new Map<string, { p: number; next: number; reward: number }>()
      for (const o of m.outcomes(m.stateIndex({ cell: omaiCell(s), items: 0, heading: -1 }), a)) {
        if (!(o.probability > 0)) continue
        const next = omaiCell(m.state(o.state).cell)
        const k = `${next}:${o.reward}`
        const prev = merged.get(k)
        if (prev) prev.p += o.probability
        else merged.set(k, { p: o.probability, next, reward: o.reward })
      }
      outcomes.push([...merged.values()])
    }
  const start = Math.max(0, kinds.indexOf('start'))
  return {
    model: { states: kinds.length, actions: 4, outcomes, terminal, terminalValue, gamma: options.gamma },
    width,
    height,
    kinds,
    start,
    world: task.world,
    omaiCell,
  }
}

/**
 * The route a policy intends from the start (omai `policyPath` on the world: each cell's action and the cell it leads
 * to, stopping at the goal, at a blocked move or an action of −1, on entering a trap, or before a cell already on the
 * route), in the figure's cell indices.
 */
export function routeOf(task: GridTask, policy: ArrayLike<number>, from = task.start): number[] {
  const n = task.width * task.height
  const onWorld = Array.from({ length: n }, (_, c) => policy[task.omaiCell(c)] ?? -1)
  return policyPath(task.world, onWorld, task.omaiCell(from)).map(task.omaiCell)
}
