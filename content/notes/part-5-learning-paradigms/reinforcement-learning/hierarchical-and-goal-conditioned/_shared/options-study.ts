/**
 * Learning with options on the four-rooms domain of Sutton, Precup and Singh (1999), all on omai: `makeFourRooms`
 * (moves succeed with probability 2/3, the goal pays 1 and ends the episode, starts are uniform), `hallwayOptions`
 * (eight options, each driving from a room to one of its two hallways), `primitiveOptions`, `smdpQLearning`,
 * `intraOptionQLearning` and `trainAgent`. Three learners: Q-learning over the four primitive actions (SMDP
 * Q-learning over one-step options is exactly Q-learning), SMDP Q-learning over the hallway options and the primitives,
 * and intra-option Q-learning over the same set.
 */
import {
  hallwayOptions,
  intraOptionQLearning,
  type OptionAgentState,
  primitiveOptions,
  smdpQLearning,
} from 'omai-engine/agents'
import { makeFourRooms } from 'omai-engine/environments'
import { trainAgent } from 'omai-engine/rl'
import { FOUR_ROOMS } from 'omai-engine/worlds'
import { gridLayout } from './layout'

export const ROOMS = gridLayout(FOUR_ROOMS)
/** The default goal: the east hallway, as in the original experiments. */
export const DEFAULT_GOAL = ROOMS.cellAt(7, 9)
export const GAMMA = 0.9
export const EPSILON = 0.1

export type Method = 'flat' | 'smdp' | 'intra'
export const METHODS: readonly Method[] = ['flat', 'smdp', 'intra']

export type OptionsInput = {
  /** The goal, a free-cell index. */
  readonly goal: number
  readonly episodes: number
  readonly runs: number
  readonly alpha: number
  readonly seed: number
}

export type OptionsStudy = {
  /** Mean steps per training episode over the runs. */
  readonly steps: Record<Method, number[]>
  /** Primitive steps per option choice over all training (1 for the flat learner). */
  readonly stepsPerChoice: Record<Method, number>
}

const goalOf = (cell: number): [number, number] => {
  const [r, c] = ROOMS.cells[cell] ?? [7, 9]
  return [r, c]
}

/** The hallway options for a goal: per option, its move in each cell it may start from (-1 elsewhere) and its target. */
export function hallwayOptionMoves(goal: number): { name: string; moves: number[]; target: number }[] {
  const env = makeFourRooms({ goal: goalOf(goal) })
  return hallwayOptions(env).map((o) => {
    const match = /\((\d+), (\d+)\)/.exec(o.name)
    const target = match ? ROOMS.cellAt(Number(match[1]), Number(match[2])) : -1
    const moves = ROOMS.cells.map((_, s) => {
      if (!o.initiation(s)) return -1
      const p = o.policy(s)
      let best = 0
      for (let a = 1; a < p.length; a++) if ((p[a] ?? 0) > (p[best] ?? 0)) best = a
      return best
    })
    return { name: o.name, moves, target }
  })
}

/** Every learner, `runs` training runs each, on the same seeds. */
export function optionsStudy(input: OptionsInput, progress: (fraction: number) => void = () => {}): OptionsStudy {
  const env = makeFourRooms({ goal: goalOf(input.goal) })
  const primitives = primitiveOptions(4)
  const withHallways = [...hallwayOptions(env), ...primitives]
  const steps = {} as Record<Method, number[]>
  const stepsPerChoice = {} as Record<Method, number>
  METHODS.forEach((method, mi) => {
    const total = new Array<number>(input.episodes).fill(0)
    let ratio = 0
    for (let r = 0; r < input.runs; r++) {
      const options = method === 'flat' ? primitives : withHallways
      const settings = { options, alpha: input.alpha, gamma: GAMMA, epsilon: EPSILON }
      const agent = method === 'intra' ? intraOptionQLearning(env, settings) : smdpQLearning(env, settings)
      const result = trainAgent(env, agent, {
        episodes: input.episodes,
        seed: input.seed * 1000 + r,
        checkpoints: false,
      })
      result.lengths.forEach((len, e) => (total[e] = (total[e] ?? 0) + len))
      const state = result.agent as OptionAgentState
      ratio += state.steps / Math.max(1, state.decisions)
      progress((mi * input.runs + r + 1) / (METHODS.length * input.runs))
    }
    steps[method] = total.map((t) => t / input.runs)
    stepsPerChoice[method] = ratio / input.runs
  })
  return { steps, stepsPerChoice }
}
