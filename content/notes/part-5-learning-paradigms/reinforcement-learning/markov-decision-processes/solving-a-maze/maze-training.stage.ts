/**
 * The maze explorer's training run, in the site worker: Q-learning or SARSA (omai `qLearning`, `sarsa`) on the maze as
 * an omai grid world (`makeGridWorld`: each move −1, the goal +10 and the end of the episode, a trap −20 and back to
 * the start; a move slips to either side with probability slip / 2), stepped by omai's `trainingAlgorithm`. After each
 * episode it keeps the action values and the cells the episode visited, in the figure's cell indices (s = y · width + x,
 * y = 0 at the bottom row).
 */
import { qLearning, sarsa, type TabularState } from 'omai-engine/agents'
import { makeGridWorld } from 'omai-engine/environments'
import { type Agent, timeLimit, trainingAlgorithm } from 'omai-engine/rl'
import { iterate } from 'omai-engine/trace'

export type MazeMethod = 'q-learning' | 'sarsa'

export type MazeTrainingInput = {
  readonly rows: readonly string[]
  readonly slip: number
  readonly gamma: number
  readonly method: MazeMethod
  readonly alpha: number
  readonly epsilon: number
  /** Decay ε as ε / (1 + e/10) over finished episodes e. */
  readonly decay: boolean
  readonly episodes: number
  readonly seed: number
  /** The longest episode in steps. */
  readonly maxSteps: number
}

export type MazeTraining = {
  /** The return and length of each episode. */
  readonly returns: number[]
  readonly lengths: number[]
  /** The exploration rate of each episode. */
  readonly epsilons: number[]
  /** The action values after each episode, Q[s · 4 + a] (actions up, right, down, left). */
  readonly q: number[][]
  /** The cells each episode visited, from its start. */
  readonly paths: number[][]
}

/** Train an agent on the maze and keep what the figure draws after each episode. */
export function trainMaze(input: MazeTrainingInput, progress: (fraction: number) => void): MazeTraining {
  const { rows, episodes } = input
  const width = rows[0].length
  const height = rows.length
  // omai numbers cells row by row from the top; the figure from the bottom row. The map is its own inverse.
  const cellOf = (c: number) => (height - 1 - Math.floor(c / width)) * width + (c % width)
  const goal = rows.join('').indexOf('G')
  const env = timeLimit(
    makeGridWorld({
      map: rows,
      slip: input.slip / 2,
      stepReward: -1,
      goalReward: 10,
      pitReward: -20,
      hazard: 'start',
    }),
    input.maxSteps,
  )
  const epsilonOf = (e: number) => (input.decay ? input.epsilon / (1 + e / 10) : input.epsilon)
  const options = {
    alpha: input.alpha,
    gamma: input.gamma,
    epsilon: input.decay ? (e: number) => epsilonOf(e) : input.epsilon,
    ...(input.decay ? { epsilonUnit: 'episodes' as const } : {}),
  }
  const run = <G extends TabularState>(agent: Agent<G, number, number>): MazeTraining => {
    const q: number[][] = []
    const paths: number[][] = []
    const algorithm = trainingAlgorithm(env, agent, { episodes, checkpoints: false })
    let episode = 0
    let path: number[] = []
    let last: { returns: readonly number[]; lengths: readonly number[] } = { returns: [], lengths: [] }
    for (const { t, state } of iterate(algorithm, { seed: input.seed, maxSteps: episodes * input.maxSteps + 1 })) {
      if (t === 0) path = [cellOf(state.observation)]
      else if (state.episode === episode) path.push(cellOf(state.observation))
      else {
        // The episode just ended: the goal ends it (its cell is not observed), the time limit cuts it.
        if (state.lengths[state.lengths.length - 1] < input.maxSteps && goal >= 0) path.push(cellOf(goal))
        paths.push(path)
        const Q = state.agent.Q
        q.push(Array.from({ length: Q.length }, (_, k) => Q[cellOf(Math.floor(k / 4)) * 4 + (k % 4)]))
        episode = state.episode
        path = [cellOf(state.observation)]
        if (episode % 10 === 0) progress(episode / episodes)
      }
      last = state
    }
    return {
      returns: [...last.returns],
      lengths: [...last.lengths],
      epsilons: Array.from({ length: q.length }, (_, e) => epsilonOf(e)),
      q,
      paths,
    }
  }
  return input.method === 'sarsa' ? run(sarsa(env, options)) : run(qLearning(env, options))
}
