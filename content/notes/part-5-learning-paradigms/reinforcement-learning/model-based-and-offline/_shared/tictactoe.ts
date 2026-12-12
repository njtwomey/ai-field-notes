/**
 * Tic-tac-toe as a search problem, for the Monte Carlo tree search and AlphaZero figures: the engine's `ticTacToe`
 * environment as an omai `Game` (`aecGame`), a few fixed positions with their exact move values (omai `alphaBeta`), and
 * a trace of omai `mctsAlgorithm` that records the root statistics after every simulation.
 */
import { alphaBeta } from 'omai-engine/agents'
import { ticTacToe, type TicTacToeState } from 'omai-engine/environments'
import { key as makeKey, keyFromPath, Generator } from 'omai-engine/random'
import { aecGame, mctsAlgorithm, type Game, type MctsOptions } from 'omai-engine/search'
import { iterate } from 'omai-engine/trace'

const ENV = ticTacToe.create()
const K0 = makeKey(0)
const SEATS = ['player_0', 'player_1']

/** The engine's tic-tac-toe as a `Game` for omai's game-tree searches, keyed by the board and the player to move. */
export const TIC_TAC_TOE: Game<TicTacToeState, number> = aecGame(ENV, {
  key: (s) => `${s.board.join('')}${s.toMove}`,
  stepKey: K0,
})

export interface Position {
  readonly id: string
  readonly label: string
  /** Cells row by row from the top left: 0 empty, 1 cross (X), 2 nought (O). */
  readonly board: readonly number[]
  /** 0 when X moves, 1 when O moves. */
  readonly toMove: 0 | 1
}

/** Fixed positions: one with a single saving move, one where half the replies lose. */
export const POSITIONS: readonly Position[] = [
  { id: 'block', label: 'X to move: block the column', board: [1, 2, 0, 0, 2, 0, 0, 0, 1], toMove: 0 },
  { id: 'corners', label: 'O to move: X holds opposite corners', board: [1, 0, 0, 0, 2, 0, 0, 0, 1], toMove: 1 },
]

export const positionState = (p: Position): TicTacToeState => ({ board: [...p.board], toMove: p.toMove, over: false })

const exactCache = new Map<string, number>()

/** The exact value of a position for the player who has just moved into it: +1 won, 0 drawn, −1 lost with best play. */
export function valueForMover(s: TicTacToeState): number {
  if (s.over) return s.winner === undefined ? 0 : 1
  const id = TIC_TAC_TOE.key?.(s) as string
  const known = exactCache.get(id)
  if (known !== undefined) return known
  const v = -alphaBeta(ENV, s).value
  exactCache.set(id, v)
  return v
}

/** The exact value of every legal move at a position, for the player to move. */
export function exactMoveValues(p: Position): { actions: number[]; values: number[] } {
  const s = positionState(p)
  const actions = [...TIC_TAC_TOE.actions(s)]
  return { actions, values: actions.map((a) => valueForMover(TIC_TAC_TOE.result(s, a))) }
}

export interface SearchTrace {
  readonly actions: number[]
  /** visits[t][i] and means[t][i]: the root statistics of move i after t simulations (t = 0 … simulations). */
  readonly visits: number[][]
  readonly means: number[][]
  /** The root move each simulation descended through (index into `actions`; −1 before the first). */
  readonly chosen: number[]
}

/** Run omai `mctsAlgorithm` from a position and record the root statistics after every simulation. */
export function searchTrace(
  p: Position,
  simulations: number,
  seed: number,
  options: MctsOptions<TicTacToeState, number> = {},
): SearchTrace {
  const visits: number[][] = []
  const means: number[][] = []
  const chosen: number[] = []
  let previous: number[] = []
  let actions: number[] = []
  for (const { state } of iterate(mctsAlgorithm(TIC_TAC_TOE, positionState(p), options), {
    seed,
    maxSteps: simulations,
  })) {
    actions = [...state.actions]
    const v = state.root.children.map((ch) => ch?.visits ?? 0)
    visits.push(v)
    means.push(state.root.children.map((ch) => (ch === undefined || ch.visits === 0 ? 0 : ch.total / ch.visits)))
    chosen.push(v.findIndex((x, i) => x > (previous[i] ?? 0)))
    previous = v
  }
  return { actions, visits, means, chosen }
}

/**
 * A stand-in for a trained policy-value network, for the AlphaZero figure: the prior puts weight `strength` on one
 * move (`guess`) at the root and spreads the rest evenly (uniform elsewhere in the tree), and the value is the exact
 * game value plus seeded Gaussian noise of standard deviation `noise`, clipped to [−1, 1].
 */
export function noisyNetwork(p: Position, guess: number, strength: number, noise: number, seed: number) {
  const rootKey = TIC_TAC_TOE.key?.(positionState(p))
  const prior = (s: TicTacToeState, actions: readonly number[]) => {
    const u = 1 / actions.length
    if (TIC_TAC_TOE.key?.(s) !== rootKey || !actions.includes(guess)) return actions.map(() => u)
    return actions.map((a) => (1 - strength) * u + (a === guess ? strength : 0))
  }
  const value = (s: TicTacToeState, player: string) => {
    // The leaf's value for the player who just moved, from the exact table, turned to `player`'s side.
    const mover = SEATS[1 - s.toMove]
    const exact = valueForMover(s) * (mover === player ? 1 : -1)
    const cells = s.board.reduce((acc, c, i) => acc + c * 3 ** i, 0)
    const z = new Generator(keyFromPath(seed, cells, s.toMove)).normal([1]).data[0] ?? 0
    return Math.max(-1, Math.min(1, exact + noise * z))
  }
  return { prior, value }
}
