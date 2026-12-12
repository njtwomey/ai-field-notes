/**
 * Coin betting with the Krichevsky–Trofimov (KT) bettor, as an online learner for unconstrained online convex
 * optimisation (Orabona and Pál 2016, Algorithm 1). It stands in for a parameter-free learner that omai-engine lacks
 * (OMAI_ENGINE_GAPS.md, online-convex-optimisation-1: `coinBetting`), and it implements the engine's
 * `OnlineLearner` contract so that `runOnline` drives it like any engine learner.
 */
import type { OnlineLearner } from 'omai-engine/optim'

/** Options of {@link coinBetting}. */
export interface CoinBettingOptions {
  /** The initial wealth epsilon (default 1): the regret against u = 0 is at most epsilon. */
  readonly initialWealth?: number
}

/** State of {@link coinBetting}: the wealth, the summed coins (negative gradients) and the current play. */
export interface CoinBettingState {
  readonly wealth: number
  readonly coins: Float64Array
  readonly x: Float64Array
}

/**
 * The KT bettor in a Hilbert space: with coins c_s = -g_s (|g_s| <= 1 assumed), the play in round t is
 * x_t = beta_t Wealth_(t-1) with the betting fraction beta_t = (sum_(s<t) c_s) / t, and Wealth_t = Wealth_(t-1) + <c_t, x_t>.
 * Its regret against every u is at most |u| sqrt(T ln(1 + 24 T^2 |u|^2 / eps^2)) + eps, with no step size to tune.
 *
 * @param options - The initial wealth.
 * @returns The learner.
 */
export function coinBetting(options: CoinBettingOptions = {}): OnlineLearner<CoinBettingState> {
  const eps = options.initialWealth ?? 1
  return {
    name: 'coinBetting',
    init: (dim) => ({ wealth: eps, coins: new Float64Array(dim), x: new Float64Array(dim) }),
    play: (s) => s.x,
    update: (s, g, t) => {
      const wealth = s.wealth - g.reduce((a, gi, i) => a + gi * (s.x[i] ?? 0), 0)
      const coins = Float64Array.from(s.coins, (c, i) => c - (g[i] ?? 0))
      // The next round is t + 1, so its betting fraction divides the summed coins by t + 1.
      const x = Float64Array.from(coins, (c) => (c / (t + 1)) * wealth)
      return { wealth, coins, x }
    },
  }
}

/**
 * The KT regret bound of Orabona and Pál (2016, Corollary 5) after T rounds against a comparator of norm `norm`.
 *
 * @param rounds - T.
 * @param norm - |u|.
 * @param initialWealth - epsilon.
 * @returns The bound.
 */
export function coinBettingBound(rounds: number, norm: number, initialWealth = 1): number {
  const t = rounds
  return (
    norm * Math.sqrt(t * Math.log(1 + (24 * t * t * norm * norm) / (initialWealth * initialWealth))) +
    initialWealth * (1 - 1 / (Math.E * Math.sqrt(Math.PI * t)))
  )
}
