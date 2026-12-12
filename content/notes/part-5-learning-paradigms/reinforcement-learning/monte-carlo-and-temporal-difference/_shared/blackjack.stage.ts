/** The blackjack study of `MonteCarloBlackjack.tsx`, in the stage worker: up to a few seconds of episodes. */
import { type BlackjackFrame, type BlackjackInput, blackjackStudy } from './blackjack'

export function blackjackRun(input: BlackjackInput, progress: (fraction: number) => void): BlackjackFrame[] {
  return blackjackStudy(input, progress)
}
