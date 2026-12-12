/** Small figure helpers shared by the notes of the exploration chapter. */
import { useState } from 'react'
import type { Tokens } from 'omai-render/theme'
import type { Learner } from './river-study'

/** The latest finished result, held while the next one is computed. */
export function useLastResult<R>(result: R | undefined): R | undefined {
  const [held, setHeld] = useState<R | undefined>(result)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

/** One palette slot per learner, the same in every figure of the chapter. */
export function learnerColour(t: Tokens, learner: Learner): string {
  switch (learner) {
    case 'epsilon-greedy':
      return t.tab0
    case 'count-bonus':
      return t.tab1
    case 'r-max':
      return t.tab2
    case 'optimistic-q':
      return t.tab3
    case 'ucb-vi':
      return t.tab4
    case 'psrl':
      return t.tab6
  }
}
