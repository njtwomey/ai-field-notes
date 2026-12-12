/**
 * The protocol study of the EvaluationProtocol figure, run in the site's stage worker (about a second on the main
 * thread): every method, label count, draw and hyperparameter setting for one data seed.
 */
import { runStudy, type Study } from './protocol-study'

/** The input of {@link protocolStudy}. */
export interface ProtocolStudyInput {
  readonly seed: number
}

/** The study for one data seed, with the seed it was made with. */
export function protocolStudy(input: ProtocolStudyInput): { readonly seed: number; readonly study: Study } {
  return { seed: input.seed, study: runStudy(input.seed) }
}
