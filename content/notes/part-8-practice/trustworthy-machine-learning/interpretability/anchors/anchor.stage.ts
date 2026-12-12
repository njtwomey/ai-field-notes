/**
 * The anchors figure's search, in the stage worker: a random forest trained on the German credit data and omai's
 * anchors search stepped for one test applicant (`anchorTrace` in `_shared/credit-anchors`).
 */
import { type AnchorTrace, type AnchorTraceOptions, anchorTrace } from '../_shared/credit-anchors'

export type AnchorInput = AnchorTraceOptions

/** Train the forest and trace the anchor search. */
export function searchAnchor(input: AnchorInput, progress: (fraction: number) => void): AnchorTrace {
  progress(0.1)
  const trace = anchorTrace(input)
  progress(1)
  return trace
}
