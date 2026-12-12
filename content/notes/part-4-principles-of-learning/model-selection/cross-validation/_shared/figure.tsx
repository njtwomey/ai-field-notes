/**
 * Small figure helpers shared by the cross-validation figures: the number format of their readouts and the last
 * finished result of a job.
 */
import { useState } from 'react'
import { formatNumber } from 'omai-render/theme'

/** Three significant figures, or a dash for a value that is not finite. */
export const fmt = (v: number | undefined) =>
  v !== undefined && Number.isFinite(v) ? formatNumber(Number(v.toPrecision(3))) : '—'

/**
 * The latest finished result of a job, held while a new run computes (draw it faded then); `undefined` until the first
 * run ends.
 */
export function useLastResult<R>(result: R | undefined): R | undefined {
  const [held, setHeld] = useState<R | undefined>(result)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}
