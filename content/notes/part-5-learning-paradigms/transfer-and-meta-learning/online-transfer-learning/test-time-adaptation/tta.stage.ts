/**
 * The heavy run of the test-time adaptation figure, for the site's stage worker: train the source network on clean
 * digits (once per seed) and run source, batch-statistics and Tent predictions over the corrupted test stream at every
 * severity (`../_shared/test-time-adaptation.ts`).
 */
import { type TtaSettings, type TtaStudy, ttaStudy } from '../_shared/test-time-adaptation'

export type TtaInput = TtaSettings

export function study(input: TtaInput, progress: (fraction: number) => void): TtaStudy {
  return ttaStudy(input, progress)
}
