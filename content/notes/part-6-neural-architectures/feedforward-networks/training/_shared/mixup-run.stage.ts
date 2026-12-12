import { mixupStudy, type MixupInput, type MixupStudy } from './mixup-run'

/** Train the plain and the mixup network in the stage worker. */
export function study(input: MixupInput, progress: (fraction: number) => void): MixupStudy {
  return mixupStudy(input, progress)
}
