import { dropoutStudy, type DropoutInput, type DropoutStudy } from './dropout-run'

/** Train the networks of the dropout figure in the stage worker. */
export function study(input: DropoutInput, progress: (fraction: number) => void): DropoutStudy {
  return dropoutStudy(input, progress)
}
