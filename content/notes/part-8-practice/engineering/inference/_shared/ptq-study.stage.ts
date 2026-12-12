import { ptqStudy, type PtqInput, type PtqStudy } from './ptq-study'

/** Quantise the layer by round-to-nearest, GPTQ and AWQ at each bit width in the stage worker. */
export function study(input: PtqInput, progress: (fraction: number) => void): PtqStudy {
  return ptqStudy(input, progress)
}
