import { excessZerosStudy, type ExcessZerosInput, type ExcessZerosResult } from './zero-inflated'

/** The excess-zeros study (Poisson, negative binomial, zero-inflated and hurdle fits), in the stage worker. */
export function excessZeros(input: ExcessZerosInput): ExcessZerosResult {
  return excessZerosStudy(input)
}
