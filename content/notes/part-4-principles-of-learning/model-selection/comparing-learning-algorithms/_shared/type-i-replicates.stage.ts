import { type TypeIOptions, type TypeIReplicate, typeIErrorReplicate } from './equalLearners'

/** Which data sets of the Type I error study to run: `from` to `to` (exclusive), after those already `done`. */
export interface ReplicatesInput extends TypeIOptions {
  /** The study's root path: data set i draws from `(root, i, ...)`. */
  root: string
  from: number
  to: number
  /** Replicates run before this block, returned first (so a chain of blocks accumulates the study). */
  done: TypeIReplicate[]
}

/** Run data sets `from` to `to` of the study in the stage worker, reporting each one done. */
export function replicates(input: ReplicatesInput, progress: (fraction: number) => void): TypeIReplicate[] {
  const out = [...input.done]
  const count = input.to - input.from
  for (let i = input.from; i < input.to; i++) {
    out.push(typeIErrorReplicate(input.root, i, input))
    progress((i - input.from + 1) / count)
  }
  return out
}
