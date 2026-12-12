import { type CurationInput, type CurationResult, curationStudy } from './ssl-corpus-curation'

/** Worker entry: curate a pretraining subset, pretrain a prototype layer on it and probe it, over several repeats. */
export function sslCorpusCuration(input: CurationInput, progress?: (fraction: number) => void): CurationResult {
  return curationStudy(input, progress)
}
