/**
 * The text example of the naive Bayes note: eleven short messages labelled spam or ham, turned into word counts by
 * omai's count vectoriser and classified by omai's multinomial or Bernoulli naive Bayes with additive smoothing. For a
 * new message it returns each vocabulary word's contribution to the log-odds of spam, read from the fitted model's
 * per-feature log-likelihoods.
 */
import { bernoulliNaiveBayes, multinomialNaiveBayes } from 'omai-engine/learn'
import { toDense } from 'omai-engine/numerics/sparse'
import { toArray } from 'omai-engine/tensor'
import { countTransform, countVectorize } from 'omai-engine/text'

/** The training messages; `spam` is 1 for spam and 0 for ham. */
export const CORPUS: readonly { readonly text: string; readonly spam: 0 | 1 }[] = [
  { text: 'win free money now', spam: 1 },
  { text: 'free prize claim now', spam: 1 },
  { text: 'claim your free money', spam: 1 },
  { text: 'win a free prize', spam: 1 },
  { text: 'money money win now', spam: 1 },
  { text: 'meeting moved to noon', spam: 0 },
  { text: 'agenda for the meeting', spam: 0 },
  { text: 'lunch money for the team', spam: 0 },
  { text: 'notes from the meeting today', spam: 0 },
  { text: 'can we meet today at noon', spam: 0 },
  { text: 'team lunch today', spam: 0 },
]

export const MESSAGES = [
  'free money now',
  'free lunch today',
  'team lunch money',
  'meeting about the prize money',
] as const

export type EventModel = 'multinomial' | 'bernoulli'

export interface TextVerdict {
  readonly vocabulary: readonly string[]
  /** How often each vocabulary word occurs in the message. */
  readonly counts: number[]
  /** Each word's term in log p(spam | x) − log p(ham | x). */
  readonly evidence: number[]
  readonly logPriorOdds: number
  readonly pSpam: number
}

const { vectorizer, matrix } = countVectorize(CORPUS.map((d) => d.text))
const X = toArray(toDense(matrix)) as number[][]
const Y = CORPUS.map((d) => d.spam)

/** Fit the chosen event model with smoothing `alpha` and explain its verdict on `message`. */
export function textNaiveBayes(model: EventModel, alpha: number, message: string): TextVerdict {
  const estimator = model === 'multinomial' ? multinomialNaiveBayes({ alpha }) : bernoulliNaiveBayes({ alpha })
  const fit = estimator.fit({ x: X, y: Y })
  const row = toArray(toDense(countTransform(vectorizer, [message]))) as number[][]
  // featureLogLikelihood: [message][class][word]; class 0 is ham, class 1 is spam.
  const [ham, spam] = fit.featureLogLikelihood(row)[0]
  const prior = fit.classLogPrior
  return {
    vocabulary: vectorizer.featureNames,
    counts: row[0],
    evidence: spam.map((v, j) => v - ham[j]),
    logPriorOdds: prior[1] - prior[0],
    pSpam: (toArray(fit.predictProba(row)) as number[][])[0][1],
  }
}
