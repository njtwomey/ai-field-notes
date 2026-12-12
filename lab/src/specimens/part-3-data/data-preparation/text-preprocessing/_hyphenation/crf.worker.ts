/**
 * The hyphenation CRF's worker: trains omai-engine's linear-chain CRF (crf with CRF++ templates, L-BFGS or OWL-QN)
 * one iteration at a time through its session, scores the held-out words by Viterbi every five iterations, and returns
 * the fitted parameters with the curves (a full run takes tens of seconds, so it runs off the page's thread).
 */
import { hyphenationLabels, hyphenationTables } from 'omai-engine/datasets'
import { crf, crfData, crfppExtractor } from 'omai-engine/pgm'
import { metricSeries } from 'omai-engine/trace'
import { serveStage } from 'omai-render/producer'
import { gapScores, hyphenationSplit, type CrfRunInput, type CrfRunResult } from './crf-run'

const isHyphen = (labels: readonly string[]) => labels.map((l) => (l === 'B' ? 1 : 0))

serveStage<CrfRunInput>(self, (input, progress): CrfRunResult => {
  const split = hyphenationSplit()
  const train = input.trainWords > 0 ? split.train.slice(0, input.trainWords) : split.train
  const X = hyphenationTables(train.map((i) => split.words[i]))
  const Y = hyphenationLabels(train.map((i) => split.tags[i]))
  const XT = hyphenationTables(split.test.map((i) => split.words[i]))
  const truth = split.test.map((i) => split.tags[i])
  const estimator = crf({
    features: crfppExtractor(input.templates),
    maxIterations: input.maxIterations,
    c1: input.c1,
    c2: input.c2,
    minAttributeFrequency: input.minFrequency,
  })
  const started = performance.now()
  const session = estimator.session(crfData(X, Y))
  const scoredAt: number[] = []
  const precision: number[] = []
  const recall: number[] = []
  const fHalf: number[] = []
  const score = () => {
    const s = gapScores(truth, session.fittedAt(session.t).predict(XT).map(isHyphen))
    scoredAt.push(session.t)
    precision.push(s.precision)
    recall.push(s.recall)
    fHalf.push(s.fHalf)
    return s
  }
  while (session.status === undefined) {
    session.advance({ steps: 1 })
    progress(Math.min(1, session.t / input.maxIterations))
    if (session.t % 5 === 0 && session.status === undefined) score()
  }
  const viterbi = score()
  const fitted = session.fittedAt(session.t)
  const posterior = gapScores(
    truth,
    fitted.predictMarginals(XT).map((word) => word.map((m) => ((m['B'] ?? 0) > 0.5 ? 1 : 0))),
  )
  const run = session.run()
  const objective = metricSeries(run, 'solver/objective')
  const nonzeros = metricSeries(run, 'solver/nonzeros')
  return {
    params: fitted.params,
    history: {
      iteration: [...objective.steps],
      objective: objective.values,
      nonzeros: nonzeros.values,
      scoredAt,
      precision,
      recall,
      fHalf,
    },
    viterbi,
    posterior,
    iterations: session.t,
    converged: session.t < input.maxIterations,
    trainWords: train.length,
    ms: performance.now() - started,
  }
})
