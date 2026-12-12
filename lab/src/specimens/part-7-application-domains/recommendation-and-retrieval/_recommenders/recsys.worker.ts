/** The recommender showcases' worker: answers a `workerStage` run with a recommender run or a feedback loop. */
import { serveStage } from 'omai-render/producer'
import { feedbackLoop, recommenderRun, type FeedbackInput, type RecommenderInput } from './recsys'

export type RecsysTask = { task: 'run'; input: RecommenderInput } | { task: 'feedback'; input: FeedbackInput }

serveStage<RecsysTask>(self, (t, progress) =>
  t.task === 'run' ? recommenderRun(t.input, progress) : feedbackLoop(t.input, progress),
)
