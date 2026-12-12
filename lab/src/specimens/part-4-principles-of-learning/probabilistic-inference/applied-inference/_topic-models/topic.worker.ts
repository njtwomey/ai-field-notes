/**
 * The topic-model comparison's worker: fits one method off the page's thread.
 */
import { serveStage } from 'omai-render/producer'
import { type TopicInput, topicRun } from './topic-study'

serveStage<TopicInput>(self, (input, progress) => topicRun(input, progress))
