/**
 * The classifier dashboard's worker: generates the data and fits the classifier off the page's thread.
 */
import { serveStage } from 'omai-render/producer'
import { type ClassifierInput, classifierStudy } from './classifier-study'

serveStage<ClassifierInput>(self, (input) => classifierStudy(input))
