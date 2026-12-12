/**
 * The variational specimens' worker: black-box VI runs and gradient-variance studies, off the page's thread.
 */
import { serveStage } from 'omai-render/producer'
import { type ViJob, viJob } from './vi-study'

serveStage<ViJob>(self, (input, progress) => viJob(input, progress))
