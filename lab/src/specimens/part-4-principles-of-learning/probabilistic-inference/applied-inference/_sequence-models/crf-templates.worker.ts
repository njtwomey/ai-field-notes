import { serveStage } from 'omai-render/producer'
import { trainTemplates, type CrfTemplatesInput } from './crf-templates'

serveStage<CrfTemplatesInput>(self, (input, progress) => trainTemplates(input, progress))
