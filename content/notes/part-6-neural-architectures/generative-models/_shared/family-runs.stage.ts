/**
 * The comparison of deep generative model families, in the site's stage worker: one family trained and scored per call
 * (see `family-runs.ts`), so the six models of a figure train in six workers side by side.
 */
export { trainFamily } from './family-runs'
