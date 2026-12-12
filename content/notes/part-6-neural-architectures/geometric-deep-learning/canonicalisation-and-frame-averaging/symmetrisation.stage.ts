/**
 * The canonicalisation and frame averaging study, run in the site's stage worker: four trainings of a small PointNet
 * on upright outlines and their evaluation on rotated ones (about a second at the defaults).
 */
export { symmetrisationStudy } from '../_shared/symmetrisation'
export type { StudyInput, StudyResult } from '../_shared/symmetrisation'
