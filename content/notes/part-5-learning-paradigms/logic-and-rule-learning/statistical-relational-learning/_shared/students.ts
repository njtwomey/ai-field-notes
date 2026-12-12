/**
 * The students-and-courses probabilistic relational model (the school example of Koller and Friedman), on
 * omai-engine's plate models: Student.intelligence and Course.difficulty with priors, and Registration.grade with both
 * as parents, reached along the registration's two foreign keys. Grounded for a small database by `groundPlateModel`
 * and queried by variable elimination.
 */
import { factorValues, groundPlateModel, plateModel, variableElimination, type BayesNet } from 'omai-engine/pgm'

/** The schema's template: one CPT per attribute, shared by every object of the class. */
export const SCHOOL = plateModel([
  { name: 'intelligence', states: ['low', 'high'], plates: ['student'], parents: [], cpt: [0.7, 0.3] },
  { name: 'difficulty', states: ['easy', 'hard'], plates: ['course'], parents: [], cpt: [0.6, 0.4] },
  {
    name: 'grade',
    states: ['A', 'B', 'C'],
    plates: ['student', 'course'],
    parents: ['intelligence', 'difficulty'],
    // rows: (low, easy), (low, hard), (high, easy), (high, hard)
    cpt: [0.3, 0.4, 0.3, 0.05, 0.25, 0.7, 0.9, 0.08, 0.02, 0.5, 0.3, 0.2],
  },
])

export type Grade = 'A' | 'B' | 'C' | 'unobserved'

/** A database: the students, the courses and the registrations with their grades. */
export interface School {
  readonly students: readonly string[]
  readonly courses: readonly string[]
  readonly registrations: readonly { readonly student: string; readonly course: string; readonly grade: Grade }[]
}

export const gradeNode = (s: string, c: string) => `grade[${s},${c}]`

/** The ground Bayesian network of a database: one node per attribute of each object, one grade per registration. */
export function groundSchool(db: School): BayesNet {
  return groundPlateModel(
    SCHOOL,
    { student: db.students, course: db.courses },
    { relations: { grade: db.registrations.map((r) => [r.student, r.course]) } },
  )
}

export interface SchoolPosterior {
  /** P(intelligence = high) per student and P(difficulty = hard) per course, given the observed grades. */
  readonly high: number[]
  readonly hard: number[]
  /** P(grade = A, B, C) for each registration (the observed ones are one-hot). */
  readonly grades: number[][]
  /** Nodes of the ground network. */
  readonly nodes: number
  /** log P(observed grades). */
  readonly logEvidence: number
}

/** Posterior marginals of every attribute given the observed grades, by variable elimination on the ground network. */
export function schoolPosterior(db: School): SchoolPosterior {
  const bn = groundSchool(db)
  const evidence: Record<string, string> = {}
  for (const r of db.registrations) if (r.grade !== 'unobserved') evidence[gradeNode(r.student, r.course)] = r.grade
  const marginal = (v: string) => {
    const res = variableElimination(bn, [v], { evidence })
    return { p: factorValues(res.posterior), logEvidence: res.logEvidence }
  }
  let logEvidence = 0
  const high = db.students.map((s) => {
    const m = marginal(`intelligence[${s}]`)
    logEvidence = m.logEvidence
    return m.p[1] ?? 0
  })
  const hard = db.courses.map((c) => marginal(`difficulty[${c}]`).p[1] ?? 0)
  const grades = db.registrations.map((r) =>
    r.grade === 'unobserved'
      ? marginal(gradeNode(r.student, r.course)).p
      : ['A', 'B', 'C'].map((g) => (g === r.grade ? 1 : 0)),
  )
  return { high, hard, grades, nodes: bn.nodes.length, logEvidence }
}
