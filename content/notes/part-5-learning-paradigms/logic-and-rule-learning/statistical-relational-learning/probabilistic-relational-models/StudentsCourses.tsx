import { useCallback, useMemo } from 'react'
import { bars, cartesian } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, ResponsiveChart, Select, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Diagram } from '@/components/diagram/Diagram'
import type { DiagramEdge, DiagramNode, DiagramSpec } from '@/components/diagram/types'
import { gradeNode, schoolPosterior, type Grade, type School } from '../_shared/students'

const STUDENTS = ['ann', 'bob', 'cat'] as const
const COURSES = ['logic', 'stats'] as const
const REGISTRATIONS = [
  { student: 'ann', course: 'logic', key: 'annLogic' },
  { student: 'bob', course: 'logic', key: 'bobLogic' },
  { student: 'bob', course: 'stats', key: 'bobStats' },
  { student: 'cat', course: 'stats', key: 'catStats' },
] as const
type RegKey = (typeof REGISTRATIONS)[number]['key']
const GRADES: { value: Grade; label: string }[] = [
  { value: 'A', label: 'A' },
  { value: 'B', label: 'B' },
  { value: 'C', label: 'C' },
  { value: 'unobserved', label: 'unobserved' },
]
const STUDENT_X: Record<string, number> = { ann: 0, bob: 4.5, cat: 9 }
const COURSE_X: Record<string, number> = { logic: 2.25, stats: 6.75 }
const fmt = (v: number) => formatNumber(v, { digits: 3 })

/**
 * The students-and-courses probabilistic relational model grounded for a database of three students, two courses and
 * four registrations: the ground Bayesian network, and the posterior of every student's intelligence and every course's
 * difficulty given the grades that are observed.
 */
export function StudentsCourses() {
  const t = useTokens()
  const { values, set } = useParams({
    annLogic: 'C' as Grade,
    bobLogic: 'C' as Grade,
    bobStats: 'A' as Grade,
    catStats: 'unobserved' as Grade,
  })
  const db: School = useMemo(
    () => ({
      students: STUDENTS,
      courses: COURSES,
      registrations: REGISTRATIONS.map((r) => ({ student: r.student, course: r.course, grade: values[r.key] })),
    }),
    [values],
  )
  const post = useMemo(() => schoolPosterior(db), [db])

  const spec: DiagramSpec = useMemo(() => {
    const nodes: DiagramNode[] = [
      ...STUDENTS.map((s, i) => ({
        id: `intelligence[${s}]`,
        x: STUDENT_X[s] ?? 0,
        y: 0,
        shape: 'box' as const,
        w: 3.4,
        h: 1.1,
        small: true,
        tone: 0,
        label: `${s}.intelligence\nP(high) = ${fmt(post.high[i] ?? 0)}`,
        shade: post.high[i] ?? 0,
      })),
      ...COURSES.map((c, i) => ({
        id: `difficulty[${c}]`,
        x: COURSE_X[c] ?? 0,
        y: 5,
        shape: 'box' as const,
        w: 3.4,
        h: 1.1,
        small: true,
        tone: 1,
        label: `${c}.difficulty\nP(hard) = ${fmt(post.hard[i] ?? 0)}`,
        shade: post.hard[i] ?? 0,
      })),
      ...REGISTRATIONS.map((r, i) => {
        const g = values[r.key]
        const p = post.grades[i] ?? [0, 0, 0]
        return {
          id: gradeNode(r.student, r.course),
          x: ((STUDENT_X[r.student] ?? 0) + (COURSE_X[r.course] ?? 0)) / 2,
          y: 2.5,
          shape: 'box' as const,
          w: 2.4,
          h: 1.1,
          small: true,
          tone: 'neutral' as const,
          label:
            g === 'unobserved'
              ? `grade(${r.student}, ${r.course})\nA ${fmt(p[0] ?? 0)}`
              : `grade(${r.student}, ${r.course})\n${g}`,
          filled: g !== 'unobserved',
        }
      }),
    ]
    const edges: DiagramEdge[] = REGISTRATIONS.flatMap((r) => [
      { from: `intelligence[${r.student}]`, to: gradeNode(r.student, r.course), route: 'straight' as const },
      { from: `difficulty[${r.course}]`, to: gradeNode(r.student, r.course), route: 'straight' as const },
    ])
    return { nodes, edges, unit: 36 }
  }, [post, values])

  const build = useCallback(
    (fig: Figure) => {
      const cats = [...STUDENTS.map((s) => `${s}: high`), ...COURSES.map((c) => `${c}: hard`)]
      return cartesian(
        [
          bars(
            cats,
            [
              { name: 'P(intelligence = high)', values: [...post.high, 0, 0], colour: t.tab0 },
              { name: 'P(difficulty = hard)', values: [0, 0, 0, ...post.hard], colour: t.tab1 },
            ],
            { stacked: true },
          ),
        ],
        { figure: fig, y: { label: 'posterior probability', limits: [0, 1] } },
      )
    },
    [post, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A relational schema grounded into a Bayesian network"
      caption="The schema has three classes: Student with attribute intelligence (low or high, prior P(high) = 0.3), Course with difficulty (easy or hard, prior P(hard) = 0.4), and Registration with grade (A, B or C), whose parents are the intelligence of its student and the difficulty of its course, reached through the registration's two foreign keys. One conditional probability table per attribute is shared by every object. The database has three students, two courses and four registrations, so the ground network has nine nodes. Set each grade, or leave it unobserved; the boxes and bars give the exact posteriors by variable elimination, and an unobserved grade shows its predicted probability of an A. Bob's grade in logic changes the belief about ann, through the difficulty of the course they share."
      controls={
        <>
          {REGISTRATIONS.map((r) => (
            <Select
              key={r.key}
              label={`grade(${r.student}, ${r.course})`}
              value={values[r.key]}
              onChange={(v) => set({ [r.key]: v as Grade } as Partial<Record<RegKey, Grade>>)}
              options={GRADES}
            />
          ))}
        </>
      }
      readouts={[
        { label: 'ground nodes', value: String(post.nodes) },
        { label: 'log P(observed grades)', value: fmt(post.logEvidence) },
        ...STUDENTS.map((s, i) => ({ label: `P(${s} high)`, value: fmt(post.high[i] ?? 0) })),
      ]}
    >
      <Diagram
        spec={spec}
        ariaLabel="Ground Bayesian network: student intelligence and course difficulty nodes with an arrow into each grade they influence"
      />
      <ResponsiveChart aspect={720 / 240} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
