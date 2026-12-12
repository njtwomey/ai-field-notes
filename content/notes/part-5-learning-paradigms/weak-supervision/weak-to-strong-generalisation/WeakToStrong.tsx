import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  Choice,
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useJob,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { useLastResult } from '../_shared/use-last-result'
import { gapRecovered, MAX_K, type WeakToStrongInput, type WeakToStrongResult } from '../_shared/weak-to-strong'

type Student = 'naive' | 'confident'
const STUDENTS = [
  { value: 'naive' as Student, label: 'naive' },
  { value: 'confident' as Student, label: 'confidence loss' },
]
const X_RANGE: [number, number] = [-1.5, 2.5]
const Y_RANGE: [number, number] = [-1, 1.5]

const show = (v: number | undefined) => (v === undefined || !Number.isFinite(v) ? '…' : formatNumber(v))

/**
 * Weak-to-strong generalisation on two moons: a logistic-regression supervisor labels a transfer set, and a strong
 * student (a logistic head on the first k coordinates of a Laplacian eigenmap learnt without labels) is fitted to those
 * labels, naively and with the auxiliary confidence loss, against the head fitted to the true labels.
 */
export function WeakToStrong() {
  const t = useTokens()
  const { values, set } = useParams({ k: 4, weakLabels: 30, alpha: 0.75, seed: 3, student: 'naive' as Student })
  const { k, weakLabels, alpha, seed, student } = values
  const tag = `${weakLabels}/${alpha}/${seed}`
  const stages = useMemo(
    () => [
      contentStage<undefined, WeakToStrongResult>({
        name: 'fitting the supervisor and the students',
        module: 'weak-to-strong-generalisation/weak-to-strong',
        fn: 'weakToStrongStage',
        input: (): WeakToStrongInput & { tag: string } => ({ weakLabels, alpha, seed, tag }),
      }),
    ],
    [weakLabels, alpha, seed, tag],
  )
  const job = useJob<WeakToStrongResult>({ stages, inputs: [tag] })
  const run = useLastResult(job.phase === 'done' ? job.result : undefined)
  const stale = run === undefined || run.tag !== tag
  const row = run?.rows[k - 1]
  const weak = run?.weak.accuracy

  const buildCurves = useCallback(
    (fig: Figure) => {
      const rows = run?.rows ?? []
      const xs = rows.map((r) => r.k)
      const fade = stale ? 0.4 : 1
      return cartesian(
        [
          lines(
            rows.length > 0
              ? [
                  {
                    name: 'weak supervisor',
                    x: [1, MAX_K],
                    y: [weak ?? 0, weak ?? 0],
                    colour: t.tab2,
                    width: 2,
                    dash: 'dashed' as const,
                    opacity: fade,
                  },
                  {
                    name: 'strong ceiling (true labels)',
                    x: xs,
                    y: rows.map((r) => r.ceiling),
                    colour: t.muted,
                    width: 2,
                    markers: true,
                    opacity: fade,
                  },
                  {
                    name: 'student, naive',
                    x: xs,
                    y: rows.map((r) => r.naive),
                    colour: t.tab0,
                    width: 2,
                    markers: true,
                    opacity: fade,
                  },
                  {
                    name: 'student, confidence loss',
                    x: xs,
                    y: rows.map((r) => r.confident),
                    colour: t.tab1,
                    width: 2,
                    markers: true,
                    opacity: fade,
                  },
                ]
              : [],
          ),
        ],
        {
          figure: fig,
          x: { label: 'eigenmap coordinates the student sees, k', limits: [0.5, MAX_K + 0.5] },
          y: { label: 'test accuracy', limits: [0.6, 1.01] },
        },
      )
    },
    [run, weak, stale, t],
  )

  const buildPlane = useCallback(
    (fig: Figure) => {
      if (!run || !row)
        return cartesian([], {
          figure: fig,
          aspect: 'equal',
          x: { label: 'x₁', limits: X_RANGE },
          y: { label: 'x₂', limits: Y_RANGE },
        })
      const predicted = student === 'naive' ? row.naivePredictions : row.confidentPredictions
      const all = run.truth.map((_, i) => i)
      const at = (rows: number[]) => ({ x: rows.map((i) => run.x1[i]), y: rows.map((i) => run.x2[i]) })
      const byClass = [0, 1].map((c) => all.filter((i) => predicted[i] === c))
      const wrong = all.filter((i) => predicted[i] !== run.truth[i])
      // The supervisor's boundary w₁x₁ + w₂x₂ + b = 0 across the plot.
      const [w1, w2] = run.weak.w
      const b = run.weak.b
      const boundary =
        Math.abs(w2) > 1e-9
          ? { x: X_RANGE, y: X_RANGE.map((u) => -(w1 * u + b) / w2) }
          : Math.abs(w1) > 1e-9
            ? { x: [-b / w1, -b / w1], y: Y_RANGE }
            : { x: [], y: [] }
      return cartesian(
        [
          lines([{ name: 'supervisor boundary', ...boundary, colour: t.tab2, width: 2, dash: 'dashed' }]),
          points(
            [
              ...byClass.map((rows, c) => ({
                name: `student predicts ${c}`,
                ...at(rows),
                colour: c === 0 ? t.tab0 : t.tab1,
                size: 5,
                opacity: 0.75,
              })),
              { name: 'student wrong', ...at(wrong), colour: t.fg, symbol: 'diamond', size: 8 },
            ].filter((p) => p.x.length > 0),
          ),
        ],
        { figure: fig, aspect: 'equal', x: { label: 'x₁', limits: X_RANGE }, y: { label: 'x₂', limits: Y_RANGE } },
      )
    },
    [run, row, student, t],
  )

  const pgr = (v: number | undefined) =>
    row && weak !== undefined && v !== undefined ? show(gapRecovered(v, weak, row.ceiling)) : '…'

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A strong student fitted to a weak supervisor's labels"
      caption={`Two moons, 600 inputs with noise 0.12 (omai-engine moons), split into a transfer set of 300 and a test set of 300. The weak supervisor is a logistic regression on the raw inputs (omai-engine linearModel) fitted to a separate set of true labels; it labels the transfer set. The strong model's pretraining is stood in for by a Laplacian eigenmap of all 600 inputs (omai-engine spectralEmbedding, 8 neighbours), learnt without labels. Fine-tuning fits a logistic head on the first k coordinates, to the supervisor's labels (naive), with the auxiliary confidence loss at weight α (ten refits, each mixing the supervisor's labels with the student's own predictions hardened at the supervisor's class share), or to the true labels (the strong ceiling). Left: test accuracy against k; drag the vertical line to choose k. Right: the chosen student's test predictions, its mistakes as ink diamonds, and the supervisor's linear boundary. With the defaults the supervisor scores 0.87. At k = 3 the head cannot represent the supervisor's boundary and the naive student scores 0.957, above its own ceiling of 0.95. At k = 4 the ceiling is 0.993 and the naive student recovers a third of the gap (0.91); the confidence loss recovers 84% (0.973). At k = 9 the head can copy the supervisor, agrees with it on 99% of test points and recovers 5%. Other seeds change the numbers, and on some the confidence loss hurts.`}
      controls={
        <>
          <NumberField
            label="coordinates k"
            value={k}
            onChange={(v) => set({ k: v })}
            min={1}
            max={MAX_K}
            integer
            slider={false}
          />
          <NumberField
            label="supervisor's true labels"
            value={weakLabels}
            onChange={(v) => set({ weakLabels: v })}
            min={6}
            max={300}
            integer
            ladder={[10, 30, 100, 300]}
            slider={false}
          />
          <NumberField
            label="confidence weight α"
            value={alpha}
            onChange={(v) => set({ alpha: v })}
            min={0}
            max={0.95}
            step={0.05}
            ladder={[0.25, 0.5, 0.75]}
            slider={false}
          />
          <NumberField
            label="seed"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={0}
            max={999}
            integer
            slider={false}
          />
          <Choice
            label="right panel"
            value={student}
            options={STUDENTS}
            onChange={(v) => set({ student: v })}
            width="auto"
          />
        </>
      }
      readouts={[
        { label: 'supervisor', value: show(weak) },
        { label: 'ceiling', value: show(row?.ceiling) },
        { label: 'naive student', value: show(row?.naive) },
        { label: 'PGR, naive', value: pgr(row?.naive) },
        { label: 'confidence-loss student', value: show(row?.confident) },
        { label: 'PGR, confidence loss', value: pgr(row?.confident) },
        {
          label: 'agreement with supervisor',
          value:
            job.phase === 'error'
              ? 'failed'
              : show(student === 'naive' ? row?.naiveAgreement : row?.confidentAgreement),
        },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          aspect={360 / 280}
          build={buildCurves}
          overlay={
            <DraggableLine
              axis="x"
              value={k}
              onChange={(v) => set({ k: Math.round(Math.min(MAX_K, Math.max(1, v))) })}
              min={1}
              max={MAX_K}
              step={1}
              label="k"
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={360 / 280} build={buildPlane} />
      </div>
    </FigureFrame>
  )
}
