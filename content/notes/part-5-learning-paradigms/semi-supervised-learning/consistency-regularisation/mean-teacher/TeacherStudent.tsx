import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, Player, Readouts, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { BoundaryMap } from '../_shared/BoundaryMap'
import {
  classifier,
  consistencyRun,
  field,
  moonsProblem,
  MOONS_BOX,
  MOONS_GRID,
  percent,
  type RunSetup,
} from '../_shared/consistency-runs'
import { useCheckpointPlayer, useSlicedRun } from '../_shared/figure-helpers'

const EVERY = 2
const PANEL = 260

/** Mean and standard deviation of a list. */
function spread(v: number[]): { mean: number; sd: number } {
  if (v.length === 0) return { mean: NaN, sd: NaN }
  const mean = v.reduce((a, b) => a + b, 0) / v.length
  return { mean, sd: Math.sqrt(v.reduce((a, b) => a + (b - mean) ** 2, 0) / v.length) }
}

/**
 * Mean teacher on two moons with eight labels: the student's and the teacher's decision boundaries at a checkpoint,
 * and their accuracies over the whole run, for a chosen EMA decay.
 */
export function TeacherStudent() {
  const t = useTokens()
  const { values, set } = useParams({ decay: 0.97, weight: 30, sigma: 0.1, steps: 600, rate: 0.01, seed: 2 })
  const { decay, weight, sigma, steps, rate, seed } = values
  const problem = useMemo(() => moonsProblem(seed), [seed])
  const setup = useMemo<RunSetup>(
    () => ({
      problem,
      method: { kind: 'mean-teacher', decay },
      steps,
      rate,
      weight,
      rampUp: Math.round(steps / 3),
      weak: sigma,
      strong: sigma,
      seed,
      every: EVERY,
    }),
    [problem, decay, steps, rate, weight, sigma, seed],
  )
  const run = useSlicedRun(setup, consistencyRun)
  const { playback, at } = useCheckpointPlayer(setup, run.checkpoints.length)
  const cp = run.checkpoints[at]
  const net = useMemo(() => classifier(2), [])
  const maps = useMemo(
    () =>
      cp
        ? {
            student: field(net, cp.state.params, MOONS_GRID, 2),
            teacher: field(net, cp.state.teacher ?? cp.state.params, MOONS_GRID, 2),
          }
        : null,
    [cp, net],
  )
  const history = useMemo(() => {
    const all = run.checkpoints
    const half = all.filter((c) => c.step > steps / 2)
    return {
      step: all.map((c) => c.step),
      student: all.map((c) => c.accuracy),
      teacher: all.map((c) => c.teacherAccuracy),
      student2: spread(half.map((c) => c.accuracy)),
      teacher2: spread(half.map((c) => c.teacherAccuracy)),
    }
  }, [run.checkpoints, steps])
  const stepNow = cp?.step ?? 0
  const sd = (v: number) => (Number.isFinite(v) ? (100 * v).toFixed(2) : '…')

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'student', x: history.step, y: history.student, colour: t.tab0 },
            { name: 'teacher', x: history.step, y: history.teacher, colour: t.tab1 },
            { x: [stepNow, stepNow], y: [0.5, 1], colour: t.muted, dash: 'dashed', width: 1 },
          ]),
        ],
        {
          figure: fig,
          title: 'accuracy during training',
          x: { label: 'step', limits: [0, steps] },
          y: { label: 'accuracy on unlabelled points', limits: [0.5, 1] },
        },
      ),
    [history, stepNow, steps, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A mean teacher on two moons"
      caption={`Two moons with 8 labelled points (large marks) and 192 unlabelled ones; two hidden layers of 32 tanh units, trained full batch with Adam. The student is trained on the labelled cross-entropy plus λ times the squared difference between its softmax output on one noisy copy of each unlabelled point and the teacher's output on another noisy copy (Gaussian noise of sd σ). After every update the teacher's weights become α times their old value plus 1 − α times the student's; the gradient never flows into the teacher. λ ramps up over the first third of training. Top: the student's and the teacher's boundaries at the player's checkpoint. Bottom: both networks' accuracy on the unlabelled points at every second step; the vertical line marks the checkpoint. With α = 0 the teacher is the student and the run is a Π-model with the gradient through one pass. Larger α smooths the teacher's accuracy over steps and makes it lag behind the student.`}
      playback={playback}
      controls={
        <>
          <NumberField
            label="EMA decay α"
            value={decay}
            onChange={(v) => set({ decay: v })}
            min={0}
            max={0.9999}
            ladder={[0, 0.9, 0.97, 0.99, 0.999]}
            slider={false}
          />
          <NumberField
            label="consistency weight λ"
            value={weight}
            onChange={(v) => set({ weight: v })}
            min={0}
            max={200}
            ladder={[10, 30, 100]}
            slider={false}
          />
          <NumberField
            label="input noise sd σ"
            value={sigma}
            onChange={(v) => set({ sigma: v })}
            min={0}
            max={0.5}
            ladder={[0.05, 0.1, 0.2]}
            slider={false}
          />
          <NumberField
            label="training steps"
            value={steps}
            onChange={(v) => set({ steps: v })}
            min={10}
            max={2000}
            integer
            ladder={[200, 600, 1200]}
            slider={false}
          />
          <NumberField
            label="Adam step size"
            value={rate}
            onChange={(v) => set({ rate: v })}
            min={1e-4}
            max={0.1}
            ladder={[0.003, 0.01, 0.03]}
            slider={false}
          />
          <NumberField label="data seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={999} integer />
          <div className="w-full">
            <Player controller={playback} stamp={(a) => `step ${run.checkpoints[a]?.step ?? 0}`} />
          </div>
        </>
      }
    >
      <div className="flex flex-col gap-4">
        <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
          <BoundaryMap
            problem={problem}
            grid={MOONS_GRID}
            box={MOONS_BOX}
            values={maps?.student ?? null}
            title="student θ"
          />
          <BoundaryMap
            problem={problem}
            grid={MOONS_GRID}
            box={MOONS_BOX}
            values={maps?.teacher ?? null}
            title="teacher θ′ (EMA of the student)"
          />
        </div>
        <ResponsiveChart aspect={720 / PANEL} narrowAspect={350 / PANEL} build={build} />
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
          <div>
            <p className="mb-1 text-xs text-muted-foreground">at the checkpoint</p>
            <Readouts
              items={[
                { label: 'step', value: cp ? `${cp.step}${run.done ? '' : ', training…'}` : '…' },
                { label: 'student accuracy', value: percent(cp?.accuracy) },
                { label: 'teacher accuracy', value: percent(cp?.teacherAccuracy) },
              ]}
            />
          </div>
          <div>
            <p className="mb-1 text-xs text-muted-foreground">second half of the run</p>
            <Readouts
              items={[
                { label: 'student mean', value: percent(history.student2.mean) },
                { label: 'student sd (points)', value: sd(history.student2.sd) },
                { label: 'teacher mean', value: percent(history.teacher2.mean) },
                { label: 'teacher sd (points)', value: sd(history.teacher2.sd) },
              ]}
            />
          </div>
        </div>
      </div>
    </FigureFrame>
  )
}
