import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, Player, ResponsiveChart, Select, useParams, useTokens } from 'omai-render/react'
import { BoundaryMap, classColour, MOON_NAMES } from '../_shared/BoundaryMap'
import type { AnnealingSchedule } from '../_shared/consistency-training'
import {
  byClass,
  classifier,
  consistencyRun,
  field,
  moonsProblem,
  MOONS_BOX,
  MOONS_GRID,
  percent,
  type Checkpoint,
  type RunSetup,
} from '../_shared/consistency-runs'
import { useCheckpointPlayer, useSlicedRun } from '../_shared/figure-helpers'

const EVERY = 5
const PANEL = 250
/** The perturbation of the comparison run: a weak jitter in place of the strong one. */
const WEAK_SD = 0.05
const SCHEDULES: { value: AnnealingSchedule; label: string }[] = [
  { value: 'none', label: 'no annealing' },
  { value: 'log', label: 'log schedule' },
  { value: 'linear', label: 'linear schedule' },
  { value: 'exp', label: 'exp schedule' },
]

/**
 * UDA on two moons with eight labels: the consistency target from the clean point against a strongly perturbed copy,
 * compared with the same run on a weakly perturbed copy, with optional training-signal annealing.
 */
export function StrongAugmentationConsistency() {
  const t = useTokens()
  const { values, set } = useParams({
    strong: 0.3,
    annealing: 'none' as AnnealingSchedule,
    temperature: 0.4,
    confidence: 0.8,
    steps: 400,
    rate: 0.01,
    seed: 2,
  })
  const { strong, annealing, temperature, confidence, steps, rate, seed } = values
  const problem = useMemo(() => moonsProblem(seed), [seed])
  const setup = useMemo<RunSetup>(
    () => ({
      problem,
      method: { kind: 'uda', temperature, confidence, annealing },
      steps,
      rate,
      weight: 1,
      weak: 0,
      strong,
      seed,
      every: EVERY,
    }),
    [problem, temperature, confidence, annealing, steps, rate, strong, seed],
  )
  const weakSetup = useMemo<RunSetup>(() => ({ ...setup, strong: WEAK_SD }), [setup])
  const run = useSlicedRun(setup, consistencyRun)
  const weakRun = useSlicedRun(weakSetup, consistencyRun)
  const { playback, at } = useCheckpointPlayer(setup, run.checkpoints.length)
  const cp = run.checkpoints[at]
  const net = useMemo(() => classifier(2), [])

  const view = useMemo(() => {
    if (!cp) return null
    const used = Int32Array.from(cp.state.pseudo, (c, i) => (cp.step > 0 && cp.state.mask[i] > 0 ? c : -1))
    const unused = Int32Array.from(cp.state.pseudo, (_, i) => (cp.step > 0 && cp.state.mask[i] === 0 ? 0 : -1))
    return { values: field(net, cp.state.params, MOONS_GRID, 2), used, unused }
  }, [cp, net])

  const curves = useMemo(() => {
    const series = (cps: Checkpoint[]) => ({
      step: cps.map((c) => c.step),
      accuracy: cps.map((c) => c.accuracy),
      loss: cps.filter((c) => c.step > 0).map((c) => c.state.unsupervisedLoss),
      lossStep: cps.filter((c) => c.step > 0).map((c) => c.step),
      kept: cps.filter((c) => c.step > 0).map((c) => c.state.labelledKept),
    })
    return { strong: series(run.checkpoints), weak: series(weakRun.checkpoints) }
  }, [run.checkpoints, weakRun.checkpoints])
  const weakEnd = weakRun.done ? weakRun.checkpoints[weakRun.checkpoints.length - 1] : undefined
  const stepNow = cp?.step ?? 0
  const topLoss = Math.max(
    0.05,
    ...curves.strong.loss.filter(Number.isFinite),
    ...curves.weak.loss.filter(Number.isFinite),
  )

  const layers = useMemo(
    () =>
      view && cp && cp.step > 0
        ? [
            points([
              {
                name: 'outside the mask',
                ...byClass(problem.unlabelled, view.unused, 0),
                colour: t.muted,
                size: 4,
                opacity: 0.7,
              },
              ...[0, 1].map((c) => ({
                name: `target: ${MOON_NAMES[c]}`,
                ...byClass(problem.unlabelled, view.used, c),
                colour: classColour(t, c),
                size: 5,
              })),
            ]),
          ]
        : [],
    [view, cp, problem, t],
  )

  const buildAccuracy = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'strong copy', x: curves.strong.step, y: curves.strong.accuracy, colour: t.tab2 },
            { name: 'weak copy', x: curves.weak.step, y: curves.weak.accuracy, colour: t.tab3, dash: 'dashed' },
            { x: [stepNow, stepNow], y: [0.5, 1], colour: t.muted, dash: 'dashed', width: 1 },
          ]),
        ],
        {
          figure: fig,
          title: 'accuracy',
          x: { label: 'step', limits: [0, steps] },
          y: { label: 'accuracy on unlabelled points', limits: [0.5, 1] },
        },
      ),
    [curves, stepNow, steps, t],
  )
  const buildLoss = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'consistency loss, strong', x: curves.strong.lossStep, y: curves.strong.loss, colour: t.tab2 },
            {
              name: 'consistency loss, weak',
              x: curves.weak.lossStep,
              y: curves.weak.loss,
              colour: t.tab3,
              dash: 'dashed',
            },
            {
              name: 'labels kept',
              x: curves.strong.lossStep,
              y: curves.strong.kept,
              colour: t.fg,
              width: 1,
              opacity: 0.45,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'loss and labels kept',
          x: { label: 'step', limits: [0, steps] },
          y: { label: 'consistency loss; share of labels kept', limits: [0, Math.max(1, topLoss)] },
        },
      ),
    [curves, steps, topLoss, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Consistency against a strong perturbation"
      caption={`Two moons with 8 labelled points (large marks) and 192 unlabelled ones; two hidden layers of 32 tanh units, trained full batch with Adam for both runs from the same start. UDA's target for each unlabelled point is the network's prediction at the clean point, sharpened by the temperature τ and kept only where the unsharpened confidence exceeds β; the network is trained to match it on a perturbed copy with Gaussian jitter. The main run uses the strong jitter sd; the comparison run uses a weak jitter of sd ${WEAK_SD}. Left: the main run's boundary, with the points inside the confidence mask coloured by the target's class and the rest grey. Middle: accuracy on the unlabelled points for both runs. Right: the consistency loss for both runs, and the share of labelled points that training-signal annealing keeps in the supervised loss. On the default seed the weak copy leaves the boundary where the labels put it; the strong copy moves it into the gap. Annealing withholds most labels for most of a short run, and on this problem it slows learning.`}
      playback={playback}
      controls={
        <>
          <NumberField
            label="strong jitter sd"
            value={strong}
            onChange={(v) => set({ strong: v })}
            min={0}
            max={0.8}
            ladder={[0.15, 0.3, 0.5]}
            slider={false}
          />
          <Select
            label="training-signal annealing"
            value={annealing}
            options={SCHEDULES}
            onChange={(v) => set({ annealing: v })}
          />
          <NumberField
            label="sharpening temperature τ"
            value={temperature}
            onChange={(v) => set({ temperature: v })}
            min={0.01}
            max={1}
            ladder={[0.4, 0.7, 1]}
            slider={false}
          />
          <NumberField
            label="confidence mask β"
            value={confidence}
            onChange={(v) => set({ confidence: v })}
            min={0}
            max={0.99}
            ladder={[0, 0.6, 0.8]}
            slider={false}
          />
          <NumberField
            label="training steps"
            value={steps}
            onChange={(v) => set({ steps: v })}
            min={10}
            max={2000}
            integer
            ladder={[100, 400, 800]}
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
      readouts={[
        { label: 'step', value: cp ? `${cp.step}${run.done ? '' : ', training…'}` : '…' },
        { label: 'accuracy, strong copy', value: percent(cp?.accuracy) },
        { label: 'accuracy, weak copy, at the end', value: percent(weakEnd?.accuracy) },
        { label: 'points inside the mask', value: percent(cp?.state.maskRate) },
        { label: 'labels kept by annealing', value: percent(cp?.state.labelledKept) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
        <BoundaryMap
          problem={problem}
          grid={MOONS_GRID}
          box={MOONS_BOX}
          values={view?.values ?? null}
          hideUnlabelled={Boolean(cp && cp.step > 0)}
          title="main run"
          layers={layers}
        />
        <ResponsiveChart className="min-w-0" aspect={300 / PANEL} narrowAspect={1} build={buildAccuracy} />
        <ResponsiveChart className="min-w-0" aspect={300 / PANEL} narrowAspect={1} build={buildLoss} />
      </div>
    </FigureFrame>
  )
}
