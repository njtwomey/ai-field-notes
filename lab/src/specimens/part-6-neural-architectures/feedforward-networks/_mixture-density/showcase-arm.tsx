/**
 * Showcase: inverse kinematics of a two-link arm. A squared-error MLP and a mixture density network trained side by
 * side in the page's worker (`mdn-run.ts`, composed from omai-engine) to predict the joint angles from the hand
 * position. Dragging the target draws the two most probable configurations of the MDN against the squared-error
 * network's single blended one. The arms and the true solutions are the arm's own geometry.
 */
import { useCallback, useMemo, useState } from 'react'
import { cartesian, heatmap, lines, points, type Layer } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  ControlPanel,
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  Player,
  ResponsiveChart,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { TrainBar, useWorkerRun } from '../../_shared/worker-run'
import { TrainingCurves } from './curves'
import {
  ARM_BOX,
  ARM_LENGTHS,
  armJoints,
  armSolutions,
  mdnData,
  meanAt,
  mixtureAt,
  mixtureModes,
  rowLogDensity,
  type MdnRun,
  type MdnRunInput,
} from './mdn-run'
import { createWorker, f3, methodOf, OPTIMISERS, SLOT, useCheckpoint, useNetworks, type Optimiser } from './shared'

type Tok = ReturnType<typeof useTokens>
const tab = (t: Tok, k: number) => [t.tab0, t.tab1, t.tab2, t.tab3, t.tab4, t.tab5, t.tab6, t.tab7][k % 8]

const DATA_SEED = 1
const N = 600
const grid = (lo: number, hi: number, n: number) => Array.from({ length: n }, (_, i) => lo + ((hi - lo) * i) / (n - 1))
const T1 = grid(-0.4, 2.2, 66)
const T2 = grid(-2.8, 2.8, 71)
/** Every (θ₁, θ₂) of the grid, θ₁ fastest (rows of the heatmap are θ₂). */
const ANGLES = T2.flatMap((b) => T1.map((a) => [a, b]))
const LOG_SPAN = 12
const P1: [number, number] = [-0.9, 1.4]
const P2: [number, number] = [-0.7, 1.4]
const NOISES: readonly { value: number; label: string }[] = [0.005, 0.01, 0.03].map((v) => ({
  value: v,
  label: String(v),
}))

/** The arm drawn as a polyline: shoulder, elbow, hand. */
function armLine(angles: readonly number[]) {
  const { elbow, hand } = armJoints(angles)
  return { x: [0, elbow[0], hand[0]], y: [0, elbow[1], hand[1]], hand }
}

export function ArmShowcase() {
  const t = useTokens()
  const { values, set } = useParams({
    noise: 0.01,
    components: 3,
    width: 24,
    optimiser: 'adam' as Optimiser,
    stepSize: 0.01,
    memory: 10,
    steps: 1500,
    seed: 1,
  })
  const settings: MdnRunInput = {
    data: { problem: 'arm', n: N, noise: values.noise, seed: DATA_SEED },
    components: values.components,
    hidden: [values.width, values.width],
    method: methodOf(values.optimiser, values.stepSize, values.memory),
    steps: values.steps,
    seed: values.seed,
  }
  const trained = useWorkerRun<MdnRunInput, MdnRun>(settings, (s) => s, createWorker)
  const run = trained.shown?.result ?? null
  const shown = trained.shown?.settings ?? settings
  const nets = useNetworks(run)
  const { shot, playback, pickStep, stamp } = useCheckpoint(run)

  const noise = shown.data.noise
  const data = useMemo(() => mdnData({ problem: 'arm', n: N, noise, seed: DATA_SEED }), [noise])
  const hands = useMemo(() => ({ x: data.x.map((r) => r[0] ?? 0), y: data.x.map((r) => r[1] ?? 0) }), [data])

  // The target: a draggable hand position.
  const [target, setTarget] = useState<[number, number]>([0.55, 0.75])
  const solutions = useMemo(() => armSolutions(target), [target])

  const answer = useMemo(() => {
    if (!nets || !shot || !run) return null
    const mix = mixtureAt(nets, shot.mixture, [target], run)
    const row = { weights: mix.weights[0] ?? [], means: mix.means[0] ?? [], scales: mix.scales[0] ?? [] }
    const modes = mixtureModes(row).slice(0, 2)
    const blended = meanAt(nets, shot.mean, [target], run)[0] ?? [Number.NaN, Number.NaN]
    // log p(θ | target) on the grid of angles, relative to its maximum and cut at −LOG_SPAN: the peaks are too narrow
    // for the density itself to show.
    const lp = rowLogDensity(row, ANGLES)
    const top = Math.max(...lp)
    const z = T2.map((_, i) => T1.map((_, j) => Math.max(-LOG_SPAN, (lp[i * T1.length + j] ?? -Infinity) - top)))
    return { modes, blended, z }
  }, [nets, shot, run, target])

  const miss = (angles: readonly number[] | undefined) => {
    if (!angles) return Number.NaN
    const { hand } = armLine(angles)
    return Math.hypot(hand[0] - target[0], hand[1] - target[1])
  }
  const title = !run ? (trained.running ? 'training…' : 'press Train to start') : undefined

  const buildArms = useCallback(
    (fig: Figure) => {
      const layers: Layer[] = [
        points([{ name: 'hand positions', ...hands, colour: t.muted, size: 3, opacity: 0.5, outline: false }]),
        lines(
          solutions.map((s) => ({
            name: 'true solutions',
            ...armLine(s),
            colour: t.fg,
            width: 1,
            dash: 'dashed' as const,
          })),
        ),
      ]
      if (answer)
        layers.push(
          lines([
            ...answer.modes.map((m, i) => ({
              name: `MDN mode ${i + 1}`,
              ...armLine(m.value),
              colour: tab(t, i === 0 ? SLOT.mdn : SLOT.second),
              width: 3,
              markers: true,
            })),
            {
              name: 'squared-error network',
              ...armLine(answer.blended),
              colour: tab(t, SLOT.mean),
              width: 3,
              markers: true,
            },
          ]),
        )
      return cartesian(layers, {
        figure: fig,
        aspect: 'equal',
        legend: false,
        title: title ?? 'arms reaching for the target',
        x: { label: 'p₁', limits: P1 },
        y: { label: 'p₂', limits: P2 },
      })
    },
    [hands, solutions, answer, title, t],
  )

  const buildAngles = useCallback(
    (fig: Figure) => {
      const layers: Layer[] = []
      if (answer)
        layers.push(
          heatmap(answer.z, {
            x: T1,
            y: T2,
            ramp: 'blues',
            range: [-LOG_SPAN, 0],
            label: 'log p(θ | target) − max',
            opacity: 0.7,
          }),
        )
      const [a0, a1] = ARM_BOX.t1
      const [b0, b1] = ARM_BOX.t2
      layers.push(
        lines([{ name: 'prior box', x: [a0, a1, a1, a0, a0], y: [b0, b0, b1, b1, b0], colour: t.fg, width: 1 }]),
      )
      if (solutions.length > 0)
        layers.push(
          points([
            {
              name: 'true solutions',
              x: solutions.map((s) => s[0] ?? 0),
              y: solutions.map((s) => s[1] ?? 0),
              colour: t.fg,
              size: 8,
            },
          ]),
        )
      if (answer && answer.modes.length > 0)
        layers.push(
          points([
            {
              name: 'MDN modes',
              x: answer.modes.map((m) => m.value[0] ?? 0),
              y: answer.modes.map((m) => m.value[1] ?? 0),
              colour: tab(t, SLOT.mdn),
              size: 7,
            },
          ]),
        )
      if (answer)
        layers.push(
          points([
            {
              name: 'squared-error network',
              x: [answer.blended[0] ?? 0],
              y: [answer.blended[1] ?? 0],
              colour: tab(t, SLOT.mean),
              size: 7,
            },
          ]),
        )
      return cartesian(layers, {
        figure: fig,
        legend: false,
        title: title ?? 'MDN log p(θ | target) over the angles',
        x: { label: 'θ₁ shoulder', limits: [T1[0] ?? 0, T1[T1.length - 1] ?? 1] },
        y: { label: 'θ₂ elbow', limits: [T2[0] ?? 0, T2[T2.length - 1] ?? 1] },
      })
    },
    [answer, solutions, title, t],
  )

  const h = run?.history
  const hi = h && shot ? h.step.indexOf(shot.step) : -1
  const status = trained.running
    ? `${Math.round(trained.progress * shown.steps)} / ${shown.steps} steps`
    : run
      ? `${run.steps} steps trained`
      : ''

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Two-link arm: the elbow can bend either way"
      purpose="Predict the joint angles that put the hand at a target. Most targets are reached with the elbow bent either way; the squared-error network averages the two answers into an arm that reaches neither, while the MDN proposes both."
      playback={playback}
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · data" columns={1}>
            <Select
              label="noise sd on the hand position"
              value={values.noise}
              options={NOISES}
              onChange={(v) => set({ noise: v })}
            />
          </ControlPanel>
          <ControlPanel title="2 · networks (same body)" columns={2}>
            <NumberField
              label="MDN components K"
              value={values.components}
              onChange={(v) => set({ components: v })}
              min={1}
              max={8}
              step={1}
              integer
              ladder={[1, 2, 3, 4, 6]}
            />
            <NumberField
              label="hidden width (two tanh layers)"
              value={values.width}
              onChange={(v) => set({ width: v })}
              min={4}
              max={48}
              step={1}
              integer
              ladder={[16, 24, 32]}
            />
          </ControlPanel>
          <ControlPanel title="3 · optimiser (full batch)" columns={2}>
            <Select
              label="optimiser"
              value={values.optimiser}
              options={OPTIMISERS}
              onChange={(v) => set({ optimiser: v })}
            />
            {values.optimiser === 'adam' ? (
              <NumberField
                label="step size"
                value={values.stepSize}
                onChange={(v) => set({ stepSize: v })}
                min={1e-5}
                max={1}
                step={1e-5}
                log
                ladder={[0.003, 0.01, 0.03]}
              />
            ) : (
              <NumberField
                label="memory (curvature pairs)"
                value={values.memory}
                onChange={(v) => set({ memory: v })}
                min={1}
                max={50}
                step={1}
                integer
                ladder={[5, 10, 20]}
              />
            )}
          </ControlPanel>
          <ControlPanel title="4 · run" columns={2}>
            <NumberField
              label="steps"
              value={values.steps}
              onChange={(v) => set({ steps: v })}
              min={1}
              max={20000}
              step={1}
              integer
              ladder={[1000, 1500, 2500]}
            />
            <NumberField
              label="seed"
              value={values.seed}
              onChange={(v) => set({ seed: v })}
              min={0}
              max={9999}
              step={1}
              integer
            />
          </ControlPanel>
          <TrainBar run={trained} status={status} />
          <Player controller={playback} stamp={stamp} />
        </div>
      }
      readouts={[
        { label: 'step', value: shot ? String(shot.step) : '—' },
        { label: 'MDN NLL', value: h && hi >= 0 ? f3(h.nll[hi]) : '—' },
        { label: 'squared-error NLL', value: h && hi >= 0 ? f3(h.meanNll[hi]) : '—' },
        { label: 'true solutions', value: String(solutions.length) },
        { label: 'miss: MDN mode 1', value: f3(miss(answer?.modes[0]?.value)) },
        { label: 'miss: MDN mode 2', value: f3(miss(answer?.modes[1]?.value)) },
        { label: 'miss: squared error', value: f3(miss(answer?.blended)) },
      ]}
      caption={`The run in the page's worker (composed from omai-engine): ${N} hand positions of an arm with links ${ARM_LENGTHS[0]} and ${ARM_LENGTHS[1]}, angles uniform on θ₁ ∈ [0, 1.8], θ₂ ∈ [−2.4, 2.4], position noise sd ${noise}; two MLPs with two tanh layers of ${shown.hidden[0]} units, one on the squared error of the angles and one an MDN with K = ${shown.components} diagonal Gaussians over (θ₁, θ₂) (mixtureDensityNll). Left: the hand positions (grey), the true solutions at the target (ink, dashed), the MDN's two most probable modes drawn as arms (orange, green), and the squared-error network's single answer, the average of the two bends, whose hand misses the target (blue). Right: the MDN's log p(θ | target) relative to its maximum (cut ${LOG_SPAN} nats below), with the prior box of the angles, the true solutions (ink), the MDN modes and the squared-error answer between them. Drag the target on the left chart; play the checkpoints from step 0, or drag the step marker on either curve.`}
    >
      <div className="grid grid-cols-1 gap-2 md:grid-cols-2">
        <ResponsiveChart
          aspect={1.1}
          build={buildArms}
          overlay={
            <DraggablePoints
              points={[target]}
              onChange={(ps) => {
                const p = ps[0]
                if (p) setTarget([p[0], p[1]])
              }}
              constrain={inBox(P1, P2)}
              labels={['target']}
            />
          }
        />
        <ResponsiveChart aspect={1.1} build={buildAngles} />
      </div>
      <TrainingCurves run={run} step={shot?.step} onStep={pickStep} steps={shown.steps} />
    </FigureFrame>
  )
}
