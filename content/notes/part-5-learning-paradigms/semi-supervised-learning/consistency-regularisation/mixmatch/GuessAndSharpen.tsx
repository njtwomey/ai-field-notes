import { useCallback, useMemo } from 'react'
import { div, log, softmax, tensor, toFlat } from 'omai-engine/tensor'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, Player, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { BoundaryMap, classColour, MOON_NAMES } from '../_shared/BoundaryMap'
import {
  byClass,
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

const EVERY = 10
const Q = Array.from({ length: 101 }, (_, k) => k / 100)

/**
 * MixMatch's sharpening p_k^(1/T) / Σ_j p_j^(1/T) of the two-class rows [1 − q, q], as a softmax of log p / T; the
 * second entry of each row. For K = 2 sharpening is invertible: sharpening at temperature 1/T recovers the average
 * guess q̄ behind a sharpened value.
 */
function sharpened(q: readonly number[], T: number): number[] {
  const rows = tensor(q.map((v) => [1 - v, v]))
  return toFlat(softmax(div(log(rows), T), 1)).filter((_, j) => j % 2 === 1)
}

/**
 * MixMatch on two moons with eight labels: the sharpening map from averaged guesses to targets, the targets of the
 * unlabelled points at a checkpoint, and the boundary trained with or without mixup.
 */
export function GuessAndSharpen() {
  const t = useTokens()
  const { values, set } = useParams({
    temperature: 0.5,
    alpha: 0.75,
    copies: 2,
    weight: 30,
    steps: 600,
    rate: 0.01,
    seed: 2,
  })
  const { temperature, alpha, copies, weight, steps, rate, seed } = values
  const problem = useMemo(() => moonsProblem(seed), [seed])
  const setup = useMemo<RunSetup>(
    () => ({
      problem,
      method: { kind: 'mixmatch', temperature, alpha, augmentations: copies },
      steps,
      rate,
      weight,
      rampUp: Math.round(steps / 3),
      weak: 0.1,
      strong: 0.1,
      seed,
      every: EVERY,
    }),
    [problem, temperature, alpha, copies, steps, rate, weight, seed],
  )
  const run = useSlicedRun(setup, consistencyRun)
  const { playback, at } = useCheckpointPlayer(setup, run.checkpoints.length)
  const cp = run.checkpoints[at]
  const net = useMemo(() => classifier(2), [])

  const view = useMemo(() => {
    if (!cp) return null
    const values = field(net, cp.state.params, MOONS_GRID, 2)
    const has = cp.step > 0
    const guessed = Int32Array.from(cp.state.pseudo, (c) => (has ? c : -1))
    // Each point's averaged guess and sharpened target for class "inner moon".
    const target = Array.from({ length: problem.unlabelled.length }, (_, i) => cp.state.targets[2 * i + 1])
    const average = sharpened(target, 1 / temperature)
    let confident = 0
    target.forEach((s) => (confident += Math.max(s, 1 - s) > 0.95 ? 1 : 0))
    return { values, guessed, target, average, has, confident: confident / target.length }
  }, [cp, net, problem, temperature])

  const layers = useMemo(
    () =>
      view?.has
        ? [
            points(
              [0, 1].map((c) => ({
                name: `target: ${MOON_NAMES[c]}`,
                ...byClass(problem.unlabelled, view.guessed, c),
                colour: classColour(t, c),
                size: 5,
              })),
            ),
          ]
        : [],
    [view, problem, t],
  )

  const curve = useMemo(() => sharpened(Q, temperature), [temperature])
  const buildMap = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'no sharpening ($T = 1$)', x: [0, 1], y: [0, 1], colour: t.muted, dash: 'dashed', width: 1 },
            { name: `sharpening at $T$ = ${temperature}`, x: Q, y: curve, colour: t.fg },
          ]),
          ...(view?.has
            ? [points([{ name: 'unlabelled points', x: view.average, y: view.target, colour: t.tab2, size: 5 }])]
            : []),
        ],
        {
          figure: fig,
          aspect: 'equal',
          title: 'sharpening',
          x: { label: 'averaged guess $\\bar{q}$ (inner moon)', limits: [0, 1] },
          y: { label: 'sharpened target', limits: [0, 1] },
        },
      ),
    [curve, temperature, view, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Guessing and sharpening labels in MixMatch"
      caption={`Two moons with 8 labelled points (large marks) and 192 unlabelled ones; two hidden layers of 32 tanh units, trained full batch with Adam. At every step each unlabelled point gets $K'$ copies with Gaussian jitter of sd 0.1; the network's predictions on the copies are averaged into a guess $\\bar{q}$ and sharpened with temperature $T$ into the target. Labelled and unlabelled copies are then shuffled together and mixed pairwise with mixup weight $\\lambda' = \\max(\\lambda, 1 - \\lambda)$, $\\lambda \\sim \\mathrm{Beta}(\\alpha, \\alpha)$; the loss is the cross-entropy on the mixed labelled copies plus the unlabelled weight times the squared error on the mixed unlabelled ones. That weight ramps up over the first third of training. Left: the boundary at the player's checkpoint and each unlabelled point coloured by the class of its target. Right: the sharpening map for the chosen $T$ (curve), with the unlabelled points' guesses and targets at the checkpoint; $T = 1$ is the identity (dashed). On this two-dimensional problem the run with $\\alpha = 0$ and $T = 1$ does best; the note explains why.`}
      playback={playback}
      controls={
        <>
          <NumberField
            label="sharpening temperature $T$"
            value={temperature}
            onChange={(v) => set({ temperature: v })}
            min={0.05}
            max={1}
            step={0.05}
          />
          <NumberField
            label="mixup $\alpha$ (0: no mixup)"
            value={alpha}
            onChange={(v) => set({ alpha: v })}
            min={0}
            max={4}
            ladder={[0, 0.3, 0.75]}
          />
          <NumberField
            label="augmentations per point $K'$"
            value={copies}
            onChange={(v) => set({ copies: v })}
            min={1}
            max={8}
            integer
            ladder={[1, 2, 4]}
          />
          <NumberField
            label="unlabelled weight $\lambda_U$"
            value={weight}
            onChange={(v) => set({ weight: v })}
            min={0}
            max={200}
            ladder={[10, 30, 75]}
          />
          <NumberField
            label="training steps"
            value={steps}
            onChange={(v) => set({ steps: v })}
            min={10}
            max={2000}
            integer
            ladder={[200, 600, 1200]}
          />
          <NumberField
            label="Adam step size"
            value={rate}
            onChange={(v) => set({ rate: v })}
            min={1e-4}
            max={0.1}
            ladder={[0.003, 0.01, 0.03]}
          />
          <NumberField label="data seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={999} integer />
          <div className="w-full">
            <Player controller={playback} stamp={(a) => `step ${run.checkpoints[a]?.step ?? 0}`} />
          </div>
        </>
      }
      readouts={[
        { label: 'step', value: cp ? `${cp.step}${run.done ? '' : ', training…'}` : '…' },
        { label: 'accuracy on unlabelled points', value: percent(cp?.accuracy) },
        { label: 'targets with the right class', value: percent(cp?.state.pseudoAccuracy) },
        { label: 'targets above 0.95', value: percent(view?.has ? view.confident : undefined) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-[3fr_2fr]">
        <BoundaryMap
          problem={problem}
          grid={MOONS_GRID}
          box={MOONS_BOX}
          values={view?.values ?? null}
          hideUnlabelled={Boolean(view?.has)}
          title="targets on the plane"
          layers={layers}
        />
        <ResponsiveChart className="min-w-0" aspect={1.05} narrowAspect={1.05} build={buildMap} />
      </div>
    </FigureFrame>
  )
}
