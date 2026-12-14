import { useCallback, useEffect, useMemo, useState } from 'react'
import { band, cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  Player,
  ResponsiveChart,
  Toggle,
  useJob,
  useParams,
  usePlayback,
  useTokens,
  type JobStage,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Button } from '@/components/ui/button'
import { contentStage } from '@/workers/stage'
import { meanCurve } from '../_shared/learning-curves'
import {
  classicalPolicies,
  HORIZON,
  meanReturn,
  phaseCurve,
  policyFromJson,
  rollout,
  testStarts,
  type Method,
} from '../_shared/pendulum-control'
import type { PendulumInput, PendulumRun } from './pendulum-runs.stage'

const METHODS: readonly { key: Method; label: string; weight: number }[] = [
  { key: 'ddpg', label: 'DDPG', weight: 1 },
  { key: 'td3', label: 'TD3', weight: 1.2 },
  { key: 'sac', label: 'SAC', weight: 1.8 },
]
const BINS = 30
const KEEP = inBox([-Math.PI, Math.PI], [-8, 8])
type Runs = Partial<Record<Method, PendulumRun[]>>
type Settings = { readonly steps: number; readonly seeds: number; readonly seed: number }
const labelOf = (key: Method) => METHODS.find((m) => m.key === key)?.label ?? key
const fmt = (v: number) => (Number.isFinite(v) ? formatNumber(Math.round(v)) : '–')

/**
 * DDPG, TD3 and soft actor-critic on Pendulum-v1, trained on demand in the stage worker one method at a time, against
 * two classical controllers: the phase portrait of each policy from a draggable start, and the learning curves.
 */
export function ContinuousControl() {
  const t = useTokens()
  const { values, set } = useParams({
    steps: 6000,
    seeds: 1,
    seed: 1,
    theta0: 3.14,
    omega0: 0,
    ddpg: true as boolean,
    td3: true as boolean,
    sac: true as boolean,
  })
  const { steps, seeds, seed, theta0, omega0 } = values
  const colour: Record<Method, string> = useMemo(() => ({ ddpg: t.tab1, td3: t.tab2, sac: t.tab0 }), [t])

  // Nothing trains until the button is pressed; the runs finished so far are kept with the settings they used.
  const [trained, setTrained] = useState<Settings | null>(null)
  const [shown, setShown] = useState<{ settings: Settings | null; runs: Runs }>({ settings: null, runs: {} })
  const stages = useMemo(
    () =>
      trained === null
        ? []
        : METHODS.map(({ key, weight }): JobStage => {
            const block = contentStage<Runs | undefined, PendulumRun[]>({
              name: `training ${key}`,
              module: 'continuous-control-on-a-pendulum/pendulum-runs',
              fn: 'pendulumRuns',
              input: (): PendulumInput => ({
                method: key,
                steps: trained.steps,
                seeds: trained.seeds,
                firstSeed: trained.seed,
              }),
            })
            return {
              name: block.name,
              weight,
              run: async (prev: Runs | undefined, ctx) => {
                const runs = await block.run(prev, ctx)
                const next: Runs = { ...(prev ?? {}), [key]: runs }
                if (!ctx.cancelled()) setShown({ settings: trained, runs: next })
                return next
              },
            }
          }),
    [trained],
  )
  const job = useJob<Runs>({ stages, inputs: [stages], active: trained !== null })
  const running = trained !== null && job.phase === 'running'
  const shownSteps = shown.settings?.steps ?? steps

  const classical = useMemo(() => classicalPolicies(), [])
  const starts = useMemo(() => testStarts(10), [])
  const classicalTest = useMemo(
    () => ({ swingUp: meanReturn(classical.swingUp, starts), lqr: meanReturn(classical.lqr, starts) }),
    [classical, starts],
  )
  // The greedy policy of each method's first run, revived on the page from its actor.
  const learned = useMemo(
    () =>
      METHODS.flatMap(({ key }) => {
        const run = shown.runs[key]?.[0]
        return run && run.actor !== null ? [{ key, policy: policyFromJson(key, run.actor) }] : []
      }),
    [shown],
  )
  const paths = useMemo(() => {
    const start: [number, number] = [theta0, omega0]
    return {
      swingUp: rollout(classical.swingUp, start),
      lqr: rollout(classical.lqr, start),
      learned: learned.map((l) => ({ key: l.key, path: rollout(l.policy, start) })),
    }
  }, [classical, learned, theta0, omega0])

  // One frame a step of 0.05 s: the states at steps 0..HORIZON.
  const playback = usePlayback(HORIZON + 1, { fps: 60 })
  const { pause, seek } = playback
  // A new start or newly trained policies open at step 0.
  useEffect(() => {
    pause()
    seek(0)
  }, [paths, pause, seek])
  const now = playback.frame

  const buildPhase = useCallback(
    (fig: Figure) => {
      const upTo = (p: { theta: readonly number[]; omega: readonly number[] }) =>
        phaseCurve(p.theta.slice(0, now + 1), p.omega.slice(0, now + 1))
      const head = (p: { theta: readonly number[]; omega: readonly number[] }) => {
        const k = Math.min(now, p.theta.length - 1)
        return { x: [p.theta[k] ?? 0], y: [p.omega[k] ?? 0] }
      }
      const shownLearned = paths.learned.filter((l) => values[l.key])
      const whole = { width: 1, opacity: 0.2 }
      return cartesian(
        [
          lines([
            {
              name: 'energy swing-up + LQR, whole episode',
              ...phaseCurve(paths.swingUp.theta, paths.swingUp.omega),
              colour: t.fg,
              dash: 'dashed',
              ...whole,
            },
            {
              name: 'LQR alone, whole episode',
              ...phaseCurve(paths.lqr.theta, paths.lqr.omega),
              colour: t.muted,
              dash: 'dotted',
              ...whole,
            },
            ...shownLearned.map((l) => ({
              name: `${labelOf(l.key)}, whole episode`,
              ...phaseCurve(l.path.theta, l.path.omega),
              colour: colour[l.key],
              ...whole,
            })),
            { name: 'energy swing-up + LQR', ...upTo(paths.swingUp), colour: t.fg, dash: 'dashed', width: 1.5 },
            { name: 'LQR alone', ...upTo(paths.lqr), colour: t.muted, dash: 'dotted', width: 1.5 },
            ...shownLearned.map((l) => ({
              name: labelOf(l.key),
              ...upTo(l.path),
              colour: colour[l.key],
              width: 1.8,
            })),
          ]),
          points([{ name: 'upright at rest', x: [0], y: [0], colour: t.fg, symbol: 'diamond', size: 12 }]),
          points([
            { name: 'swing-up + LQR now', ...head(paths.swingUp), colour: t.fg, size: 7 },
            { name: 'LQR alone now', ...head(paths.lqr), colour: t.muted, size: 7 },
            ...shownLearned.map((l) => ({
              name: `${labelOf(l.key)} now`,
              ...head(l.path),
              colour: colour[l.key],
              size: 7,
            })),
          ]),
          points([
            { x: [theta0], y: [omega0], colour: t.fg, symbol: 'none', labels: ['start'], labelOffset: [8, -12] },
          ]),
        ],
        {
          figure: fig,
          title: 'phase portrait from the start',
          x: { label: 'angle $\\theta$ from upright (rad)', limits: [-Math.PI, Math.PI] },
          y: { label: 'angular velocity $\\dot{\\theta}$ (rad/s)', limits: [-8, 8] },
        },
      )
    },
    [paths, values, theta0, omega0, colour, now, t],
  )

  const curves = useMemo(
    () =>
      METHODS.map(({ key }) => ({ key, mean: meanCurve(shown.runs[key] ?? [], shownSteps, BINS, 0) })).filter(
        (c) => c.mean.x.length > 0 && values[c.key],
      ),
    [shown, shownSteps, values],
  )
  const buildCurves = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'energy swing-up + LQR',
              x: [0, shownSteps],
              y: [classicalTest.swingUp, classicalTest.swingUp],
              colour: t.fg,
              dash: 'dashed',
            },
          ]),
          ...(curves.length === 0
            ? []
            : [
                band(
                  curves.map((c) => ({
                    name: `${labelOf(c.key)}, 95% interval`,
                    x: c.mean.x,
                    lower: c.mean.lower,
                    upper: c.mean.upper,
                    colour: colour[c.key],
                    opacity: 0.15,
                  })),
                ),
                lines(
                  curves.map((c) => ({
                    name: labelOf(c.key),
                    x: c.mean.x,
                    y: c.mean.value,
                    colour: colour[c.key],
                    width: 2.5,
                  })),
                ),
              ]),
        ],
        {
          figure: fig,
          title: 'learning curves',
          x: { label: 'environment steps', limits: [0, shownSteps] },
          y: { label: 'episode return', limits: [-2000, 0] },
        },
      ),
    [curves, classicalTest, shownSteps, colour, t],
  )

  const testOf = (key: Method) => {
    const runs = shown.runs[key]
    if (!runs || runs.length === 0) return running ? 'training…' : 'not trained'
    const fromStart = paths.learned.find((l) => l.key === key)?.path.total ?? NaN
    return `${fmt(runs.reduce((a, r) => a + r.testReturn, 0) / runs.length)} (from the start: ${fmt(fromStart)})`
  }

  return (
    <FigureFrame
      width="fill"
      height="auto"
      playback={playback}
      title="Swinging up a pendulum: three actor-critics and two controllers"
      caption={`Pendulum-v1: a pole driven by a torque $u$ in $[-2, 2]$ must swing up from hanging and balance upright; each of the 200 steps of an episode costs $\\theta^2 + 0.1 \\dot{\\theta}^2 + 0.001 u^2$, so the return is at most 0. Left: the path in the $(\\theta, \\dot{\\theta})$ plane of each policy from the start, which can be dragged; $\\theta = \\pm\\pi$ is hanging down. The dashed path is the hand-designed controller that pumps energy into the swing and hands over to LQR near upright; the dotted path is LQR alone, which saturates and fails from far below. Play to watch each policy's state (dots) travel its path over the 10 s episode, with the whole paths faint. Press Train to train DDPG, TD3 and SAC (actors and critics of two hidden layers of 32 units) in the site worker, one method after another; 6,000 steps of all three take about 40 s on a laptop (${running ? `training: ${Math.round(job.progress * 100)}%` : shown.settings ? 'done' : 'not started'}). Right: the mean episode return over seeds during training, with a 95% bootstrap band, against the swing-up controller's mean return over ten seeded starts (dashed). The readouts give each final greedy policy's mean return over those starts.`}
      controls={
        <>
          <NumberField
            label="environment steps per run"
            value={steps}
            onChange={(v) => set({ steps: v })}
            min={1000}
            max={30000}
            integer
            ladder={[2000, 4000, 6000, 10000, 20000]}
          />
          <NumberField
            label="seeds"
            value={seeds}
            onChange={(v) => set({ seeds: v })}
            min={1}
            max={5}
            integer
            ladder={[1, 2, 3, 5]}
          />
          <NumberField label="first seed" value={seed} onChange={(v) => set({ seed: v })} min={0} max={999} integer />
          <Button size="sm" disabled={running} onClick={() => setTrained({ steps, seeds, seed })}>
            {running ? 'Training…' : 'Train'}
          </Button>
          <div className="w-full">
            <Player controller={playback} stamp={(f) => `$t$ = ${(f * 0.05).toFixed(2)} s`} />
          </div>
          {METHODS.map(({ key, label: name }) => (
            <Toggle
              key={key}
              label={name}
              value={values[key]}
              onChange={(v) => set({ [key]: v } as Partial<typeof values>)}
            />
          ))}
        </>
      }
      readouts={[
        {
          label: 'swing-up + LQR: mean return, from the start',
          value: `${fmt(classicalTest.swingUp)}, ${fmt(paths.swingUp.total)}`,
        },
        {
          label: 'LQR alone: mean return, from the start',
          value: `${fmt(classicalTest.lqr)}, ${fmt(paths.lqr.total)}`,
        },
        ...METHODS.map(({ key, label: name }) => ({
          label: `${name}: mean return of the final policy`,
          value: testOf(key),
        })),
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2" style={{ opacity: running ? 0.75 : 1 }}>
        <ResponsiveChart
          aspect={1.1}
          build={buildPhase}
          overlay={
            <DraggablePoints
              points={[[theta0, omega0]]}
              labels={['start']}
              colour={t.tab3}
              constrain={KEEP}
              onChange={(pts) => {
                const q = pts[0]
                if (q) set({ theta0: Number(q[0].toFixed(2)), omega0: Number(q[1].toFixed(2)) })
              }}
            />
          }
        />
        <ResponsiveChart aspect={1.1} build={buildCurves} />
      </div>
    </FigureFrame>
  )
}
