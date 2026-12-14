import { useCallback, useMemo } from 'react'
import { changingMazeTruth } from 'omai-engine/environments'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { worldView } from 'omai-render/gym'
import {
  FigureFrame,
  NumberField,
  ResponsiveChart,
  SceneView,
  SeedInput,
  useJob,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import type { ChangingMazeInput, ChangingMazeResult } from '../_shared/dyna.stage'
import { useLastResult } from '../_shared/figure-hooks'

type Kind = 'blocking' | 'shortcut'
const KINDS: { value: Kind; label: string }[] = [
  { value: 'blocking', label: 'blocking maze (the gap moves at step 1000)' },
  { value: 'shortcut', label: 'shortcut maze (a second gap opens at step 3000)' },
]
const STEPS: Record<Kind, number> = { blocking: 3000, shortcut: 6000 }

/** Dyna-Q against Dyna-Q+ on a maze that changes: cumulative reward against time steps. */
export function ChangingMaze() {
  const t = useTokens()
  const { values, set } = useParams({ kind: 'shortcut' as Kind, n: 10, kappa: 0.001, runs: 5, seed: 1 })
  const { kind, n, kappa, runs, seed } = values
  const truth = useMemo(() => changingMazeTruth(kind), [kind])
  const scenes = useMemo(() => truth.worlds.map((w) => worldView(w, {})), [truth])
  const job = useJob<ChangingMazeResult>({
    inputs: [kind, n, kappa, runs, seed],
    stages: [
      contentStage<undefined, ChangingMazeResult>({
        name: 'training both agents',
        module: 'model-based-and-offline/_shared/dyna',
        fn: 'changingMazeStudy',
        input: (): ChangingMazeInput => ({ kind, n, kappa, runs, seed, steps: STEPS[kind] }),
      }),
    ],
  })
  const result = useLastResult(job.phase === 'done' ? job.result : undefined)
  const shown = result?.input.kind ?? kind
  const change = changingMazeTruth(shown).changeAt
  const top = result ? Math.max(10, ...result.dynaQ, ...result.dynaQPlus) * 1.05 : 10

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        result
          ? [
              lines([
                {
                  name: 'maze changes',
                  x: [change, change],
                  y: [0, top],
                  colour: t.muted,
                  dash: 'dashed',
                  width: 1.5,
                },
                { name: 'Dyna-Q', x: result.t, y: result.dynaQ, colour: t.tab0, width: 2 },
                {
                  name: `Dyna-Q+ ($\\kappa = ${result.input.kappa}$)`,
                  x: result.t,
                  y: result.dynaQPlus,
                  colour: t.tab1,
                  width: 2,
                },
              ]),
            ]
          : [],
        {
          figure: fig,
          title: `cumulative reward, mean of ${result?.input.runs ?? runs} runs`,
          x: { label: 'time steps', limits: [0, STEPS[shown]] },
          y: { label: 'goals reached', limits: [0, top] },
        },
      ),
    [result, change, top, shown, runs, t],
  )

  const status =
    job.phase === 'running'
      ? `training… ${Math.round(100 * job.progress)}%`
      : job.phase === 'error'
        ? `failed: ${String(job.error)}`
        : 'ready'

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Dyna-Q and Dyna-Q+ when the maze changes"
      caption="Sutton and Barto's changing mazes (Examples 8.2 and 8.3): reward 1 at the goal G and 0 otherwise, the clock running across episodes. In the blocking maze the gap in the wall moves from the right end to the left end at step 1000, so the learned path is cut. In the shortcut maze a second gap opens at the right end at step 3000 while the long way stays open. Both agents plan $n$ steps per real step with step size 1, discount 0.95 and $\varepsilon = 0.1$. Dyna-Q+ adds the bonus $\kappa \sqrt{\tau}$ to the modelled reward of a pair untried for $\tau$ steps, and plans untried actions of visited states as staying put with reward 0. Top: the layout before and after the change. Bottom: goals reached so far. A steeper curve is a shorter path."
      controls={
        <>
          <Select label="maze" value={kind} options={KINDS} onChange={(v) => set({ kind: v })} />
          <NumberField
            label="planning steps $n$"
            value={n}
            onChange={(v) => set({ n: v })}
            min={0}
            max={100}
            step={1}
            integer
            ladder={[5, 10, 50]}
          />
          <NumberField
            label="bonus $\kappa$"
            value={kappa}
            onChange={(v) => set({ kappa: v })}
            min={0}
            max={0.05}
            step={0.0001}
            ladder={[0.0001, 0.001, 0.01]}
          />
          <NumberField
            label="runs averaged"
            value={runs}
            onChange={(v) => set({ runs: v })}
            min={1}
            max={20}
            step={1}
            integer
            ladder={[1, 5, 10]}
          />
          <SeedInput value={seed} onChange={(v) => set({ seed: v })} />
        </>
      }
      readouts={[
        { label: 'status', value: status },
        { label: 'shortest path before / after', value: `${truth.shortest[0]} / ${truth.shortest[1]} steps` },
        {
          label: 'goals reached at the end (Dyna-Q / Dyna-Q+)',
          value: result
            ? `${formatNumber(result.dynaQ[result.dynaQ.length - 1] ?? 0)} / ${formatNumber(result.dynaQPlus[result.dynaQPlus.length - 1] ?? 0)}`
            : '…',
        },
      ]}
    >
      <div className="flex flex-col gap-3">
        <div className="grid grid-cols-2 gap-3">
          {['before the change', 'after the change'].map((label, i) => (
            <figure key={label} className="flex flex-col gap-1">
              <figcaption className="text-sm text-muted-foreground">{label}</figcaption>
              <div role="img" aria-label={`The ${kind} maze ${label}`}>
                <SceneView scene={scenes[i]!} className="mx-auto h-auto w-full max-w-xs" />
              </div>
            </figure>
          ))}
        </div>
        <ResponsiveChart aspect={720 / 280} narrowAspect={1.4} build={build} />
      </div>
    </FigureFrame>
  )
}
