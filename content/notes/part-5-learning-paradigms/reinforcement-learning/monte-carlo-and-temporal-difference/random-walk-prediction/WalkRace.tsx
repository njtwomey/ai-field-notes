import { useCallback, useEffect, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  useJob,
  useParams,
  usePlayback,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { useLastResult } from '../_shared/figure'
import { trueValues, WALK19 } from '../_shared/random-walk'
import type { RaceInput, RaceResult } from '../_shared/random-walk.stage'

const STATES = Array.from({ length: WALK19.n }, (_, i) => i + 1)
const TRUE = trueValues(WALK19)

/** TD(0), n-step TD, true online TD(λ) and constant-α Monte Carlo on the same episodes of the 19-state random walk. */
export function WalkRace() {
  const t = useTokens()
  const { values, set } = useParams({ alpha: 0.1, n: 4, lambda: 0.8, mcAlpha: 0.02, runs: 20, episodes: 100, seed: 1 })
  const { alpha, n, lambda, mcAlpha, runs, episodes, seed } = values

  const names = useMemo(
    () => ['TD(0)', `$${n}$-step TD`, `true online TD($\\lambda = ${lambda}$)`, 'Monte Carlo'],
    [n, lambda],
  )
  const colours = useMemo(() => [t.tab0, t.tab1, t.tab2, t.tab3], [t])
  const stages = useMemo(() => {
    const input: RaceInput = {
      runs,
      episodes,
      seed,
      entries: [
        { method: { kind: 'n-step', n: 1 }, alpha },
        { method: { kind: 'n-step', n }, alpha },
        { method: { kind: 'td-lambda', lambda, trace: 'dutch' }, alpha },
        { method: { kind: 'monte-carlo' }, alpha: mcAlpha },
      ],
    }
    return [
      contentStage<undefined, RaceResult>({
        name: 'learning',
        module: 'monte-carlo-and-temporal-difference/_shared/random-walk',
        fn: 'walkRace',
        input: () => input,
      }),
    ]
  }, [alpha, n, lambda, mcAlpha, runs, episodes, seed])
  const job = useJob<RaceResult>({ stages, inputs: [alpha, n, lambda, mcAlpha, runs, episodes, seed] })
  const result = useLastResult(job.phase === 'done' ? job.result : undefined)
  const length = result === undefined ? 1 : result.curves[0].length

  const walk = usePlayback(length, { fps: 60 })
  const { pause, seek } = walk
  useEffect(() => {
    pause()
    seek(0)
  }, [result, pause, seek])
  const at = Math.min(walk.frame, length - 1)

  const buildCurves = useCallback(
    (fig: Figure) =>
      cartesian(
        result === undefined
          ? []
          : [
              lines(
                result.curves.map((curve, i) => ({
                  name: names[i],
                  x: curve.map((_, e) => e),
                  y: curve,
                  colour: colours[i],
                })),
              ),
            ],
        {
          figure: fig,
          x: { label: 'episodes', limits: [0, Math.max(length - 1, 1)] },
          y: { label: `RMS error (mean of ${runs} runs)`, limits: [0, 0.6] },
        },
      ),
    [result, names, colours, length, runs],
  )
  const buildEstimates = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'true value', x: STATES, y: TRUE, colour: t.fg, dash: 'dashed' },
            ...(result === undefined
              ? []
              : result.estimates.map((e, i) => ({
                  name: names[i],
                  x: STATES,
                  y: e[Math.min(at, e.length - 1)],
                  colour: colours[i],
                  markers: true,
                }))),
          ]),
        ],
        {
          figure: fig,
          x: { label: 'state', limits: [0.5, WALK19.n + 0.5] },
          y: { label: 'value (first run)', limits: [-1.05, 1.05] },
        },
      ),
    [result, at, names, colours, t.fg],
  )

  const status =
    job.phase === 'running'
      ? ` Computing: ${Math.round(100 * job.progress)}%.`
      : job.phase === 'error'
        ? ` The run failed: ${String(job.error)}.`
        : ''
  const errorAt = (i: number) => (result === undefined ? '…' : formatNumber(result.curves[i][at]))
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Four prediction methods on one random walk"
      caption={`The 19-state random walk starts in the middle, moves left or right with probability ½ and ends with reward −1 off the left end or +1 off the right end; the true values rise in steps of 0.1 from −0.9 to 0.9 (dashed). All four methods start from 0 and learn from the same episodes. Top: the root-mean-squared error over the 19 states after each episode, averaged over the runs. Bottom: the estimates of the first run after the episode marked by the playhead; drag it or use the player. The TD methods share the step size $\\alpha$; Monte Carlo has its own, since its targets are noisier. Computed in your browser.${status}`}
      controls={
        <>
          <NumberField
            label="step size $\alpha$ (TD methods)"
            value={alpha}
            onChange={(v) => set({ alpha: v })}
            min={0.01}
            max={1}
            step={0.01}
            ladder={[0.05, 0.1, 0.2, 0.4]}
          />
          <NumberField
            label="$n$"
            value={n}
            onChange={(v) => set({ n: v })}
            min={2}
            max={64}
            step={1}
            integer
            ladder={[2, 4, 8, 16]}
          />
          <NumberField
            label="$\lambda$"
            value={lambda}
            onChange={(v) => set({ lambda: v })}
            min={0}
            max={1}
            step={0.05}
          />
          <NumberField
            label="step size $\alpha$ (Monte Carlo)"
            value={mcAlpha}
            onChange={(v) => set({ mcAlpha: v })}
            min={0.005}
            max={1}
            step={0.005}
            ladder={[0.01, 0.02, 0.05, 0.1]}
          />
          <NumberField
            label="episodes"
            value={episodes}
            onChange={(v) => set({ episodes: v })}
            min={10}
            max={300}
            step={10}
            integer
            ladder={[50, 100, 300]}
          />
          <NumberField
            label="runs"
            value={runs}
            onChange={(v) => set({ runs: v })}
            min={1}
            max={100}
            step={1}
            integer
            ladder={[5, 20, 50, 100]}
          />
          <NumberField
            label="seed"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={999}
            step={1}
            integer
          />
          <div className="w-full">
            <Player controller={walk} stamp={(k) => `after episode ${k}`} />
          </div>
        </>
      }
      readouts={names.map((name, i) => ({ label: `${name}, error`, value: errorAt(i) }))}
    >
      <ResponsiveChart
        aspect={720 / 260}
        narrowAspect={1.3}
        build={buildCurves}
        overlay={
          <DraggableLine
            colour={t.tab4}
            axis="x"
            value={at}
            onChange={(x) => {
              pause()
              seek(Math.min(length - 1, Math.max(0, Math.round(x))))
            }}
            min={0}
            max={length - 1}
            step={1}
            label="episode"
          />
        }
      />
      <ResponsiveChart aspect={720 / 240} narrowAspect={1.4} build={buildEstimates} />
    </FigureFrame>
  )
}
