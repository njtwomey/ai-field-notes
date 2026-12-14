import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  Toggle,
  useJob,
  useParams,
  useTokens,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { useLastResult } from '../../_shared/figure'
import type { ScheduleRaceInput, ScheduleRaceResult } from '../_shared/schedule-runs'
import { type Cooldown, type ScheduleId, scheduleArea, scheduleCurve } from '../_shared/schedules'

const NAMES: Record<ScheduleId, string> = {
  cosine: 'cosine to 10%',
  wsd: 'warmup-stable-decay',
  constant: 'constant',
}
const SHAPES: { value: Cooldown; label: string }[] = [
  { value: 'linear', label: 'linear' },
  { value: 'sqrt', label: '1 − √' },
]

/** Cosine decay against warmup-stable-decay on a toy character model, same peak rate, warmup and steps. */
export function ScheduleRace() {
  const t = useTokens()
  const { values, set } = useParams({
    steps: 240,
    peak: 0.03,
    warmup: 20,
    cooldown: 0.2,
    shape: 'sqrt' as Cooldown,
    constant: false as boolean,
    seed: 1,
  })
  const { steps, peak, warmup, cooldown, shape, constant, seed } = values
  const colour: Record<ScheduleId, string> = useMemo(() => ({ cosine: t.tab0, wsd: t.tab1, constant: t.tab2 }), [t])
  const ids: ScheduleId[] = useMemo(() => (constant ? ['cosine', 'wsd', 'constant'] : ['cosine', 'wsd']), [constant])
  const spec = useMemo(() => ({ steps, peak, warmup, cooldown, shape }), [steps, peak, warmup, cooldown, shape])
  const stepAxis = useMemo(() => Array.from({ length: steps + 1 }, (_, i) => i), [steps])
  const rates = useMemo(
    () => ({
      cosine: scheduleCurve('cosine', spec),
      wsd: scheduleCurve('wsd', spec),
      constant: scheduleCurve('constant', spec),
    }),
    [spec],
  )

  const input: ScheduleRaceInput = useMemo(
    () => ({ steps, peak, warmup, cooldown, shape, constant, seed }),
    [steps, peak, warmup, cooldown, shape, constant, seed],
  )
  const stages = useMemo(
    () => [
      contentStage<undefined, ScheduleRaceResult>({
        name: 'training the toy model under each schedule',
        module: 'training-and-analysis/_shared/schedule-runs',
        fn: 'race',
        input: () => input,
      }),
    ],
    [input],
  )
  const job = useJob<ScheduleRaceResult>({ stages, inputs: [input] })
  const result = useLastResult(job.phase === 'done' ? job.result : undefined)
  const stale = job.phase === 'running'

  const buildRates = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(
            ids.map((id) => ({
              name: NAMES[id],
              x: stepAxis,
              y: rates[id],
              colour: colour[id],
              width: id === 'wsd' ? 2.5 : 2,
            })),
          ),
        ],
        {
          figure: fig,
          title: 'learning rate',
          x: { label: 'step', limits: [0, steps] },
          y: { label: 'learning rate', limits: [0, 1.1 * peak] },
        },
      ),
    [ids, colour, stepAxis, rates, steps, peak],
  )

  const buildLoss = useCallback(
    (fig: Figure) => {
      const runs = result?.runs ?? []
      const finals = runs.filter((r) => r.curves.steps.length > 0)
      return cartesian(
        [
          lines(
            runs.map((r) => ({
              name: NAMES[r.id],
              x: r.curves.steps,
              y: r.curves.loss,
              colour: colour[r.id],
              width: r.id === 'wsd' ? 2.5 : 2,
              opacity: stale ? 0.4 : 1,
            })),
          ),
          ...(finals.length > 0
            ? [
                points([
                  {
                    name: 'final loss',
                    x: finals.map((r) => r.curves.steps[r.curves.steps.length - 1] ?? 0),
                    y: finals.map((r) => r.curves.loss[r.curves.loss.length - 1] ?? Number.NaN),
                    colour: t.fg,
                    symbol: 'diamond',
                    size: 9,
                  },
                ]),
              ]
            : []),
        ],
        {
          figure: fig,
          title: 'held-out loss',
          legend: false,
          x: { label: 'step', limits: [0, result?.input.steps ?? steps] },
          y: { label: 'cross-entropy (nats per character)', limits: [1.8, 3.6] },
        },
      )
    },
    [result, stale, steps, colour, t],
  )

  const finalOf = (id: ScheduleId) => {
    const run = result?.runs.find((r) => r.id === id)
    const v = run?.curves.loss[run.curves.loss.length - 1]
    return v === undefined ? '…' : formatNumber(v, { digits: 3 })
  }
  const cooldownStart = steps * (1 - cooldown)

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Cosine against warmup-stable-decay at the same budget"
      purpose="Set the peak rate, the warmup and the cooldown, and compare the loss each schedule reaches with the same number of steps."
      caption={`A one-block transformer of width 16 learns to predict the next character of 16 nursery rhymes (2,174 characters), trained in the worker with AdamW ($\\beta_1 = 0.9$, $\\beta_2 = 0.95$, weight decay 0.1, clipping at 1) on batches of 8 windows of 16 characters. Each schedule has the same peak rate, linear warmup and number of steps: cosine decays to 10% of the peak by the last step; warmup-stable-decay (WSD) holds the peak and decays to zero over the final cooldown. Top: the schedules. Bottom: the loss on 32 fixed windows every 10 steps, with a diamond at the end of each run. With "also a constant rate" on, WSD's loss follows the constant-rate run until its cooldown starts, then falls below it: the late decay removes the noise that a large rate leaves in the weights. In this short run cosine finishes last, because it lowers the rate while the model is still learning fast; in large language-model runs a WSD cooldown of 10 to 20% of the steps matches cosine. Drag the vertical line to move the start of the cooldown.${stale ? ` (Training: ${Math.round(100 * job.progress)}%.)` : ''}${job.phase === 'error' ? ` (The training failed: ${String(job.error)}.)` : ''}`}
      controls={
        <>
          <NumberField
            label="steps"
            value={steps}
            onChange={(v) => set({ steps: Math.max(40, Math.round(v)) })}
            min={40}
            max={1000}
            step={10}
            integer
            ladder={[120, 240, 480]}
          />
          <NumberField
            label="peak learning rate"
            value={peak}
            onChange={(v) => set({ peak: v })}
            min={0.001}
            max={0.2}
            step={0.005}
            ladder={[0.01, 0.03, 0.05, 0.1]}
          />
          <NumberField
            label="warmup steps"
            value={warmup}
            onChange={(v) => set({ warmup: Math.max(1, Math.round(v)) })}
            min={1}
            max={200}
            step={1}
            integer
            ladder={[1, 10, 20, 50]}
          />
          <NumberField
            label="WSD cooldown, share of steps"
            value={cooldown}
            onChange={(v) => set({ cooldown: v })}
            min={0.05}
            max={0.6}
            step={0.05}
            ladder={[0.1, 0.2, 0.3]}
          />
          <Choice
            label="cooldown shape"
            value={shape}
            options={SHAPES}
            onChange={(v) => set({ shape: v })}
            width="auto"
          />
          <Toggle label="also a constant rate" value={constant} onChange={(v) => set({ constant: v })} />
          <NumberField
            label="seed"
            value={seed}
            onChange={(v) => set({ seed: Math.max(0, Math.round(v)) })}
            min={0}
            max={999}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        ...ids.map((id) => ({ label: `final loss, ${NAMES[id]}`, value: finalOf(id) })),
        ...ids.map((id) => ({
          label: `sum of rates, ${NAMES[id]}`,
          value: formatNumber(scheduleArea(id, spec), { digits: 3 }),
        })),
      ]}
    >
      <ResponsiveChart
        aspect={720 / 200}
        narrowAspect={1.6}
        build={buildRates}
        overlay={
          <DraggableLine
            axis="x"
            value={cooldownStart}
            onChange={(v) =>
              set({ cooldown: Math.min(0.6, Math.max(0.05, Math.round((20 * (steps - v)) / steps) / 20)) })
            }
            min={0.4 * steps}
            max={0.95 * steps}
            step={steps / 20}
            label="start of the cooldown"
            colour={t.tab1}
          />
        }
      />
      <ResponsiveChart className="mt-4" aspect={720 / 260} narrowAspect={1.3} build={buildLoss} />
    </FigureFrame>
  )
}
