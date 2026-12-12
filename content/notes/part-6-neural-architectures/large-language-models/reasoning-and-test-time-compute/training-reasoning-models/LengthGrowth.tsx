import { useCallback, useEffect, useMemo } from 'react'
import { bars, cartesian, lines, referenceLines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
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
import { useLastResult } from '../_shared/hooks'
import { accuracyAt, LENGTHS, type LengthTrainingInput, type LengthTrainingRun } from '../_shared/reasoning-training'

const PROMPTS = 16
const CATEGORIES = LENGTHS.map((L) => (L >= 1000 ? `${L / 1000}k` : String(L)))
const ACCURACY = accuracyAt(LENGTHS)

/**
 * GRPO on a toy reasoning task where the policy only chooses how long to think: pass@1 and the mean thinking length
 * over training, and the policy over lengths at the scrubbed step beside the accuracy each length gives.
 */
export function LengthGrowth() {
  const t = useTokens()
  const { values, set } = useParams({ steps: 200, learningRate: 0.05, groupSize: 8, lengthPenalty: 0, seed: 1 })
  const steps = Math.max(10, Math.round(values.steps))
  const groupSize = Math.max(2, Math.round(values.groupSize))
  const seed = Math.max(0, Math.round(values.seed))
  const { learningRate, lengthPenalty } = values

  const job = useJob<LengthTrainingRun>({
    inputs: [steps, learningRate, groupSize, lengthPenalty, seed],
    stages: [
      contentStage<undefined, LengthTrainingRun>({
        name: 'training',
        module: 'reasoning-and-test-time-compute/_shared/reasoning-training',
        fn: 'training',
        input: (): LengthTrainingInput => ({
          steps,
          learningRate,
          groupSize,
          prompts: PROMPTS,
          lengthPenalty,
          seed,
        }),
      }),
    ],
  })
  const run = useLastResult(job.phase === 'done' ? job.result : undefined)
  const count = run ? run.probs.length : 1
  const pb = usePlayback(count, { fps: 60 })
  const { pause, seek } = pb
  useEffect(() => {
    pause()
    seek(0)
  }, [run, pause, seek])
  const frame = Math.min(pb.frame, count - 1)
  const xs = useMemo(() => (run ? run.probs.map((_, i) => i) : []), [run])

  const buildAccuracy = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'pass@1', x: xs, y: run?.passAt1 ?? [], colour: t.tab0, width: 2 },
            { name: 'groups with equal rewards', x: xs, y: run?.equalGroups ?? [], colour: t.muted, width: 1 },
          ]),
          referenceLines({ x: [{ value: frame, label: `step ${frame}` }] }, { colour: t.fg, dash: 'dashed' }),
        ],
        {
          figure: fig,
          title: 'accuracy of one sample',
          x: { label: 'training step', limits: [0, steps] },
          y: { label: 'share', limits: [0, 1] },
        },
      ),
    [run, xs, frame, steps, t],
  )

  const buildLength = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'mean thinking length', x: xs, y: run?.meanLength ?? [], colour: t.tab1, width: 2 }]),
          referenceLines({ x: [{ value: frame, label: '' }] }, { colour: t.fg, dash: 'dashed' }),
        ],
        {
          figure: fig,
          title: 'thinking length',
          x: { label: 'training step', limits: [0, steps] },
          y: {
            label: 'tokens (log scale)',
            scale: 'log',
            limits: [LENGTHS[0] ?? 250, LENGTHS[LENGTHS.length - 1] ?? 16000],
          },
        },
      ),
    [run, xs, frame, steps, t],
  )

  const policy = run?.probs[frame] ?? LENGTHS.map(() => 0)
  const buildPolicy = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          bars(CATEGORIES, [
            { name: `policy at step ${frame}`, values: policy, colour: t.tab1 },
            { name: 'accuracy at that length', values: ACCURACY, colour: t.muted },
          ]),
        ],
        {
          figure: fig,
          title: 'policy over thinking lengths',
          x: { label: 'thinking length (tokens)' },
          y: { label: 'probability', limits: [0, 1] },
        },
      ),
    [policy, frame, t],
  )

  const status =
    job.phase === 'running' ? `training… ${Math.round(100 * job.progress)}%` : job.phase === 'error' ? 'failed' : 'done'
  const at = (series: readonly number[] | undefined, digits = 3) =>
    run ? formatNumber(series?.[frame] ?? 0, { digits }) : '…'
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Reinforcement learning lengthens the chain of thought"
      playback={pb}
      caption="A toy of reasoning-model training. The policy chooses only how many tokens to think before answering. Each prompt needs a length drawn from a log-normal law with median 2,000 tokens; an answer is right with probability 0.9 when the policy thought at least that long and 0.1 otherwise. A verifier rewards a right answer with 1, minus an optional penalty per 1,000 thinking tokens. GRPO samples a group of answers per prompt, standardises the rewards within each group and takes one Adam step on the softmax over lengths. The base policy mostly stops after 250–500 tokens. Nothing rewards length directly; length grows because longer thinking is right more often. Scrub the player to step through training."
      controls={
        <>
          <NumberField
            label="training steps"
            value={steps}
            onChange={(v) => set({ steps: v })}
            min={10}
            max={2000}
            step={10}
            integer
            ladder={[50, 100, 200, 500, 1000]}
            slider={false}
          />
          <NumberField
            label="learning rate"
            value={learningRate}
            onChange={(v) => set({ learningRate: Math.min(1, Math.max(0.001, v)) })}
            min={0.001}
            max={1}
            step={0.001}
            ladder={[0.01, 0.02, 0.05, 0.1, 0.2]}
            slider={false}
          />
          <NumberField
            label="group size G"
            value={groupSize}
            onChange={(v) => set({ groupSize: v })}
            min={2}
            max={64}
            step={1}
            integer
            ladder={[2, 4, 8, 16, 32]}
            slider={false}
          />
          <NumberField
            label="penalty per 1k tokens"
            value={lengthPenalty}
            onChange={(v) => set({ lengthPenalty: Math.min(0.5, Math.max(0, v)) })}
            min={0}
            max={0.5}
            step={0.01}
          />
          <NumberField
            label="seed"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={0}
            max={999}
            step={1}
            integer
            slider={false}
          />
          <div className="w-full">
            <Player controller={pb} stamp={(f) => `step ${f}`} />
          </div>
        </>
      }
      readouts={[
        { label: 'status', value: status },
        { label: 'pass@1', value: at(run?.passAt1) },
        { label: 'mean thinking length', value: run ? `${Math.round(run.meanLength[frame] ?? 0)} tokens` : '…' },
        { label: 'mean reward', value: at(run?.reward) },
        { label: 'groups with no signal', value: at(run?.equalGroups, 2) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
        <ResponsiveChart className="min-w-0" aspect={1} build={buildAccuracy} />
        <ResponsiveChart className="min-w-0" aspect={1} build={buildLength} />
        <ResponsiveChart className="min-w-0" aspect={1} build={buildPolicy} />
      </div>
    </FigureFrame>
  )
}
