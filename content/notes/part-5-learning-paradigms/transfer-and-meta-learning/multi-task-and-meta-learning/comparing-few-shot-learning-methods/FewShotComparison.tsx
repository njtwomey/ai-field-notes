import { useCallback, useEffect, useMemo, useState } from 'react'
import { band, cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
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
import type { ClassificationComparison } from '../_shared/few-shot-classes.stage'
import type { Comparison } from '../_shared/sine-meta.stage'

const SHOTS = [1, 2, 5, 10, 20]
const SINE_SHOTS = [2, 5, 10, 20]
const SINE_LABELS: Record<Comparison['method'], string> = {
  maml: 'MAML',
  fomaml: 'first-order MAML',
  reptile: 'Reptile',
  pretrain: 'pretrained, fine-tuned',
  scratch: 'random initialisation',
}
const CLASS_LABELS = {
  raw: 'nearest mean, raw inputs',
  pretrained: 'pretrained embedding',
  prototypical: 'prototypical network',
}

/** The last defined value, kept on screen while the next one is computed. */
function useLast<R>(value: R | undefined): R | undefined {
  const [held, setHeld] = useState(value)
  useEffect(() => {
    if (value !== undefined) setHeld(value)
  }, [value])
  return value ?? held
}

const pct = (v: number | undefined) => (v === undefined ? '—' : `${formatNumber(100 * v)}%`)

/**
 * Few-shot learners compared on the same test tasks with 95% intervals: sine regression (MAML, first-order MAML,
 * Reptile, pretraining, random initialisation; sine-meta.stage.ts) and N-way classification of synthetic classes
 * (raw nearest mean, pretrained embedding, prototypical network; few-shot-classes.stage.ts).
 */
export function FewShotComparison() {
  const t = useTokens()
  const { values, set } = useParams({ ways: 5, iterations: 1000, steps: 400, k: 5 })
  const { ways, iterations, steps, k } = values

  const sineStages = useMemo(
    () => [
      contentStage<undefined, Comparison[]>({
        name: 'meta-training on sine tasks',
        module: 'multi-task-and-meta-learning/_shared/sine-meta',
        fn: 'compareSine',
        input: () => ({
          methods: ['maml', 'fomaml', 'reptile', 'pretrain'],
          iterations,
          shots: SINE_SHOTS,
          steps: 10,
          tasks: 100,
          seed: 1,
        }),
      }),
    ],
    [iterations],
  )
  const sineJob = useJob<Comparison[]>({ stages: sineStages, inputs: [sineStages] })
  const sine = useLast(sineJob.phase === 'done' ? sineJob.result : undefined)

  const classStages = useMemo(
    () => [
      contentStage<undefined, ClassificationComparison>({
        name: 'training embeddings',
        module: 'multi-task-and-meta-learning/_shared/few-shot-classes',
        fn: 'compareClassification',
        input: () => ({ ways, shots: SHOTS, steps, episodes: 200, seed: 1 }),
      }),
    ],
    [ways, steps],
  )
  const classJob = useJob<ClassificationComparison>({ stages: classStages, inputs: [classStages] })
  const cls = useLast(classJob.phase === 'done' ? classJob.result : undefined)

  const sineColour: Record<Comparison['method'], string> = {
    maml: t.fg,
    fomaml: t.tab2,
    reptile: t.tab0,
    pretrain: t.tab1,
    scratch: t.muted,
  }
  const classColour = { raw: t.muted, pretrained: t.tab1, prototypical: t.tab0 }

  const buildSine = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          band(
            (sine ?? []).map((r) => ({
              x: SINE_SHOTS,
              lower: r.mean.map((m, i) => Math.max(0.01, m - (r.half[i] ?? 0))),
              upper: r.mean.map((m, i) => m + (r.half[i] ?? 0)),
              colour: sineColour[r.method],
              opacity: 0.12,
            })),
          ),
          lines(
            (Object.keys(SINE_LABELS) as Comparison['method'][]).map((m) => {
              const r = sine?.find((s) => s.method === m)
              return {
                name: SINE_LABELS[m],
                x: r ? SINE_SHOTS : [],
                y: r ? r.mean : [],
                colour: sineColour[m],
                width: 2,
              }
            }),
          ),
        ],
        {
          figure: fig,
          x: { label: 'support points $K$', scale: 'log', limits: [2, 20] },
          y: { label: 'MSE after 10 steps', scale: 'log', limits: [0.1, 10] },
        },
      ),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [sine, t],
  )

  const buildClass = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          band(
            (cls?.results ?? []).map((r) => ({
              x: SHOTS,
              lower: r.mean.map((m, i) => m - (r.half[i] ?? 0)),
              upper: r.mean.map((m, i) => m + (r.half[i] ?? 0)),
              colour: classColour[r.method],
              opacity: 0.15,
            })),
          ),
          lines(
            (['raw', 'pretrained', 'prototypical'] as const).map((m) => {
              const r = cls?.results.find((s) => s.method === m)
              return { name: CLASS_LABELS[m], x: r ? SHOTS : [], y: r ? r.mean : [], colour: classColour[m], width: 2 }
            }),
          ),
          ...(cls
            ? [points(cls.results.map((r) => ({ x: SHOTS, y: r.mean, colour: classColour[r.method], size: 4 })))]
            : []),
        ],
        {
          figure: fig,
          x: { label: 'shots per class', scale: 'log', limits: [1, 20] },
          y: { label: `${ways}-way accuracy`, limits: [0, 1] },
        },
      ),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [cls, ways, t],
  )

  const at = SHOTS.indexOf(k)
  const find = (m: 'raw' | 'pretrained' | 'prototypical') => cls?.results.find((r) => r.method === m)
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Few-shot learners on the same test tasks"
      caption="Left: sine regression. Each method meta-trains the same network (two hidden layers of 40 ReLU units) on random sine tasks, then adapts by 10 gradient steps to 100 test tasks from $K$ support points: MAML (ink), first-order MAML (green), Reptile (blue), pretraining with fine-tuning (orange) and a random initialisation (grey); lines are mean squared errors, bands 95% intervals over tasks. Right: $N$-way classification of 20 held-out synthetic classes, whose inputs mix a nonlinear view of a 2-D class cluster with six noise coordinates. Queries go to the nearest class mean of the support set in the raw inputs (grey), in an embedding pretrained by ordinary classification of 64 other classes (orange), or in an embedding trained on 5-way 5-shot episodes as a prototypical network (blue); bands are 95% intervals over 200 episodes. Training runs in the background (a few seconds). Drag the line on the right to read one number of shots."
      controls={
        <>
          <NumberField
            label="ways $N$"
            value={ways}
            onChange={(v) => set({ ways: v })}
            min={2}
            max={10}
            step={1}
            integer
          />
          <NumberField
            label="embedding training steps"
            value={steps}
            onChange={(v) => set({ steps: v })}
            min={50}
            max={3000}
            step={50}
            integer
            ladder={[200, 400, 1000]}
          />
          <NumberField
            label="sine meta-training iterations"
            value={iterations}
            onChange={(v) => set({ iterations: v })}
            min={100}
            max={5000}
            step={100}
            integer
            ladder={[500, 1000, 2000]}
          />
        </>
      }
      readouts={[
        ...(['raw', 'pretrained', 'prototypical'] as const).map((m) => ({
          label: `${CLASS_LABELS[m]}, ${k}-shot`,
          value:
            at >= 0 && find(m)
              ? `${pct(find(m)?.mean[at])} ± ${formatNumber(100 * (find(m)?.half[at] ?? NaN))}`
              : classJob.phase === 'running'
                ? 'training…'
                : '—',
        })),
        {
          label: `pretrained − prototypical, paired, ${k}-shot`,
          value:
            at >= 0 && cls
              ? `${formatNumber(100 * (cls.difference.mean[at] ?? NaN))} ± ${formatNumber(100 * (cls.difference.half[at] ?? NaN))} points`
              : '—',
        },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={360 / 300} narrowAspect={1.2} build={buildSine} />
        <ResponsiveChart
          className="min-w-0"
          aspect={360 / 300}
          narrowAspect={1.2}
          build={buildClass}
          overlay={
            <DraggableLine
              colour={t.tab3}
              axis="x"
              value={k}
              onChange={(v) => set({ k: SHOTS.reduce((b, s) => (Math.abs(s - v) < Math.abs(b - v) ? s : b), 1) })}
              min={1}
              max={20}
              label="shots"
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
