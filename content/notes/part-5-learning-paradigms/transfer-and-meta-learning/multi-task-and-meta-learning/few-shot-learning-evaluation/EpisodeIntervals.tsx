import { useCallback, useEffect, useMemo, useState } from 'react'
import { band, cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useJob,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { mean, sem } from 'omai-engine/stats'
import { contentStage } from '@/workers/stage'
import type { EpisodeStudy } from '../_shared/few-shot-classes.stage'

const WAYS = 5
const FIRST = 5
const SHOTS = [
  { value: 1, label: '1-shot' },
  { value: 5, label: '5-shot' },
]

/** The last defined value, kept on screen while the next one is computed. */
function useLast<R>(value: R | undefined): R | undefined {
  const [held, setHeld] = useState(value)
  useEffect(() => {
    if (value !== undefined) setHeld(value)
  }, [value])
  return value ?? held
}

/** About 40 episode counts, evenly spaced on a log scale from FIRST to `last`. */
function checkpoints(last: number): number[] {
  const out = new Set<number>()
  for (let i = 0; i <= 40; i++) out.add(Math.round(FIRST * (last / FIRST) ** (i / 40)))
  return [...out].filter((e) => e >= FIRST && e <= last)
}

/** Mean and 95% half-width (1.96 standard errors, engine `sem`) of the first `e` values. */
const interval = (a: readonly number[], e: number) => {
  const s = a.slice(0, e)
  return { m: mean(s), h: 1.96 * sem(s), se: sem(s) }
}

/**
 * Mean episode accuracy and its 95% interval as meta-test episodes accumulate, for two learners scored on the same
 * episodes, and the interval of their difference computed paired (per episode) and unpaired (few-shot-classes.stage.ts).
 */
export function EpisodeIntervals() {
  const t = useTokens()
  const { values, set } = useParams({ shots: 5, queries: 15, episodes: 600, steps: 400, e: 100 })
  const { shots, queries, episodes, steps, e } = values

  const stages = useMemo(
    () => [
      contentStage<undefined, EpisodeStudy>({
        name: 'training embeddings and scoring episodes',
        module: 'multi-task-and-meta-learning/_shared/few-shot-classes',
        fn: 'episodeStudy',
        input: () => ({ ways: WAYS, shots, queries, episodes, steps, seed: 1 }),
      }),
    ],
    [shots, queries, episodes, steps],
  )
  const job = useJob<EpisodeStudy>({ stages, inputs: [stages] })
  const study = useLast(job.phase === 'done' ? job.result : undefined)

  const curves = useMemo(() => {
    if (!study) return undefined
    const n = study.pretrained.length
    const diff = study.pretrained.map((v, i) => v - (study.prototypical[i] ?? 0))
    const es = checkpoints(n)
    const at = (a: number[]) => es.map((k) => interval(a, k))
    const pre = at(study.pretrained)
    const pro = at(study.prototypical)
    return {
      es,
      n,
      pre,
      pro,
      paired: at(diff),
      unpaired: es.map((_, i) => 1.96 * Math.hypot(pre[i]?.se ?? 0, pro[i]?.se ?? 0)),
      diff,
    }
  }, [study])

  const pct = (v: number) => 100 * v
  const buildAccuracy = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          band(
            curves
              ? [
                  { name: 'pretrained, 95% interval', r: curves.pre, colour: t.tab1 },
                  { name: 'prototypical, 95% interval', r: curves.pro, colour: t.tab0 },
                ].map(({ name, r, colour }) => ({
                  name,
                  x: curves.es,
                  lower: r.map((v) => pct(v.m - v.h)),
                  upper: r.map((v) => pct(v.m + v.h)),
                  colour,
                  opacity: 0.18,
                }))
              : [],
          ),
          lines([
            {
              name: 'pretrained embedding',
              x: curves ? curves.es : [],
              y: curves ? curves.pre.map((v) => pct(v.m)) : [],
              colour: t.tab1,
              width: 2,
            },
            {
              name: 'prototypical network',
              x: curves ? curves.es : [],
              y: curves ? curves.pro.map((v) => pct(v.m)) : [],
              colour: t.tab0,
              width: 2,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'meta-test episodes $E$', scale: 'log', limits: [FIRST, episodes] },
          y: { label: `${WAYS}-way ${shots}-shot accuracy (%)`, limits: [60, 100] },
        },
      ),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [curves, episodes, shots, t],
  )

  const buildDifference = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          band(
            curves
              ? [
                  {
                    name: 'unpaired 95% interval',
                    x: curves.es,
                    lower: curves.paired.map((v, i) => pct(v.m - (curves.unpaired[i] ?? 0))),
                    upper: curves.paired.map((v, i) => pct(v.m + (curves.unpaired[i] ?? 0))),
                    colour: t.muted,
                    opacity: 0.2,
                  },
                  {
                    name: 'paired 95% interval',
                    x: curves.es,
                    lower: curves.paired.map((v) => pct(v.m - v.h)),
                    upper: curves.paired.map((v) => pct(v.m + v.h)),
                    colour: t.tab2,
                    opacity: 0.3,
                  },
                ]
              : [],
          ),
          lines([
            { name: 'no difference', x: [FIRST, episodes], y: [0, 0], colour: t.fg, width: 1, dash: 'dashed' as const },
            {
              name: 'pretrained − prototypical',
              x: curves ? curves.es : [],
              y: curves ? curves.paired.map((v) => pct(v.m)) : [],
              colour: t.tab2,
              width: 2,
            },
            { name: '$E$', x: [e, e], y: [-10, 10], colour: t.muted, width: 1 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'meta-test episodes $E$', scale: 'log', limits: [FIRST, episodes] },
          y: { label: 'difference in accuracy (points)', limits: [-10, 10] },
        },
      ),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [curves, episodes, e, t],
  )

  const now = curves && e >= FIRST ? Math.min(e, curves.n) : undefined
  const read = (a: number[] | undefined) => {
    if (!a || now === undefined) return job.phase === 'running' ? 'computing…' : '—'
    const r = interval(a, now)
    return `${formatNumber(pct(r.m))} ± ${formatNumber(pct(r.h))}`
  }
  const unpairedNow =
    study && now !== undefined
      ? formatNumber(pct(1.96 * Math.hypot(sem(study.pretrained.slice(0, now)), sem(study.prototypical.slice(0, now)))))
      : '—'
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Episodic accuracy and its confidence interval"
      caption="Two learners on the same sequence of 5-way meta-test episodes of 20 held-out synthetic classes: nearest class mean in an embedding pretrained by ordinary classification of 64 other classes, and in an embedding trained as a prototypical network (training and scoring run in the worker, about a second). Left: the mean accuracy over the first $E$ episodes with its 95% interval, mean $\pm 1.96\, s/\sqrt{E}$, for the pretrained embedding (orange) and the prototypical network (blue); the band narrows as $1/\sqrt{E}$. Right: the mean per-episode difference (green) with the paired interval (green band, from the per-episode differences) and the unpaired one (grey band, from the two separate intervals); the dashed ink line is no difference. Episodes that are hard for one learner are hard for the other, so the paired interval is several times narrower. Drag the line to read the numbers at one $E$."
      controls={
        <>
          <Select label="shots $K$" value={shots} options={SHOTS} onChange={(v) => set({ shots: v as number })} />
          <NumberField
            label="queries per class"
            value={queries}
            onChange={(v) => set({ queries: v })}
            min={1}
            max={30}
            step={1}
            integer
            ladder={[5, 15]}
          />
          <NumberField
            label="meta-test episodes"
            value={episodes}
            onChange={(v) => set({ episodes: v, e: Math.min(e, v) })}
            min={20}
            max={2000}
            step={10}
            integer
            ladder={[100, 600, 2000]}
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
        </>
      }
      readouts={[
        { label: `pretrained, E = ${now ?? e}`, value: read(study?.pretrained) },
        { label: `prototypical, E = ${now ?? e}`, value: read(study?.prototypical) },
        { label: 'difference, paired', value: read(curves?.diff) },
        { label: 'difference, unpaired half-width', value: unpairedNow },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          aspect={360 / 300}
          narrowAspect={1.2}
          build={buildAccuracy}
          overlay={
            <DraggableLine
              colour={t.tab3}
              axis="x"
              value={e}
              onChange={(v) => set({ e: Math.max(FIRST, Math.min(episodes, Math.round(v))) })}
              min={FIRST}
              max={episodes}
              label="episodes $E$"
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={360 / 300} narrowAspect={1.2} build={buildDifference} />
      </div>
    </FigureFrame>
  )
}
