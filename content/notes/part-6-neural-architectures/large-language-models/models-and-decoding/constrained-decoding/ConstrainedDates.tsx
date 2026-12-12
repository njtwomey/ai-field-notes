import { useCallback, useEffect, useMemo, useState } from 'react'
import { cartesian, histogram, referenceLines, type Layer } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  useJob,
  usePlayback,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { toFlat } from 'omai-engine/tensor'
import { contentStage } from '@/workers/stage'
import { barBins } from '../../../_shared/axis-helpers'
import {
  DATE_STATES,
  DATE_TOKENS,
  dateState,
  END,
  sampleDate,
  type DateStudyResult,
} from '../_shared/date-language-model'

const XS = DATE_TOKENS.map((_, i) => i)
const MONTHS = Array.from({ length: 12 }, (_, i) => i + 1)
const STUDY_SEED = 11

/** The last finished result, kept on screen while the next one is computed. */
function useLastResult<R>(result: R | undefined): R | undefined {
  const [held, setHeld] = useState<R | undefined>(undefined)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

/** Constrained sampling of a date from a character n-gram model: the mask at each step, and what masking does to the months. */
export function ConstrainedDates() {
  const t = useTokens()
  const { values, set } = useParams({ order: 4, seed: 0, samples: 1000 })
  const { order, seed, samples } = values

  const sample = useMemo(() => sampleDate(order, seed, true), [order, seed])
  const free = useMemo(() => sampleDate(order, seed, false), [order, seed])
  const count = sample.steps.length
  const playback = usePlayback(count, { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [sample, pause, seek])
  const pos = Math.max(0, Math.min(playback.frame, count - 1))

  const step = useMemo(() => {
    const st = sample.steps[pos]
    if (!st?.probs || !st.processed || !st.kept) return null
    const raw = toFlat(st.probs) as number[]
    const processed = toFlat(st.processed) as number[]
    const kept = (toFlat(st.kept) as unknown[]).map(Boolean)
    return {
      raw,
      masked: processed.map((p, i) => (kept[i] ? p : 0)),
      removed: raw.reduce((a, p, i) => a + (kept[i] ? 0 : p), 0),
      allowed: kept.filter(Boolean).length,
      token: st.token,
      state: dateState(sample.generated.slice(0, pos)),
    }
  }, [sample, pos])

  const stages = useMemo(
    () => [
      contentStage<undefined, DateStudyResult>({
        name: 'sampling dates',
        module: 'constrained-decoding/date-study',
        fn: 'dateStudy',
        input: () => ({ order, samples, seed: STUDY_SEED }),
      }),
    ],
    [order, samples],
  )
  const job = useJob<DateStudyResult>({ stages, inputs: [order, samples] })
  const study = useLastResult(job.phase === 'done' ? job.result : undefined)

  const buildStep = useCallback(
    (fig: Figure) => {
      const layers: Layer[] = []
      if (step) {
        layers.push(
          histogram(XS, { ...barBins(XS, step.raw, 0.4), name: 'model probability', colour: t.muted, opacity: 1 }),
          histogram(XS, {
            ...barBins(XS, step.masked, 0.22),
            name: 'masked and renormalised',
            colour: t.tab0,
            opacity: 1,
          }),
          referenceLines({ x: [{ value: step.token, label: 'sampled' }] }, { colour: t.fg, dash: 'dashed' }),
        )
      }
      return cartesian(layers, {
        figure: fig,
        x: {
          label: 'next token',
          limits: [-0.5, XS.length - 0.5],
          ticks: { interval: 1 },
          format: (v: number) => (Number.isInteger(v) ? (DATE_TOKENS[v] ?? '') : ''),
        },
        y: { label: 'probability', limits: [0, 1] },
      })
    },
    [step, t],
  )

  const buildMonths = useCallback(
    (fig: Figure) => {
      const layers: Layer[] = []
      if (study) {
        layers.push(
          histogram(
            MONTHS.map((m) => m - 0.2),
            {
              ...barBins(
                MONTHS.map((m) => m - 0.2),
                study.monthsConstrained,
                0.18,
              ),
              name: 'masked decoding',
              colour: t.tab0,
              opacity: 1,
            },
          ),
          histogram(
            MONTHS.map((m) => m + 0.2),
            {
              ...barBins(
                MONTHS.map((m) => m + 0.2),
                study.monthsConditional,
                0.18,
              ),
              name: 'model given a valid date (rejection)',
              colour: t.tab1,
              opacity: 1,
            },
          ),
        )
      }
      return cartesian(layers, {
        figure: fig,
        x: { label: 'month', limits: [0.4, 12.6], ticks: { interval: 1 } },
        y: {
          label: 'share of valid dates',
          limits: [0, 1.1 * Math.max(0.2, ...(study?.monthsConstrained ?? []), ...(study?.monthsConditional ?? []))],
        },
      })
    },
    [study, t],
  )

  const late = (s: DateStudyResult) => s.monthsConstrained.slice(9).reduce((a, b) => a + b, 0)
  const lateConditional = (s: DateStudyResult) => s.monthsConditional.slice(9).reduce((a, b) => a + b, 0)
  const shown = sample.generated.slice(0, pos + 1).filter((i) => i !== END)

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Masking a character model to the date pattern"
      playback={playback}
      caption="A character n-gram model trained on 400 valid dates samples a new one over 12 tokens: the digits, the hyphen and ⟨end⟩. At each step the automaton of the pattern YYYY-MM-DD allows some tokens; the grey bars are the model's probabilities, the blue bars the allowed ones renormalised, and the dashed line the token drawn. Step through a sample with the player. The lower chart compares the months of 1000 masked samples with the months of the unconstrained samples that happened to be valid, which follow the model's distribution conditioned on validity. Masking keeps the model's full probability for a month starting with 1 even though many of its continuations (13 to 19) are then forbidden, so October to December come out too often. A higher order makes the model more often valid on its own and the two distributions closer."
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap gap-3">
            <NumberField
              label="n-gram order"
              value={order}
              onChange={(v) => set({ order: v })}
              min={2}
              max={6}
              step={1}
              integer
              ladder={[2, 3, 4, 5]}
              slider={false}
            />
            <NumberField
              label="sample seed"
              value={seed}
              onChange={(v) => set({ seed: v })}
              min={0}
              max={999}
              step={1}
              integer
              slider={false}
            />
            <NumberField
              label="samples in the study"
              value={samples}
              onChange={(v) => set({ samples: v })}
              min={200}
              max={4000}
              step={100}
              integer
              ladder={[500, 1000, 2000]}
              slider={false}
            />
          </div>
          <Player controller={playback} stamp={(k) => `token ${k + 1} of ${count}`} />
        </div>
      }
      readouts={[
        { label: 'automaton state', value: step?.state === undefined ? '—' : (DATE_STATES[step.state] ?? '—') },
        { label: 'allowed tokens', value: `${step?.allowed ?? 0} of ${DATE_TOKENS.length}` },
        { label: 'mass removed this step', value: formatNumber(step?.removed ?? 0) },
        { label: 'same seed, no mask', value: `${free.text || '(empty)'} (${free.valid ? 'valid' : 'invalid'})` },
        { label: 'valid without the mask', value: study ? formatNumber(study.validUnconstrained) : '…' },
        {
          label: 'October to December: masked / given valid',
          value: study ? `${formatNumber(late(study))} / ${formatNumber(lateConditional(study))}` : '…',
        },
      ]}
    >
      <div className="mb-3 rounded border border-border bg-muted/30 px-3 py-2 font-mono text-sm">
        <span className="font-semibold text-muted-foreground">Generated: </span>
        <span>{shown.map((i) => DATE_TOKENS[i]).join('')}</span>
        {sample.generated[pos] === END ? <span className="text-muted-foreground"> ⟨end⟩</span> : null}
      </div>
      <ResponsiveChart aspect={720 / 260} narrowAspect={1.3} build={buildStep} />
      <ResponsiveChart aspect={720 / 240} narrowAspect={1.3} build={buildMonths} />
    </FigureFrame>
  )
}
