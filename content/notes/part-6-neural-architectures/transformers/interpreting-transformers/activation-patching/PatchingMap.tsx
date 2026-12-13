import { useCallback, useMemo } from 'react'
import { cartesian, matrix } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useColourMode,
  useParams,
  useTokens,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import palette from '@design/palette.json'
import { TOKEN_NAMES } from '../_shared/circuits'
import { type Corruption, PATCH_SITES, patchingStudy } from '../_shared/patching'

type Direction = 'denoise' | 'noise'
const CORRUPTIONS: { value: Corruption; label: string }[] = [
  { value: 'value', label: 'the answer' },
  { value: 'key', label: 'the earlier match' },
]
const nameOf = (tok: number) => TOKEN_NAMES[tok] ?? '?'
const DIRECTIONS: { value: Direction; label: string }[] = [
  { value: 'denoise', label: 'restore clean (denoise)' },
  { value: 'noise', label: 'insert corrupted (noise)' },
]

/**
 * Activation patching on the planted induction model: the share of the clean-corrupted logit difference that patching
 * one site at one position moves, for every component and position.
 */
export function PatchingMap() {
  const t = useTokens()
  const mode = useColourMode()
  const { values, set } = useParams({ seed: 1, corruption: 'key' as Corruption, direction: 'denoise' as Direction })
  const { seed, corruption, direction } = values
  const study = useMemo(() => patchingStudy(seed, corruption, direction), [seed, corruption, direction])
  const columns = useMemo(
    () =>
      study.clean.map((tok, i) =>
        i === study.changed ? `${i} ${nameOf(tok)}→${nameOf(study.corrupted[i] ?? tok)}` : `${i} ${nameOf(tok)}`,
      ),
    [study],
  )
  const last = study.clean.length - 1

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          matrix(study.recovered, {
            rowLabels: PATCH_SITES.map((s) => s.label),
            colLabels: columns,
            colColours: columns.map((_, i) => (i === study.changed ? t.tab1 : i === last ? t.tab0 : undefined)),
            ramp: [...palette.diverging.negative, palette.diverging.midpoint[mode], ...palette.diverging.positive],
            centre: 0,
            range: [-1, 1],
            format: (v) => (Math.abs(v) < 0.005 ? '' : formatNumber(v, { digits: 2 })),
            label: direction === 'denoise' ? 'share restored' : 'share destroyed',
          }),
        ],
        { figure: fig, title: 'patched site (rows) and position (columns)', x: { label: 'position and token' } },
      ),
    [study, columns, last, direction, mode, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Activation patching of an induction circuit"
      caption={`The planted two-layer model of the induction-head note reads a clean prompt whose last token, ${nameOf(study.clean[last] ?? 0)}, appeared earlier at position ${corruption === 'value' ? study.changed - 1 : study.changed}, followed by the answer ${nameOf(study.answer)}. The corrupted prompt changes one token (orange label): the answer itself, so the model copies ${nameOf(study.alternative)} instead, or the earlier copy of the last token, so the model finds no match and guesses uniformly. The metric is the logit of ${nameOf(study.answer)} minus the logit of ${nameOf(study.alternative)} at the last position (blue label). Each cell patches one site at one position: with "restore clean" it runs the corrupted prompt with that one activation taken from the clean run and shows the share of the metric's gap it restores; with "insert corrupted" it runs the clean prompt with that activation taken from the corrupted run and shows the share it destroys. Rows are the token embeddings, each head's contribution to the stream, and the whole stream after each block; the feed-forward layers write nothing in this model and are left out. Changing the answer is carried by the embedding at its own position and by the induction head at the last position. Changing the earlier match is also carried by the previous-token head at the position after it, which is where the induction head's key reads it.`}
      controls={
        <>
          <NumberField
            label="prompt seed"
            value={seed}
            onChange={(v) => set({ seed: Math.max(0, Math.round(v)) })}
            min={0}
            max={999}
            step={1}
            integer
          />
          <Choice
            label="corrupt"
            value={corruption}
            options={CORRUPTIONS}
            onChange={(v) => set({ corruption: v })}
            width="auto"
          />
          <Choice
            label="patch by"
            value={direction}
            options={DIRECTIONS}
            onChange={(v) => set({ direction: v })}
            width="auto"
          />
        </>
      }
      readouts={[
        { label: 'clean prompt', value: study.clean.map(nameOf).join(' ') },
        { label: 'corrupted prompt', value: study.corrupted.map(nameOf).join(' ') },
        { label: 'logit difference, clean', value: formatNumber(study.cleanMetric, { digits: 2 }) },
        { label: 'logit difference, corrupted', value: formatNumber(study.corruptedMetric, { digits: 2 }) },
      ]}
    >
      <ResponsiveChart className="min-w-0" aspect={720 / 300} build={build} />
    </FigureFrame>
  )
}
