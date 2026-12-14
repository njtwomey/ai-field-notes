import { useCallback, useMemo } from 'react'
import palette from '@design/palette.json'
import { cartesian, lines, matrix, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { ctcFrameLogProbs, ctcView } from '../_shared/seq2seq'

type Word = 'cat' | 'see'
type View = 'forward' | 'posterior'

// Classes per target word: 0 is the blank; the target lists class indices.
const WORDS: Record<Word, { classes: string[]; target: number[] }> = {
  cat: { classes: ['∅', 'c', 'a', 't'], target: [1, 2, 3] },
  see: { classes: ['∅', 's', 'e'], target: [1, 2, 2] },
}
const WORD_OPTIONS: { value: Word; label: string }[] = [
  { value: 'cat', label: '"cat": three different labels' },
  { value: 'see', label: '"see": a repeated label' },
]
const VIEWS: { value: View; label: string }[] = [
  { value: 'forward', label: 'forward $\\alpha$, normalised per frame' },
  { value: 'posterior', label: 'posterior $\\alpha\\beta / p(y \\mid x)$' },
]
const HANDLE_Y = 1.1
const snap = (v: number) => Math.round(v * 10) / 10

/**
 * CTC on a toy network. Each label of the target word has a bump of probability centred on a draggable frame; the blank
 * takes the rest. Top: the per-frame class probabilities. Bottom: the lattice of the blank-extended target over the
 * frames, from the engine's forward-backward, with the most probable alignment marked.
 */
export function CtcLattice() {
  const t = useTokens()
  const { values, set } = useParams({
    word: 'cat' as Word,
    frames: 8,
    centres: [2, 4.5, 7] as number[],
    sharpness: 3,
    width: 0.8,
    view: 'forward' as View,
  })
  const { classes, target } = WORDS[values.word]
  const centres = useMemo(
    () => target.map((_, k) => Math.min(values.frames, Math.max(1, values.centres[k] ?? 1))),
    [target, values.centres, values.frames],
  )
  const logProbs = useMemo(
    () =>
      ctcFrameLogProbs(target, centres, {
        classes: classes.length,
        frames: values.frames,
        sharpness: values.sharpness,
        width: values.width,
      }),
    [target, centres, classes.length, values.frames, values.sharpness, values.width],
  )
  const view = useMemo(() => ctcView(logProbs, target), [logProbs, target])
  const frameAxis = useMemo(() => Array.from({ length: values.frames }, (_, i) => i + 1), [values.frames])
  const colours = useMemo(() => [t.muted, t.tab0, t.tab1, t.tab2], [t])

  const buildFrames = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(
            classes.map((name, c) => ({
              name: c === 0 ? 'blank $\\varnothing$' : name,
              x: frameAxis,
              y: logProbs.map((row) => Math.exp(row[c] ?? -Infinity)),
              colour: colours[c] ?? t.fg,
              width: c === 0 ? 1.5 : 2.5,
              dash: c === 0 ? ('dashed' as const) : ('solid' as const),
              markers: true,
            })),
          ),
          points([
            {
              x: centres,
              y: centres.map(() => HANDLE_Y),
              labels: target.map((c) => classes[c] ?? ''),
              symbol: 'none',
              labelPosition: 'top' as const,
              labelOffset: [0, -8] as const,
              labelColour: t.fg,
              labelWeight: 'bold' as const,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'frame', limits: [0.5, values.frames + 0.5], ticks: { interval: 1 } },
          y: { label: '$p$(class | frame)', limits: [0, 1.25] },
        },
      ),
    [classes, frameAxis, logProbs, centres, target, values.frames, colours, t],
  )

  const onPath = useMemo(() => {
    const cells = new Set<string>()
    view.bestStates.forEach((s, f) => cells.add(`${s}:${f}`))
    return cells
  }, [view.bestStates])
  const buildLattice = useCallback(
    (fig: Figure) => {
      const z = view.extended.map((_, s) =>
        (values.view === 'forward' ? view.forward : view.posterior).map((row) => row[s] ?? 0),
      )
      return cartesian(
        [
          matrix(z, {
            rowLabels: view.extended.map((c, s) => `${s} ${classes[c] ?? ''}`),
            colLabels: frameAxis.map(String),
            ramp: palette.sequential,
            range: [0, 1],
            format: (v) => (v < 0.005 ? '' : formatNumber(v, { digits: 2 })),
            marks: (v, r, c) => (onPath.has(`${r}:${c}`) ? `◆ ${formatNumber(v, { digits: 2 })}` : undefined),
            label: values.view === 'forward' ? 'forward share' : 'posterior',
          }),
        ],
        { figure: fig, x: { label: 'frame' }, y: { label: 'state of the extended target' } },
      )
    },
    [view, values.view, classes, frameAxis, onPath],
  )

  const word = (labels: readonly number[]) => labels.map((c) => classes[c] ?? '?').join('')
  const feasible = view.likelihood > 0
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The CTC lattice of a word over the frames"
      caption="A toy CTC network: each label of the target has a bump of probability centred on a frame, and the blank $\varnothing$ takes the rest of each frame's probability. Drag the letters at the top to move the bumps. The lattice below has one row per state of the blank-extended target $(\varnothing, l_1, \varnothing, l_2, \dots, \varnothing)$ and one column per frame. An alignment is a path that starts in one of the first two rows, moves at each frame to the same row, the next row, or two rows down when that skips a blank between different labels, and ends in one of the last two rows. The forward view shows $\alpha$ normalised at each frame: where the probability of the paths that have read the frames so far sits. The posterior view also accounts for the frames still to come. Diamonds mark the most probable single alignment. With 'see', the two e's need a blank between them, so the bumps for the two e's must sit at least two frames apart."
      controls={
        <>
          <Select label="target" value={values.word} options={WORD_OPTIONS} onChange={(v) => set({ word: v })} />
          <NumberField
            label="frames $T$"
            value={values.frames}
            onChange={(v) => set({ frames: v })}
            min={3}
            max={12}
            step={1}
            integer
          />
          <NumberField
            label="peak logit"
            value={values.sharpness}
            onChange={(v) => set({ sharpness: v })}
            min={0}
            max={8}
            step={0.25}
          />
          <NumberField
            label="bump width (frames)"
            value={values.width}
            onChange={(v) => set({ width: v })}
            min={0.3}
            max={3}
            step={0.1}
          />
          <Select label="lattice" value={values.view} options={VIEWS} onChange={(v) => set({ view: v })} />
        </>
      }
      readouts={[
        { label: '$p(y \\mid x)$', value: formatNumber(view.likelihood, { digits: 3 }) },
        { label: 'CTC loss, $-\\ln p(y \\mid x)$', value: feasible ? formatNumber(-Math.log(view.likelihood)) : '∞' },
        { label: 'alignments that collapse to $y$', value: String(view.alignments) },
        {
          label: 'best alignment',
          value: feasible ? view.bestPath.map((c) => (c === 0 ? '∅' : (classes[c] ?? '?'))).join(' ') : 'none',
        },
        { label: 'greedy decoding', value: word(view.greedy) || '(empty)' },
      ]}
    >
      <div className="flex flex-col gap-4">
        <ResponsiveChart
          aspect={720 / 260}
          build={buildFrames}
          overlay={
            <DraggablePoints
              points={centres.map((c) => [c, HANDLE_Y] as [number, number])}
              constrain={inBox([1, values.frames], [HANDLE_Y, HANDLE_Y])}
              onChange={(pts) => {
                const next = [...values.centres]
                pts.forEach((p, k) => {
                  next[k] = snap(p[0])
                })
                set({ centres: next })
              }}
              colour={(k) => colours[target[k] ?? 0] ?? t.fg}
              labels={target.map((c, k) => `centre of label ${k + 1}, ${classes[c] ?? ''}`)}
            />
          }
        />
        <ResponsiveChart aspect={720 / 300} build={buildLattice} />
      </div>
    </FigureFrame>
  )
}
