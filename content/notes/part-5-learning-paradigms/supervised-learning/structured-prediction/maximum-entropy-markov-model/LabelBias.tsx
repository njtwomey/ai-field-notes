import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { linspace, softmax, toFlat } from 'omai-engine/tensor'

type Word = 'rib' | 'rob'
const WORDS: { value: Word; label: string }[] = [
  { value: 'rob', label: 'r o b' },
  { value: 'rib', label: 'r i b' },
]
const P_AXIS = toFlat(linspace(0.01, 0.99, 99))
const snap = (v: number) => Math.min(0.99, Math.max(0.01, Number((Math.round(v / 0.01) * 0.01).toFixed(2))))

type Pair = { rib: number; rob: number }

/**
 * The label-bias example of Lafferty, McCallum and Pereira. Two paths leave the start on "r": 1→2→3 spells "rib",
 * 4→5→3 spells "rob". States 1 and 4 each have one successor, so an MEMM's local softmax gives that transition
 * probability 1 whatever the second letter is; only the first transition, fixed by the training share p of "rib",
 * decides. A CRF normalises over whole paths, so the evidence feature on the second letter (weight w) is not cancelled.
 */
function probabilities(ps: readonly number[], w: number, word: Word): { memm: Pair; crf: Pair }[] {
  // CRF: path scores add the start bias and the evidence feature, then normalise over both paths.
  const matchRib = word === 'rib' ? w : 0
  const matchRob = word === 'rob' ? w : 0
  const crf = toFlat(
    softmax(
      ps.map((p) => [Math.log(p) + matchRib, Math.log(1 - p) + matchRob]),
      1,
    ),
  )
  // MEMM: P(path | x) is the product of local transition probabilities; the middle letter never enters.
  return ps.map((p, i) => ({ memm: { rib: p, rob: 1 - p }, crf: { rib: crf[2 * i], rob: crf[2 * i + 1] } }))
}

const decode = (d: Pair) => (d.rib >= d.rob ? 'rib' : 'rob')

export function LabelBias() {
  const t = useTokens()
  const { values, set } = useParams({ word: 'rob' as Word, p: 0.6, w: 4 })
  const { word, p, w } = values

  const curves = useMemo(() => probabilities(P_AXIS, w, word), [w, word])
  const here = probabilities([p], w, word)[0]

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'MEMM: $P(\\text{correct path} \\mid x)$',
              x: P_AXIS,
              y: curves.map((c) => c.memm[word]),
              colour: t.tab1,
              width: 2,
            },
            {
              name: 'CRF: $P(\\text{correct path} \\mid x)$',
              x: P_AXIS,
              y: curves.map((c) => c.crf[word]),
              colour: t.tab0,
              width: 2,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'training share of rib, $p$', limits: [0, 1] },
          y: { label: '$P(\\text{correct path} \\mid x)$', limits: [0, 1] },
        },
      ),
    [curves, word, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Label bias"
      caption="Two words, rib and rob, share their first and last letters. In training, a fraction $p$ of the words starting with r were rib. An MEMM (orange) decides between the two paths at the first letter and then passes probability 1 along each path, because each middle state has only one successor, so the second letter cannot change its mind. A CRF (blue) weighs the evidence of the second letter (weight $w$) against the same prior, over whole paths. Choose the observed word and drag the vertical line at $p$."
      controls={
        <>
          <Choice label="observed word $x$" value={word} options={WORDS} onChange={(v) => set({ word: v })} />
          <NumberField
            label="training share of rib, $p$"
            value={p}
            onChange={(v) => set({ p: v })}
            min={0.01}
            max={0.99}
            step={0.01}
          />
          <NumberField
            label="CRF evidence weight $w$"
            value={w}
            onChange={(v) => set({ w: v })}
            min={0}
            max={8}
            step={0.1}
          />
        </>
      }
      readouts={[
        { label: 'MEMM decodes', value: decode(here.memm) },
        { label: 'MEMM P(correct)', value: formatNumber(here.memm[word]) },
        { label: 'CRF decodes', value: decode(here.crf) },
        { label: 'CRF P(correct)', value: formatNumber(here.crf[word]) },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 300}
        narrowAspect={1.4}
        build={build}
        overlay={
          <DraggableLine
            colour={t.tab2}
            axis="x"
            value={p}
            onChange={(v) => set({ p: snap(v) })}
            min={0.01}
            max={0.99}
            step={0.01}
            label="p"
          />
        }
      />
    </FigureFrame>
  )
}
