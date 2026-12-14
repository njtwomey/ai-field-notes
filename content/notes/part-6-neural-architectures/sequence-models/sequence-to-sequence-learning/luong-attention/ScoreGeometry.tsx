import { useCallback, useMemo } from 'react'
import palette from '@design/palette.json'
import { bars, cartesian, heatmap, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  ResponsiveChart,
  Toggle,
  useColourMode,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { linspace, toFlat } from 'omai-engine/tensor'
import {
  attentionWeights,
  concatWeights,
  effectiveQuery,
  scaledRotation,
  score,
  type ScoreKind,
} from '../_shared/seq2seq'

const WORDS = ['the', 'black', 'cat', 'sleeps', '.']
const KEYS: number[][] = [
  [0.9, -1.2],
  [-1.4, 0.8],
  [1.2, 1.1],
  [-0.3, 1.7],
  [-1.0, -1.1],
]
const KINDS: { value: ScoreKind; label: string }[] = [
  { value: 'dot', label: 'dot: $\\mathbf{h}_t^\\top \\bar{\\mathbf{h}}_s$' },
  { value: 'general', label: 'general: $\\mathbf{h}_t^\\top \\mathbf{W} \\bar{\\mathbf{h}}_s$' },
  { value: 'concat', label: 'concat: $\\mathbf{v}^\\top \\tanh(\\mathbf{W} [\\mathbf{h}_t; \\bar{\\mathbf{h}}_s])$' },
]
const BOX = 2.5
const G = toFlat(linspace(-BOX, BOX, 41))
const HIDDEN = 8
const clamp = (v: number) => Math.min(BOX - 0.1, Math.max(-BOX + 0.1, v))
const snap = (v: number) => Math.round(clamp(v) * 20) / 20

/**
 * Luong's three score functions for one decoder state against five encoder states in the plane. The heatmap is the
 * score a key would get at each point of the plane; the bars are the attention weights of the five keys under each
 * score, globally or in a local-p window.
 */
export function ScoreGeometry() {
  const t = useTokens()
  const mode = useColourMode()
  const { values, set } = useParams({
    kind: 'dot' as ScoreKind,
    query: [1.0, 0.6] as number[],
    keys: KEYS,
    angle: 0,
    scale: 1,
    seed: 1,
    local: false as boolean,
    centre: 3,
    halfWidth: 1,
  })
  const w = useMemo(() => scaledRotation((values.angle * Math.PI) / 180, values.scale), [values.angle, values.scale])
  const concat = useMemo(() => concatWeights(values.seed, HIDDEN, 1.2), [values.seed])
  const q = values.query
  const ghost = useMemo(() => effectiveQuery(w, q), [w, q])

  const weights = useMemo(() => {
    const local = values.local ? { centre: values.centre, halfWidth: values.halfWidth } : undefined
    const of = (kind: ScoreKind) =>
      attentionWeights(
        values.keys.map((k) => score(kind, q, k, w, concat)),
        local,
      )
    return { dot: of('dot'), general: of('general'), concat: of('concat') }
  }, [values.keys, values.local, values.centre, values.halfWidth, q, w, concat])

  const field = useMemo(() => {
    const z = G.map((y) => G.map((x) => score(values.kind, q, [x, y], w, concat)))
    const top = Math.max(1e-9, ...z.flat().map(Math.abs))
    return heatmap(z, {
      x: G,
      y: G,
      ramp: [...palette.diverging.negative, palette.diverging.midpoint[mode], ...palette.diverging.positive],
      range: [-top, top],
      centre: 0,
      label: 'score of a key here',
      opacity: 0.85,
    })
  }, [values.kind, q, w, concat, mode])

  const buildPlane = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          field,
          points([
            {
              name: 'encoder states $\\bar{\\mathbf{h}}_s$',
              x: values.keys.map((k) => k[0] ?? 0),
              y: values.keys.map((k) => k[1] ?? 0),
              labels: WORDS,
              labelOffset: [6, -10] as const,
              labelColour: t.fg,
              colour: t.tab0,
              size: 9,
            },
            {
              name: 'decoder state $\\mathbf{h}_t$',
              x: [q[0] ?? 0],
              y: [q[1] ?? 0],
              labels: ['$\\mathbf{h}_t$'],
              labelOffset: [6, -10] as const,
              labelColour: t.fg,
              colour: t.fg,
              symbol: 'diamond',
              size: 11,
            },
            ...(values.kind === 'general'
              ? [
                  {
                    name: '$\\mathbf{W}^\\top \\mathbf{h}_t$',
                    x: [ghost[0]],
                    y: [ghost[1]],
                    labels: ['$\\mathbf{W}^\\top \\mathbf{h}_t$'],
                    labelColour: t.muted,
                    colour: t.muted,
                    symbol: 'diamond',
                    size: 9,
                  },
                ]
              : []),
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          legend: false,
          x: { label: 'state, coordinate 1', limits: [-BOX, BOX] },
          y: { label: 'state, coordinate 2', limits: [-BOX, BOX] },
        },
      ),
    [field, values.keys, values.kind, q, ghost, t],
  )

  const buildWeights = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          bars(WORDS, [
            { name: 'dot', values: weights.dot, colour: t.tab1 },
            { name: 'general', values: weights.general, colour: t.tab2 },
            { name: 'concat', values: weights.concat, colour: t.tab3 },
          ]),
        ],
        { figure: fig, x: { label: 'source word $s$' }, y: { label: 'attention weight $a_t(s)$', limits: [0, 1] } },
      ),
    [weights, t],
  )

  const winner = (a: readonly number[]) => {
    const i = a.indexOf(Math.max(...a))
    return `${WORDS[i] ?? '?'} (${formatNumber(a[i] ?? 0, { digits: 2 })})`
  }
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Three ways to score a decoder state against the encoder states"
      caption="Five encoder states of the source 'the black cat sleeps .' (blue) and the decoder state $\mathbf{h}_t$ (ink diamond, pink handle) as points in a plane. Drag any of them. The colour is the score a key would get at each point under the chosen function. Dot and general scores are linear in the key: their contours are straight lines, so the key furthest along $\mathbf{h}_t$ (dot) or along $\mathbf{W}^\top \mathbf{h}_t$ (general, grey diamond) wins, and a long key can beat a well-aimed short one. $\mathbf{W}$ here is a rotation by the angle times the scale, standing for a learned map between the decoder's and the encoder's coordinates. The concat score is a layer of eight tanh units with weights drawn at random from the seed, as at initialisation: its field is bounded and curved. Right: the attention weights of the five words under the dot (orange), general (green) and concat (amber) scores. The local-p window keeps positions within $D$ of $p_t$ and multiplies their softmax weights by a Gaussian with $\sigma = D/2$, so the weights sum to less than 1."
      controls={
        <>
          <Select label="heatmap" value={values.kind} options={KINDS} onChange={(v) => set({ kind: v })} />
          <NumberField
            label="$\mathbf{W}$: rotation (degrees)"
            value={values.angle}
            onChange={(v) => set({ angle: v })}
            min={-180}
            max={180}
            step={5}
          />
          <NumberField
            label="$\mathbf{W}$: scale"
            value={values.scale}
            onChange={(v) => set({ scale: v })}
            min={0.25}
            max={3}
            step={0.05}
          />
          <NumberField
            label="concat weights seed"
            value={values.seed}
            onChange={(v) => set({ seed: v })}
            min={0}
            max={999}
            step={1}
            integer
          />
          <Toggle label="local-p window" value={values.local} onChange={(v) => set({ local: v })} />
          <NumberField
            label="window centre $p_t$"
            value={values.centre}
            onChange={(v) => set({ centre: v })}
            min={1}
            max={5}
            step={0.1}
          />
          <NumberField
            label="half-width $D$"
            value={values.halfWidth}
            onChange={(v) => set({ halfWidth: v })}
            min={1}
            max={4}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'dot picks', value: winner(weights.dot) },
        { label: 'general picks', value: winner(weights.general) },
        { label: 'concat picks', value: winner(weights.concat) },
        {
          label: 'dot weights, total',
          value: values.local
            ? formatNumber(
                weights.dot.reduce((a, b) => a + b, 0),
                { digits: 3 },
              )
            : '1 (global)',
        },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-5">
        <div className="min-w-0 md:col-span-3">
          <ResponsiveChart
            square
            build={buildPlane}
            overlay={
              <DraggablePoints
                points={[q, ...values.keys].map((p) => [p[0] ?? 0, p[1] ?? 0] as [number, number])}
                constrain={inBox([-BOX + 0.1, BOX - 0.1], [-BOX + 0.1, BOX - 0.1])}
                onChange={(pts) => {
                  const [first, ...rest] = pts
                  set({
                    query: first === undefined ? values.query : [snap(first[0]), snap(first[1])],
                    keys: rest.map((p) => [snap(p[0]), snap(p[1])]),
                  })
                }}
                colour={(i) => (i === 0 ? t.tab4 : t.tab0)}
                labels={['decoder state', ...WORDS.map((word) => `encoder state of "${word}"`)]}
              />
            }
          />
        </div>
        <ResponsiveChart className="min-w-0 md:col-span-2" aspect={0.9} build={buildWeights} />
      </div>
    </FigureFrame>
  )
}
