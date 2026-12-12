import { useCallback, useMemo } from 'react'
import { cartesian, points, vectorField } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { entropy } from 'omai-engine/information'
import { item, softmax, toFlat } from 'omai-engine/tensor'
import { MathText } from '@/components/content/MathText'

type Word = { w: string; x: number; y: number; g: number }

// A hand-placed two-dimensional embedding space: three semantic regions and function words near the origin.
const WORDS: Word[] = [
  { w: 'goal', x: 2.6, y: 1.9, g: 0 },
  { w: 'match', x: 2.2, y: 2.4, g: 0 },
  { w: 'striker', x: 3.0, y: 2.3, g: 0 },
  { w: 'league', x: 2.0, y: 1.6, g: 0 },
  { w: 'coach', x: 1.6, y: 2.1, g: 0 },
  { w: 'stadium', x: 2.7, y: 1.3, g: 0 },
  { w: 'bank', x: -2.4, y: 1.7, g: 1 },
  { w: 'loan', x: -2.9, y: 1.2, g: 1 },
  { w: 'shares', x: -2.1, y: 2.3, g: 1 },
  { w: 'market', x: -1.6, y: 1.8, g: 1 },
  { w: 'profit', x: -2.6, y: 2.6, g: 1 },
  { w: 'interest', x: -3.0, y: 0.6, g: 1 },
  { w: 'rain', x: 0.2, y: -2.8, g: 2 },
  { w: 'storm', x: 0.8, y: -2.5, g: 2 },
  { w: 'wind', x: -0.5, y: -2.4, g: 2 },
  { w: 'forecast', x: -0.1, y: -1.9, g: 2 },
  { w: 'cloud', x: 0.6, y: -3.1, g: 2 },
  { w: 'flood', x: -0.9, y: -2.9, g: 2 },
  { w: 'transfer', x: 0.3, y: 2.4, g: 0 },
  { w: 'sponsor', x: 0.1, y: 1.7, g: 1 },
  { w: 'the', x: 0.2, y: 0.1, g: 3 },
  { w: 'of', x: -0.2, y: 0.3, g: 3 },
  { w: 'and', x: 0.1, y: -0.3, g: 3 },
  { w: 'said', x: -0.4, y: -0.1, g: 3 },
]
const GROUPS = ['sport', 'finance', 'weather', 'function words']
const RANGE: [number, number] = [-4, 4]
const TOP = 5
const STEP = 0.05
const snap = (v: number) => Number((Math.round(Math.min(4, Math.max(-4, v)) / STEP) * STEP).toFixed(2))

/** ETM topic–word distribution: β_kv ∝ exp(ρ_vᵀ α_k), here with a two-dimensional topic vector α_k. */
export function EtmTopicVector() {
  const t = useTokens()
  const { values, set } = useParams({ ax: 2.2, ay: 1.8 })
  const { ax, ay } = values

  const beta = useMemo(() => toFlat(softmax(WORDS.map((d) => d.x * ax + d.y * ay))), [ax, ay])

  const order = beta.map((p, i) => [p, i] as const).sort((a, b) => b[0] - a[0])
  const top = order.slice(0, TOP).map(([, i]) => i)
  const h = item(entropy(beta))

  const build = useCallback(
    (fig: Figure) => {
      const slots = [t.tab0, t.tab1, t.tab2, t.tab3]
      const groupShapes = ['circle', 'rect', 'triangle', 'diamond']
      return cartesian(
        [
          points(
            GROUPS.map((name, g) => {
              const ws = WORDS.filter((d) => d.g === g)
              return {
                name,
                x: ws.map((d) => d.x),
                y: ws.map((d) => d.y),
                colour: slots[g],
                symbol: groupShapes[g],
                size: 8,
              }
            }),
          ),
          points([
            {
              name: `top ${TOP} words`,
              x: top.map((i) => WORDS[i].x),
              y: top.map((i) => WORDS[i].y),
              colour: t.fg,
              symbol: 'diamond',
              size: 16,
            },
          ]),
          vectorField([{ from: [0, 0], to: [ax, ay], magnitude: 1 }], { colour: t.fg, width: 2, head: 10 }),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'embedding dimension 1', limits: RANGE },
          y: { label: 'embedding dimension 2', limits: RANGE },
        },
      )
    },
    [t, top, ax, ay],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A topic is a vector in word-embedding space"
      controls={
        <>
          <NumberField label="α₁" value={ax} onChange={(v) => set({ ax: v })} min={-4} max={4} step={STEP} />
          <NumberField label="α₂" value={ay} onChange={(v) => set({ ay: v })} min={-4} max={4} step={STEP} />
        </>
      }
      caption={
        <MathText text="Each point is a word embedding $\rhovec_v$; the arrow is a topic embedding $\alphavec_k$. Topic $k$ gives word $v$ probability $\beta_{kv} \propto \exp(\rhovec_v^\top\alphavec_k)$, so the top words (ink diamonds) are those furthest along the arrow's direction. Drag the arrow's tip. A longer arrow makes the topic sharper; a short one spreads it over the whole vocabulary. Function words sit near the origin, so their inner product with any topic vector is near zero and they rarely top a topic." />
      }
      readouts={[
        {
          label: 'top words',
          value: order
            .slice(0, TOP)
            .map(([p, i]) => `${WORDS[i].w} ${p.toFixed(3)}`)
            .join(', '),
        },
        { label: 'perplexity of the topic', value: formatNumber(Math.exp(h)) },
      ]}
    >
      <div className="mx-auto w-full max-w-md">
        <ResponsiveChart
          square
          build={build}
          overlay={
            <DraggablePoints
              points={[[ax, ay]]}
              constrain={inBox(RANGE, RANGE)}
              onChange={(pts) => {
                const p = pts[0]
                if (p) set({ ax: snap(p[0]), ay: snap(p[1]) })
              }}
              colour={t.fg}
              labels={['topic vector α']}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
