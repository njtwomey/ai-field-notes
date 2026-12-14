import { useCallback, useMemo, useState } from 'react'
import { alignment, uniformity } from 'omai-engine/learn'
import { ntXent } from 'omai-engine/losses'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item } from 'omai-engine/tensor'
import { cartesian, lines, points as pointLayer } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  NumberField,
  onCircle,
  ResponsiveChart,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Button } from '@/components/ui/button'

const PAIRS = 4
const R = 1.35
const CIRCLE = Array.from({ length: 121 }, (_, i) => (2 * Math.PI * i) / 120)
const CIRCLE_X = CIRCLE.map(Math.cos)
const CIRCLE_Y = CIRCLE.map(Math.sin)
/** The pair (input) of each embedding: indices 2p and 2p + 1 are the two views of input p. */
const GROUP = Array.from({ length: 2 * PAIRS }, (_, i) => Math.floor(i / 2))
/** A marker shape per pair, so the two views of an input share colour and shape. */
const SYMBOLS = ['circle', 'rect', 'triangle', 'diamond']
const ON_CIRCLE = onCircle([0, 0], 1)
const clampLogTau = (v: number) => Math.min(0, Math.max(-2, Number((Math.round(v / 0.05) * 0.05).toFixed(2))))

type Pt = [number, number]
const at = (theta: number): Pt => [Math.cos(theta), Math.sin(theta)]

/** Angles for the 8 embeddings: indices 2p and 2p + 1 are the two views of input p. */
const PRESETS = {
  spread: Array.from({ length: 2 * PAIRS }, (_, i) => (Math.PI / 2) * Math.floor(i / 2) + (i % 2 ? 0.12 : -0.12)),
  collapsed: Array.from({ length: 2 * PAIRS }, (_, i) => 0.8 + 0.03 * i),
  misaligned: Array.from({ length: 2 * PAIRS }, (_, i) => (Math.PI / 4) * Math.floor(i / 2) + (i % 2 ? Math.PI : 0)),
}

function random(seed: number): number[] {
  const r = new Generator(keyFromPath(0, seed))
  return Array.from({ length: 2 * PAIRS }, () => 2 * Math.PI * item(r.uniform([])))
}

/**
 * Alignment E‖f(x) − f(y)‖² over positive pairs, uniformity log E exp(−2‖f(x) − f(y)‖²) over all pairs of distinct
 * embeddings, and the InfoNCE loss with each embedding as an anchor and the six non-partners as negatives (NT-Xent).
 */
function metrics(points: Pt[], tau: number) {
  return {
    align: alignment(
      points.filter((_, i) => i % 2 === 0),
      points.filter((_, i) => i % 2 === 1),
    ),
    uniform: uniformity(points),
    nce: item(ntXent(points, GROUP, { temperature: tau })),
  }
}

export function AlignUniform() {
  const t = useTokens()
  const [angles, setAngles] = useState<number[]>(PRESETS.spread)
  const [seed, setSeed] = useState(1)
  const { values, set } = useParams({ logTau: -0.7 })
  const tau = 10 ** values.logTau

  const points = useMemo(() => angles.map(at), [angles])
  const m = useMemo(() => metrics(points, tau), [points, tau])
  const slot = useCallback((p: number) => [t.tab0, t.tab1, t.tab2, t.tab3][p] ?? t.fg, [t])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'unit circle', x: CIRCLE_X, y: CIRCLE_Y, colour: t.muted, width: 1, opacity: 0.7 }]),
          // The two views of each input, joined by a segment (one curve, broken between pairs).
          lines([
            {
              x: points.flatMap((p, i) => (i % 2 === 0 ? [p[0], points[i + 1][0], NaN] : [])),
              y: points.flatMap((p, i) => (i % 2 === 0 ? [p[1], points[i + 1][1], NaN] : [])),
              colour: t.muted,
              width: 1,
            },
          ]),
          pointLayer(
            Array.from({ length: PAIRS }, (_, p) => ({
              name: `pair ${p + 1}`,
              x: [points[2 * p][0], points[2 * p + 1][0]],
              y: [points[2 * p][1], points[2 * p + 1][1]],
              colour: slot(p),
              symbol: SYMBOLS[p],
              size: 9,
            })),
          ),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { limits: [-R, R], show: false, splitLine: false },
          y: { limits: [-R, R], show: false, splitLine: false },
        },
      ),
    [points, t, slot],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Alignment and uniformity on the unit circle"
      caption="Eight normalised embeddings: four inputs, each seen through two augmentations that share a colour and marker shape. Drag any point along the circle. Alignment is small when the two views of each input sit together. Uniformity is small (more negative) when all eight points spread around the circle. A collapsed encoder is perfectly aligned but has the worst uniformity."
      controls={
        <>
          <NumberField
            label="InfoNCE temperature $\tau$"
            value={tau}
            onChange={(v) => set({ logTau: clampLogTau(Math.log10(v)) })}
            min={0.01}
            max={1}
            log
          />
          <div className="flex flex-wrap gap-2">
            <Button variant="outline" size="sm" onClick={() => setAngles(PRESETS.spread)}>
              Aligned and spread
            </Button>
            <Button variant="outline" size="sm" onClick={() => setAngles(PRESETS.collapsed)}>
              Collapsed
            </Button>
            <Button variant="outline" size="sm" onClick={() => setAngles(PRESETS.misaligned)}>
              Spread, not aligned
            </Button>
            <Button
              variant="outline"
              size="sm"
              onClick={() => {
                setSeed((s) => s + 1)
                setAngles(random(seed + 1))
              }}
            >
              Random
            </Button>
          </div>
        </>
      }
      readouts={[
        { label: 'alignment (lower is better)', value: formatNumber(m.align) },
        { label: 'uniformity (lower is better)', value: formatNumber(m.uniform) },
        { label: 'InfoNCE loss (nats)', value: formatNumber(m.nce) },
      ]}
    >
      <div className="mx-auto max-w-lg">
        <ResponsiveChart
          square
          build={build}
          overlay={
            <DraggablePoints
              points={points}
              constrain={ON_CIRCLE}
              colour={(i) => slot(GROUP[i])}
              onChange={(next) => {
                const i = next.findIndex((p, j) => p !== points[j])
                const p = next[i]
                if (p) setAngles((a) => a.map((v, j) => (j === i ? Math.atan2(p[1], p[0]) : v)))
              }}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
