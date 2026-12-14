import { useCallback, useMemo } from 'react'
import { cartesian, heatmap, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import palette from '@design/palette.json'
import { BETAS, bottleneckSweep, distinctCodes, INPUTS, LABELS } from '../_shared/bottleneck'

const CODE_SIZES = [2, 3, 4, 6].map((v) => ({ value: v, label: String(v) }))
const XS = Array.from({ length: INPUTS }, (_, i) => i + 1)
const LOG_BETAS = BETAS.map((b) => Math.log(b))

/** The grid index whose beta is nearest to b on a log scale. */
function nearestStep(b: number): number {
  const l = Math.log(b)
  let best = 0
  LOG_BETAS.forEach((v, i) => {
    if (Math.abs(v - l) < Math.abs(LOG_BETAS[best] - l)) best = i
  })
  return best
}

/**
 * The information bottleneck on a twelve-valued input X and a three-valued label Y. Left: the information curve traced by
 * the optimal code as beta rises from 1 to 100, with the operating point at the chosen beta. Right: the encoder q(z | x)
 * at that beta, and the label conditional p(y | x) it compresses.
 */
export function BottleneckCurve() {
  const t = useTokens()
  const { values, set } = useParams({ width: 2.5, clusters: 4, step: 30 })
  const { width, clusters, step } = values

  const sweep = useMemo(() => bottleneckSweep({ width, clusters, seed: 1 }), [width, clusters])
  const beta = BETAS[step]
  const ix = sweep.compression[step]
  const iy = sweep.relevance[step]
  const vertices = useMemo(() => sweep.compression.map((c, i): [number, number] => [c, sweep.relevance[i]]), [sweep])

  // The encoder at the chosen beta, with code values that predict Y identically merged.
  const encoder = useMemo(() => distinctCodes(sweep.encoders[step], sweep.conditional), [sweep, step])

  const xMax = Math.log2(clusters) * 1.08
  const yMax = Math.max(sweep.information * 1.12, 0.05)

  const buildCurve = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: '$I(Z; Y) = I(X; Y)$',
              x: [0, xMax],
              y: [sweep.information, sweep.information],
              colour: t.muted,
              dash: 'dashed',
            },
            {
              name: '$I(Z; Y) = I(X; Z)$',
              x: [0, sweep.information],
              y: [0, sweep.information],
              colour: t.muted,
              dash: 'dotted',
            },
            { name: 'optimal codes', x: sweep.compression, y: sweep.relevance, colour: t.tab0, width: 2 },
          ]),
          points([
            { name: `$\\beta$ = ${formatNumber(beta)}`, x: [ix], y: [iy], colour: t.fg, symbol: 'diamond', size: 11 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'compression $I(X; Z)$ (bits)', limits: [0, xMax] },
          y: { label: 'relevance $I(Z; Y)$ (bits)', limits: [0, yMax] },
        },
      ),
    [sweep, beta, ix, iy, xMax, yMax, t],
  )

  const buildEncoder = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          heatmap(encoder, {
            x: XS,
            y: encoder.map((_, z) => z + 1),
            ramp: palette.sequential,
            range: [0, 1],
            label: '$q(z \\mid x)$',
            cellText: (v, row, col) => `q(z = ${row + 1} | x = ${col + 1}) = ${formatNumber(v)}`,
          }),
        ],
        {
          figure: fig,
          x: { label: 'input $x$' },
          y: { label: 'code $z$' },
        },
      ),
    [encoder],
  )

  const buildLabels = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(
            Array.from({ length: LABELS }, (_, y) => ({
              name: `$p(y = ${y + 1} \\mid x)$`,
              x: XS,
              y: sweep.conditional.map((row) => row[y]),
              colour: [t.tab1, t.tab2, t.tab3][y],
              width: 2,
              markers: true,
            })),
          ),
        ],
        {
          figure: fig,
          x: { label: 'input $x$', limits: [0.5, INPUTS + 0.5] },
          y: { label: '$p(y \\mid x)$', limits: [0, 1] },
        },
      ),
    [sweep, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The information curve and the code at one $\beta$"
      caption={`$X$ takes ${INPUTS} equally likely values, $x$ = 1, …, ${INPUTS}, and $Y$ three values, with $p(y \\mid x)$ proportional to $\\exp(-(x - c_y)^2 / 2w^2)$ for centres $c_y$ = 2.5, 6.5 and 10.5 and width $w$. For each $\\beta$ on a grid of 61 values from 1 to 100, the engine's information bottleneck iterates the self-consistent equations to convergence, starting from the code found at the previous $\\beta$. Left: the compression and relevance of each optimal code, in bits. No code lies above the dashed line $I(Z; Y) = I(X; Y)$ or the dotted line $I(Z; Y) = I(X; Z)$. Below the critical $\\beta$, where the code that ignores $X$ stops being a local minimum, the optimal code sits at the origin. Above it the curve rises with slope $1/\\beta$ at each operating point, and it flattens once the allowed code values are used up. Right: the encoder $q(z \\mid x)$ at the chosen $\\beta$, with code values that predict $Y$ identically merged and the rest ordered by the inputs they hold, above the label conditional it compresses. The code first splits the inputs into a left and a right half, then adds a middle value, then a fourth; soft assignments near the boundaries harden as $\\beta$ grows. Drag the diamond along the curve to choose $\\beta$.`}
      controls={
        <>
          <NumberField
            label="$\beta$"
            value={beta}
            onChange={(v) => set({ step: nearestStep(v) })}
            min={1}
            max={100}
            log
            ladder={[1, 1.5, 2, 3, 5, 10, 20, 50, 100]}
          />
          <NumberField
            label="label width $w$"
            value={width}
            onChange={(v) => set({ width: v })}
            min={1}
            max={5}
            step={0.5}
          />
          <Choice
            label="code values"
            value={clusters}
            options={CODE_SIZES}
            onChange={(v) => set({ clusters: v })}
            width="auto"
          />
        </>
      }
      readouts={[
        { label: '$\\beta$', value: formatNumber(beta) },
        { label: 'critical $\\beta$', value: formatNumber(sweep.criticalBeta) },
        { label: '$I(X; Z)$', value: `${formatNumber(ix)} bits` },
        { label: '$I(Z; Y)$', value: `${formatNumber(iy)} bits` },
        { label: '$I(X; Y)$', value: `${formatNumber(sweep.information)} bits` },
        { label: 'effective code values $2^{I(X; Z)}$', value: formatNumber(2 ** ix) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart
          aspect={1}
          build={buildCurve}
          overlay={
            <DraggablePoints
              points={[[ix, iy]]}
              labels={['operating point at β']}
              colour={t.tab4}
              constrain={(p) => {
                let best = 0
                let bestD = Number.POSITIVE_INFINITY
                vertices.forEach(([a, b], i) => {
                  const d = ((a - p[0]) / xMax) ** 2 + ((b - p[1]) / yMax) ** 2
                  if (d < bestD - 1e-12) {
                    bestD = d
                    best = i
                  }
                })
                return vertices[best]
              }}
              onChange={(pts) => {
                const p = pts[0]
                if (p === undefined) return
                const i = vertices.findIndex(([a, b]) => a === p[0] && b === p[1])
                if (i >= 0) set({ step: i })
              }}
            />
          }
        />
        <div className="flex flex-col gap-2">
          <ResponsiveChart aspect={720 / 360} build={buildEncoder} />
          <ResponsiveChart aspect={720 / 280} build={buildLabels} />
        </div>
      </div>
    </FigureFrame>
  )
}
