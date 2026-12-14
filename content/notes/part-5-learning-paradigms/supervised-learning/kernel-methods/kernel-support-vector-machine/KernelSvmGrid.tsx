import { useCallback, useEffect, useMemo, useState } from 'react'
import palette from '@design/palette.json'
import { cartesian, contours, heatmap, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  chain,
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  onGrid,
  ResponsiveChart,
  useColourMode,
  useJob,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import {
  classificationData,
  decisionField,
  gammaToLengthScale,
  type GridSetting,
  LOG_C,
  LOG_GAMMA,
  type Shape,
  SHAPES,
  WINDOW,
} from '../_shared/kernelSvm'

const C_BOX: [number, number] = [LOG_C[0], LOG_C[LOG_C.length - 1]]
const GAMMA_BOX: [number, number] = [LOG_GAMMA[0], LOG_GAMMA[LOG_GAMMA.length - 1]]
const STEP = LOG_C[1] - LOG_C[0]
const FIELD_RANGE: [number, number] = [-2, 2]

/** The last finished result of a job, kept while a new one runs. */
function useLastResult<R>(result: R | undefined): R | undefined {
  const [held, setHeld] = useState<R | undefined>(result)
  useEffect(() => {
    if (result !== undefined) setHeld(result)
  }, [result])
  return result ?? held
}

/**
 * Held-out accuracy of an RBF SVM over a logarithmic (C, γ) grid, with the decision function of the cell under the
 * draggable handle.
 */
export function KernelSvmGrid() {
  const t = useTokens()
  const mode = useColourMode()
  const { values, set } = useParams({
    shape: 'moons' as Shape,
    n: 100,
    noise: 0.25,
    seed: 1,
    logC: 1,
    logGamma: 0.5,
  })
  const setting: GridSetting = useMemo(
    () => ({ shape: values.shape, n: values.n, noise: values.noise, seed: values.seed }),
    [values.shape, values.n, values.noise, values.seed],
  )
  const stages = useMemo(
    () => [
      contentStage<undefined, number[][]>({
        name: 'training 81 machines',
        module: 'kernel-support-vector-machine/grid',
        fn: 'svmGrid',
        input: () => setting,
      }),
    ],
    [setting],
  )
  const job = useJob<number[][]>({ stages, inputs: [setting] })
  const grid = useLastResult(job.phase === 'done' ? job.result : undefined)
  const stale = job.phase === 'running'

  const col = Math.round((values.logC - C_BOX[0]) / STEP)
  const row = Math.round((values.logGamma - GAMMA_BOX[0]) / STEP)
  const best = useMemo(() => {
    if (!grid) return undefined
    let b = { acc: -1, r: 0, c: 0 }
    grid.forEach((cells, r) =>
      cells.forEach((acc, c) => {
        if (acc > b.acc) b = { acc, r, c }
      }),
    )
    return b
  }, [grid])

  const train = useMemo(() => classificationData(setting.shape, setting.n, setting.noise, setting.seed, 1), [setting])
  const C = 10 ** values.logC
  const gamma = 10 ** values.logGamma
  const field = useMemo(
    () => decisionField(train, C, gammaToLengthScale(gamma), setting.shape, 41),
    [train, C, gamma, setting.shape],
  )

  const buildGrid = useCallback(
    (fig: Figure) =>
      cartesian(
        grid
          ? [
              heatmap(grid, {
                x: LOG_C,
                y: LOG_GAMMA,
                ramp: palette.sequential,
                range: [0.5, 1],
                label: 'held-out accuracy',
                opacity: stale ? 0.4 : 1,
              }),
              ...(best
                ? [
                    points([
                      {
                        name: 'best cell',
                        x: [LOG_C[best.c]],
                        y: [LOG_GAMMA[best.r]],
                        colour: t.fg,
                        symbol: 'diamond',
                        size: 14,
                      },
                    ]),
                  ]
                : []),
            ]
          : [],
        {
          figure: fig,
          x: { label: 'log₁₀ C', limits: [C_BOX[0] - STEP / 2, C_BOX[1] + STEP / 2] },
          y: { label: 'log₁₀ γ', limits: [GAMMA_BOX[0] - STEP / 2, GAMMA_BOX[1] + STEP / 2] },
        },
      ),
    [grid, best, stale, t],
  )

  const buildField = useCallback(
    (fig: Figure) => {
      const of = (c: number) => train.x.filter((_, i) => train.y[i] === c)
      const [neg, pos] = [of(0), of(1)]
      const clipped = field.field.map((r) => r.map((v) => Math.max(FIELD_RANGE[0], Math.min(FIELD_RANGE[1], v))))
      return cartesian(
        [
          heatmap(clipped, {
            x: field.gx,
            y: field.gy,
            ramp: [...palette.diverging.negative, palette.diverging.midpoint[mode], ...palette.diverging.positive],
            range: FIELD_RANGE,
            centre: 0,
            label: 'f(x)',
          }),
          contours(field.field, { x: field.gx, y: field.gy, levels: [0], colour: t.fg, labels: false }),
          points([
            { name: 'class −1', x: neg.map((p) => p[0]), y: neg.map((p) => p[1]), colour: t.tab0, size: 6 },
            {
              name: 'class +1',
              x: pos.map((p) => p[0]),
              y: pos.map((p) => p[1]),
              colour: t.tab1,
              symbol: 'rect',
              size: 6,
            },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'x₁', limits: WINDOW[setting.shape].x },
          y: { label: 'x₂', limits: WINDOW[setting.shape].y },
        },
      )
    },
    [field, train, setting.shape, mode, t],
  )

  const here = grid?.[row]?.[col]
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Choosing $C$ and $\gamma$ by held-out accuracy"
      caption="Left: accuracy on 500 fresh points of an RBF SVM trained on $n$ points, at every $(C, \gamma)$ of a grid with half-decade steps; the ink diamond marks the best cell. Drag the handle to pick a cell; right: that machine's decision function and boundary. Small $C$ with small $\gamma$ underfits (a nearly linear boundary), large $\gamma$ overfits (islands around single points), and the good cells lie along a diagonal ridge, where a smaller $\gamma$ needs a larger $C$."
      controls={
        <>
          <Select label="data" value={values.shape} options={SHAPES} onChange={(v) => set({ shape: v })} />
          <NumberField
            label="training points n"
            value={values.n}
            onChange={(v) => set({ n: v })}
            min={20}
            max={300}
            step={10}
            integer
            ladder={[50, 100, 200, 300]}
          />
          <NumberField
            label="noise"
            value={values.noise}
            onChange={(v) => set({ noise: v })}
            min={0}
            max={0.5}
            step={0.01}
          />
          <NumberField
            label="data seed"
            value={values.seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={100}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'C, γ', value: `${formatNumber(C)}, ${formatNumber(gamma)}` },
        { label: 'held-out accuracy here', value: here === undefined ? '…' : formatNumber(here) },
        {
          label: 'best cell',
          value: best
            ? `C = ${formatNumber(10 ** LOG_C[best.c])}, γ = ${formatNumber(10 ** LOG_GAMMA[best.r])}: ${formatNumber(best.acc)}`
            : '…',
        },
        { label: 'support vectors', value: `${field.support.length} of ${values.n}` },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart
          square
          build={buildGrid}
          overlay={
            <DraggablePoints
              points={[[values.logC, values.logGamma]]}
              constrain={chain(onGrid(STEP), inBox(C_BOX, GAMMA_BOX))}
              onChange={(pts) => {
                const p = pts[0]
                if (p) set({ logC: p[0], logGamma: p[1] })
              }}
              colour={t.tab2}
              labels={['(C, γ)']}
            />
          }
        />
        <ResponsiveChart square build={buildField} />
      </div>
    </FigureFrame>
  )
}
