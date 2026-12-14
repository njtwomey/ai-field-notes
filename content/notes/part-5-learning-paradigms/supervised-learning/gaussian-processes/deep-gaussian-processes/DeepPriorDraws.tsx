import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Generator, keyFromPath } from 'omai-engine/random'
import { linspace, toFlat } from 'omai-engine/tensor'
import { deepGpDraw } from '../_shared/deep'

const X_RANGE: [number, number] = [-5, 5]
const GRID = toFlat(linspace(X_RANGE[0], X_RANGE[1], 151))
const STEP = GRID[1] - GRID[0]
const LAYERS = 3
const Y_RANGE: [number, number] = [-3.2, 3.2]

/** Fraction of grid intervals where a path's slope is below 0.05 in magnitude. */
const flatFraction = (f: readonly number[]) =>
  f.slice(1).filter((v, i) => Math.abs(v - f[i]) / STEP < 0.05).length / (f.length - 1)

/** Prior draws of 1-, 2- and 3-layer deep GPs, which share their earlier layers, and the hidden layer as a warp. */
export function DeepPriorDraws() {
  const t = useTokens()
  const { values: state, set } = useParams({ ell: 1, draws: 5, seed: 1 })

  const paths = useMemo(
    () =>
      Array.from({ length: state.draws }, (_, d) =>
        deepGpDraw(
          GRID,
          LAYERS,
          state.ell,
          Array.from({ length: LAYERS }, (_, l) =>
            toFlat(new Generator(keyFromPath(0, 4500, state.seed, d, l)).normal([GRID.length])),
          ),
        ),
      ),
    [state.ell, state.draws, state.seed],
  )
  const flat = useMemo(
    () =>
      Array.from(
        { length: LAYERS },
        (_, l) => paths.reduce((s, p) => s + flatFraction(p[l]), 0) / Math.max(paths.length, 1),
      ),
    [paths],
  )

  const curves = useCallback(
    (select: (p: number[][]) => { x: number[]; y: number[] }) =>
      lines(
        paths.map((p, d) => ({
          name: d === 0 ? 'highlighted draw' : `draw ${d + 1}`,
          ...select(p),
          colour: d === 0 ? t.fg : t.tab0,
          width: d === 0 ? 1.8 : 1,
          opacity: d === 0 ? 1 : 0.55,
        })),
      ),
    [paths, t],
  )
  const buildLayer = useCallback(
    (layer: number) => (fig: Figure) =>
      cartesian([curves((p) => ({ x: GRID, y: p[layer] }))], {
        figure: fig,
        title: `${layer + 1} layer${layer === 0 ? '' : 's'}`,
        x: { label: 'x', limits: X_RANGE },
        y: { label: `f${layer + 1}(x)`, limits: Y_RANGE },
      }),
    [curves],
  )
  const buildOne = useMemo(() => buildLayer(0), [buildLayer])
  const buildTwo = useMemo(() => buildLayer(1), [buildLayer])
  const buildThree = useMemo(() => buildLayer(2), [buildLayer])
  const buildWarp = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(
            paths.length
              ? [{ name: 'layer 2 against the hidden layer', x: paths[0][0], y: paths[0][1], colour: t.fg, width: 1.5 }]
              : [],
          ),
        ],
        {
          figure: fig,
          title: 'highlighted draw: layer 2 against its input',
          x: { label: 'hidden value h = f1(x)', limits: Y_RANGE },
          y: { label: 'f2 = g2(h)', limits: Y_RANGE },
        },
      ),
    [paths, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Composing Gaussian processes"
      caption="Prior draws of deep GPs with squared exponential layers of unit variance and a common length-scale $\ell$. Each layer takes the previous layer's output as its input, so the 2-layer draw is the 1-layer draw passed through a second GP, and the 3-layer draw passes that through a third; the highlighted draw (ink) is the same draw in every panel. Where the hidden layer $f_1$ is flat, a whole interval of $x$ maps to nearly one input of the next layer, and the output is flat there too; where $f_1$ is steep, the output changes quickly. Deep draws therefore alternate flat plateaus and sharp transitions, which a single stationary GP cannot produce. The last panel plots layer 2 against its own input $h = f_1(x)$ for the highlighted draw: the curve retraces one smooth GP draw $g_2$ back and forth as $f_1$ sweeps up and down. With more layers or longer length-scales, most of each path becomes flat (readouts)."
      controls={
        <>
          <NumberField
            label="length-scale ℓ"
            value={state.ell}
            onChange={(ell) => set({ ell })}
            min={0.3}
            max={3}
            log
            ladder={[0.5, 1, 2]}
          />
          <NumberField
            label="draws"
            value={state.draws}
            onChange={(draws) => set({ draws })}
            min={1}
            max={12}
            step={1}
            integer
          />
          <NumberField
            label="seed"
            value={state.seed}
            onChange={(seed) => set({ seed })}
            min={1}
            max={50}
            step={1}
            integer
          />
        </>
      }
      readouts={flat.map((v, l) => ({
        label: `flat fraction, ${l + 1} layer${l === 0 ? '' : 's'}`,
        value: formatNumber(Number(v.toFixed(2))),
      }))}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={360 / 240} build={buildOne} />
        <ResponsiveChart className="min-w-0" aspect={360 / 240} build={buildTwo} />
        <ResponsiveChart className="min-w-0" aspect={360 / 240} build={buildThree} />
        <ResponsiveChart className="min-w-0" aspect={360 / 240} build={buildWarp} />
      </div>
    </FigureFrame>
  )
}
