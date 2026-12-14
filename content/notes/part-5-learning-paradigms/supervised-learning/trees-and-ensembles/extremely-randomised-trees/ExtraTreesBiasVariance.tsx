import { useCallback, useMemo, useState } from 'react'
import { band, cartesian, histogram, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useJob, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { ET_GRID, ET_METHODS, ET_RANGE, type EtInput, type EtResult, etTruth } from '../_shared/extra-trees'

const PARTS = ['squared bias', 'variance']
const partOfTick = (v: number) => PARTS[Math.round(v)] ?? ''

/**
 * A random forest and extra-trees refitted to many training sets from one curve: their mean fits, the spread across
 * training sets, a few single fits, and the integrated squared bias and variance of each.
 */
export function ExtraTreesBiasVariance() {
  const t = useTokens()
  const { values, set } = useParams({ minSplit: 10, trees: 50, replicates: 30, n: 100, noise: 0.3, draws: 3, seed: 1 })
  const { minSplit, trees, replicates, n, noise, draws, seed } = values
  const input = useMemo(
    (): EtInput => ({ minSplit, trees, replicates, n, noise, seed }),
    [minSplit, trees, replicates, n, noise, seed],
  )
  const stages = useMemo(
    () => [
      contentStage<undefined, EtResult>({
        name: 'refitting both ensembles',
        module: 'trees-and-ensembles/_shared/extra-trees',
        fn: 'study',
        input: () => input,
      }),
    ],
    [input],
  )
  const job = useJob<EtResult>({ stages, inputs: [input] })
  const [last, setLast] = useState<EtResult | undefined>(undefined)
  const finished = job.phase === 'done' ? job.result : undefined
  if (finished !== undefined && finished !== last) setLast(finished)
  const run = finished ?? last
  const colours = useMemo(() => [t.tab0, t.tab1], [t])

  const buildFits = useCallback(
    (fig: Figure) => {
      const axes = {
        figure: fig,
        x: { label: '$x$', limits: ET_RANGE },
        y: { label: '$y$', limits: [-1.8, 2] as [number, number] },
      }
      if (run === undefined) return cartesian([], axes)
      const shown = Math.min(draws, run.methods[0].fits.length)
      return cartesian(
        [
          ...(run.first.x.length
            ? [points([{ name: 'one training set', x: run.first.x, y: run.first.y, colour: t.muted, size: 3 }])]
            : []),
          band(
            run.methods.map((m, k) => ({
              name: `${ET_METHODS[k]}, mean ± 1 sd over training sets`,
              x: ET_GRID,
              lower: m.mean.map((v, g) => v - m.sd[g]),
              upper: m.mean.map((v, g) => v + m.sd[g]),
              colour: colours[k],
              opacity: 0.15,
            })),
          ),
          lines([
            ...run.methods.flatMap((m, k) =>
              m.fits.slice(0, shown).map((f, r) => ({
                name: r === 0 ? `${ET_METHODS[k]}, single fits` : undefined,
                x: ET_GRID,
                y: f,
                colour: colours[k],
                width: 0.7,
                opacity: 0.5,
              })),
            ),
            ...run.methods.map((m, k) => ({
              name: `${ET_METHODS[k]}, mean fit`,
              x: ET_GRID,
              y: m.mean,
              colour: colours[k],
              width: 2,
            })),
            {
              name: 'true curve',
              x: ET_GRID,
              y: ET_GRID.map(etTruth),
              colour: t.fg,
              width: 1.2,
              dash: 'dashed' as const,
            },
          ]),
        ],
        axes,
      )
    },
    [run, draws, t, colours],
  )

  const buildParts = useCallback(
    (fig: Figure) => {
      const axes = {
        figure: fig,
        x: { label: '', limits: [-0.5, 1.5] as [number, number], format: partOfTick, ticks: { interval: 1 } },
        y: { label: 'averaged over $x$' },
      }
      if (run === undefined) return cartesian([], axes)
      return cartesian(
        run.methods.map((m, k) => {
          const xs = [0 + (k - 0.5) * 0.3, 1 + (k - 0.5) * 0.3]
          return histogram(xs, {
            bins: xs.flatMap((x) => [x - 0.13, x + 0.13]),
            weights: [m.bias2, m.variance],
            name: ET_METHODS[k],
            colour: colours[k],
            opacity: 0.85,
          })
        }),
        axes,
      )
    },
    [run, colours],
  )

  const status = job.phase === 'running' ? ` (refitting… ${Math.round(100 * job.progress)}%)` : ''
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Bias and variance of extra-trees and a random forest"
      caption={`Both ensembles (omai's randomForestRegressor and extraTreesRegressor, ${trees} trees each) are refitted to ${replicates} training sets of ${n} points (grey) from the dashed ink curve with noise of standard deviation ${noise}. With one feature the forest's feature sampling does nothing, so it is bagged CART trees; extra-trees use every row and one uniform threshold per node. Left: the mean fit of each ensemble over the training sets (random forest blue, extra-trees orange), a band of ± 1 standard deviation, and single fits as thin lines. Right: the squared bias and the variance of each ensemble, averaged over $x$. At $n_{\\min} = 10$ extra-trees have about half the forest's variance at a similar bias. At $n_{\\min} = 2$ their trees split down to single points, the average interpolates each training set's noise, and their variance exceeds the forest's, whose bootstrap still averages neighbouring points.${status}`}
      controls={
        <>
          <NumberField
            label="minimum node size to split $n_{\min}$"
            value={minSplit}
            onChange={(v) => set({ minSplit: v })}
            min={2}
            max={40}
            step={1}
            integer
            ladder={[2, 5, 10, 20]}
          />
          <NumberField
            label="trees per ensemble $M$"
            value={trees}
            onChange={(v) => set({ trees: v })}
            min={1}
            max={200}
            step={1}
            integer
            ladder={[1, 10, 50, 200]}
          />
          <NumberField
            label="training sets $R$"
            value={replicates}
            onChange={(v) => set({ replicates: v })}
            min={5}
            max={60}
            step={1}
            integer
            ladder={[10, 30, 60]}
          />
          <NumberField
            label="points per training set"
            value={n}
            onChange={(v) => set({ n: v })}
            min={20}
            max={300}
            step={1}
            integer
            ladder={[50, 100, 300]}
          />
          <NumberField
            label="noise standard deviation"
            value={noise}
            onChange={(v) => set({ noise: v })}
            min={0.05}
            max={1}
            step={0.05}
          />
          <NumberField
            label="single fits drawn"
            value={draws}
            onChange={(v) => set({ draws: v })}
            min={0}
            max={20}
            step={1}
            integer
            ladder={[0, 3, 10]}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={99} step={1} integer />
        </>
      }
      readouts={ET_METHODS.flatMap((name, k) => {
        const m = run?.methods[k]
        return [
          { label: `${name}: squared bias`, value: m ? formatNumber(m.bias2) : '…' },
          { label: `${name}: variance`, value: m ? formatNumber(m.variance) : '…' },
          { label: `${name}: sum`, value: m ? formatNumber(m.bias2 + m.variance) : '…' },
        ]
      })}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
        <div className="md:col-span-2">
          <ResponsiveChart aspect={3 / 2} build={buildFits} />
        </div>
        <ResponsiveChart aspect={3 / 4} build={buildParts} />
      </div>
    </FigureFrame>
  )
}
