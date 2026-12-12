import { useCallback, useMemo } from 'react'
import { cartesian, histogram as bars, lines } from 'omai-render/charts'
import { niceRange, type Figure } from 'omai-render/figure'
import {
  Choice,
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Button } from '@/components/ui/button'
import { iqr, std } from 'omai-engine/stats'
import { linspace, toFlat } from 'omai-engine/tensor'
import { useHeldRange } from '../../_shared/charts'
import { DOMAIN, ise, sample, trueDensityAt } from '../_shared/bimodal'
import { equalCountHistogram, equalWidthHistogram, histogramCv } from '../_shared/histograms'

const GRID = Array.from(toFlat(linspace(DOMAIN[0], DOMAIN[1], 400)))
const TRUTH = trueDensityAt(GRID)
const CV_WIDTHS = Array.from(toFlat(linspace(0.05, 1.5, 146)))

type Layout = 'width' | 'count'
const LAYOUTS = [
  { value: 'width', label: 'equal width' },
  { value: 'count', label: 'equal count' },
] as const satisfies readonly { value: Layout; label: string }[]

export function HistogramExplorer() {
  const t = useTokens()
  const { values, set } = useParams({ width: 0.5, origin: 0, n: 200, layout: 'width' as Layout })
  const { width, origin, n, layout } = values
  const data = useMemo(() => sample(n, 23), [n])
  const rules = useMemo(() => {
    const scott = 3.49 * std(data, { ddof: 1 }) * n ** (-1 / 3)
    const fd = 2 * iqr(data) * n ** (-1 / 3)
    const sturges = (Math.max(...data) - Math.min(...data)) / (Math.ceil(Math.log2(n)) + 1)
    return { scott, fd, sturges }
  }, [data, n])
  const cvWidth = useMemo(() => {
    const scores = CV_WIDTHS.map((h) => histogramCv(data, h, origin))
    return CV_WIDTHS[scores.indexOf(Math.min(...scores))]
  }, [data, origin])
  const hist = useMemo(
    () => (layout === 'width' ? equalWidthHistogram(data, width, origin, DOMAIN) : equalCountHistogram(data, width)),
    [data, width, origin, layout],
  )
  const error = ise(GRID, GRID.map(hist.at), TRUTH)

  const yRange = useHeldRange(niceRange([0, Math.max(...hist.heights, ...TRUTH)]), layout)

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          bars(hist.centres, {
            bins: hist.edges,
            weights: hist.heights,
            name: 'histogram',
            colour: t.tab0,
            opacity: 0.6,
          }),
          lines([{ name: 'true density', x: GRID, y: TRUTH, colour: t.tab1, width: 2, dash: 'dashed' }]),
        ],
        { figure: fig, x: { label: 'x', limits: DOMAIN }, y: { label: 'density', limits: yRange } },
      ),
    [hist, yRange, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Bin width and bin origin"
      caption="A density histogram of a sample from a two-component Gaussian mixture (dashed). Drag the vertical line to move one bin edge, which shifts the whole grid of bins: with wide bins the shape changes noticeably, even though the data do not. The bin width trades bias (wide bins flatten the narrow mode) against variance (narrow bins are noisy). The buttons apply the Freedman–Diaconis rule, Scott's rule and least-squares cross-validation. Equal-count bins put their edges at sample quantiles, as many bins as equal-width bins of the chosen width would put over the data's range: narrow where the data are dense, wide in the tails, and independent of the origin."
      controls={
        <>
          <NumberField
            label="bin width h"
            value={width}
            onChange={(v) => set({ width: v })}
            min={0.05}
            max={1.5}
            step={0.01}
          />
          <NumberField
            label="bin edge position"
            value={origin}
            onChange={(v) => set({ origin: v })}
            min={-1.5}
            max={1.5}
            step={0.01}
          />
          <NumberField
            label="sample size n"
            value={n}
            onChange={(v) => set({ n: v })}
            min={20}
            max={1000}
            step={10}
            integer
          />
          <Choice label="bins" value={layout} options={LAYOUTS} onChange={(v) => set({ layout: v })} />
          <div className="flex flex-wrap gap-2">
            <Button variant="outline" size="sm" onClick={() => set({ width: rules.fd })}>
              Freedman–Diaconis
            </Button>
            <Button variant="outline" size="sm" onClick={() => set({ width: rules.scott })}>
              Scott
            </Button>
            <Button variant="outline" size="sm" onClick={() => set({ width: cvWidth })}>
              Cross-validation
            </Button>
          </div>
        </>
      }
      readouts={[
        { label: 'integrated squared error', value: formatNumber(error) },
        { label: 'Freedman–Diaconis h', value: formatNumber(rules.fd) },
        { label: 'Scott h', value: formatNumber(rules.scott) },
        { label: 'Sturges h', value: formatNumber(rules.sturges) },
        { label: 'cross-validated h', value: formatNumber(cvWidth) },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 340}
        narrowAspect={1.2}
        build={build}
        overlay={
          layout === 'width' ? (
            <DraggableLine
              axis="x"
              value={origin}
              min={-1.5}
              max={1.5}
              step={0.01}
              label="bin edge"
              onChange={(v) => set({ origin: v })}
            />
          ) : undefined
        }
      />
    </FigureFrame>
  )
}
