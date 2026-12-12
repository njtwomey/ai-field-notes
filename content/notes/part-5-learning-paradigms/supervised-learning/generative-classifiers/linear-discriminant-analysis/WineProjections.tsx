import { useCallback, useMemo } from 'react'
import { cartesian, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, ResponsiveChart, Toggle, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { wineProjections } from '../_shared/wine-projection'

const SYMBOLS = ['circle', 'rect', 'triangle'] as const

/** The wine data on its two discriminant axes beside its first two principal components. */
export function WineProjections() {
  const { values: s, set } = useParams({ standardise: true as boolean })
  const t = useTokens()
  const r = useMemo(() => wineProjections(s.standardise), [s.standardise])

  const scatter = useCallback(
    (rows: number[][], xl: string, yl: string) => (fig: Figure) => {
      const colours = [t.tab0, t.tab1, t.tab2]
      return cartesian(
        [
          points(
            [0, 1, 2].map((c) => {
              const mine = rows.filter((_, i) => r.y[i] === c)
              return {
                name: `cultivar ${c + 1}`,
                x: mine.map((p) => p[0]),
                y: mine.map((p) => p[1]),
                colour: colours[c],
                symbol: SYMBOLS[c],
                size: 6,
              }
            }),
          ),
        ],
        { figure: fig, x: { label: xl }, y: { label: yl } },
      )
    },
    [r, t],
  )
  const buildLda = useMemo(() => scatter(r.lda, 'discriminant axis 1', 'discriminant axis 2'), [scatter, r])
  const buildPca = useMemo(() => scatter(r.pca, 'principal component 1', 'principal component 2'), [scatter, r])

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Reduced-rank LDA against PCA on the wine data"
      caption="178 Italian wines described by 13 chemical measurements, from three cultivars (the UCI wine data). Left: the projection onto LDA's two discriminant axes, the leading eigenvectors of the within-class scatter inverted times the between-class scatter. Right: the first two principal components, which ignore the labels. With three classes LDA needs only two axes. Turning standardisation off leaves the discriminant view unchanged, because LDA is invariant to rescaling the features; PCA's first component then follows the feature with the largest raw variance (proline)."
      controls={<Toggle label="standardise features" value={s.standardise} onChange={(v) => set({ standardise: v })} />}
      readouts={[
        { label: 'LDA: between-class share of axes 1, 2', value: r.ldaShare.map((v) => formatNumber(v)).join(', ') },
        { label: 'PCA: variance share of components 1, 2', value: r.pcaShare.map((v) => formatNumber(v)).join(', ') },
        { label: 'LDA 5-fold accuracy, 13 features', value: formatNumber(r.ldaAccuracy) },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <div className="min-w-0">
          <p className="mb-1 text-center text-xs text-muted-foreground">Discriminant axes (supervised)</p>
          <ResponsiveChart square build={buildLda} />
        </div>
        <div className="min-w-0">
          <p className="mb-1 text-center text-xs text-muted-foreground">Principal components (unsupervised)</p>
          <ResponsiveChart square build={buildPca} />
        </div>
      </div>
    </FigureFrame>
  )
}
