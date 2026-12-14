import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'

type CorpusModeOption = 'length' | 'zipf' | 'heaps'

const CORPUS_MODE_OPTIONS: { value: CorpusModeOption; label: string }[] = [
  { value: 'length', label: 'Document Length & Context Truncation' },
  { value: 'zipf', label: 'Zipf’s Law (Term Frequency vs Rank)' },
  { value: 'heaps', label: 'Heaps’ Law (Vocabulary Growth Scaling)' },
]

export function CorpusStatisticsVisualizer() {
  const { values, set } = useParams({
    corpusMode: 'length' as CorpusModeOption,
    contextLimit: 1024,
    zipfSlope: 1.0,
    heapsExponent: 0.52,
  })

  const { corpusMode, contextLimit, zipfSlope, heapsExponent } = values

  const results = useMemo(() => {
    if (corpusMode === 'length') {
      // Document length distribution (lognormal density sampled at 20 length points from 100 to 5000)
      const lengths = [
        100, 200, 300, 400, 600, 800, 1000, 1200, 1500, 1800, 2000, 2400, 2800, 3200, 3600, 4000, 4500, 5000,
      ]
      // Lognormal parameters: mu = 6.8 (mean ~900 tokens), sigma = 0.8
      const densities = lengths.map((l) => {
        const logl = Math.log(l)
        const d = (1 / (l * 0.8 * Math.sqrt(2 * Math.PI))) * Math.exp(-Math.pow(logl - 6.8, 2) / (2 * 0.64))
        return d * 150000 // scaled frequency %
      })

      // Truncation line at contextLimit
      const cutoff = lengths.map((l) => (l === contextLimit ? 50 : 0))

      // Estimate truncated document fraction
      const truncatedPct =
        lengths
          .filter((l) => l > contextLimit)
          .reduce((sum, _, i) => sum + (densities[lengths.length - 1 - i] || 0), 0) / 10

      return {
        x: lengths,
        y: densities,
        baseline: cutoff,
        truncatedPct: Math.min(95, Math.max(1, truncatedPct)),
      }
    } else if (corpusMode === 'zipf') {
      // Ranks 1 to 20 on log scale (log10(rank) vs log10(freq))
      // freq(r) = C / r^s
      const ranks = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000]
      const logRanks = ranks.map((r) => Math.log10(r))
      const logFreqs = ranks.map((r) => 5.0 - zipfSlope * Math.log10(r))
      const idealSlope1 = ranks.map((r) => 5.0 - 1.0 * Math.log10(r))

      return {
        x: logRanks,
        y: logFreqs,
        baseline: idealSlope1,
        truncatedPct: 0,
      }
    } else {
      // Heaps law: V(N) = 30 * N^beta for N in [1k, 1M]
      // N sampled at 12 log points: 1k to 1M
      const nValues = [1000, 3000, 10000, 30000, 100000, 300000, 1000000]
      const logN = nValues.map((n) => Math.log10(n))
      const vocabSize = nValues.map((n) => Math.log10(30 * Math.pow(n, heapsExponent)))
      const linearBound = nValues.map((n) => Math.log10(n * 0.3))

      return {
        x: logN,
        y: vocabSize,
        baseline: linearBound,
        truncatedPct: 0,
      }
    }
  }, [corpusMode, contextLimit, zipfSlope, heapsExponent])

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'Empirical Distribution / Fitted Curve', x: results.x, y: results.y, colour: t.tab0, width: 2.5 },
          ]),
          points([
            {
              name: 'Measurement Points',
              x: results.x,
              y: results.y,
              colour: corpusMode === 'length' && results.truncatedPct > 20 ? t.tab1 : t.tab0,
              size: 7,
            },
          ]),
          ...(corpusMode !== 'length'
            ? [
                lines([
                  {
                    name: 'Theoretical Reference Slope',
                    x: results.x,
                    y: results.baseline,
                    colour: t.tab2,
                    width: 1.8,
                    dash: 'dashed',
                  },
                ]),
              ]
            : []),
        ],
        {
          figure: fig,
          title: 'Corpus Statistical Profile',
          x: {
            label:
              corpusMode === 'length'
                ? 'Document Sequence Length (Tokens)'
                : corpusMode === 'zipf'
                  ? '$\\log_{10}$ Term Rank (1 to 1,000)'
                  : '$\\log_{10}$ Total Token Volume (1k to 1M Tokens)',
            limits: (corpusMode === 'length' ? [0, 5200] : corpusMode === 'zipf' ? [0, 3.2] : [3.0, 6.2]) as [
              number,
              number,
            ],
          },
          y: {
            label:
              corpusMode === 'length'
                ? 'Relative Token Frequency / Density'
                : corpusMode === 'zipf'
                  ? '$\\log_{10}$ Empirical Frequency'
                  : '$\\log_{10}$ Unique Vocabulary Size (Types)',
            limits: (corpusMode === 'length' ? [0, 80] : corpusMode === 'zipf' ? [1.0, 5.5] : [2.0, 5.5]) as [
              number,
              number,
            ],
          },
        },
      ),
    [results, corpusMode, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Corpus Statistics & Lexical Scaling Explorer"
      caption="Profiling textual corpora tracks sequence length distributions, context window truncation loss, Zipfian word frequency dropoff, and the sublinear vocabulary growth of Heaps' law."
      controls={
        <>
          <Select
            label="corpus profiling metric"
            value={corpusMode}
            options={CORPUS_MODE_OPTIONS}
            onChange={(v) => set({ corpusMode: v })}
          />
          <NumberField
            label="transformer context limit ($L_{\max}$)"
            value={contextLimit}
            onChange={(v) => set({ contextLimit: v })}
            min={256}
            max={4096}
            step={256}
            integer
          />
          <NumberField
            label="Zipf power-law exponent ($s$)"
            value={zipfSlope}
            onChange={(v) => set({ zipfSlope: v })}
            min={0.7}
            max={1.4}
            step={0.05}
          />
          <NumberField
            label="Heaps' law exponent ($\beta$)"
            value={heapsExponent}
            onChange={(v) => set({ heapsExponent: v })}
            min={0.35}
            max={0.7}
            step={0.02}
          />
        </>
      }
      readouts={[
        ...(corpusMode === 'length'
          ? [
              { label: 'Context Cutoff', value: `${contextLimit} tokens` },
              {
                label: (
                  <span className="inline-flex items-center gap-1.5">
                    <span
                      aria-hidden
                      className="size-2 shrink-0 rounded-full"
                      style={{ background: results.truncatedPct > 20 ? t.tab7 : t.tab0 }}
                    />
                    {'Truncated Tail Loss'}
                  </span>
                ),
                value: `${results.truncatedPct.toFixed(1)}% of docs clipped`,
              },
              {
                label: 'Padding Efficiency',
                value: contextLimit > 2048 ? 'High padding overhead on short texts' : 'Balanced context',
              },
            ]
          : []),
        ...(corpusMode === 'zipf'
          ? [
              { label: 'Power-Law Exponent ($s$)', value: `${zipfSlope.toFixed(2)}` },
              { label: 'Hapax Legomena Mass', value: '~50% of distinct words appear exactly once' },
            ]
          : []),
        ...(corpusMode === 'heaps'
          ? [
              { label: 'Heaps Growth Exponent', value: `${heapsExponent.toFixed(2)}` },
              {
                label: 'Vocab at 1M Tokens',
                value: `~${Math.round(Math.pow(10, results.y[results.y.length - 1])).toLocaleString()} subword types`,
              },
            ]
          : []),
      ]}
    >
      <ResponsiveChart aspect={2} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
