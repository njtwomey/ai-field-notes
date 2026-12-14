import { useMemo } from 'react'
import { FigureFrame, Select, useParams, useTokens } from 'omai-render/react'

interface RawItem {
  rawCategory: string
  rawPrice: string
  rawWeight: string
  rawDate: string
}

const RAW_INVENTORY: RawItem[] = [
  { rawCategory: 'Laptop', rawPrice: '$1,200', rawWeight: '2.2 kg', rawDate: '2026-10-11' },
  { rawCategory: 'laptop', rawPrice: '€1,100', rawWeight: '4.85 lbs', rawDate: '11/10/2026' },
  { rawCategory: ' LAPTOP ', rawPrice: '£950', rawWeight: '2200 g', rawDate: 'Oct 11, 2026' },
  { rawCategory: 'Smart Phone', rawPrice: '$800', rawWeight: '180 g', rawDate: '2026-10-11' },
  { rawCategory: 'smartphone', rawPrice: '€740', rawWeight: '0.18 kg', rawDate: '2026/10/11' },
  { rawCategory: 'Cell Phone', rawPrice: '$820', rawWeight: '0.40 lbs', rawDate: '11-Oct-2026' },
]

type PipelineStep = 'raw' | 'canonical'

const PIPELINE_STEP_OPTIONS: { value: PipelineStep; label: string }[] = [
  { value: 'raw', label: 'raw multi-source inputs (heterogeneous variants)' },
  { value: 'canonical', label: 'standardised canonical representation' },
]

export function ValueStandardisationVisualizer() {
  const { values, set } = useParams({ pipelineStep: 'raw' as PipelineStep })

  const results = useMemo(() => {
    if (values.pipelineStep === 'raw') {
      return {
        rows: RAW_INVENTORY.map((item) => ({
          category: item.rawCategory,
          price: item.rawPrice,
          weight: item.rawWeight,
          date: item.rawDate,
          isVariant: true,
        })),
      }
    }

    // Standardised canonical form:
    // Category: uppercase canonical enum ['LAPTOP', 'SMARTPHONE']
    // Price: USD normalized (1 EUR = 1.08 USD, 1 GBP = 1.28 USD)
    // Weight: grams (integer) or kg (float)
    // Date: ISO 8601 YYYY-MM-DD
    const canonicalRows = [
      { category: 'LAPTOP', price: '$1,200.00', weight: '2.20 kg', date: '2026-10-11', isVariant: false },
      { category: 'LAPTOP', price: '$1,188.00', weight: '2.20 kg', date: '2026-10-11', isVariant: false },
      { category: 'LAPTOP', price: '$1,216.00', weight: '2.20 kg', date: '2026-10-11', isVariant: false },
      { category: 'SMARTPHONE', price: '$800.00', weight: '0.18 kg', date: '2026-10-11', isVariant: false },
      { category: 'SMARTPHONE', price: '$799.20', weight: '0.18 kg', date: '2026-10-11', isVariant: false },
      { category: 'SMARTPHONE', price: '$820.00', weight: '0.18 kg', date: '2026-10-11', isVariant: false },
    ]

    return { rows: canonicalRows }
  }, [values.pipelineStep])

  // Readouts counted from the rows on screen: distinct category strings, currency symbols, weight units and date
  // layouts (digits and letters masked, so '2026-10-11' and '2026-10-12' share a layout).
  const distinct = (xs: string[]) => [...new Set(xs)]
  const rows = results.rows
  const categories = distinct(rows.map((r) => r.category)).length
  const currencies = distinct(rows.map((r) => r.price.trim()[0]))
  const units = distinct(rows.map((r) => r.weight.replace(/[\d.,\s]/g, '')))
  const dateLayouts = distinct(rows.map((r) => r.date.replace(/\d/g, 'd').replace(/[A-Za-z]/g, 'a'))).length
  const plural = (n: number, one: string, many = `${one}s`) => `${n} ${n === 1 ? one : many}`
  const t = useTokens()

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Entity canonicalisation and value standardisation"
      caption="Six records of two products from different sources, shown raw or standardised with the selector. The raw records write the category six ways and use three currencies, three weight units and five date formats. Standardisation trims and case-folds the categories and maps aliases such as 'Cell Phone' to one name, converts prices to US dollars at a fixed exchange rate, weights to kilograms and dates to ISO 8601."
      exportFormats={[]}
      controls={
        <>
          <Select
            label="standardisation state"
            value={values.pipelineStep}
            options={PIPELINE_STEP_OPTIONS}
            onChange={(v) => set({ pipelineStep: v })}
          />
        </>
      }
      readouts={[
        { label: 'category cardinality', value: plural(categories, 'distinct value') },
        {
          label: 'price scale',
          value: `${plural(currencies.length, 'currency', 'currencies')} (${currencies.join(' ')})`,
        },
        { label: 'weight scale', value: `${plural(units.length, 'unit')} (${units.join(', ')})` },
        { label: 'date standard', value: plural(dateLayouts, 'date format') },
      ]}
    >
      <div style={{ padding: '12px 16px', overflowX: 'auto', fontSize: '13px', lineHeight: 1.5 }}>
        <table style={{ width: '100%', borderCollapse: 'collapse', textAlign: 'left' }}>
          <thead>
            <tr style={{ borderBottom: '2px solid rgba(128,128,128,0.3)', fontWeight: 600 }}>
              <th style={{ padding: '6px 8px' }}>Category</th>
              <th style={{ padding: '6px 8px' }}>Normalized Price</th>
              <th style={{ padding: '6px 8px' }}>Normalized Weight</th>
              <th style={{ padding: '6px 8px' }}>Date (ISO 8601)</th>
            </tr>
          </thead>
          <tbody>
            {results.rows.map((row, idx) => (
              <tr key={idx} style={{ borderBottom: '1px solid rgba(128,128,128,0.15)' }}>
                <td
                  style={{
                    padding: '6px 8px',
                    color: values.pipelineStep === 'canonical' ? t.tab2 : 'inherit',
                    fontWeight: values.pipelineStep === 'canonical' ? 600 : 'normal',
                  }}
                >
                  {row.category}
                </td>
                <td style={{ padding: '6px 8px' }}>{row.price}</td>
                <td style={{ padding: '6px 8px' }}>{row.weight}</td>
                <td style={{ padding: '6px 8px' }}>{row.date}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </FigureFrame>
  )
}
