import type { ReactNode } from 'react'

/**
 * A specimen: one small, self-contained use of an omai-engine module. It declares what it runs and returns something the lab
 * can show. Modules ship several; the lab lists and searches them, and the test suite runs them as smoke tests.
 */
export type Specimen = {
  /** The topic it belongs to: a path of the notes' taxonomy, e.g. `part-1-mathematical-foundations/statistics/linear-models`. */
  module: string
  title: string
  description: string
  tags?: string[]
  /** Renders the specimen; views from `@lab/views` show engine objects generically. */
  render: () => ReactNode
}
