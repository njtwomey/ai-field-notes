import { useCallback, useRef, useState } from 'react'

/** An element's content-box size in CSS pixels, kept current with a ResizeObserver. */
export type ElementSize = { width: number; height: number }

/**
 * The size of the element the returned callback ref is attached to (0 × 0 until it is measured). The games draw their
 * canvases at this width, so the views fill the figure's column at any page width.
 */
export function useElementSize<T extends HTMLElement>(): [(el: T | null) => void, ElementSize] {
  const [size, setSize] = useState<ElementSize>({ width: 0, height: 0 })
  const observer = useRef<ResizeObserver | null>(null)
  const ref = useCallback((el: T | null) => {
    observer.current?.disconnect()
    observer.current = null
    if (!el) return
    const measure = (width: number, height: number) =>
      setSize((s) => (s.width === width && s.height === height ? s : { width, height }))
    const ro = new ResizeObserver(([entry]) => {
      if (entry) measure(Math.floor(entry.contentRect.width), Math.floor(entry.contentRect.height))
    })
    ro.observe(el)
    observer.current = ro
  }, [])
  return [ref, size]
}
