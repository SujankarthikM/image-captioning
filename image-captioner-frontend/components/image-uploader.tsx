"use client"

import * as React from "react"
import { useState, useCallback, useMemo, useRef } from "react"
import { Button } from "@/components/ui/button"
import { Card, CardContent } from "@/components/ui/card"
import { cn } from "@/lib/utils"

type CaptionResponse = { caption: string } | string

export default function ImageUploader() {
  const [file, setFile] = useState<File | null>(null)
  const [previewUrl, setPreviewUrl] = useState<string | null>(null)
  const [isDragging, setIsDragging] = useState(false)
  const [loading, setLoading] = useState(false)

  // Streaming caption states
  const [fullCaption, setFullCaption] = useState<string | null>(null)
  const [streamedCaption, setStreamedCaption] = useState<string>("")
  const [streaming, setStreaming] = useState(false)
  const timerRef = useRef<number | null>(null)

  const [error, setError] = useState<string | null>(null)

  const clearStream = useCallback(() => {
    if (timerRef.current) {
      window.clearTimeout(timerRef.current)
      timerRef.current = null
    }
    setStreaming(false)
    setStreamedCaption("")
  }, [])

  const onFilesSelected = useCallback(
    (files: FileList | null) => {
      if (!files || files.length === 0) return
      const f = files[0]
      if (!f.type.startsWith("image/")) {
        setError("Please select an image file.")
        return
      }
      setError(null)
      setFullCaption(null)
      clearStream()
      setFile(f)
      const url = URL.createObjectURL(f)
      setPreviewUrl(url)
    },
    [clearStream],
  )

  const onDrop = useCallback(
    (e: React.DragEvent<HTMLLabelElement>) => {
      e.preventDefault()
      e.stopPropagation()
      setIsDragging(false)
      onFilesSelected(e.dataTransfer.files)
    },
    [onFilesSelected],
  )

  const onDragOver = useCallback(
    (e: React.DragEvent<HTMLLabelElement>) => {
      e.preventDefault()
      e.stopPropagation()
      if (!isDragging) setIsDragging(true)
    },
    [isDragging],
  )

  const onDragLeave = useCallback((e: React.DragEvent<HTMLLabelElement>) => {
    e.preventDefault()
    e.stopPropagation()
    setIsDragging(false)
  }, [])

  // Typewriter streaming of a finished caption string
  const startStreaming = useCallback(
    (text: string) => {
      clearStream()
      setStreaming(true)
      setStreamedCaption("")
      let i = 0

      const tick = () => {
        i += 1
        setStreamedCaption(text.slice(0, i))
        if (i < text.length) {
          // Slightly vary speed: faster for letters, tiny pause after spaces/punctuation
          const ch = text[i - 1]
          const delay = ch === " " ? 30 : /[,.!?;:]/.test(ch) ? 70 : 16
          timerRef.current = window.setTimeout(tick, delay)
        } else {
          setStreaming(false)
          timerRef.current = null
        }
      }

      timerRef.current = window.setTimeout(tick, 180)
    },
    [clearStream],
  )

  const handleUpload = useCallback(async () => {
    if (!file) return
    setLoading(true)
    setError(null)
    setFullCaption(null)
    clearStream()

    try {
      const form = new FormData()
      form.append("file", file, file.name)

      const res = await fetch("/api/predict", { method: "POST", body: form })

      if (!res.ok) {
        const txt = await res.text()
        throw new Error(txt || `Request failed: ${res.status}`)
      }

      const contentType = res.headers.get("content-type") || ""
      let result: CaptionResponse
      if (contentType.includes("application/json")) {
        result = await res.json()
      } else {
        result = await res.text()
      }

      const cap = typeof result === "string" ? result : (result.caption ?? JSON.stringify(result))
      setFullCaption(cap)
      startStreaming(cap)
    } catch (err: any) {
      setError(err?.message || "Something went wrong while generating the caption.")
    } finally {
      setLoading(false)
    }
  }, [file, startStreaming, clearStream])

  React.useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl)
      if (timerRef.current) window.clearTimeout(timerRef.current)
    }
  }, [previewUrl])

  const dropClasses = useMemo(
    () =>
      cn(
        "relative flex flex-col items-center justify-center gap-2 rounded-lg border border-dashed p-8 transition-all",
        "bg-card text-foreground",
        isDragging
          ? "border-primary/70 ring-2 ring-primary/40 shadow-[0_0_36px_rgba(56,189,248,0.25)]"
          : "border-border hover:border-primary/40 hover:shadow-[0_0_20px_rgba(236,72,153,0.15)] hover:-translate-y-[1px]",
      ),
    [isDragging],
  )

  return (
    <div className="flex flex-col gap-6">
      <label
        htmlFor="image-input"
        onDrop={onDrop}
        onDragOver={onDragOver}
        onDragLeave={onDragLeave}
        className={dropClasses}
      >
        <input
          id="image-input"
          type="file"
          accept="image/*"
          className="sr-only"
          onChange={(e) => onFilesSelected(e.target.files)}
        />
        {/* subtle neon ring */}
        <div
          className={cn(
            "pointer-events-none absolute inset-0 rounded-lg transition-opacity",
            isDragging ? "opacity-100 ring-2 ring-primary/30" : "opacity-0",
          )}
          aria-hidden="true"
        />
        <div className="flex flex-col items-center gap-2 text-center">
          <div
            className={cn(
              "grid place-items-center rounded-md border border-border p-3 transition-colors",
              "bg-muted/40",
            )}
            aria-hidden="true"
          >
            {/* Minimal neon cross icon */}
            <div className="relative h-6 w-6">
              <span className="absolute left-1/2 top-0 h-full w-[2px] -translate-x-1/2 bg-primary/80" />
              <span className="absolute left-0 top-1/2 h-[2px] w-full -translate-y-1/2 bg-accent-foreground/80" />
            </div>
          </div>
          <p className="text-sm text-muted-foreground">Drag and drop an image here, or click to browse</p>
        </div>
      </label>

      {previewUrl && (
        <Card className="overflow-hidden border border-border shadow-sm transition-transform hover:scale-[1.01]">
          <CardContent className="p-0">
            <div className="relative bg-muted">
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img
                src={previewUrl || "/placeholder.svg?height=480&width=800&query=preview%20image"}
                alt="Selected preview"
                className="w-full max-h-[480px] object-contain transition-opacity duration-300"
              />
              {/* a subtle overlay light bar */}
              <div className="pointer-events-none absolute inset-x-0 top-0 h-1 bg-primary/30" />
            </div>
          </CardContent>
        </Card>
      )}

      <div className="flex items-center gap-3">
        <Button
          type="button"
          onClick={handleUpload}
          disabled={!file || loading}
          className="transition-transform hover:scale-[1.02] active:scale-[0.99] hover:shadow-[0_0_20px_rgba(56,189,248,0.25)]"
        >
          {loading ? (
            <span className="inline-flex items-center gap-2">
              <span className="h-4 w-4 animate-spin rounded-full border-2 border-primary/30 border-t-primary" />
              Generating…
            </span>
          ) : (
            "Generate Caption"
          )}
        </Button>
        {!file && <p className="text-xs text-muted-foreground">Select an image to enable captioning.</p>}
        {fullCaption && !streaming && <span className="text-xs text-muted-foreground">Done</span>}
      </div>

      {error && (
        <div
          role="alert"
          className="rounded-md border border-destructive/30 bg-destructive/5 px-3 py-2 text-sm text-destructive-foreground"
        >
          {error}
        </div>
      )}

      {(streamedCaption || fullCaption) && (
        <Card
          className={cn(
            "border border-border shadow-sm transition-all",
            streaming ? "shadow-[0_0_24px_rgba(236,72,153,0.18)]" : "hover:shadow-[0_0_20px_rgba(56,189,248,0.18)]",
            "animate-in fade-in-0 zoom-in-95",
          )}
        >
          <CardContent className="p-5">
            <p className="mb-2 text-xs uppercase tracking-wide text-muted-foreground">Caption</p>
            <blockquote className="text-pretty text-base leading-relaxed font-mono" aria-live="polite">
              “{streamedCaption || fullCaption}”{/* Blinking caret while streaming */}
              <span
                className={cn(
                  "ml-1 inline-block h-[1em] w-[0.5ch] align-baseline bg-primary/70",
                  streaming ? "animate-[caret_1s_steps(1)_infinite]" : "opacity-0",
                )}
              />
            </blockquote>
          </CardContent>
        </Card>
      )}
    </div>
  )
}
