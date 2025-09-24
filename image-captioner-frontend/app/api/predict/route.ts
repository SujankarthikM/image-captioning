import { NextResponse } from "next/server"

export const runtime = "nodejs" // ensure server features available in Next.js

export async function POST(request: Request) {
  try {
    const form = await request.formData()
    const incoming = form.get("file")
    if (!(incoming instanceof File)) {
      return NextResponse.json({ error: "Missing 'file' in form-data" }, { status: 400 })
    }

    const targetBase = process.env.FLASK_API_URL || "http://127.0.0.1:5000"
    const targetUrl = `${targetBase.replace(/\/$/, "")}/predict`

    const forward = new FormData()
    forward.append("file", incoming, incoming.name)

    const res = await fetch(targetUrl, {
      method: "POST",
      body: forward,
      // Do not set Content-Type; the browser/fetch will set correct multipart boundary
    })

    const contentType = res.headers.get("content-type") || ""
    const status = res.status

    if (contentType.includes("application/json")) {
      const data = await res.json()
      return NextResponse.json(data, { status })
    } else {
      const text = await res.text()
      // Try to normalize plain text into a common shape for the client
      return NextResponse.json({ caption: text }, { status })
    }
  } catch (err: any) {
    return NextResponse.json({ error: err?.message || "Server error" }, { status: 500 })
  }
}
