import ImageUploader from "@/components/image-uploader"
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card"

export default function Page() {
  return (
    <main className="min-h-dvh flex items-center justify-center p-6">
      <div className="w-full max-w-3xl">
        <Card className="border border-border shadow-sm transition-all hover:shadow-[0_0_24px_rgba(56,189,248,0.25)]">
          <CardHeader>
            {/* Title with accent + tight, futuristic vibes */}
            <CardTitle className="text-balance tracking-tight">
              <span className="text-primary">Neon</span> <span className="text-accent-foreground/90">Captioner</span>
            </CardTitle>
            <CardDescription className="text-pretty">
              Upload an image via drag-and-drop or click. Preview it, then watch your caption stream in, character by
              character.
            </CardDescription>
          </CardHeader>
          <CardContent>
            <ImageUploader />
          </CardContent>
        </Card>
      </div>
    </main>
  )
}
