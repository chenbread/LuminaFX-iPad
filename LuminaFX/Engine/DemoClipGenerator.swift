import Foundation
import AVFoundation
import CoreVideo
import CoreGraphics

/// Generates a 3.5-second 1280x720 30fps procedural 3D-shaded architectural & neon motion video clip on-device
/// so users can immediately test AI Depth Relighting, SSR, Volumetric God Rays, RIFE 120fps, FSR 4K, and 10-bit HDR.
enum DemoClipGenerator {
    static func generateDemoVideo() async throws -> URL {
        let outURL = FileManager.default.temporaryDirectory.appendingPathComponent("LuminaFX_DemoScene.mov")
        if FileManager.default.fileExists(atPath: outURL.path) {
            return outURL
        }

        return try await withCheckedThrowingContinuation { continuation in
            DispatchQueue.global(qos: .userInitiated).async {
                do {
                    let width = 1280
                    let height = 720
                    let fps: Int32 = 30
                    let totalFrames = 90 // 3.0 seconds

                    let writer = try AVAssetWriter(outputURL: outURL, fileType: .mov)
                    let settings: [String: Any] = [
                        AVVideoCodecKey: AVVideoCodecType.hevc,
                        AVVideoWidthKey: width,
                        AVVideoHeightKey: height
                    ]
                    let input = AVAssetWriterInput(mediaType: .video, outputSettings: settings)
                    input.expectsMediaDataInRealTime = false

                    let attrs: [String: Any] = [
                        kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
                        kCVPixelBufferWidthKey as String: width,
                        kCVPixelBufferHeightKey as String: height,
                        kCVPixelBufferCGImageCompatibilityKey as String: true
                    ]
                    let adaptor = AVAssetWriterInputPixelBufferAdaptor(
                        assetWriterInput: input,
                        sourcePixelBufferAttributes: attrs
                    )
                    writer.add(input)
                    writer.startWriting()
                    writer.startSession(atSourceTime: .zero)

                    let colorSpace = CGColorSpace(name: CGColorSpace.sRGB)!

                    for frame in 0..<totalFrames {
                        while !input.isReadyForMoreMediaData {
                            Thread.sleep(forTimeInterval: 0.002)
                        }
                        guard let pool = adaptor.pixelBufferPool else { break }
                        var pbOpt: CVPixelBuffer?
                        CVPixelBufferPoolCreatePixelBuffer(kCFAllocatorDefault, pool, &pbOpt)
                        guard let pb = pbOpt else { continue }

                        CVPixelBufferLockBaseAddress(pb, [])
                        if let base = CVPixelBufferGetBaseAddress(pb),
                           let ctx = CGContext(
                            data: base,
                            width: width,
                            height: height,
                            bitsPerComponent: 8,
                            bytesPerRow: CVPixelBufferGetBytesPerRow(pb),
                            space: colorSpace,
                            bitmapInfo: CGImageAlphaInfo.premultipliedFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue
                           ) {
                            let t = CGFloat(frame) / CGFloat(totalFrames)
                            drawProceduralScene(ctx: ctx, width: CGFloat(width), height: CGFloat(height), t: t, colorSpace: colorSpace)
                        }
                        CVPixelBufferUnlockBaseAddress(pb, [])

                        let pts = CMTime(value: CMTimeValue(frame), timescale: fps)
                        _ = adaptor.append(pb, withPresentationTime: pts)
                    }

                    input.markAsFinished()
                    writer.finishWriting {
                        if writer.status == .completed {
                            continuation.resume(returning: outURL)
                        } else {
                            continuation.resume(throwing: writer.error ?? VideoExportError.exportFailed("測試短片建立失敗"))
                        }
                    }
                } catch {
                    continuation.resume(throwing: error)
                }
            }
        }
    }

    private static func drawProceduralScene(ctx: CGContext, width: CGFloat, height: CGFloat, t: CGFloat, colorSpace: CGColorSpace) {
        // 1. Twilight sky gradient (far background for Volumetric God Rays & Depth)
        let skyColors = [
            CGColor(colorSpace: colorSpace, components: [0.05, 0.08, 0.18, 1.0])!,
            CGColor(colorSpace: colorSpace, components: [0.16, 0.22, 0.38, 1.0])!,
            CGColor(colorSpace: colorSpace, components: [0.85, 0.52, 0.26, 1.0])!
        ] as CFArray
        if let skyGrad = CGGradient(colorsSpace: colorSpace, colors: skyColors, locations: [0.0, 0.65, 1.0]) {
            ctx.drawLinearGradient(skyGrad, start: CGPoint(x: 0, y: height), end: CGPoint(x: 0, y: height * 0.35), options: [])
        }

        // Glowing sun disc (triggers HDR ITM & Volumetric Rays)
        let sunX = width * (0.25 + 0.18 * sin(t * .pi * 2.0))
        let sunY = height * 0.68
        let sunColors = [
            CGColor(colorSpace: colorSpace, components: [1.0, 0.98, 0.90, 1.0])!,
            CGColor(colorSpace: colorSpace, components: [1.0, 0.65, 0.25, 0.0])!
        ] as CFArray
        if let sunGrad = CGGradient(colorsSpace: colorSpace, colors: sunColors, locations: [0.0, 1.0]) {
            ctx.drawRadialGradient(
                sunGrad,
                startCenter: CGPoint(x: sunX, y: sunY),
                startRadius: 4,
                endCenter: CGPoint(x: sunX, y: sunY),
                endRadius: 95,
                options: []
            )
        }

        // 2. Reflective wet floor plane with perspective grid
        let floorColors = [
            CGColor(colorSpace: colorSpace, components: [0.12, 0.14, 0.20, 1.0])!,
            CGColor(colorSpace: colorSpace, components: [0.04, 0.05, 0.08, 1.0])!
        ] as CFArray
        if let floorGrad = CGGradient(colorsSpace: colorSpace, colors: floorColors, locations: [0.0, 1.0]) {
            ctx.saveGState()
            ctx.addRect(CGRect(x: 0, y: 0, width: width, height: height * 0.38))
            ctx.clip()
            ctx.drawLinearGradient(floorGrad, start: CGPoint(x: 0, y: height * 0.38), end: CGPoint(x: 0, y: 0), options: [])
            ctx.restoreGState()
        }

        // Architectural pillars (strong depth silhouettes for God Rays & Relighting)
        let pillarXs: [CGFloat] = [0.14, 0.36, 0.64, 0.86]
        for (idx, px) in pillarXs.enumerated() {
            let parallax = sin(t * .pi * 2.0) * CGFloat(14 + idx * 6)
            let x = width * px + parallax - 36
            let h = height * (0.55 + CGFloat(idx % 2) * 0.12)
            ctx.setFillColor(CGColor(colorSpace: colorSpace, components: [0.15, 0.17, 0.23, 1.0])!)
            ctx.fill(CGRect(x: x, y: height * 0.22, width: 72, height: h))
            // Crisp highlight edge (tests FSR 1.0 EASU + RCAS diagonal/edge sharpening)
            ctx.setFillColor(CGColor(colorSpace: colorSpace, components: [0.42, 0.50, 0.68, 1.0])!)
            ctx.fill(CGRect(x: x, y: height * 0.22, width: 8, height: h))
        }

        // 3. Fast-moving foreground 3D shaded sphere (tests RIFE 2x/4x smooth optical flow interpolation!)
        let sphereX = width * (0.18 + 0.64 * (0.5 - 0.5 * cos(t * .pi * 2.0)))
        let sphereY = height * (0.36 + 0.08 * sin(t * .pi * 4.0))
        let radius: CGFloat = 86
        let sphereColors = [
            CGColor(colorSpace: colorSpace, components: [0.96, 0.98, 1.0, 1.0])!,
            CGColor(colorSpace: colorSpace, components: [0.20, 0.56, 0.92, 1.0])!,
            CGColor(colorSpace: colorSpace, components: [0.04, 0.10, 0.24, 1.0])!
        ] as CFArray
        if let sphereGrad = CGGradient(colorsSpace: colorSpace, colors: sphereColors, locations: [0.0, 0.45, 1.0]) {
            ctx.saveGState()
            ctx.addEllipse(in: CGRect(x: sphereX - radius, y: sphereY - radius, width: radius * 2, height: radius * 2))
            ctx.clip()
            ctx.drawRadialGradient(
                sphereGrad,
                startCenter: CGPoint(x: sphereX - radius * 0.32, y: sphereY + radius * 0.35),
                startRadius: 6,
                endCenter: CGPoint(x: sphereX, y: sphereY),
                endRadius: radius,
                options: []
            )
            ctx.restoreGState()
        }
    }
}
