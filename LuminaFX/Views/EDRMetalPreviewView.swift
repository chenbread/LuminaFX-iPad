import SwiftUI
import MetalKit
import AVFoundation
import CoreImage

/// Live 10-bit EDR (Extended Dynamic Range) Metal Preview Controller
/// Pulls frames from AVPlayer via AVPlayerItemVideoOutput and renders the full AI Relight + SSR + FSR + HDR pipeline live.
@MainActor
final class PreviewPlaybackController: ObservableObject {
    @Published var isPlaying: Bool = false
    @Published var currentTimeSeconds: Double = 0.0
    @Published var durationSeconds: Double = 1.0
    @Published var videoResolutionText: String = "尚未載入影片"
    @Published var edrHeadroomRatio: Float = 1.0
    @Published var liveMemoryMB: Double = 0.0

    let player = AVPlayer()
    private var videoOutput: AVPlayerItemVideoOutput?
    private var displayLink: CADisplayLink?
    private var videoTransform: CGAffineTransform = .identity
    private var orientedBuffer: CVPixelBuffer?

    fileprivate var latestPixelBuffer: CVPixelBuffer?
    fileprivate weak var mtkView: MTKView?
    private let ciContext: CIContext? = {
        guard let dev = MetalContext.shared?.device else { return nil }
        return CIContext(mtlDevice: dev, options: [.cacheIntermediates: false])
    }()

    init() {
        setupDisplayLink()
    }

    func cleanup() {
        player.pause()
        displayLink?.invalidate()
        displayLink = nil
    }

    private func setupDisplayLink() {
        let proxy = DisplayLinkProxy { [weak self] in
            Task { @MainActor in
                self?.tickFrame()
            }
        }
        let link = CADisplayLink(target: proxy, selector: #selector(DisplayLinkProxy.onTick))
        link.preferredFrameRateRange = CAFrameRateRange(minimum: 15, maximum: 30, preferred: 24)
        link.add(to: .main, forMode: .common)
        self.displayLink = link
    }

    func loadVideo(url: URL) async {
        player.pause()
        isPlaying = false
        latestPixelBuffer = nil
        orientedBuffer = nil

        let asset = AVURLAsset(url: url)
        guard let track = (try? await asset.loadTracks(withMediaType: .video))?.first else {
            videoResolutionText = "無法讀取影片軌"
            return
        }

        let naturalSize = (try? await track.load(.naturalSize)) ?? CGSize(width: 1920, height: 1080)
        let prefTransform = (try? await track.load(.preferredTransform)) ?? .identity
        let nominalFPS = (try? await track.load(.nominalFrameRate)) ?? 30.0
        let dur = (try? await asset.load(.duration)) ?? CMTime(seconds: 1, preferredTimescale: 600)

        self.videoTransform = prefTransform
        let transformedRect = CGRect(origin: .zero, size: naturalSize).applying(prefTransform)
        let dispW = Int(abs(transformedRect.width))
        let dispH = Int(abs(transformedRect.height))
        self.durationSeconds = max(CMTimeGetSeconds(dur), 0.1)
        self.currentTimeSeconds = 0.0
        self.videoResolutionText = "\(dispW)×\(dispH) · \(Int(round(nominalFPS)))fps"

        let outAttrs: [String: Any] = [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_64RGBAHalf,
            kCVPixelBufferMetalCompatibilityKey as String: true,
            kCVPixelBufferIOSurfacePropertiesKey as String: [:] as [String: Any]
        ]
        let output = AVPlayerItemVideoOutput(pixelBufferAttributes: outAttrs)
        let item = AVPlayerItem(asset: asset)
        item.add(output)
        self.videoOutput = output
        player.replaceCurrentItem(with: item)

        // Decode initial poster frame immediately
        try? await Task.sleep(nanoseconds: 180_000_000)
        forceGrabFrame(at: .zero, asset: asset)
    }

    func togglePlayPause() {
        guard player.currentItem != nil else { return }
        if isPlaying {
            player.pause()
            isPlaying = false
        } else {
            if currentTimeSeconds >= durationSeconds - 0.08 {
                player.seek(to: .zero, toleranceBefore: .zero, toleranceAfter: .zero)
            }
            player.play()
            isPlaying = true
        }
    }

    func seek(to seconds: Double) {
        let clamped = max(0.0, min(seconds, durationSeconds))
        currentTimeSeconds = clamped
        let target = CMTime(seconds: clamped, preferredTimescale: 600)
        player.seek(to: target, toleranceBefore: .zero, toleranceAfter: .zero) { [weak self] _ in
            Task { @MainActor in
                self?.pullCurrentOutputBuffer(forceRedraw: true)
            }
        }
    }

    func requestRedraw() {
        mtkView?.setNeedsDisplay()
    }

    private func tickFrame() {
        liveMemoryMB = MetalContext.currentMemoryFootprintMB()
        if let screen = mtkView?.window?.windowScene?.screen {
            edrHeadroomRatio = Float(screen.currentEDRHeadroom)
        }

        if player.timeControlStatus == .playing {
            isPlaying = true
            let t = CMTimeGetSeconds(player.currentTime())
            if t.isFinite {
                currentTimeSeconds = min(max(t, 0.0), durationSeconds)
            }
            if currentTimeSeconds >= durationSeconds - 0.04 {
                player.pause()
                isPlaying = false
            }
            pullCurrentOutputBuffer(forceRedraw: false)
        } else if latestPixelBuffer == nil {
            pullCurrentOutputBuffer(forceRedraw: false)
        }
    }

    private func pullCurrentOutputBuffer(forceRedraw: Bool) {
        guard let output = videoOutput else { return }
        let itemTime = output.itemTime(forHostTime: CACurrentMediaTime())
        guard itemTime.isValid else { return }

        if output.hasNewPixelBuffer(forItemTime: itemTime) || forceRedraw {
            if let rawPB = output.copyPixelBuffer(forItemTime: itemTime, itemTimeForDisplay: nil) {
                latestPixelBuffer = normalizeOrientationIfNeeded(rawPB)
                mtkView?.setNeedsDisplay()
            } else if forceRedraw {
                mtkView?.setNeedsDisplay()
            }
        }
    }

    private func forceGrabFrame(at time: CMTime, asset: AVAsset) {
        let gen = AVAssetImageGenerator(asset: asset)
        gen.appliesPreferredTrackTransform = true
        gen.requestedTimeToleranceBefore = .zero
        gen.requestedTimeToleranceAfter = .zero
        if let cgImg = try? gen.copyCGImage(at: time, actualTime: nil) {
            if let pb = Self.makePixelBuffer(from: cgImg) {
                latestPixelBuffer = pb
                mtkView?.setNeedsDisplay()
            }
        }
    }

    private func normalizeOrientationIfNeeded(_ pb: CVPixelBuffer) -> CVPixelBuffer {
        let isIdentity = videoTransform.a == 1 && videoTransform.b == 0 && videoTransform.c == 0 && videoTransform.d == 1
        guard !isIdentity, let ciCtx = ciContext else {
            return pb
        }

        var ciImg = CIImage(cvPixelBuffer: pb).transformed(by: videoTransform)
        // CoreImage origin is bottom-left; translate bounding box back to (0, 0)
        ciImg = ciImg.transformed(by: CGAffineTransform(translationX: -ciImg.extent.origin.x, y: -ciImg.extent.origin.y))
        let targetW = max(Int(round(ciImg.extent.width)), 2)
        let targetH = max(Int(round(ciImg.extent.height)), 2)

        if orientedBuffer == nil || CVPixelBufferGetWidth(orientedBuffer!) != targetW || CVPixelBufferGetHeight(orientedBuffer!) != targetH {
            let attrs: [CFString: Any] = [
                kCVPixelBufferIOSurfacePropertiesKey: [:] as CFDictionary,
                kCVPixelBufferMetalCompatibilityKey: true
            ]
            var newPB: CVPixelBuffer?
            CVPixelBufferCreate(kCFAllocatorDefault, targetW, targetH, kCVPixelFormatType_64RGBAHalf, attrs as CFDictionary, &newPB)
            orientedBuffer = newPB
        }

        if let dst = orientedBuffer {
            ciCtx.render(ciImg, to: dst)
            return dst
        }
        return pb
    }

    private static func makePixelBuffer(from cgImage: CGImage) -> CVPixelBuffer? {
        let w = cgImage.width
        let h = cgImage.height
        let attrs: [CFString: Any] = [
            kCVPixelBufferIOSurfacePropertiesKey: [:] as CFDictionary,
            kCVPixelBufferMetalCompatibilityKey: true,
            kCVPixelBufferCGImageCompatibilityKey: true
        ]
        var pb: CVPixelBuffer?
        guard CVPixelBufferCreate(kCFAllocatorDefault, w, h, kCVPixelFormatType_32BGRA, attrs as CFDictionary, &pb) == kCVReturnSuccess,
              let unwrapped = pb else {
            return nil
        }

        CVPixelBufferLockBaseAddress(unwrapped, [])
        defer { CVPixelBufferUnlockBaseAddress(unwrapped, []) }

        guard let base = CVPixelBufferGetBaseAddress(unwrapped),
              let cs = CGColorSpace(name: CGColorSpace.sRGB),
              let ctx = CGContext(
                data: base,
                width: w,
                height: h,
                bitsPerComponent: 8,
                bytesPerRow: CVPixelBufferGetBytesPerRow(unwrapped),
                space: cs,
                bitmapInfo: CGImageAlphaInfo.premultipliedFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue
              ) else {
            return nil
        }
        ctx.draw(cgImage, in: CGRect(x: 0, y: 0, width: w, height: h))
        return unwrapped
    }
}

private final class DisplayLinkProxy: NSObject {
    let callback: () -> Void
    init(callback: @escaping () -> Void) {
        self.callback = callback
    }
    @objc func onTick() {
        callback()
    }
}

/// UIViewRepresentable wrapping MTKView configured for 16-bit Float Linear Rec.2020 EDR HDR display
struct EDRMetalPreviewView: UIViewRepresentable {
    @ObservedObject var controller: PreviewPlaybackController
    var config: ProcessingConfig
    var enableSplitCompare: Bool
    var splitWipeX: Float

    func makeCoordinator() -> Coordinator {
        Coordinator(parent: self)
    }

    func makeUIView(context: Context) -> MTKView {
        let mtkView = MTKView()
        mtkView.device = MetalContext.shared?.device
        mtkView.delegate = context.coordinator
        mtkView.colorPixelFormat = .rgba16Float
        mtkView.framebufferOnly = false // Required so compute shaders can write directly to drawable.texture
        mtkView.isPaused = true
        mtkView.enableSetNeedsDisplay = true
        mtkView.clearColor = MTLClearColorMake(0.04, 0.04, 0.05, 1.0)
        mtkView.contentMode = .scaleAspectFit
        mtkView.backgroundColor = .clear

        if let metalLayer = mtkView.layer as? CAMetalLayer {
            metalLayer.wantsExtendedDynamicRangeContent = true
            metalLayer.pixelFormat = .rgba16Float
            if let edrColorSpace = CGColorSpace(name: CGColorSpace.extendedLinearITUR_2020) {
                metalLayer.colorspace = edrColorSpace
            }
        }

        controller.mtkView = mtkView
        return mtkView
    }

    func updateUIView(_ uiView: MTKView, context: Context) {
        context.coordinator.parent = self
        if let metalLayer = uiView.layer as? CAMetalLayer {
            let wantsHDR = config.hdrTransferMode.isHDR
            metalLayer.wantsExtendedDynamicRangeContent = wantsHDR
            let targetSpaceName = wantsHDR ? CGColorSpace.extendedLinearITUR_2020 : CGColorSpace.sRGB
            if let cs = CGColorSpace(name: targetSpaceName) {
                metalLayer.colorspace = cs
            }
        }
        uiView.setNeedsDisplay()
    }

    final class Coordinator: NSObject, MTKViewDelegate {
        var parent: EDRMetalPreviewView
        private let renderer: HDRPipelineRenderer? = {
            guard let ctx = MetalContext.shared else { return nil }
            return HDRPipelineRenderer(context: ctx)
        }()

        init(parent: EDRMetalPreviewView) {
            self.parent = parent
        }

        func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {
            view.setNeedsDisplay()
        }

        func draw(in view: MTKView) {
            let latestPB: CVPixelBuffer? = MainActor.assumeIsolated {
                parent.controller.latestPixelBuffer
            }
            guard let drawable = view.currentDrawable,
                  let renderer = renderer,
                  let ctx = MetalContext.shared,
                  let pb = latestPB else {
                // Clear empty preview smoothly
                if let drawable = view.currentDrawable,
                   let passDesc = view.currentRenderPassDescriptor,
                   let cmd = MetalContext.shared?.commandQueue.makeCommandBuffer(),
                   let enc = cmd.makeRenderCommandEncoder(descriptor: passDesc) {
                    enc.endEncoding()
                    cmd.present(drawable)
                    cmd.commit()
                }
                return
            }

            let srcW = CVPixelBufferGetWidth(pb)
            let srcH = CVPixelBufferGetHeight(pb)
            // Keep aspect ratio matched to video inside MTKView
            let maxDrawableEdge: CGFloat = 2048
            let scale = min(1.0, maxDrawableEdge / CGFloat(max(srcW, srcH)))
            let targetSize = CGSize(width: max(2, floor(CGFloat(srcW) * scale)), height: max(2, floor(CGFloat(srcH) * scale)))
            if abs(view.drawableSize.width - targetSize.width) > 2 || abs(view.drawableSize.height - targetSize.height) > 2 {
                view.drawableSize = targetSize
            }

            guard let stageA = renderer.processBaseHDRFrame(
                pixelBuffer: pb,
                config: parent.config,
                retainOriginalLinear: parent.enableSplitCompare
            ) else {
                return
            }

            renderer.upscaleAndEncode(
                linearHDRTexture: stageA.processedLinear,
                originalLinearTexture: stageA.originalLinear,
                to: drawable.texture,
                config: parent.config,
                isLiveEDRPreview: true,
                splitWipeX: parent.splitWipeX,
                enableSplitCompare: parent.enableSplitCompare
            )

            if let cmd = ctx.commandQueue.makeCommandBuffer() {
                cmd.present(drawable)
                cmd.commit()
            }

            ctx.recycleTexture(stageA.processedLinear)
            ctx.recycleTexture(stageA.originalLinear)
        }
    }
}
