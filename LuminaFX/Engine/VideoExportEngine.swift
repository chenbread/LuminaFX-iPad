import Foundation
import AVFoundation
import VideoToolbox
import CoreVideo
import Metal
import Photos
import UIKit

/// Live telemetry snapshot during on-device AI HDR video export
struct ExportTelemetry: Equatable {
    var progress: Double = 0.0
    var processedOutputFrames: Int = 0
    var estimatedTotalOutputFrames: Int = 0
    var processingFPS: Double = 0.0
    var memoryFootprintMB: Double = 0.0
    var thermalStateDescription: String = "正常 (Nominal)"
    var outputResolutionText: String = ""
    var statusMessage: String = "準備管線中..."
}

enum VideoExportError: LocalizedError {
    case metalUnavailable
    case noVideoTrack
    case readerInitFailed(String)
    case writerInitFailed(String)
    case pixelBufferPoolUnavailable
    case cancelled
    case exportFailed(String)

    var errorDescription: String? {
        switch self {
        case .metalUnavailable: return "找不到支援 Metal 的 Apple GPU 裝置。"
        case .noVideoTrack: return "所選檔案不包含有效的影片軌道。"
        case .readerInitFailed(let msg): return "影片解碼器初始化失敗：\(msg)"
        case .writerInitFailed(let msg): return "10-bit HEVC 編碼器初始化失敗：\(msg)"
        case .pixelBufferPoolUnavailable: return "無法建立硬體 IOSurface 影像緩衝池。"
        case .cancelled: return "已取消匯出。"
        case .exportFailed(let msg): return "匯出失敗：\(msg)"
        }
    }
}

/// Streaming Zero-Copy Video Post-Processing & 10-bit HEVC Main10 HDR Exporter
final class VideoExportEngine {
    private let cancelLock = NSLock()
    private var _isCancelled: Bool = false

    var isCancelled: Bool {
        cancelLock.lock()
        defer { cancelLock.unlock() }
        return _isCancelled
    }

    func cancel() {
        cancelLock.lock()
        _isCancelled = true
        cancelLock.unlock()
    }

    /// Computes safe even target resolution capped at 4K UHD (3840 long edge) for VideoToolbox HEVC Main10 compatibility
    static func computeTargetDimensions(sourceWidth: Int, sourceHeight: Int, config: ProcessingConfig) -> (width: Int, height: Int) {
        let mult = config.enableFSR ? config.fsrScale.multiplier : 1.0
        var targetW = Double(sourceWidth) * mult
        var targetH = Double(sourceHeight) * mult

        let maxLongEdge = 3840.0
        let currentLong = max(targetW, targetH)
        if currentLong > maxLongEdge {
            let clampScale = maxLongEdge / currentLong
            targetW *= clampScale
            targetH *= clampScale
        }

        let evenW = max(2, (Int(round(targetW)) / 2) * 2)
        let evenH = max(2, (Int(round(targetH)) / 2) * 2)
        return (evenW, evenH)
    }

    /// Runs the full on-device pipeline (AI Depth Relight + SSR + Volumetric + Bloom + RIFE 2x/4x + FSR 1.0 + 10-bit HDR)
    func exportVideo(
        sourceURL: URL,
        config: ProcessingConfig,
        onTelemetry: @escaping @Sendable (ExportTelemetry) -> Void
    ) async throws -> URL {
        cancelLock.lock()
        _isCancelled = false
        cancelLock.unlock()

        guard let context = MetalContext.shared else {
            throw VideoExportError.metalUnavailable
        }
        context.purgePool()

        let asset = AVURLAsset(url: sourceURL, options: [AVURLAssetPreferPreciseDurationAndTimingKey: true])
        let videoTracks = try await asset.loadTracks(withMediaType: .video)
        guard let videoTrack = videoTracks.first else {
            throw VideoExportError.noVideoTrack
        }
        let audioTracks = (try? await asset.loadTracks(withMediaType: .audio)) ?? []

        let naturalSize = try await videoTrack.load(.naturalSize)
        let preferredTransform = try await videoTrack.load(.preferredTransform)
        let nominalFPS = try await videoTrack.load(.nominalFrameRate)
        let duration = try await asset.load(.duration)

        let srcW = max(Int(abs(naturalSize.width)), 2)
        let srcH = max(Int(abs(naturalSize.height)), 2)
        let (dstW, dstH) = Self.computeTargetDimensions(sourceWidth: srcW, sourceHeight: srcH, config: config)

        let sourceFPS = Double(nominalFPS > 1 ? nominalFPS : 30.0)
        let rifeFactor = config.rifeMode.factor
        let targetFPS = sourceFPS * Double(rifeFactor)
        let durationSec = max(CMTimeGetSeconds(duration), 0.1)
        let estSourceFrames = max(Int(round(durationSec * sourceFPS)), 1)
        let estOutputFrames = estSourceFrames * rifeFactor

        let outDir = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first
            ?? FileManager.default.temporaryDirectory
        let timestamp = Int(Date().timeIntervalSince1970)
        let hdrTag = config.hdrTransferMode == .hlg ? "HLG10" : (config.hdrTransferMode == .pq ? "HDR10PQ" : "SDR")
        let outURL = outDir.appendingPathComponent("LuminaFX_\(dstW)x\(dstH)_\(Int(round(targetFPS)))fps_\(hdrTag)_\(timestamp).mov")
        try? FileManager.default.removeItem(at: outURL)

        // Setup AVAssetReader (16-bit half-float RGBA preserves full 10-bit HDR source precision)
        let reader: AVAssetReader
        do {
            reader = try AVAssetReader(asset: asset)
        } catch {
            throw VideoExportError.readerInitFailed(error.localizedDescription)
        }

        let readerVideoSettings: [String: Any] = [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_64RGBAHalf,
            kCVPixelBufferMetalCompatibilityKey as String: true,
            kCVPixelBufferIOSurfacePropertiesKey as String: [:] as [String: Any]
        ]
        let readerVideoOutput = AVAssetReaderTrackOutput(track: videoTrack, outputSettings: readerVideoSettings)
        readerVideoOutput.alwaysCopiesSampleData = false
        guard reader.canAdd(readerVideoOutput) else {
            throw VideoExportError.readerInitFailed("無法附加 16-bit 線性影片讀取管線。")
        }
        reader.add(readerVideoOutput)

        var readerAudioOutput: AVAssetReaderTrackOutput? = nil
        if let audioTrack = audioTracks.first {
            let audioOut = AVAssetReaderTrackOutput(track: audioTrack, outputSettings: nil) // compressed passthrough
            audioOut.alwaysCopiesSampleData = false
            if reader.canAdd(audioOut) {
                reader.add(audioOut)
                readerAudioOutput = audioOut
            }
        }

        // Setup AVAssetWriter (10-bit HEVC Main10 for HDR, or HEVC Main for SDR)
        let writer: AVAssetWriter
        do {
            writer = try AVAssetWriter(outputURL: outURL, fileType: .mov)
        } catch {
            throw VideoExportError.writerInitFailed(error.localizedDescription)
        }

        let pixelsCount = Double(dstW * dstH)
        let targetBitrate = Int(min(max(pixelsCount * targetFPS * 0.16, 18_000_000), 140_000_000))

        var compressionProps: [String: Any] = [
            AVVideoAverageBitRateKey: targetBitrate,
            AVVideoExpectedSourceFrameRateKey: targetFPS,
            AVVideoAllowFrameReorderingKey: true
        ]
        if config.hdrTransferMode.isHDR {
            compressionProps[kVTCompressionPropertyKey_ProfileLevel as String] = kVTProfileLevel_HEVC_Main10_AutoLevel
        }

        let colorProps: [String: Any]
        switch config.hdrTransferMode {
        case .hlg:
            colorProps = [
                AVVideoColorPrimariesKey: AVVideoColorPrimaries_ITU_R_2020,
                AVVideoTransferFunctionKey: AVVideoTransferFunction_ITU_R_2100_HLG,
                AVVideoYCbCrMatrixKey: AVVideoYCbCrMatrix_ITU_R_2020
            ]
        case .pq:
            colorProps = [
                AVVideoColorPrimariesKey: AVVideoColorPrimaries_ITU_R_2020,
                AVVideoTransferFunctionKey: AVVideoTransferFunction_SMPTE_ST_2084_PQ,
                AVVideoYCbCrMatrixKey: AVVideoYCbCrMatrix_ITU_R_2020
            ]
        case .sdr:
            colorProps = [
                AVVideoColorPrimariesKey: AVVideoColorPrimaries_ITU_R_709_2,
                AVVideoTransferFunctionKey: AVVideoTransferFunction_ITU_R_709_2,
                AVVideoYCbCrMatrixKey: AVVideoYCbCrMatrix_ITU_R_709_2
            ]
        }

        let writerVideoSettings: [String: Any] = [
            AVVideoCodecKey: AVVideoCodecType.hevc,
            AVVideoWidthKey: dstW,
            AVVideoHeightKey: dstH,
            AVVideoCompressionPropertiesKey: compressionProps,
            AVVideoColorPropertiesKey: colorProps
        ]

        let writerVideoInput = AVAssetWriterInput(mediaType: .video, outputSettings: writerVideoSettings)
        writerVideoInput.expectsMediaDataInRealTime = false
        writerVideoInput.transform = preferredTransform
        writerVideoInput.mediaTimeScale = CMTimeScale(max(Int(round(targetFPS * 1000)), 60000))

        let outPixelFormat: OSType = config.hdrTransferMode.isHDR
            ? kCVPixelFormatType_64RGBAHalf
            : kCVPixelFormatType_32BGRA
        let adaptorMTLFormat: MTLPixelFormat = config.hdrTransferMode.isHDR
            ? .rgba16Float
            : .bgra8Unorm

        let adaptorAttrs: [String: Any] = [
            kCVPixelBufferPixelFormatTypeKey as String: outPixelFormat,
            kCVPixelBufferWidthKey as String: dstW,
            kCVPixelBufferHeightKey as String: dstH,
            kCVPixelBufferMetalCompatibilityKey as String: true,
            kCVPixelBufferIOSurfacePropertiesKey as String: [:] as [String: Any]
        ]
        let adaptor = AVAssetWriterInputPixelBufferAdaptor(
            assetWriterInput: writerVideoInput,
            sourcePixelBufferAttributes: adaptorAttrs
        )

        guard writer.canAdd(writerVideoInput) else {
            throw VideoExportError.writerInitFailed("無法建立 \(dstW)x\(dstH) HEVC 10-bit 編碼軌道。")
        }
        writer.add(writerVideoInput)

        var writerAudioInput: AVAssetWriterInput? = nil
        if let audioTrack = audioTracks.first, readerAudioOutput != nil {
            let formatDescs = try? await audioTrack.load(.formatDescriptions)
            let audioIn = AVAssetWriterInput(mediaType: .audio, outputSettings: nil, sourceFormatHint: formatDescs?.first)
            audioIn.expectsMediaDataInRealTime = false
            if writer.canAdd(audioIn) {
                writer.add(audioIn)
                writerAudioInput = audioIn
            }
        }

        guard reader.startReading() else {
            throw VideoExportError.readerInitFailed(reader.error?.localizedDescription ?? "Unknown reader failure")
        }
        guard writer.startWriting() else {
            throw VideoExportError.writerInitFailed(writer.error?.localizedDescription ?? "Unknown writer failure")
        }
        writer.startSession(atSourceTime: .zero)

        // Run heavy GPU + Neural Engine streaming loop on a dedicated background thread
        return try await withCheckedThrowingContinuation { continuation in
            DispatchQueue.global(qos: .userInitiated).async {
                let renderer = HDRPipelineRenderer(context: context)
                let rife = RIFEInterpolator(context: context)
                renderer.resetTemporalState()

                guard let pool = adaptor.pixelBufferPool else {
                    reader.cancelReading()
                    writer.cancelWriting()
                    continuation.resume(throwing: VideoExportError.pixelBufferPoolUnavailable)
                    return
                }

                let startWallTime = CFAbsoluteTimeGetCurrent()
                var writtenFrames = 0
                var lastWrittenPTS: CMTime? = nil
                var prevLitTex: MTLTexture? = nil
                var prevPTS: CMTime? = nil

                let resolutionLabel = "\(dstW)×\(dstH) @ \(Int(round(targetFPS)))fps (\(hdrTag))"

                func appendEncodedFrame(linearTex: MTLTexture, pts: CMTime) -> Bool {
                    if let last = lastWrittenPTS, CMTimeCompare(pts, last) <= 0 {
                        return true // Skip duplicate VFR timestamp safely
                    }
                    while !writerVideoInput.isReadyForMoreMediaData {
                        if self.isCancelled { return false }
                        Thread.sleep(forTimeInterval: 0.003)
                    }

                    var outPBOpt: CVPixelBuffer?
                    guard CVPixelBufferPoolCreatePixelBuffer(kCFAllocatorDefault, pool, &outPBOpt) == kCVReturnSuccess,
                          let outPB = outPBOpt else {
                        return false
                    }

                    Self.tagColorAttachments(pixelBuffer: outPB, mode: config.hdrTransferMode)

                    guard let (dstTex, dstToken) = context.makeTexture(from: outPB, pixelFormat: adaptorMTLFormat) else {
                        return false
                    }
                    _ = dstToken
                    renderer.upscaleAndEncode(
                        linearHDRTexture: linearTex,
                        originalLinearTexture: nil,
                        to: dstTex,
                        config: config,
                        isLiveEDRPreview: false
                    )

                    guard adaptor.append(outPB, withPresentationTime: pts) else {
                        return false
                    }
                    lastWrittenPTS = pts
                    writtenFrames += 1
                    return true
                }

                var exportError: Error? = nil

                while reader.status == .reading {
                    if self.isCancelled {
                        exportError = VideoExportError.cancelled
                        break
                    }

                    var shouldBreak = false
                    autoreleasepool {
                        guard let sampleBuffer = readerVideoOutput.copyNextSampleBuffer() else {
                            shouldBreak = true
                            return
                        }
                        let currPTS = CMSampleBufferGetPresentationTimeStamp(sampleBuffer)
                        guard let imageBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else {
                            return
                        }

                        guard let stageA = renderer.processBaseHDRFrame(pixelBuffer: imageBuffer, config: config, retainOriginalLinear: false) else {
                            return
                        }
                        let currLitTex = stageA.processedLinear

                        if let pTex = prevLitTex, let pPTS = prevPTS {
                            // 1. Emit previous original frame at pPTS
                            if !appendEncodedFrame(linearTex: pTex, pts: pPTS) {
                                exportError = VideoExportError.exportFailed(writer.error?.localizedDescription ?? "影格寫入中斷")
                                shouldBreak = true
                                context.recycleTexture(currLitTex)
                                return
                            }

                            // 2. Emit RIFE intermediate frames (2x: t=0.5 | 4x: t=0.25, 0.5, 0.75)
                            let dt = CMTimeSubtract(currPTS, pPTS)
                            if rifeFactor > 1 && CMTimeCompare(dt, .zero) > 0 {
                                let isCut = rife.prepareFramePair(
                                    frame0LinearHDR: pTex,
                                    frame1LinearHDR: currLitTex,
                                    sceneCutThreshold: config.sceneCutThreshold
                                )

                                for step in 1..<rifeFactor {
                                    if self.isCancelled {
                                        exportError = VideoExportError.cancelled
                                        shouldBreak = true
                                        break
                                    }
                                    let t = Float(step) / Float(rifeFactor)
                                    let stepOffset = CMTimeMultiplyByRatio(dt, multiplier: Int32(step), divisor: Int32(rifeFactor))
                                    let interpPTS = CMTimeAdd(pPTS, stepOffset)

                                    if let interpTex = context.checkoutTexture(width: pTex.width, height: pTex.height, pixelFormat: .rgba16Float) {
                                        let ok = rife.interpolatePreparedPair(
                                            frame0LinearHDR: pTex,
                                            frame1LinearHDR: currLitTex,
                                            timestep: t,
                                            isSceneCut: isCut,
                                            outputTexture: interpTex
                                        )
                                        if ok {
                                            _ = appendEncodedFrame(linearTex: interpTex, pts: interpPTS)
                                        }
                                        context.recycleTexture(interpTex)
                                    }
                                }
                            }

                            // Recycle previous frame texture immediately so VRAM never accumulates!
                            context.recycleTexture(pTex)
                        }

                        prevLitTex = currLitTex
                        prevPTS = currPTS

                        // Update live telemetry & apply proactive thermal protection on fanless iPad
                        let elapsed = max(CFAbsoluteTimeGetCurrent() - startWallTime, 0.01)
                        let fps = Double(writtenFrames) / elapsed
                        let prog = min(max(CMTimeGetSeconds(currPTS) / durationSec, 0.0), 0.99)
                        let thermal = ProcessInfo.processInfo.thermalState

                        onTelemetry(ExportTelemetry(
                            progress: prog,
                            processedOutputFrames: writtenFrames,
                            estimatedTotalOutputFrames: estOutputFrames,
                            processingFPS: fps,
                            memoryFootprintMB: MetalContext.currentMemoryFootprintMB(),
                            thermalStateDescription: Self.describeThermalState(thermal),
                            outputResolutionText: resolutionLabel,
                            statusMessage: "AI 光影 + \(config.rifeMode == .off ? "原生幀率" : config.rifeMode.rawValue) + FSR 渲染中..."
                        ))

                        if thermal == .critical {
                            Thread.sleep(forTimeInterval: 0.035)
                        } else if thermal == .serious {
                            Thread.sleep(forTimeInterval: 0.015)
                        }
                    }

                    if shouldBreak { break }
                }

                // Flush trailing final video frame
                if exportError == nil, !self.isCancelled, let finalTex = prevLitTex, let finalPTS = prevPTS {
                    _ = appendEncodedFrame(linearTex: finalTex, pts: finalPTS)
                }
                context.recycleTexture(prevLitTex)
                prevLitTex = nil
                renderer.resetTemporalState()

                if let err = exportError {
                    reader.cancelReading()
                    writer.cancelWriting()
                    try? FileManager.default.removeItem(at: outURL)
                    context.purgePool()
                    continuation.resume(throwing: err)
                    return
                }

                writerVideoInput.markAsFinished()

                // Copy Audio Track Samples (Lossless Passthrough)
                if let audioOut = readerAudioOutput, let audioIn = writerAudioInput {
                    while reader.status == .reading {
                        if self.isCancelled { break }
                        if audioIn.isReadyForMoreMediaData {
                            if let audioSample = audioOut.copyNextSampleBuffer() {
                                _ = audioIn.append(audioSample)
                            } else {
                                break
                            }
                        } else {
                            Thread.sleep(forTimeInterval: 0.002)
                        }
                    }
                    audioIn.markAsFinished()
                }

                if self.isCancelled {
                    reader.cancelReading()
                    writer.cancelWriting()
                    try? FileManager.default.removeItem(at: outURL)
                    context.purgePool()
                    continuation.resume(throwing: VideoExportError.cancelled)
                    return
                }

                writer.finishWriting {
                    context.purgePool()
                    if writer.status == .completed {
                        onTelemetry(ExportTelemetry(
                            progress: 1.0,
                            processedOutputFrames: writtenFrames,
                            estimatedTotalOutputFrames: max(writtenFrames, estOutputFrames),
                            processingFPS: Double(writtenFrames) / max(CFAbsoluteTimeGetCurrent() - startWallTime, 0.01),
                            memoryFootprintMB: MetalContext.currentMemoryFootprintMB(),
                            thermalStateDescription: Self.describeThermalState(ProcessInfo.processInfo.thermalState),
                            outputResolutionText: resolutionLabel,
                            statusMessage: "匯出完成！"
                        ))
                        continuation.resume(returning: outURL)
                    } else {
                        let msg = writer.error?.localizedDescription ?? "封裝 MOV 容器時發生未知錯誤"
                        continuation.resume(throwing: VideoExportError.exportFailed(msg))
                    }
                }
            }
        }
    }

    // MARK: - Save Exported HDR Video to iPad Photos Library

    static func saveToPhotoLibrary(videoURL: URL) async throws {
        let status = await PHPhotoLibrary.requestAuthorization(for: .addOnly)
        guard status == .authorized || status == .limited else {
            throw VideoExportError.exportFailed("未授予「照片」儲存權限，請至 iPad 設定開啟權限，或直接點擊「分享 / 存入檔案」。")
        }

        try await PHPhotoLibrary.shared().performChanges {
            PHAssetChangeRequest.creationRequestForAssetFromVideo(atFileURL: videoURL)
        }
    }

    private static func tagColorAttachments(pixelBuffer: CVPixelBuffer, mode: HDRTransferMode) {
        switch mode {
        case .hlg:
            CVBufferSetAttachment(pixelBuffer, kCVImageBufferColorPrimariesKey, kCVImageBufferColorPrimaries_ITU_R_2020, .shouldPropagate)
            CVBufferSetAttachment(pixelBuffer, kCVImageBufferTransferFunctionKey, kCVImageBufferTransferFunction_ITU_R_2100_HLG, .shouldPropagate)
            CVBufferSetAttachment(pixelBuffer, kCVImageBufferYCbCrMatrixKey, kCVImageBufferYCbCrMatrix_ITU_R_2020, .shouldPropagate)
        case .pq:
            CVBufferSetAttachment(pixelBuffer, kCVImageBufferColorPrimariesKey, kCVImageBufferColorPrimaries_ITU_R_2020, .shouldPropagate)
            CVBufferSetAttachment(pixelBuffer, kCVImageBufferTransferFunctionKey, kCVImageBufferTransferFunction_SMPTE_ST_2084_PQ, .shouldPropagate)
            CVBufferSetAttachment(pixelBuffer, kCVImageBufferYCbCrMatrixKey, kCVImageBufferYCbCrMatrix_ITU_R_2020, .shouldPropagate)
        case .sdr:
            CVBufferSetAttachment(pixelBuffer, kCVImageBufferColorPrimariesKey, kCVImageBufferColorPrimaries_ITU_R_709_2, .shouldPropagate)
            CVBufferSetAttachment(pixelBuffer, kCVImageBufferTransferFunctionKey, kCVImageBufferTransferFunction_ITU_R_709_2, .shouldPropagate)
            CVBufferSetAttachment(pixelBuffer, kCVImageBufferYCbCrMatrixKey, kCVImageBufferYCbCrMatrix_ITU_R_709_2, .shouldPropagate)
        }
    }

    private static func describeThermalState(_ state: ProcessInfo.ThermalState) -> String {
        switch state {
        case .nominal:  return "散熱良好 (Nominal)"
        case .fair:     return "溫熱正常 (Fair)"
        case .serious:  return "高溫智慧控頻中 (Serious)"
        case .critical: return "過熱保護節流中 (Critical)"
        @unknown default: return "正常"
        }
    }
}
